import dspy
import pytest

from delibra import Debate, Panel, Persona, Report, SearchPolicy, SearXNG, Source


def panel(search=False):
    return Panel(
        topic="Transit",
        agents=[
            Persona(
                name="A",
                background="driver",
                private_notes=["secretA"],
                search=SearchPolicy(enabled=search),
            ),
            Persona(name="B", background="planner"),
        ],
    )


def ballot(*stances, citations=()):
    return {
        "judgment": {
            "argument": "my argument",
            "votes": [
                {"stance": s, "confidence": 0.6, "reason": "cost"} for s in stances
            ],
            "citations": list(citations),
        }
    }


def test_debate():
    first = ballot("oppose", "support", "uncertain")
    last = ballot("support", "support", "uncertain")
    other = ballot("support", "oppose", "support")
    answers = [
        {"claims": ["a", "b", "c"]},
        first,
        other,
        first,
        other,
        last,
        other,
        {"analysis": "Cost drives disagreement", "open_questions": ["Price?"]},
    ]
    lm = dspy.utils.DummyLM(answers)
    with dspy.context(lm=lm):
        result = Debate(retries=0)(panel())
    assert [f.status for f in result.findings] == [
        "consensus",
        "disagreement",
        "unresolved",
    ]
    assert result.findings[0].changed == ["A"]
    assert Report.model_validate_json(result.model_dump_json()) == result
    messages = [str(x["messages"]) for x in lm.history]
    assert "my argument" not in messages[2]
    assert "my argument" in messages[3]
    assert "secretA" not in messages[4]


def test_search_isolation():
    calls = []

    def search(topic, policy):
        calls.append(topic)
        return [
            Source(title="Shared", url="https://example.org"),
            Source(title="unpublished", url="https://example.net"),
        ]

    p = panel(True).model_copy(update={"claims": ("costs",)})
    lm = dspy.utils.DummyLM(
        [ballot("support", citations=[1]), ballot("oppose")] * 3
        + [{"analysis": "split", "open_questions": []}]
    )
    with dspy.context(lm=lm):
        result = Debate(search=search)(p)
    assert calls == ["Transit"]
    assert result.transcript[0].sources[1].title == "Shared"
    assert "unpublished" not in result.model_dump_json()
    assert "unpublished" not in str(lm.history[3]["messages"])


def test_missing_search():
    with pytest.raises(ValueError, match="search provider"):
        Debate()(panel(True))


@pytest.mark.parametrize(
    "bad,error",
    [
        (ballot("support", citations=[1]), "citation"),
        (ballot("oppose", "support"), "one vote"),
    ],
)
def test_reject(bad, error):
    with (
        dspy.context(lm=dspy.utils.DummyLM([{"claims": ["a"]}, bad])),
        pytest.raises(ValueError, match=error),
    ):
        Debate(retries=0)(panel())


def test_domains(monkeypatch):
    class Results:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "results": [
                    {"title": "x", "url": url}
                    for url in [
                        "file:///etc",
                        "https://fakeexample.org",
                        "https://example.org.evil.net",
                        "https://news.example.org",
                        "https://example.org",
                    ]
                ]
            }

    def get(url, **kwargs):
        assert kwargs["params"]["q"] == "Transit (site:example.org)"
        return Results()

    monkeypatch.setattr("requests.get", get)
    client = SearXNG("http://localhost/search")
    assert client("offline", SearchPolicy()) == ()
    assert [
        s.url.host
        for s in client(
            "Transit", SearchPolicy(enabled=True, domains=["example.org"], limit=1)
        )
    ] == ["news.example.org"]


def test_unique():
    with pytest.raises(ValueError, match="unique"):
        Panel(topic="Test", agents=panel().agents, claims=["A", "a"])


def test_retry_and_separate_models():
    first = dspy.utils.DummyLM([ballot("support", "support")] + [ballot("oppose")] * 3)
    second = dspy.utils.DummyLM([ballot("support")] * 3)
    moderator = dspy.utils.DummyLM(
        [{"claims": ["cost"]}, {"analysis": "split", "open_questions": []}]
    )
    with dspy.context(lm=moderator):
        result = Debate(agent_lms={"A": first, "B": second})(panel())
    assert result.findings[0].status == "disagreement"
    assert len(first.history) == 4
    assert "Fix your previous error" in str(first.history[1]["messages"])
    assert len(second.history) == 3


def test_all_uncertain():
    lm = dspy.utils.DummyLM(
        [{"claims": ["cost"]}]
        + [ballot("uncertain")] * 6
        + [{"analysis": "unknown", "open_questions": []}]
    )
    with dspy.context(lm=lm):
        assert Debate()(panel()).findings[0].status == "unresolved"
