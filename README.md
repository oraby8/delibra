# Delibra

A Python library for simulated persona debates. Python 3.11+, DSPy 3.5.
Install from this directory with `uv sync --locked` or use `pip install .` in another project.

## Try it

On server4-ts, from ~/delibra, launch the optional local model in a separate terminal.
The example uses Qwen3-1.7B with vLLM on one GPU. The cached weights are in .smoke/hf.

```sh
HF_HOME="$PWD/.smoke/hf" CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen3-1.7B --host 127.0.0.1 --port 18431 --gpu-memory-utilization .23 --max-model-len 8192 --enforce-eager --generation-config vllm
```

After the server starts, run `uv run examples/local.py`. Override MODEL and API_BASE for another compatible chat server. The /no_think context hint is specific to Qwen. A real run is saved in examples/report.json. No GPU is needed to read it or run the automated tests.

## Library usage

```python
import dspy
from delibra import Debate, Panel, Persona, SearchPolicy, SearXNG

panel = Panel(
    topic="Should the city pilot free bus fares?",
    context=["The pilot would last six months."],
    agents=[
        Persona(
            name="Nora",
            background="Transit planner",
            values=["Access"],
            private_notes=["Focus on ridership"],
        ),
        Persona(
            name="Ali",
            background="City budget analyst",
            personality="Skeptical",
            reasoning="Compare opportunity costs",
        ),
    ],
    rounds=2,
)
lm = dspy.LM(
    "openai/Qwen/Qwen3-1.7B",
    model_type="chat",
    engine="lm15",
    api_key="local",
    api_base="http://127.0.0.1:18431/v1",
)
with dspy.context(lm=lm, adapter=dspy.JSONAdapter()):
    report = Debate()(panel)
for finding in report.findings:
    print(finding.claim, finding.status, finding.changed, finding.final)
print(report.analysis, report.open_questions)
```

Omit claims to let DSPy propose the agenda or supply a list of affirmative statements for reproducible comparisons. Use Debate(agent_lms={"Ali": another_lm}) for a model override. Panel and Report support model_dump_json() and model_validate_json(). Each run starts fresh.

## Search permissions

Search is disabled by default. To enable it, set the following on an individual Persona and supply a trusted SearXNG endpoint with JSON enabled to Debate.

```python
researcher = Persona(
    name="Lee",
    background="Researcher",
    search=SearchPolicy(enabled=True, domains=["worldbank.org"], limit=3),
)
engine = Debate(search=SearXNG("http://127.0.0.1:8080/search"))
```

Include researcher in the panel and call engine(panel) inside the DSPy context.
Each enabled persona gets one topic query before opening. The provider receives the topic and optional site filters. SearXNG can send queries to external engines. Domains restrict returned sources, including subdomains. The library reads snippets only. A custom callable taking (topic, policy) can supply a sequence of Source objects and must enforce its own filters.

Private notes and uncited results go only to the assigned agent prompt. Agents may repeat them publicly. Model providers and DSPy logs may see prompts. Treat snippets and generated text as untrusted. Citation numbers refer to the source map on each turn. Validation checks references, not factual accuracy.

## Interpretation and testing

Opening judgments are independent. Later phases share all completed rounds, including cited sources. Calls run sequentially against the same snapshot per phase. Final votes determine each claim status. Unanimous support or opposition counts as consensus. Both support and opposition constitute disagreement. Other combinations remain unresolved. Confidence is subjective. The model writes the analysis from opening and final votes and reasons. Inspect the transcript for details.

The default retries one wrong vote count or invalid citation. Other errors propagate. Long panels may exceed the model context window. Budget one call per agent per phase, one synthesis and optionally one agenda call, plus retries.

Run `uv run pytest -q`, `uv run ruff check`, `uv run python scripts/licenses.py` and `uv build`. DEPENDENCIES.tsv lists reviewed installed dependency metadata on Linux. The audit flags unfamiliar licenses. External search services and inference servers are separate from the Python package.
