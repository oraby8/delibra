from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    field_validator,
    model_validator,
)


class Record(BaseModel):
    model_config = ConfigDict(
        extra="forbid", str_strip_whitespace=True, frozen=True, str_min_length=1
    )


class SearchPolicy(Record):
    enabled: bool = False
    domains: tuple[str, ...] = ()
    limit: int = Field(default=3, ge=1, le=10)

    @field_validator("domains")
    @classmethod
    def domains_only(cls, domains):
        import re

        if any(
            not re.fullmatch(r"[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+", d) for d in domains
        ):
            raise ValueError("Specify host names without schemes or paths")
        return tuple(d.lower() for d in domains)


class Persona(Record):
    name: str
    background: str
    personality: str = "Reflective"
    reasoning: str = "Evidence-based"
    values: tuple[str, ...] = ()
    beliefs: tuple[str, ...] = ()
    biases: tuple[str, ...] = ()
    private_notes: tuple[str, ...] = ()
    search: SearchPolicy = Field(default_factory=SearchPolicy)


class Panel(Record):
    topic: str
    agents: tuple[Persona, ...] = Field(min_length=2)
    claims: tuple[str, ...] = ()
    context: tuple[str, ...] = ()
    rounds: int = Field(default=1, ge=1, le=20)

    @model_validator(mode="after")
    def distinct(self):
        for items in ([a.name for a in self.agents], self.claims):
            if len({x.casefold() for x in items}) != len(items):
                raise ValueError("Names and claims must be unique")
        return self


class Source(Record):
    url: HttpUrl
    title: str
    snippet: str = ""


class Vote(Record):
    stance: Literal["support", "oppose", "uncertain"]
    confidence: float = Field(ge=0, le=1)
    reason: str


class Judgment(Record):
    argument: str
    votes: tuple[Vote, ...]
    citations: tuple[int, ...] = ()


class Turn(Record):
    agent: str
    phase: str
    judgment: Judgment
    sources: dict[int, Source] = Field(default_factory=dict)


class Finding(Record):
    claim: str
    status: Literal["consensus", "disagreement", "unresolved"]
    opening: dict[str, Vote]
    final: dict[str, Vote]

    @property
    def changed(self):
        return [
            name
            for name, v in self.final.items()
            if v.stance != self.opening[name].stance
        ]


class Report(Record):
    topic: str
    transcript: tuple[Turn, ...]
    findings: tuple[Finding, ...]
    analysis: str
    open_questions: tuple[str, ...]
