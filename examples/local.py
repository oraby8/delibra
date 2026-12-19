import os

import dspy

from delibra import Debate, Panel, Persona

lm = dspy.LM(
    "openai/" + os.getenv("MODEL", "Qwen/Qwen3-1.7B"),
    api_base=os.getenv("API_BASE", "http://127.0.0.1:18431/v1"),
    api_key="local",
    model_type="chat",
    engine="lm15",
    max_tokens=2400,
    temperature=0,
    cache=False,
)
panel = Panel(
    topic="Should our software company adopt a four-day week?",
    context=["/no_think"],
    claims=[
        "A four-day week would improve retention.",
        "The support team can maintain current coverage without hiring.",
    ],
    agents=[
        Persona(
            name="Maya",
            background="HR director focused on burnout",
            values=["Employee wellbeing"],
        ),
        Persona(
            name="Sam",
            background="Operations lead managing a 24/7 support desk",
            personality="Skeptical",
            beliefs=["Coverage gaps increase stress"],
        ),
    ],
)
with dspy.context(lm=lm, adapter=dspy.JSONAdapter()):
    report = Debate()(panel)
print(report.model_dump_json(indent=2))
