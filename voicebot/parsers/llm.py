"""Method 3: a large language model (Claude) with a JSON-schema output.

Needs the `anthropic` package and an API key (ANTHROPIC_API_KEY) or an
`ant auth login` profile. Structured outputs guarantee valid JSON, so the
answer can always be turned into a Goal.
"""

from __future__ import annotations

import json

from voicebot.goal import Goal
from voicebot.parsers.prompt import SCHEMA, SYSTEM

class LLMParser:
    name = "llm"

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low"):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model
        self.effort = effort  # simple classification: low effort keeps latency down

    def parse(self, text: str) -> Goal:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=SYSTEM,
            messages=[{"role": "user", "content": text}],
            output_config={"effort": self.effort,
                           "format": {"type": "json_schema", "schema": SCHEMA}},
        )
        if response.stop_reason == "refusal":
            return Goal(None, None)
        raw = next(b.text for b in response.content if b.type == "text")
        return Goal.from_dict(json.loads(raw))
