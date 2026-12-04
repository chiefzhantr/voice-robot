"""The three command-understanding methods we compare."""

from __future__ import annotations


def get_parser(name: str, **kwargs):
    if name == "rules":
        from voicebot.parsers.rules import RuleParser

        return RuleParser()
    if name == "bert":
        from voicebot.parsers.bert import BertParser

        return BertParser(kwargs.get("model_dir", "models/distilbert"))
    if name == "llm":
        from voicebot.parsers.llm import LLMParser

        return LLMParser(model=kwargs.get("llm_model") or "claude-opus-5-5")
    if name == "qwen":
        from voicebot.parsers.local_llm import LocalLLMParser

        return LocalLLMParser(model=kwargs.get("local_model") or "qwen2.5:3b")
    raise ValueError(f"unknown parser {name!r} (use rules, bert, llm or qwen)")
