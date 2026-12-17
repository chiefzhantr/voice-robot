"""Pre-demo check: run this before the presentation.

    python check_setup.py          # quick checks
    python check_setup.py --mic    # also records 3 s and transcribes it (say "go to the red ball")
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

OK, BAD, WARN = "\033[32mOK  \033[0m", "\033[31mFAIL\033[0m", "\033[33mWARN\033[0m"
problems = 0


def check(name, fn, required=True):
    global problems
    try:
        msg = fn()
        print(f"{OK} {name}" + (f": {msg}" if msg else ""))
    except Exception as e:
        print(f"{BAD if required else WARN} {name}: {e}")
        if required:
            problems += 1


def py():
    v = sys.version_info
    assert v >= (3, 10), f"Python {v.major}.{v.minor}; use 3.12 (.venv)"
    return f"{v.major}.{v.minor}.{v.micro} ({sys.executable})"


def sim():
    from voicebot.agent import RobotAgent
    from voicebot.parsers.rules import RuleParser
    from voicebot.world import make_env

    env = make_env(render_mode=None)
    env.reset(seed=1)
    log = RobotAgent(RuleParser()).run(env, env.unwrapped.mission)
    assert log.env_success, log.status
    return f"robot solved '{log.text}'"


def window():
    import pygame  # noqa: F401

    return "pygame available for the live window"


def bert():
    assert Path("models/distilbert/heads.pt").exists(), "no model: run `python train_bert.py`"
    from voicebot.parsers.bert import BertParser

    g = BertParser().parse("fetch the red ball")
    assert g.action == "pickup" and g.color == "red", g
    return str(g)


def whisper_model():
    cache = Path.home() / ".cache" / "whisper" / "base.pt"
    assert cache.exists(), "base model not downloaded yet (first --voice run downloads 140 MB: needs internet)"
    import whisper  # noqa: F401

    return "base model cached"


def mic():
    import sounddevice as sd

    return sd.query_devices(kind="input")["name"]


def ollama():
    with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3) as r:
        names = [m["name"] for m in json.load(r)["models"]]
    assert any(n.startswith("qwen2.5") for n in names), f"no qwen model: {names}"
    return ", ".join(names)


def tts():
    from voicebot.speech import Speaker

    s = Speaker()
    s.say("Voice check. If you can hear me, replies work.")
    return "spoke a test phrase (you should have heard it)"


def mic_test():
    from voicebot.speech import WhisperSTT, record

    stt = WhisperSTT("base")
    print("     Speak now for 3 seconds...")
    audio = record(seconds=3)
    level = float(abs(audio).max()) if len(audio) else 0.0
    assert level > 0.01, "silence recorded: allow microphone access for VS Code / Terminal in System Settings"
    t0 = time.perf_counter()
    text = stt.transcribe(audio)
    return f"heard {text!r} in {time.perf_counter() - t0:.2f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mic", action="store_true")
    args = ap.parse_args()

    check("Python", py)
    check("Simulator + planner", sim)
    check("Live window", window)
    check("DistilBERT parser", bert)
    check("Whisper", whisper_model)
    check("Microphone device", mic)
    check("Voice replies", tts, required=False)
    check("Ollama + Qwen (only for --parser qwen)", ollama, required=False)
    if args.mic:
        check("Microphone + Whisper", mic_test)
    print("\nAll required checks passed." if problems == 0 else f"\n{problems} problem(s) to fix.")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
