"""Full-system test on the recorded voice commands (weeks 12-13).

    python eval_voice.py --parser rules --whisper-model base
    python eval_voice.py --parser bert  --whisper-model small

For every recording: Whisper -> parser -> planner -> robot, on the same map
(level + seed) it was recorded on. To trace failures to a stage, the same
command is also run with the *reference* text (perfect speech recognition):

    stt_error     : fails with Whisper text, but works with the reference text
    parse_error   : wrong goal even with the reference text
    plan_error    : right goal, but planning / execution failed

Metrics: WER (overall and per language), parse accuracy, end-to-end success,
and latency (speech-to-movement, target < 3 s).
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
import time
from collections import Counter
from pathlib import Path

import jiwer

from voicebot.agent import RobotAgent
from voicebot.goal import Goal
from voicebot.parsers import get_parser
from voicebot.speech import WhisperSTT, load_wav
from voicebot.world import make_env


def normalize(s: str) -> str:
    return " ".join(jiwer.RemovePunctuation()(s.lower()).split())


def run(agent, row, text):
    env = make_env(row["level"], render_mode=None)
    env.reset(seed=int(row["seed"]))
    return agent.run(env, text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="recordings/index.csv")
    ap.add_argument("--parser", default="rules", choices=["rules", "bert", "llm", "qwen"])
    ap.add_argument("--planner", default="astar")
    ap.add_argument("--whisper-model", default="base")
    ap.add_argument("--language", default=None, help="force Whisper language (default: from the index)")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.index)))
    root = Path(args.index).parent
    agent = RobotAgent(get_parser(args.parser), args.planner)
    stt_models = {}

    results = []
    for row in rows:
        lang = args.language or row["language"]
        if lang not in stt_models:
            stt_models[lang] = WhisperSTT(args.whisper_model, lang)
        audio = load_wav(root / row["file"])
        t0 = time.perf_counter()
        hyp = stt_models[lang].transcribe(audio)
        stt_s = time.perf_counter() - t0

        log = run(agent, row, hyp)
        ref_log = run(agent, row, row["reference"])
        gold = Goal.from_dict(row)
        parsed_ok = Goal.from_dict(log.goal) == gold
        ref_parsed_ok = Goal.from_dict(ref_log.goal) == gold

        if log.env_success:
            cause = "ok"
        elif not ref_parsed_ok:
            cause = "parse_error"
        elif ref_log.env_success:
            cause = "stt_error"
        else:
            cause = "plan_error"

        latency = stt_s + log.timings.get("parse", 0) + log.timings.get("plan", 0)
        results.append({
            "file": row["file"], "speaker": row["speaker"], "language": row["language"],
            "reference": row["reference"], "hypothesis": hyp,
            "wer": jiwer.wer(normalize(row["reference"]), normalize(hyp) or "<empty>"),
            "parsed_ok": parsed_ok, "success": log.env_success, "status": log.status,
            "cause": cause, "latency_s": latency, "reply": log.reply,
        })
        print(f"{row['file']:28s} {cause:12s} ref={row['reference']!r} hyp={hyp!r}")

    out = Path("results")
    out.mkdir(exist_ok=True)
    path = out / f"voice_{args.parser}_{args.whisper_model}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    print("\n=== Summary ===")
    for lang in sorted({r["language"] for r in results}):
        part = [r for r in results if r["language"] == lang]
        wer = jiwer.wer([normalize(r["reference"]) for r in part], [normalize(r["hypothesis"]) or "<empty>" for r in part])
        print(f"[{lang}] n={len(part)}  WER={wer:.3f}  parse acc={st.mean(r['parsed_ok'] for r in part):.3f}  "
              f"success={st.mean(r['success'] for r in part):.3f}")
    lat = [r["latency_s"] for r in results]
    print(f"latency: mean {st.mean(lat):.2f}s, max {max(lat):.2f}s, under 3 s: "
          f"{st.mean(x < 3 for x in lat):.1%}")
    print("failure causes:", dict(Counter(r["cause"] for r in results)))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
