"""Compare the three command-understanding methods (rules / DistilBERT / LLM).

    python eval_parsers.py --parsers rules bert
    python eval_parsers.py --parsers rules bert llm --limit 200   # LLM costs money: limit it
    python eval_parsers.py --parsers qwen --local-model qwen2.5:3b   # free, local (Ollama)

Reports per-field accuracy, exact match (all four fields right) and latency,
on data/test.jsonl and data/test_unseen.jsonl (phrasings never seen in training).
Writes results/parsers.csv and results/parser_errors_<name>.jsonl for error analysis.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from voicebot.goal import Goal
from voicebot.parsers import get_parser

FIELDS = ["action", "obj_type", "color", "loc"]


def load(path, limit=None):
    rows = [json.loads(line) for line in open(path)]
    return rows[:limit] if limit else rows


def score(parser, rows):
    correct = {f: 0 for f in FIELDS}
    exact, errors = 0, []
    t0 = time.perf_counter()
    if hasattr(parser, "parse_batch"):
        preds = []
        for i in range(0, len(rows), 64):
            preds += parser.parse_batch([r["text"] for r in rows[i:i + 64]])
    else:
        preds = [parser.parse(r["text"]) for r in rows]
    elapsed = time.perf_counter() - t0
    for r, p in zip(rows, preds):
        gold = Goal.from_dict(r)
        ok = {f: getattr(p, f) == getattr(gold, f) for f in FIELDS}
        for f in FIELDS:
            correct[f] += ok[f]
        if all(ok.values()):
            exact += 1
        else:
            errors.append({"text": r["text"], "gold": gold.to_dict(), "pred": p.to_dict()})
    n = len(rows)
    res = {f: correct[f] / n for f in FIELDS}
    res.update(exact_match=exact / n, ms_per_command=1000 * elapsed / n, n=n)
    return res, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parsers", nargs="+", default=["rules", "bert"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--splits", nargs="+", default=["test", "test_unseen", "test_multilingual"])
    ap.add_argument("--llm-model", default=None, help="Claude model for --parsers llm")
    ap.add_argument("--local-model", default=None, help="Ollama model for --parsers qwen, e.g. qwen2.5:7b")
    args = ap.parse_args()

    out = Path("results")
    out.mkdir(exist_ok=True)
    table = []
    for name in args.parsers:
        parser = get_parser(name, llm_model=args.llm_model, local_model=args.local_model)
        for split in args.splits:
            rows = load(Path(args.data) / f"{split}.jsonl", args.limit)
            res, errors = score(parser, rows)
            table.append({"parser": name, "split": split, **res})
            with open(out / f"parser_errors_{name}_{split}.jsonl", "w") as f:
                for e in errors:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")

    keys = ["parser", "split", "n", *FIELDS, "exact_match", "ms_per_command"]
    # Merge with earlier runs, so results of slow parsers (LLM) are not lost.
    path = out / "parsers.csv"
    done = {(r["parser"], r["split"]) for r in table}
    if path.exists():
        old = [r for r in csv.DictReader(open(path)) if (r["parser"], r["split"]) not in done]
        table = old + table
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(table)

    print(f"{'parser':7s} {'split':17s} {'n':>5s} " + " ".join(f"{k:>9s}" for k in FIELDS)
          + f" {'exact':>7s} {'ms/cmd':>8s}")
    for r in table:
        r = {k: (float(v) if k in FIELDS or k in ("exact_match", "ms_per_command") else v) for k, v in r.items()}
        r["n"] = int(r["n"])
        print(f"{r['parser']:7s} {r['split']:17s} {r['n']:5d} "
              + " ".join(f"{r[k]:9.3f}" for k in FIELDS)
              + f" {r['exact_match']:7.3f} {r['ms_per_command']:8.2f}")
    print("\nSaved results/parsers.csv and results/parser_errors_*.jsonl")


if __name__ == "__main__":
    main()
