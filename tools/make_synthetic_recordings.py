"""Create a fake voice test set with the macOS `say` command (smoke test only).

    python tools/make_synthetic_recordings.py --n 20
    python eval_voice.py --index recordings_synthetic/index.csv

Use it to check that eval_voice.py works before the team records real voices.
Synthetic voices are much cleaner than real ones: do NOT report these numbers.
"""

from __future__ import annotations

import argparse
import csv
import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from record_testset import LEVELS, command_for  # noqa: E402
from voicebot.world import make_env  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default="recordings_synthetic")
    args = ap.parse_args()

    rng = random.Random(0)
    out = Path(args.out)
    (out / "say").mkdir(parents=True, exist_ok=True)
    fields = ["file", "speaker", "language", "level", "seed", "reference", "action", "obj_type", "color", "loc"]
    with open(out / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i in range(args.n):
            level = LEVELS[i % len(LEVELS)]
            seed = 90_000 + i
            env = make_env(level, render_mode=None)
            env.reset(seed=seed)
            text, gold = command_for(env, rng, "en")
            name = f"say/en_{i:03d}.wav"
            subprocess.run(["say", "-o", str(out / name), "--file-format=WAVE",
                            "--data-format=LEI16@16000", text], check=True)
            w.writerow({"file": name, "speaker": "say", "language": "en", "level": level,
                        "seed": seed, "reference": text, **gold})
    print(f"Wrote {args.n} synthetic recordings to {out}/")


if __name__ == "__main__":
    main()
