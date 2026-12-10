"""Generate the labelled command dataset for training / testing the parsers.

Each row: {"text": ..., "action": ..., "obj_type": ..., "color": ..., "loc": ...}

Sources:
  1. Official BabyAI missions (sampled from the simulator).
  2. Our own paraphrase templates ("fetch the red ball", "go get that red ball").
  3. A few noisy variants (fillers, missing articles, typical Whisper mistakes).

Split 70 / 15 / 15 into train / val / test. Some templates are kept ONLY for
test_unseen.jsonl, to measure how well each parser handles new phrasings.

Usage:  python data/make_dataset.py --n 6000
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ACTION_TEMPLATES = {
    "goto": [
        "go to {the} {obj}", "go to {the} {obj}", "move to {the} {obj}", "walk to {the} {obj}",
        "navigate to {the} {obj}", "head to {the} {obj}", "head towards {the} {obj}",
        "approach {the} {obj}", "go next to {the} {obj}", "move towards {the} {obj}",
        "can you go to {the} {obj}", "please go to {the} {obj}", "reach {the} {obj}",
        "drive to {the} {obj}", "go over to {the} {obj}", "i want you to go to {the} {obj}",
        "find {the} {obj}", "travel to {the} {obj}", "{the} {obj} go there",
    ],
    "pickup": [
        "pick up {the} {obj}", "pick {the} {obj} up", "grab {the} {obj}", "take {the} {obj}",
        "fetch {the} {obj}", "go get {the} {obj}", "get {the} {obj}", "collect {the} {obj}",
        "lift {the} {obj}", "please pick up {the} {obj}", "can you grab {the} {obj}",
        "bring me {the} {obj}", "go and pick up {the} {obj}", "retrieve {the} {obj}",
        "i need {the} {obj} pick it up",
    ],
    "open": [
        "open {the} {obj}", "please open {the} {obj}", "can you open {the} {obj}",
        "go open {the} {obj}", "unlock {the} {obj}", "open up {the} {obj}",
        "go and open {the} {obj}", "i want {the} {obj} opened",
    ],
    "drop": [
        "drop {the} {obj}", "put down {the} {obj}", "put {the} {obj} down", "release {the} {obj}",
        "let go of {the} {obj}", "please drop {the} {obj}", "drop it", "put it down",
        "drop that", "release it", "you can drop it now", "let it go",
    ],
}

# Kept out of train/val, used only in test_unseen.jsonl
UNSEEN_TEMPLATES = {
    "goto": ["make your way to {the} {obj}", "proceed to {the} {obj}", "get yourself to {the} {obj}",
             "stand in front of {the} {obj}", "visit {the} {obj}"],
    "pickup": ["snatch {the} {obj}", "pick {the} {obj}", "hold {the} {obj}", "carry {the} {obj}"],
    "open": ["swing open {the} {obj}", "get {the} {obj} open"],
    "drop": ["set {the} {obj} down", "leave {the} {obj} here", "set it down", "place it on the floor"],
}

COLORS = ["red", "green", "blue", "purple", "yellow", "grey"]
COLOR_SYNONYMS = {"grey": ["grey", "gray"], "purple": ["purple", "purple", "violet"]}
OBJ_SYNONYMS = {
    "ball": ["ball", "ball", "ball", "sphere"],
    "box": ["box", "box", "box", "crate", "cube"],
    "key": ["key"],
    "door": ["door", "door", "door", "gate"],
    "goal": ["goal", "goal", "goal", "exit", "finish", "finish line", "green square"],
}
LOC_PHRASES = {
    "front": ["in front of you", "ahead of you", "in front"],
    "behind": ["behind you", "behind"],
    "left": ["on your left", "to your left", "on the left"],
    "right": ["on your right", "to your right", "on the right"],
}
FILLERS = ["", "", "", "", "um ", "okay ", "robot ", "hey robot ", "now "]
# Typical speech recognition slips; the label stays the correct one.
ASR_NOISE = {"red": ["read"], "ball": ["bowl", "all"], "box": ["blocks", "fox"], "key": ["kee"],
             "door": ["dore"], "grey": ["great"], "blue": ["blew"], "go": ["goal"]}


def make_example(rng: random.Random, templates: dict) -> dict:
    action = rng.choices(["goto", "pickup", "open", "drop"], weights=[0.4, 0.35, 0.13, 0.12])[0]
    if action == "open":
        obj = "door" if rng.random() < 0.75 else "box"  # "open the box" shows what is inside
    elif action == "goto":
        obj = rng.choice(["ball", "box", "key", "door", "goal"])
    else:
        obj = rng.choice(["ball", "box", "key"])
    template = rng.choice(templates[action])
    if action == "drop" and "{obj}" not in template:  # "drop it": no object mentioned
        text = " ".join((rng.choice(FILLERS) + template).split())
        return {"text": text, "action": "drop", "obj_type": None, "color": None, "loc": None}
    color = rng.choice(COLORS + [None])
    loc = rng.choice(["front", "behind", "left", "right"]) if rng.random() < 0.2 and action != "drop" else None
    if obj == "goal":  # the goal has no colour or location ("the green square" is its name)
        color, loc = None, None

    words = []
    if color:
        words.append(rng.choice(COLOR_SYNONYMS.get(color, [color])))
    words.append(rng.choice(OBJ_SYNONYMS[obj]))
    obj_phrase = " ".join(words)
    if loc:
        obj_phrase += " " + rng.choice(LOC_PHRASES[loc])

    the = "the" if obj == "goal" else rng.choice(["the", "the", "a", "that", "this", ""])
    text = template.format(the=the, obj=obj_phrase)
    text = rng.choice(FILLERS) + text
    text = " ".join(text.split())
    if rng.random() < 0.05:  # simulate an ASR mistake on one word
        toks = text.split()
        i = rng.randrange(len(toks))
        if toks[i] in ASR_NOISE:
            toks[i] = rng.choice(ASR_NOISE[toks[i]])
        text = " ".join(toks)
    return {"text": text, "action": action, "obj_type": obj, "color": color, "loc": loc}


def babyai_examples(n: int, seed: int) -> list[dict]:
    """Official missions from the simulator, labelled from its instruction object."""
    import gymnasium as gym
    import minigrid  # noqa: F401

    from voicebot.world import SUPPORTED_LEVELS

    kind = {"GoToInstr": "goto", "PickupInstr": "pickup", "OpenInstr": "open"}
    out = []
    for i in range(n):
        env = gym.make(SUPPORTED_LEVELS[i % len(SUPPORTED_LEVELS)])
        env.reset(seed=seed + i)
        ins = env.unwrapped.instrs
        out.append({"text": env.unwrapped.mission, "action": kind[type(ins).__name__],
                    "obj_type": ins.desc.type, "color": ins.desc.color, "loc": ins.desc.loc})
    return out


def write(path: Path, rows: list[dict]) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000, help="number of template examples")
    ap.add_argument("--babyai", type=int, default=800, help="number of official BabyAI missions")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows = [make_example(rng, ACTION_TEMPLATES) for _ in range(args.n)]
    rows += babyai_examples(args.babyai, args.seed)

    # De-duplicate by text so the same sentence never appears in two splits.
    uniq = {}
    for r in rows:
        uniq.setdefault(r["text"], r)
    rows = list(uniq.values())
    rng.shuffle(rows)

    n = len(rows)
    n_train, n_val = int(0.70 * n), int(0.15 * n)
    splits = {"train": rows[:n_train], "val": rows[n_train:n_train + n_val], "test": rows[n_train + n_val:]}
    unseen = {}
    for _ in range(600):
        r = make_example(rng, UNSEEN_TEMPLATES)
        if r["text"] not in uniq:
            unseen.setdefault(r["text"], r)
    splits["test_unseen"] = list(unseen.values())

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        write(out / f"{name}.jsonl", part)
        print(f"{name:12s} {len(part):5d} examples")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    main()
