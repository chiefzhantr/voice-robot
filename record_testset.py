"""Record the team's voice test set (week 12). Each person records ~40 commands.

    python record_testset.py --speaker aida --n 40
    python record_testset.py --speaker aida --n 10 --language ru   # small Russian test

For each command the script shows a map (window), prints a command to read
(or you can say your own paraphrase and type what you said), records your voice
and saves:
    recordings/<speaker>/<id>.wav
    recordings/index.csv   (file, speaker, language, level, seed, reference, gold labels)
The level+seed lets eval_voice.py rebuild exactly the same map later.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from data.make_dataset import ACTION_TEMPLATES, UNSEEN_TEMPLATES  # noqa: F401
from voicebot.speech import record, save_wav
from voicebot.world import make_env

# Short Russian / Kazakh prompts for the small multilingual test
RU = {"goto": "иди к {c} {o}", "pickup": "возьми {c} {o}", "open": "открой {c} дверь"}
KK = {"goto": "{c} {o} бар", "pickup": "{c} {o} ал", "open": "{c} есікті аш"}
RU_COL = {"red": "красному", "green": "зелёному", "blue": "синему", "purple": "фиолетовому",
          "yellow": "жёлтому", "grey": "серому", None: ""}
RU_COL_ACC = {"red": "красный", "green": "зелёный", "blue": "синий", "purple": "фиолетовый",
              "yellow": "жёлтый", "grey": "серый", None: ""}
RU_OBJ = {"ball": ("мячу", "мяч"), "box": ("коробке", "коробку"), "key": ("ключу", "ключ"), "door": ("двери", "дверь")}
KK_COL = {"red": "қызыл", "green": "жасыл", "blue": "көк", "purple": "күлгін", "yellow": "сары", "grey": "сұр", None: ""}
KK_OBJ = {"ball": ("допқа", "допты"), "box": ("қорапқа", "қорапты"), "key": ("кілтке", "кілтті"), "door": ("есікке", "есікті")}

LEVELS = ["BabyAI-GoToLocal-v0", "BabyAI-PickupLoc-v0", "BabyAI-GoToObj-v0", "BabyAI-OpenDoor-v0"]


def command_for(env, rng, language):
    ins = env.unwrapped.instrs
    action = {"GoToInstr": "goto", "PickupInstr": "pickup", "OpenInstr": "open"}[type(ins).__name__]
    d = ins.desc
    gold = {"action": action, "obj_type": d.type, "color": d.color, "loc": d.loc}
    if language == "en":
        if rng.random() < 0.5:
            text = env.unwrapped.mission
        else:
            obj = " ".join(x for x in [d.color, d.type] if x)
            if d.loc:
                obj += {"front": " in front of you", "behind": " behind you"}.get(d.loc, f" on your {d.loc}")
            text = rng.choice(ACTION_TEMPLATES[action]).format(the="the", obj=obj)
    elif language == "ru":
        if action == "goto":
            text = RU[action].format(c=RU_COL[d.color], o=RU_OBJ[d.type][0])
        elif action == "pickup":
            text = RU[action].format(c=RU_COL_ACC[d.color], o=RU_OBJ[d.type][1])
        else:
            text = RU[action].format(c=RU_COL_ACC[d.color].replace("ый", "ую").replace("ий", "юю"))
    else:
        o = KK_OBJ[d.type][0 if action == "goto" else 1]
        text = KK[action].format(c=KK_COL[d.color], o=o)
    return " ".join(text.split()), gold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speaker", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--language", default="en", choices=["en", "ru", "kk"])
    ap.add_argument("--seed0", type=int, default=50_000)
    ap.add_argument("--out", default="recordings")
    args = ap.parse_args()

    rng = random.Random(hash(args.speaker) % 10_000)
    out = Path(args.out)
    (out / args.speaker).mkdir(parents=True, exist_ok=True)
    index = out / "index.csv"
    new_file = not index.exists()
    fields = ["file", "speaker", "language", "level", "seed", "reference",
              "action", "obj_type", "color", "loc"]

    with open(index, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new_file:
            w.writeheader()
        i = 0
        while i < args.n:
            level = LEVELS[i % len(LEVELS)] if args.language == "en" else LEVELS[i % 2]
            seed = args.seed0 + rng.randrange(100_000)
            env = make_env(level, render_mode="human")
            env.reset(seed=seed)
            text, gold = command_for(env, rng, args.language)
            print(f"\n[{i + 1}/{args.n}] Please say:  \"{text}\"")
            input("  Press Enter to start recording...")
            audio = record()
            env.close()
            said = input(f"  Did you say exactly that? Enter = yes, or type what you said, or 'r' to redo: ").strip()
            if said.lower() == "r":
                continue
            ref = said or text
            name = f"{args.speaker}/{args.language}_{i:03d}.wav"
            save_wav(out / name, audio)
            w.writerow({"file": name, "speaker": args.speaker, "language": args.language,
                        "level": level, "seed": seed, "reference": ref, **gold})
            f.flush()
            i += 1
    print(f"\nSaved {args.n} recordings to {out}/{args.speaker}/ and {index}")


if __name__ == "__main__":
    main()
