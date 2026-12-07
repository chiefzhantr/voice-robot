"""Live demo: say (or type) commands, watch the robot do them, hear the replies.

The map stays the same between commands, and the robot remembers where it is
and what it holds, so commands can be chained ("pick up the red key",
"go to the blue box", "put it down").

Examples:
    python demo.py --voice --parser bert            # free play with the microphone
    python demo.py --voice --parser bert --game     # quest mode: complete tasks to win
    python demo.py                                  # typed commands, rule parser
    python demo.py --text "go to the red ball" --seed 3 --gif out.gif   # one command → GIF (Colab)

Inside the demo:
    Enter (empty line) = speak (with --voice)    map  = list objects
    new  = new map (new quest in --game)         task = repeat the current task
    hint = example command for the task          quit = exit
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from voicebot.agent import RobotAgent
from voicebot.game import Quest, generate_quest
from voicebot.parsers import get_parser
from voicebot.speech import Speaker
from voicebot.world import DEFAULT_LEVEL, make_env, object_inventory

GAME_LEVEL = "BabyAI-GoTo-v0"  # 3x3 rooms with doors: enough space for a quest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", default=None, help=f"default: {DEFAULT_LEVEL} ({GAME_LEVEL} with --game)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--parser", default="rules", choices=["rules", "bert", "llm", "qwen"])
    ap.add_argument("--local-model", default="qwen2.5:3b", help="Ollama model for --parser qwen")
    ap.add_argument("--planner", default="astar", choices=["astar", "bfs"])
    ap.add_argument("--voice", action="store_true", help="use the microphone + Whisper")
    ap.add_argument("--whisper-model", default="base")
    ap.add_argument("--language", default="en", help="Whisper language: en / ru / kk / auto")
    ap.add_argument("--no-tts", action="store_true", help="print replies instead of speaking")
    ap.add_argument("--game", action="store_true", help="quest mode: a sequence of tasks to complete")
    ap.add_argument("--tasks", type=int, default=4, help="number of tasks in a quest")
    ap.add_argument("--text", help="run a single command and exit")
    ap.add_argument("--gif", help="save the episode as a GIF (works in Colab)")
    ap.add_argument("--no-window", action="store_true", help="do not open a live window")
    ap.add_argument("--log", default="logs/demo.jsonl")
    args = ap.parse_args()

    level = args.level or (GAME_LEVEL if args.game else DEFAULT_LEVEL)
    live = not (args.no_window or args.gif)
    env = make_env(level, render_mode="human" if live else "rgb_array")
    agent = RobotAgent(get_parser(args.parser, local_model=args.local_model), args.planner)
    speaker = Speaker(enabled=not args.no_tts)

    stt = None
    if args.voice:
        from voicebot.speech import WhisperSTT, record

        print(f"Loading Whisper '{args.whisper_model}'...")
        stt = WhisperSTT(args.whisper_model, None if args.language == "auto" else args.language)

    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    seed = args.seed
    quest: Quest | None = None
    frames = []

    def show(text: str):
        """Put a line of text under the map in the live window."""
        env.unwrapped.mission = text
        if live:
            env.render()

    def new_map():
        nonlocal seed, quest
        env.reset(seed=seed)
        env.unwrapped.max_steps = 10**9  # many commands on one map: never time out
        rng = random.Random(seed)
        seed = None if seed is None else seed + 1
        print("\nObjects on the map:", ", ".join(object_inventory(env)))
        if args.game:
            quest = Quest(generate_quest(env, args.tasks, rng))
            print("\n=== New quest ===")
            for i, t in enumerate(quest.tasks, 1):
                print(f"  {i}. {t.text()}")
            show(quest.status_line())
            speaker.say(f"New mission with {len(quest.tasks)} tasks. First: {quest.tasks[0].text()}.")
        else:
            show("Say a command")
            print("For example:", env.unwrapped.mission if False else "go to the "
                  + object_inventory(env)[0])

    def on_step(e):
        if args.gif:
            frames.append(e.render())
        elif live:
            time.sleep(0.08)  # slow down so people can follow the robot

    new_map()
    if args.gif:
        frames.append(env.render())

    while True:
        timings = {}
        if args.text:
            text = args.text
        else:
            keys = "Enter = speak, " if stt else ""
            extra = "task, hint, " if args.game else ""
            try:
                text = input(f"\nCommand ({keys}{extra}new, map, quit): ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            cmd = text.lower()
            if cmd in ("quit", "exit", "q"):
                break
            if cmd == "new":
                new_map()
                continue
            if cmd == "map":
                print("Objects:", ", ".join(object_inventory(env)))
                held = env.unwrapped.carrying
                print("Holding:", f"{held.color} {held.type}" if held else "nothing")
                continue
            if args.game and cmd == "task":
                speaker.say(quest.status_line())
                continue
            if args.game and cmd == "hint":
                speaker.say(quest.hint() if not quest.done else "The mission is complete. Type new.")
                continue
            if not text and stt:
                audio = record()
                t0 = time.perf_counter()
                text = stt.transcribe(audio)
                timings["stt"] = time.perf_counter() - t0
                print(f"You said: {text!r}")
            if not text:
                continue

        log = agent.run(env, text, on_step=on_step)
        log.timings.update(timings)
        total = sum(v for k, v in log.timings.items() if k != "execute")
        print(f"  goal={log.goal}  status={log.status}  steps={log.steps}  think-time={total:.2f}s")

        reply = log.reply
        if args.game and quest and not quest.done:
            news = quest.update(env, log)
            if news:
                reply += " " + " ".join(news)
            show(quest.status_line())
        elif not args.game:
            show(f"Last command: {text}")
        speaker.say(reply)

        with open(args.log, "a") as f:
            f.write(json.dumps({**log.__dict__, "level": level}) + "\n")

        if args.text:
            break
        if args.game and quest and quest.done:
            print("\nType 'new' for another quest, or 'quit'.")

    if args.gif and frames:
        import imageio.v2 as imageio

        imageio.mimsave(args.gif, frames, duration=0.25 if len(frames) < 40 else 0.1, loop=0)
        print(f"Saved {args.gif} ({len(frames)} frames)")
    env.close()


if __name__ == "__main__":
    main()
