"""Live demo: say (or type) a command, watch the robot do it, hear the reply.

Examples:
    python demo.py                       # typed commands, rule parser, live window
    python demo.py --voice               # microphone + Whisper
    python demo.py --voice --parser bert # use the trained DistilBERT parser
    python demo.py --text "go to the red ball" --seed 3 --gif out.gif   # one command, save a GIF (Colab)

Inside the demo:  Enter on an empty line = speak (with --voice),
                  "new" = new map,  "map" = list objects,  "quit" = exit.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from voicebot.agent import RobotAgent
from voicebot.parsers import get_parser
from voicebot.speech import Speaker
from voicebot.world import DEFAULT_LEVEL, make_env, object_inventory


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", default=DEFAULT_LEVEL)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--parser", default="rules", choices=["rules", "bert", "llm", "qwen"])
    ap.add_argument("--local-model", default="qwen2.5:3b", help="Ollama model for --parser qwen")
    ap.add_argument("--planner", default="astar", choices=["astar", "bfs"])
    ap.add_argument("--voice", action="store_true", help="use the microphone + Whisper")
    ap.add_argument("--whisper-model", default="base")
    ap.add_argument("--language", default="en", help="Whisper language: en / ru / kk / auto")
    ap.add_argument("--no-tts", action="store_true", help="print replies instead of speaking")
    ap.add_argument("--text", help="run a single command and exit")
    ap.add_argument("--gif", help="save the episode as a GIF (works in Colab)")
    ap.add_argument("--no-window", action="store_true", help="do not open a live window")
    ap.add_argument("--log", default="logs/demo.jsonl")
    args = ap.parse_args()

    live = not (args.no_window or args.gif)
    env = make_env(args.level, render_mode="human" if live else "rgb_array")
    agent = RobotAgent(get_parser(args.parser, local_model=args.local_model), args.planner)
    speaker = Speaker(enabled=not args.no_tts)

    stt = None
    if args.voice:
        from voicebot.speech import WhisperSTT, record

        print(f"Loading Whisper '{args.whisper_model}'...")
        stt = WhisperSTT(args.whisper_model, None if args.language == "auto" else args.language)

    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    seed = args.seed

    def new_map():
        nonlocal seed
        env.reset(seed=seed)
        seed = None if seed is None else seed + 1
        print("\nObjects on the map:", ", ".join(object_inventory(env)))
        print("Example mission:", env.unwrapped.mission)

    frames = []

    def on_step(e):
        if args.gif:
            frames.append(e.render())
        elif live:
            time.sleep(0.12)  # slow down so people can follow the robot

    new_map()
    if args.gif:
        frames.append(env.render())

    while True:
        timings = {}
        if args.text:
            text = args.text
        else:
            prompt = "\nCommand (Enter = speak, new, map, quit): " if stt else "\nCommand (new, map, quit): "
            text = input(prompt).strip()
            if text.lower() in ("quit", "exit", "q"):
                break
            if text.lower() == "new":
                new_map()
                continue
            if text.lower() == "map":
                print("Objects:", ", ".join(object_inventory(env)))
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
        speaker.say(log.reply)
        total = sum(v for k, v in log.timings.items() if k != "execute")
        print(f"  goal={log.goal}  status={log.status}  steps={log.steps}  "
              f"think-time={total:.2f}s")
        with open(args.log, "a") as f:
            f.write(json.dumps(log.__dict__) + "\n")

        if args.text:
            break
        if log.status == "success":
            input("  Press Enter for a new map...")
            new_map()

    if args.gif and frames:
        import imageio.v2 as imageio

        imageio.mimsave(args.gif, frames, duration=0.25, loop=0)
        print(f"Saved {args.gif} ({len(frames)} frames)")
    env.close()


if __name__ == "__main__":
    main()
