"""Live demo: say (or type) commands, watch the robot do them, hear the replies.

Game mode (--game): bring the treasure ball to the goal, level by level.
Locked doors need the key of the same colour, keys can hide in boxes, and the
robot can carry only one thing, so the order of commands matters.

Free play (default): any BabyAI map; the map stays the same between commands
and the robot remembers where it is and what it holds.

Examples:
    python demo.py --voice --parser bert --game          # the game, by voice
    python demo.py --parser bert --game --start 3        # typed, start at level 3
    python demo.py --voice --parser bert                 # free play
    python demo.py --text "go to the red ball" --seed 3 --gif out.gif   # one command → GIF (Colab)

Inside the demo (typed, or said out loud):
    Enter = speak (with --voice)   hint  = what to do next     map  = objects, what I hold
    next  = next level / new map   again = restart the level   quit = exit
    level 3 = jump to a level (game mode)
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from voicebot.agent import RobotAgent
from voicebot.game import LevelGame
from voicebot.levels import LEVELS, QuestEnv
from voicebot.parsers import get_parser
from voicebot.speech import Speaker
from voicebot.world import DEFAULT_LEVEL, make_env, object_inventory

META = {  # words that control the demo instead of the robot (typed or spoken)
    "quit": {"quit", "exit", "q", "stop the game"},
    "next": {"next", "next level", "new", "new map", "new level"},
    "again": {"again", "restart", "restart the level", "try again", "reset"},
    "hint": {"hint", "help", "give me a hint", "what should i do", "what now"},
    "map": {"map", "where am i", "what do you see", "what do you have"},
}


def meta_command(text: str) -> str | None:
    t = re.sub(r"[^\w\s]", "", text.lower()).strip()
    for name, words in META.items():
        if t in words:
            return name
    if level_number(t) is not None:
        return "level"
    return None


def level_number(text: str) -> int | None:
    """'level 3', 'go to level three' (Whisper often writes numbers as words) -> 3."""
    m = re.fullmatch(r"(?:go to )?level (\d|one|two|three|four)", text)
    if not m:
        return None
    w = m.group(1)
    return int(w) if w.isdigit() else ["one", "two", "three", "four"].index(w) + 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", action="store_true", help="game mode: levels with keys, locks and a goal")
    ap.add_argument("--start", type=int, default=1, help="first level in game mode (1-4)")
    ap.add_argument("--level", default=DEFAULT_LEVEL, help="BabyAI level for free play")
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
    render_mode = "human" if live else "rgb_array"
    agent = RobotAgent(get_parser(args.parser, local_model=args.local_model), args.planner)
    speaker = Speaker(enabled=not args.no_tts)

    stt = None
    if args.voice:
        from voicebot.speech import WhisperSTT, record

        print(f"Loading Whisper '{args.whisper_model}'...")
        stt = WhisperSTT(args.whisper_model, None if args.language == "auto" else args.language)

    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    env = None
    game: LevelGame | None = None
    level_no = args.start
    seed = args.seed
    frames = []

    def show(text: str):
        """Put a line of text under the map in the live window."""
        env.unwrapped.mission = text
        if live:
            env.render()

    def load(new_seed: bool = True):
        """Load the current game level (or a new free-play map)."""
        nonlocal env, game, seed
        if new_seed and env is not None and seed is not None:
            seed += 1
        if args.game:
            if env is not None and getattr(env, "level", None) != level_no:
                env.close()
                env = None
            env = env or QuestEnv(level_no, render_mode=render_mode)
            env.reset(seed=seed)
            game = LevelGame(level_no, seed)
            print(f"\n=== Level {level_no}: {LEVELS[level_no]} (par {game.par} commands) ===")
            print("Objects:", ", ".join(object_inventory(env)))
            show(game.status_line(env))
            speaker.say(game.intro(env))
        else:
            env = env or make_env(args.level, render_mode=render_mode)
            env.reset(seed=seed)
            env.unwrapped.max_steps = 10**9  # many commands on one map: never time out
            print("\nObjects on the map:", ", ".join(object_inventory(env)))
            show("Say a command")

    def on_step(e):
        if args.gif:
            frames.append(e.render())
        elif live:
            time.sleep(0.08)  # slow down so people can follow the robot

    load(new_seed=False)
    if args.gif:
        frames.append(env.render())

    while True:
        timings = {}
        if args.text:
            text = args.text
        else:
            keys = "Enter = speak, " if stt else ""
            try:
                text = input(f"\nCommand ({keys}hint, map, next, again, quit): ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not text and stt:
                audio = record()
                t0 = time.perf_counter()
                text = stt.transcribe(audio)
                timings["stt"] = time.perf_counter() - t0
                print(f"You said: {text!r}")
            if not text:
                continue

            meta = meta_command(text)
            if meta == "quit":
                break
            if meta == "next":
                if args.game:
                    level_no = level_no % max(LEVELS) + 1
                load()
                continue
            if meta == "again":
                load(new_seed=False)
                continue
            if meta == "level" and args.game:
                n = level_number(re.sub(r"[^\w\s]", "", text.lower()).strip())
                if n in LEVELS:
                    level_no = n
                    load(new_seed=False)
                else:
                    speaker.say(f"There are only {max(LEVELS)} levels.")
                continue
            if meta == "hint":
                speaker.say(game.hint(env) if args.game else "Try: go to the " + object_inventory(env)[0])
                continue
            if meta == "map":
                held = env.unwrapped.carrying
                print("Objects:", ", ".join(object_inventory(env)))
                speaker.say(f"I am holding the {held.color} {held.type}." if held else "My hands are empty.")
                continue

        log = agent.run(env, text, on_step=on_step)
        log.timings.update(timings)
        total = sum(v for k, v in log.timings.items() if k != "execute")
        print(f"  goal={log.goal}  status={log.status}  steps={log.steps}  think-time={total:.2f}s")

        reply = log.reply
        if args.game and not game.finished:
            reply = " ".join([reply, *game.update(env, log)])
            show(game.status_line(env))
        elif not args.game:
            show(f"Last command: {text}")
        speaker.say(reply)

        with open(args.log, "a") as f:
            f.write(json.dumps({**log.__dict__, "game_level": level_no if args.game else args.level}) + "\n")

        if args.text:
            break

    if args.gif and frames:
        import imageio.v2 as imageio

        imageio.mimsave(args.gif, frames, duration=0.25 if len(frames) < 40 else 0.1, loop=0)
        print(f"Saved {args.gif} ({len(frames)} frames)")
    env.close()


if __name__ == "__main__":
    main()
