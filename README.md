# From Speech to Action: a Voice-Commanded Robot Agent in BabyAI

A user says a command ("go get the red ball"). Whisper turns it into text, a parser
turns the text into a goal, A* plans a path, the robot moves in the BabyAI simulator
and answers by voice ("Done. I picked up the red ball." / "There is no green box here.").

<p><img src="results/demo_level3.gif" width="360" alt="level 3: two locks"> <img src="results/demo_multiroom.gif" width="250" alt="go get the yellow ball"></p>

```
mic ─► Whisper ─► parser (rules | DistilBERT | LLM) ─► A* / BFS ─► BabyAI robot ─► pyttsx3 reply
        (text)         Goal(action, object, color, loc)     actions        success?
```

## Setup (macOS / Linux, Python 3.12)

```bash
cd voice-robot
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows: use WSL or Google Colab (Minigrid officially supports only Linux/macOS).
On macOS, allow microphone access for your terminal app or VS Code
(System Settings → Privacy & Security → Microphone).

## Run the demo

In VS Code: open the folder, press `Cmd+Shift+D`, pick a configuration, press ▶.
From a terminal:

```bash
python check_setup.py --mic                     # check everything before a presentation
python demo.py --voice --parser bert --game     # the game (below)
python demo.py --voice --parser bert            # free play
python demo.py --parser bert --game             # same, typed commands (backup if the mic fails)
python demo.py --voice --parser qwen --language auto   # Russian / Kazakh (needs `ollama serve`)
python demo.py --text "fetch the red ball" --seed 3 --gif robot.gif   # one command → GIF (Colab)
```

The map stays the same between commands and the robot remembers where it is and what
it holds, so commands can be chained: "pick up the red key", "go to the blue box", "put it down".
If its hands are full, it puts the held object down first, in a place where it does not
block a corridor or doorway.

**Game mode (`--game`).** Bring the treasure ball to the goal (green square), level by level:

| Level | Name | What makes it hard | Par |
|---|---|---|---|
| 1 | First key | the door to the ball and the goal is locked | 4 |
| 2 | Hidden key | the key is inside one of the boxes ("open the blue box") | 5 |
| 3 | Two locks | two locked doors; the robot holds only one thing, so key and ball must be juggled | 6 |
| 4 | Long way | four rooms, a hidden key in a side room, a wrong key and a decoy ball | 7 |

Rules: a locked door opens only with the key of its colour; the robot carries one object
(picking up another one puts the first down, where it does not block a passage).
The robot explains why something does not work, for example
*"I cannot get to the goal: the blue door is locked. I need the blue key. I am holding the green ball."*

A level solution, e.g. level 3: `pick up the yellow key → open the yellow door → pick up the blue key →
open the blue door → pick up the green ball → go to the goal`. Par is the fewest commands (computed by a
small solver that also gives the hints); stars compare your commands with par. Colours and positions
change with the seed; the solver wins all 4 levels on 80/80 seeds.

Inside the demo (type it, or say it): Enter = speak, `hint` = what to do next,
`map` = objects and what the robot holds, `next` = next level, `again` = restart the level,
`level 3` = jump to a level, `quit` = exit. `--start 3` starts the game at level 3.
Every command is logged to `logs/demo.jsonl` (goal, status, failing stage, timings).

## Project layout

| File | What it does | Suggested owner |
|---|---|---|
| `voicebot/speech.py` | microphone recording, Whisper STT, pyttsx3 voice replies | Person 1 |
| `voicebot/parsers/rules.py` | Method 1: keyword/regex parser (EN + small RU/KK vocabulary) | Person 2 |
| `voicebot/parsers/bert.py`, `train_bert.py` | Method 2: DistilBERT with 4 heads (action, object, color, location) | Person 2 |
| `voicebot/parsers/llm.py` | Method 3: Claude with JSON-schema output | Person 2 |
| `voicebot/planner.py` | A* and BFS over (x, y, direction) states, path → robot actions | Person 3 |
| `voicebot/world.py` | BabyAI env helpers: find matching objects, set the mission to the user's goal | Person 4 |
| `eval_planning.py` | A* vs BFS vs BabyAI expert bot | Person 4 |
| `eval_parsers.py` | rules vs DistilBERT vs LLM accuracy | Person 2 / 4 |
| `eval_voice.py`, `record_testset.py` | voice test set: WER, end-to-end success, failure causes | Person 1 / 4 |
| `voicebot/agent.py`, `demo.py` | connects all stages, robot state, logging, live demo, GIFs | Person 5 |
| `voicebot/levels.py`, `voicebot/game.py` | game levels (keys, locks, boxes, goal), solver for hints / par, score | Person 5 |
| `data/make_dataset.py` | labelled commands: BabyAI missions + paraphrases, 70/15/15 split | Person 2 |
| `notebooks/colab.ipynb` | train DistilBERT on a Colab GPU, run evaluations, save GIFs | everyone |

## How it works

**Goal.** Every parser outputs `Goal(action, obj_type, color, loc)`, for example
`Goal("pickup", "ball", "red", None)`. Actions: `goto`, `pickup`, `open` (door or box), `drop`. Objects: ball, box, key, door, goal.
Locations ("the box on your left") are relative to the robot's starting pose, the same as in BabyAI.

**Planning.** The robot cannot move sideways, so the search state is `(x, y, direction)`
with actions left, right and forward (cost 1 each). Crossing a closed door costs 2
(toggle + forward). The goal is to *face* the target cell: that is how BabyAI checks
"go to", and where the robot must stand to pick up or open. The A* heuristic is the
Manhattan distance to a cell next to the target, plus 1 if the robot must turn. This
never overestimates, so A* finds paths as short as BFS while expanding fewer states.
If several objects match ("a red ball"), the nearest reachable one is used.

**Checking success.** `world.set_instruction` replaces the episode's mission with the
user's goal, so the **simulator itself** confirms the task was done (reward > 0).

**Missing objects / no path.** The agent checks the map first and replies
"There is no green box here." or "I can see the ... but I cannot reach it."

## Experiments

```bash
python data/make_dataset.py                       # data/train|val|test|test_unseen.jsonl
python train_bert.py --epochs 3                   # models/distilbert/  (Colab: ~2 min)
python eval_parsers.py --parsers rules bert       # + llm with --limit 200 (needs ANTHROPIC_API_KEY)
python eval_planning.py --episodes 100            # results/planning_summary.csv
python record_testset.py --speaker <name> --n 40  # each team member, week 12
python eval_voice.py --parser bert --whisper-model base
python -m pytest -q                               # unit tests
```

`test_unseen.jsonl` uses phrasings that never appear in training, to show how each
parser handles new wording. Planning test seeds start at 10 000 and voice test seeds
at 50 000, so they are never used during development.

`eval_voice.py` runs every recording twice: once with Whisper's text and once with the
reference text. This tells which stage caused each failure (`stt_error`,
`parse_error`, `plan_error`).

To check the voice pipeline before recording real voices:
`python tools/make_synthetic_recordings.py && python eval_voice.py --index recordings_synthetic/index.csv`
(synthetic `say` voices are too clean: do not report these numbers).

### Local LLM parser (Qwen via Ollama, free and offline)

```bash
brew install ollama && ollama serve      # or install the Ollama app from ollama.com
ollama pull qwen2.5:3b                   # ~1.9 GB  (qwen2.5:7b ~4.7 GB: slower, more accurate)
python eval_parsers.py --parsers qwen --local-model qwen2.5:3b
python demo.py --voice --parser qwen
```

### Claude parser (API)

Needs `ANTHROPIC_API_KEY` (or `ant auth login`). The default model is `claude-opus-5-5`
at low effort. Every call costs money, so use `--limit` in `eval_parsers.py`.

## First results (30 episodes per level, quick run)

| Level | Method | Success | Avg. actions | States expanded |
|---|---|---|---|---|
| GoToLocal | A* | 100% | 6.0 | 19 |
| GoToLocal | BFS | 100% | 6.0 | 45 |
| GoToLocal | Expert bot | 100% | 6.4 | — |
| GoToObjMaze | A* | 100% | 28.9 | 365 |
| GoToObjMaze | BFS | 100% | 28.9 | 675 |
| GoToObjMaze | Expert bot | 100% | 72.3 | — |

Command understanding (exact match = all four fields right):

| Parser | test (n=811) | test_unseen (n=565) | RU/KK (n=25) | ms / command |
|---|---|---|---|---|
| Rules | 98.1% | 54.8% | 100%* | 0.04 |
| DistilBERT (3 epochs, CPU, ~2 min) | 99.6% | 94.2% | 0% | ~2 |
| Qwen 2.5 3B, local (Ollama, few-shot prompt, no training) | 96.7% | 90.5% | 76% | ~330–750 |
| Claude (API) | run `eval_parsers.py --parsers llm --limit 200` | | | |

\* The RU/KK rule vocabulary and the RU/KK test sentences were written by the same people,
so 100% is optimistic; record real Russian/Kazakh speech to check it.

Main error types (see `results/parser_errors_*.jsonl`):
rules fail on new verbs ("snatch", "make your way to"); DistilBERT does not understand
Russian/Kazakh at all (trained on English only); Qwen 3B is robust to new wording and
languages but often **invents a location** ("go to the blue door" → loc = behind) and
sometimes reads "go get" as "go to".

Fairness note for the report: our planner sees the whole map, while the expert bot sees
only a 7×7 view and has to explore. That is why the bot takes more steps in multi-room levels.

## Limits and future work

Simulation only. One-step commands (go to, pick up, open, drop); multi-step goals are reached by chaining commands (game mode). No reinforcement learning:
it can be future work (for example, training a policy on BabyAI and comparing it with A*).
