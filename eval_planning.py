"""Compare our planners (A*, BFS) with the BabyAI expert bot (published baseline).

    python eval_planning.py --episodes 100
    python eval_planning.py --levels BabyAI-GoToLocal-v0 --episodes 300

For every level and seed we run, on the same map:
  * our agent with A*   (text mission -> rule parser -> A* -> actions)
  * our agent with BFS
  * the BabyAI expert bot (minigrid.utils.baby_ai_bot.BabyAIBot)

Metrics: success rate, number of actions (path length), search effort
(states expanded), and time. Note: our planner sees the full map, while the
bot sees only the 7x7 view in front of the robot and must explore, so the bot
may take more steps. Mention this in the report.
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
import time
from pathlib import Path

from minigrid.utils.baby_ai_bot import BabyAIBot

from voicebot.agent import RobotAgent
from voicebot.parsers.rules import RuleParser
from voicebot.world import SUPPORTED_LEVELS, make_env


def run_agent(level, seed, algorithm):
    env = make_env(level, render_mode=None)
    env.reset(seed=seed)
    t0 = time.perf_counter()
    log = RobotAgent(RuleParser(), algorithm).run(env, env.unwrapped.mission)
    total = time.perf_counter() - t0
    return {"success": log.env_success, "steps": log.steps, "expanded": log.expanded,
            "time_ms": 1000 * log.timings.get("plan", 0.0), "total_ms": 1000 * total, "status": log.status}


def run_bot(level, seed):
    env = make_env(level, render_mode=None)
    env.reset(seed=seed)
    bot = BabyAIBot(env)
    u = env.unwrapped
    steps, success, think = 0, False, 0.0
    t_start = time.perf_counter()
    while steps < u.max_steps:
        t0 = time.perf_counter()
        try:
            action = bot.replan()
        except Exception:
            break
        think += time.perf_counter() - t0
        if action == u.actions.done:
            break
        _, reward, terminated, truncated, _ = env.step(action)
        steps += 1
        if terminated or truncated:
            success = bool(terminated and reward > 0)
            break
    return {"success": success, "steps": steps, "expanded": bot.bfs_step_counter,
            "time_ms": 1000 * think, "total_ms": 1000 * (time.perf_counter() - t_start), "status": ""}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", nargs="+", default=SUPPORTED_LEVELS)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=10_000, help="test seeds start here (not used in development)")
    args = ap.parse_args()

    rows = []
    for level in args.levels:
        for i in range(args.episodes):
            seed = args.seed0 + i
            for method, fn in [("astar", lambda: run_agent(level, seed, "astar")),
                               ("bfs", lambda: run_agent(level, seed, "bfs")),
                               ("expert_bot", lambda: run_bot(level, seed))]:
                rows.append({"level": level, "seed": seed, "method": method, **fn()})
        print(f"done {level}")

    out = Path("results")
    out.mkdir(exist_ok=True)
    with open(out / "planning_episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Summary. Path length is compared only on episodes that ALL methods solved.
    summary = []
    print(f"\n{'level':24s} {'method':11s} {'success':>8s} {'steps':>7s} {'expanded':>9s} {'ms':>7s}")
    for level in args.levels:
        lv = [r for r in rows if r["level"] == level]
        solved_by_all = {s for s in {r["seed"] for r in lv}
                         if all(r["success"] for r in lv if r["seed"] == s)}
        for method in ["astar", "bfs", "expert_bot"]:
            m = [r for r in lv if r["method"] == method]
            common = [r for r in m if r["seed"] in solved_by_all] or [{"steps": 0, "expanded": 0, "time_ms": 0}]
            s = {"level": level, "method": method,
                 "success_rate": sum(r["success"] for r in m) / len(m),
                 "mean_steps": st.mean(r["steps"] for r in common),
                 "mean_expanded": st.mean(r["expanded"] for r in common),
                 "mean_time_ms": st.mean(r["time_ms"] for r in common)}
            summary.append(s)
            print(f"{level:24s} {method:11s} {s['success_rate']:8.2%} {s['mean_steps']:7.1f} "
                  f"{s['mean_expanded']:9.1f} {s['mean_time_ms']:7.2f}")
    with open(out / "planning_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print("\nSaved results/planning_episodes.csv and results/planning_summary.csv")
    print("(expanded for expert_bot = total BFS steps inside the bot; not directly comparable)")


if __name__ == "__main__":
    main()
