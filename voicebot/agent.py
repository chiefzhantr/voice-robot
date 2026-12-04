"""The robot's "brain": text -> goal -> plan -> actions -> reply.

Every stage is timed and logged, so a failure can be traced to the step that
caused it (speech, understanding, planning or execution).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from voicebot.goal import Goal
from voicebot.planner import ACTION_NAMES, PICKUP, TOGGLE, PlanResult, plan
from voicebot.world import find_targets, robot_state, set_instruction


@dataclass
class EpisodeLog:
    text: str
    goal: dict | None = None
    status: str = ""  # success / not_understood / no_object / no_path / failed
    failed_stage: str | None = None  # parse / plan / execute
    reply: str = ""
    actions: list[str] = field(default_factory=list)
    steps: int = 0
    expanded: int = 0
    timings: dict = field(default_factory=dict)
    env_success: bool = False


class RobotAgent:
    def __init__(self, parser, algorithm: str = "astar"):
        self.parser = parser
        self.algorithm = algorithm

    # -- stage 1: understanding ------------------------------------------------
    def understand(self, text: str) -> Goal:
        return self.parser.parse(text)

    # -- stage 2: planning -----------------------------------------------------
    def make_plan(self, env, goal: Goal) -> PlanResult:
        u = env.unwrapped
        targets = find_targets(env, goal)
        result = plan(u.grid, robot_state(env), targets, self.algorithm)
        if result.found:
            if goal.action == "pickup":
                result.actions.append(PICKUP)
            elif goal.action == "open":
                door = u.grid.get(*result.target)
                if not door.is_open:
                    result.actions.append(TOGGLE)
        return result

    # -- full pipeline ---------------------------------------------------------
    def run(self, env, text: str, on_step: Callable | None = None) -> EpisodeLog:
        log = EpisodeLog(text=text)

        t0 = time.perf_counter()
        goal = self.understand(text)
        log.timings["parse"] = time.perf_counter() - t0
        log.goal = goal.to_dict()

        if not goal.is_valid():
            log.status, log.failed_stage = "not_understood", "parse"
            log.reply = "Sorry, I did not understand the command."
            return log

        if not find_targets(env, goal):
            log.status, log.failed_stage = "no_object", "plan"
            log.reply = f"There is no {goal.describe()} here."
            return log

        t0 = time.perf_counter()
        set_instruction(env, goal)
        result = self.make_plan(env, goal)
        log.timings["plan"] = time.perf_counter() - t0
        log.expanded = result.expanded

        if not result.found:
            log.status, log.failed_stage = "no_path", "plan"
            log.reply = f"I can see the {goal.describe()}, but I cannot reach it."
            return log

        t0 = time.perf_counter()
        terminated = False
        reward = 0.0
        for a in result.actions:
            _, reward, terminated, truncated, _ = env.step(a)
            log.actions.append(ACTION_NAMES[a])
            if on_step:
                on_step(env)
            if terminated or truncated:
                break
        log.timings["execute"] = time.perf_counter() - t0
        log.steps = len(log.actions)
        log.env_success = bool(terminated and reward > 0)

        if log.env_success:
            log.status = "success"
            verb = {"goto": "I am at", "pickup": "I picked up", "open": "I opened"}[goal.action]
            log.reply = f"Done. {verb} the {goal.describe()}."
        else:
            log.status, log.failed_stage = "failed", "execute"
            log.reply = "I tried, but the task is not finished."
        return log
