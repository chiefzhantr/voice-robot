"""The robot's "brain": text -> goal -> plan -> actions -> reply.

Every stage is timed and logged, so a failure can be traced to the step that
caused it (speech, understanding, planning or execution).

The robot keeps its state between commands (position, the object it holds),
so several commands can be chained on the same map.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from minigrid.core.constants import DIR_TO_VEC

from voicebot.goal import Goal
from voicebot.planner import ACTION_NAMES, DROP, LEFT, PICKUP, RIGHT, TOGGLE, PlanResult, plan
from voicebot.world import find_targets, robot_state, set_instruction


@dataclass
class EpisodeLog:
    text: str
    goal: dict | None = None
    status: str = ""  # success / not_understood / no_object / no_path / failed / nothing_to_do
    failed_stage: str | None = None  # parse / plan / execute
    reply: str = ""
    actions: list[str] = field(default_factory=list)
    steps: int = 0
    expanded: int = 0
    timings: dict = field(default_factory=dict)
    env_success: bool = False


def _name(obj) -> str:
    return f"{obj.color} {obj.type}"


def _matches(obj, goal: Goal) -> bool:
    return obj is not None and obj.type == goal.obj_type and goal.color in (None, obj.color)


class RobotAgent:
    def __init__(self, parser, algorithm: str = "astar"):
        self.parser = parser
        self.algorithm = algorithm

    # -- stage 1: understanding ------------------------------------------------
    def understand(self, text: str) -> Goal:
        return self.parser.parse(text)

    # -- stage 2: planning -----------------------------------------------------
    def make_plan(self, env, goal: Goal, targets=None) -> PlanResult:
        u = env.unwrapped
        if targets is None:
            targets = find_targets(env, goal)
        result = plan(u.grid, robot_state(env), targets, self.algorithm)
        if result.found:
            if goal.action == "pickup":
                result.actions.append(PICKUP)
            elif goal.action == "open":
                if not u.grid.get(*result.target).is_open:
                    result.actions.append(TOGGLE)
        return result

    @staticmethod
    def _reachable_cells(grid, start, blocked=None) -> int:
        """How many cells the robot can walk to (through doors), with one extra blocked cell."""
        seen, stack = {start}, [start]
        while stack:
            x, y = stack.pop()
            for dx, dy in DIR_TO_VEC:
                n = (x + dx, y + dy)
                if n in seen or n == blocked or not (0 <= n[0] < grid.width and 0 <= n[1] < grid.height):
                    continue
                c = grid.get(*n)
                if c is None or (c.type == "door" and not c.is_locked):
                    seen.add(n)
                    stack.append(n)
        return len(seen)

    def drop_actions(self, env) -> list[int] | None:
        """Actions to put the held object down without blocking a corridor or doorway.

        1. If a free cell next to the robot is safe, turn to it and drop.
        2. Otherwise walk to the nearest safe free cell (A*) and drop there.
        3. Otherwise drop anywhere free nearby. None if the robot is boxed in.
        A cell is safe if blocking it cuts nothing off: the robot can still reach
        every other cell it could reach before.
        """
        u = env.unwrapped
        x, y, d = robot_state(env)
        before = self._reachable_cells(u.grid, (x, y))

        def safe(cell):
            return (u.grid.get(*cell) is None and cell != (x, y)
                    and self._reachable_cells(u.grid, (x, y), blocked=cell) == before - 1)

        fallback = None
        for turns in ([], [RIGHT], [LEFT], [RIGHT, RIGHT]):
            nd = (d + turns.count(RIGHT) - turns.count(LEFT)) % 4
            dx, dy = DIR_TO_VEC[nd]
            cell = (x + dx, y + dy)
            if u.grid.get(*cell) is None:
                if safe(cell):
                    return turns + [DROP]
                fallback = fallback or turns + [DROP]

        # No safe cell right here: look for the nearest one within a few steps.
        candidates = [(cx, cy) for cx in range(max(0, x - 6), min(u.grid.width, x + 7))
                      for cy in range(max(0, y - 6), min(u.grid.height, y + 7)) if safe((cx, cy))]
        if candidates:
            result = plan(u.grid, (x, y, d), candidates, self.algorithm)
            if result.found:
                return result.actions + [DROP]
        return fallback

    # -- execution -------------------------------------------------------------
    @staticmethod
    def _execute(env, actions, log: EpisodeLog, on_step):
        terminated, reward = False, 0.0
        for a in actions:
            _, reward, terminated, truncated, _ = env.step(a)
            log.actions.append(ACTION_NAMES[a])
            if on_step:
                on_step(env)
            if terminated or truncated:
                break
        log.steps = len(log.actions)
        return terminated, reward

    def _drop(self, env, goal: Goal, log: EpisodeLog, on_step) -> EpisodeLog:
        held = env.unwrapped.carrying
        if held is None:
            log.status, log.failed_stage = "nothing_to_do", "plan"
            log.reply = "I am not holding anything."
            return log
        if goal.obj_type and not _matches(held, goal):
            log.status, log.failed_stage = "no_object", "plan"
            log.reply = f"I am holding the {_name(held)}, not a {goal.describe()}."
            return log
        acts = self.drop_actions(env)
        if acts is None:
            log.status, log.failed_stage = "no_path", "plan"
            log.reply = "There is no free space to put it down."
            return log
        self._execute(env, acts, log, on_step)
        log.env_success = env.unwrapped.carrying is None
        log.status = "success" if log.env_success else "failed"
        log.reply = f"Done. I put down the {_name(held)}." if log.env_success else "I could not put it down."
        return log

    # -- full pipeline ---------------------------------------------------------
    def run(self, env, text: str, on_step: Callable | None = None) -> EpisodeLog:
        log = EpisodeLog(text=text)
        u = env.unwrapped

        t0 = time.perf_counter()
        goal = self.understand(text)
        log.timings["parse"] = time.perf_counter() - t0
        log.goal = goal.to_dict()

        if not goal.is_valid():
            log.status, log.failed_stage = "not_understood", "parse"
            log.reply = "Sorry, I did not understand the command."
            return log

        if goal.action == "drop":
            return self._drop(env, goal, log, on_step)

        if goal.action == "pickup" and _matches(u.carrying, goal):
            log.status, log.env_success = "success", True
            log.reply = f"I am already holding the {_name(u.carrying)}."
            return log

        targets = find_targets(env, goal)
        if not targets:
            log.status, log.failed_stage = "no_object", "plan"
            log.reply = f"There is no {goal.describe()} here."
            return log

        if goal.action == "open":
            closed = [p for p in targets if not u.grid.get(*p).is_open]
            if not closed:
                # Already open (maybe the robot drove through it): just go to it.
                t0 = time.perf_counter()
                result = plan(u.grid, robot_state(env), targets, self.algorithm)
                log.timings["plan"] = time.perf_counter() - t0
                log.expanded = result.expanded
                if result.found:
                    self._execute(env, result.actions, log, on_step)
                log.status, log.env_success = "success", True
                log.reply = f"The {goal.describe()} is already open."
                return log
            targets = closed

        prefix = ""
        t0 = time.perf_counter()
        if goal.action == "pickup" and u.carrying is not None:
            # Hands are full: put the current object down first.
            held = u.carrying
            acts = self.drop_actions(env)
            if acts is None:
                log.status, log.failed_stage = "no_path", "plan"
                log.reply = f"My hands are full and there is no space to put the {_name(held)} down."
                return log
            self._execute(env, acts, log, on_step)
            prefix = f"I put down the {_name(held)}. "
            targets = find_targets(env, goal)

        set_instruction(env, goal)
        result = self.make_plan(env, goal, targets)
        log.timings["plan"] = time.perf_counter() - t0
        log.expanded = result.expanded

        if not result.found:
            log.status, log.failed_stage = "no_path", "plan"
            log.reply = prefix + f"I can see the {goal.describe()}, but I cannot reach it."
            return log

        t0 = time.perf_counter()
        before = len(log.actions)
        terminated, reward = self._execute(env, result.actions, log, on_step)
        log.timings["execute"] = time.perf_counter() - t0

        if len(log.actions) == before and goal.action == "goto":
            log.env_success = True  # already standing in front of it
        else:
            log.env_success = bool(terminated and reward > 0)

        if log.env_success:
            log.status = "success"
            verb = {"goto": "I am at", "pickup": "I picked up", "open": "I opened"}[goal.action]
            obj = u.grid.get(*result.target) if goal.action != "pickup" else u.carrying
            log.reply = prefix + f"Done. {verb} the {_name(obj) if obj else goal.describe()}."
        else:
            log.status, log.failed_stage = "failed", "execute"
            log.reply = prefix + "I tried, but the task is not finished."
        return log
