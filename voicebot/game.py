"""Game mode: get the treasure ball to the goal, level by level.

The robot holds one object, locked doors need the key of the same colour, and
keys can hide in boxes, so the player has to think about the order of commands:

    Level 3, "Two locks":  pick up the yellow key -> open the yellow door ->
    pick up the blue key -> open the blue door -> pick up the green ball -> go to the goal

`next_step` is a small solver that looks at the state of the world and returns
the next useful command. It is used for hints, for "par" (the fewest commands
needed) and in the tests to prove that every level can be won.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from voicebot.goal import Goal
from voicebot.levels import LEVELS, QuestEnv, make_level
from voicebot.planner import locked_doors_in_way
from voicebot.world import find_targets, robot_state


def _pos_of(u, obj):
    for x in range(u.grid.width):
        for y in range(u.grid.height):
            if u.grid.get(x, y) is obj:
                return (x, y)
    return None


def _unlock_step(u, color: str, depth: int = 0) -> str:
    """Command that gets us closer to opening the locked door of this colour."""
    held = u.carrying
    if held is not None and held.type == "key" and held.color == color:
        return f"open the {color} door"
    keys = [(x, y) for x in range(u.grid.width) for y in range(u.grid.height)
            if (c := u.grid.get(x, y)) is not None and c.type == "key" and c.color == color]
    boxes = [(x, y) for x in range(u.grid.width) for y in range(u.grid.height)
             if (c := u.grid.get(x, y)) is not None and c.type == "box" and c.contains is not None
             and c.contains.type == "key" and c.contains.color == color]
    where = keys or boxes
    if not where:
        return f"open the {color} door"
    # Is that key itself behind another locked door?
    locks = locked_doors_in_way(u.grid, robot_state(u), where, None)
    if locks and depth < 3:
        return _unlock_step(u, locks[0].color, depth + 1)
    if keys:
        return f"pick up the {color} key"
    return f"open the {u.grid.get(*boxes[0]).color} box"


def next_step(env) -> str | None:
    """The next useful command for the current state, or None if already won."""
    u = env.unwrapped
    if u.won:
        return None
    goals = find_targets(env, Goal("goto", "goal"))
    treasure = u.treasure
    held = u.carrying

    # Locked doors between the robot and the ball, and between the ball and the goal.
    if held is treasure:
        locks = locked_doors_in_way(u.grid, robot_state(u), goals, None)
    else:
        tpos = _pos_of(u, treasure)
        locks = locked_doors_in_way(u.grid, robot_state(u), [tpos], None)
        for d in locked_doors_in_way(u.grid, (*tpos, 0), goals, None):
            if d not in locks:
                locks.append(d)

    if locks:
        return _unlock_step(u, locks[0].color)
    if held is not treasure:
        return f"pick up the {treasure.color} ball"
    return "go to the goal"


def solve(level: int, seed: int | None, parser=None, max_commands: int = 30) -> list[str]:
    """Play a level with the hint solver; returns the commands used."""
    from voicebot.agent import RobotAgent
    from voicebot.parsers.rules import RuleParser

    env = make_level(level, seed)
    agent = RobotAgent(parser or RuleParser())
    used = []
    while not env.won and len(used) < max_commands:
        cmd = next_step(env)
        agent.run(env, cmd)
        used.append(cmd)
    return used if env.won else used + ["<failed>"]


@dataclass
class LevelGame:
    level: int
    seed: int | None
    par: int = 0
    commands: int = 0
    steps: int = 0
    started: float = field(default_factory=time.time)
    finished: float | None = None

    def __post_init__(self):
        self.par = len(solve(self.level, self.seed))

    @property
    def name(self) -> str:
        return LEVELS[self.level]

    def intro(self, env: QuestEnv) -> str:
        return (f"Level {self.level}, {self.name}. Bring the {env.treasure.color} ball to the goal. "
                + {1: "The door is locked: find the key first.",
                   2: "The key is hidden in a box.",
                   3: "Two locked doors. Remember: I can carry only one thing.",
                   4: "A long way. Look around the other room too."}[self.level])

    def status_line(self, env: QuestEnv) -> str:
        if self.finished:
            return f"Level {self.level} complete! {self.commands} commands (par {self.par})"
        held = env.carrying
        hand = f" | holding: {held.color} {held.type}" if held else ""
        return f"Level {self.level}: bring the {env.treasure.color} ball to the goal{hand}"

    def update(self, env: QuestEnv, log) -> list[str]:
        """Call after every command. Returns extra things for the robot to say."""
        self.commands += 1
        self.steps += log.steps
        if env.won and not self.finished:
            self.finished = time.time()
            return [self.summary()]
        cell = env.grid.get(*env.agent_pos)
        if cell is not None and cell.type == "goal" and not env.won:
            return [f"This is the goal, but I need to bring the {env.treasure.color} ball here."]
        return []

    @property
    def stars(self) -> int:
        return 3 if self.commands <= self.par else 2 if self.commands <= self.par + 3 else 1

    def summary(self) -> str:
        secs = (self.finished or time.time()) - self.started
        s = self.stars
        nxt = " Say next for the next level." if self.level < max(LEVELS) else " You finished the game!"
        return (f"Level complete! {self.commands} commands, par {self.par}, {self.steps} robot steps, "
                f"{secs:.0f} seconds. {s} star{'s' if s > 1 else ''}!{nxt}")

    def hint(self, env) -> str:
        step = next_step(env)
        return f"Try: {step}." if step else "You already won. Say next."
