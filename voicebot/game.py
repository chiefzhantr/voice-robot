"""Quest mode: a sequence of tasks on one map, completed by voice commands.

Example quest:
    1. Go to the red ball
    2. Open the green door
    3. Bring the yellow key to the blue box     (pick it up, then go to the box)
    4. Pick up the grey ball

Tasks are checked from the state of the world (what the robot faces / holds /
which doors are open), not from the command text, so any wording that gets the
job done counts. Par = the smallest number of commands that can finish the quest.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

from minigrid.core.constants import DIR_TO_VEC

from voicebot.goal import Goal
from voicebot.planner import plan
from voicebot.world import find_targets, robot_state

CARRYABLE = ("ball", "box", "key")


@dataclass
class Task:
    kind: str  # goto / pickup / open / bring
    obj: tuple[str, str]  # (color, type)
    dest: tuple[str, str] | None = None  # for "bring"

    def text(self) -> str:
        o = f"the {self.obj[0]} {self.obj[1]}"
        if self.kind == "goto":
            return f"Go to {o}"
        if self.kind == "pickup":
            return f"Pick up {o}"
        if self.kind == "open":
            return f"Open {o}"
        return f"Bring {o} to the {self.dest[0]} {self.dest[1]}"

    @property
    def par(self) -> int:  # minimum commands
        return 2 if self.kind == "bring" else 1


def _front(env):
    u = env.unwrapped
    x, y, d = robot_state(env)
    dx, dy = DIR_TO_VEC[d]
    return u.grid.get(x + dx, y + dy)


def _is(obj, desc) -> bool:
    return obj is not None and (obj.color, obj.type) == desc


def is_done(env, task: Task) -> bool:
    u = env.unwrapped
    if task.kind == "goto":
        return _is(_front(env), task.obj)
    if task.kind == "pickup":
        return _is(u.carrying, task.obj)
    if task.kind == "open":
        # The robot opens doors it drives through, so only count a door that it
        # opened on purpose: it must be standing in front of it.
        front = _front(env)
        return _is(front, task.obj) and front.is_open
    if task.kind == "bring":
        return _is(u.carrying, task.obj) and _is(_front(env), task.dest)
    raise ValueError(task.kind)


def _reachable(env, desc) -> bool:
    targets = find_targets(env, Goal("goto", desc[1], desc[0]))
    return plan(env.unwrapped.grid, robot_state(env), targets, "astar").found


def generate_quest(env, n_tasks: int = 4, rng: random.Random | None = None) -> list[Task]:
    """Pick n tasks that make sense on this map. Objects with a unique
    color+type are preferred, so each task names exactly one object."""
    rng = rng or random.Random()
    u = env.unwrapped
    counts: dict[tuple[str, str], int] = {}
    closed_doors = set()
    for c in u.grid.grid:
        if c is not None and c.type in (*CARRYABLE, "door"):
            counts[(c.color, c.type)] = counts.get((c.color, c.type), 0) + 1
    for c in u.grid.grid:
        if c is not None and c.type == "door" and not c.is_open and not c.is_locked:
            closed_doors.add((c.color, c.type))
    # a door colour counts as "closed" only if every door of that colour is closed
    for c in u.grid.grid:
        if c is not None and c.type == "door" and c.is_open:
            closed_doors.discard((c.color, c.type))

    unique = [d for d, k in counts.items() if k == 1 and _reachable(env, d)]
    objs = [d for d in unique if d[1] in CARRYABLE] or [d for d in counts if d[1] in CARRYABLE]
    doors = [d for d in sorted(closed_doors) if _reachable(env, d)]
    rng.shuffle(objs)
    rng.shuffle(doors)

    kinds = ["goto", "pickup", "bring", "open"] if doors else ["goto", "pickup", "bring"]
    tasks: list[Task] = []
    used: set = set()
    for _ in range(n_tasks * 5):
        if len(tasks) == n_tasks:
            break
        kind = rng.choice(kinds)
        if kind == "open":
            free = [d for d in doors if d not in used]
            if not free:
                continue
            tasks.append(Task("open", free[0]))
            used.add(free[0])
            continue
        free = [d for d in objs if d not in used]
        if kind == "bring":
            dests = [d for d in unique if d not in used and d not in free[:1]]
            if not free or not dests:
                continue
            dest = rng.choice(dests)
            tasks.append(Task("bring", free[0], dest))
            used.update({free[0], dest})
            continue
        if not free:
            continue
        tasks.append(Task(kind, free[0]))
        used.add(free[0])
    return tasks


@dataclass
class Quest:
    tasks: list[Task]
    current: int = 0
    commands: int = 0
    steps: int = 0
    started: float = field(default_factory=time.time)
    finished: float | None = None

    @property
    def done(self) -> bool:
        return self.current >= len(self.tasks)

    @property
    def par(self) -> int:
        return sum(t.par for t in self.tasks)

    def status_line(self) -> str:
        if self.done:
            return f"Mission complete! {self.commands} commands (par {self.par})"
        return f"Task {self.current + 1}/{len(self.tasks)}: {self.tasks[self.current].text()}"

    def update(self, env, log) -> list[str]:
        """Call after every command. Returns things for the robot to say."""
        self.commands += 1
        self.steps += log.steps
        said = []
        while not self.done and is_done(env, self.tasks[self.current]):
            self.current += 1
            if self.done:
                self.finished = time.time()
                said.append(self.summary())
            else:
                said.append(f"Task complete! Next: {self.tasks[self.current].text()}.")
        return said

    def summary(self) -> str:
        secs = (self.finished or time.time()) - self.started
        stars = 3 if self.commands <= self.par else 2 if self.commands <= self.par + 2 else 1
        return (f"Mission complete! {len(self.tasks)} tasks, {self.commands} commands "
                f"(par {self.par}), {self.steps} robot steps, {secs:.0f} seconds. "
                f"{stars} star{'s' if stars > 1 else ''}!")

    def hint(self) -> str:
        t = self.tasks[self.current]
        o = f"{t.obj[0]} {t.obj[1]}"
        if t.kind == "bring":
            return f"Try: pick up the {o}, then: go to the {t.dest[0]} {t.dest[1]}."
        return {"goto": f"Try: go to the {o}.", "pickup": f"Try: pick up the {o}.",
                "open": f"Try: open the {o}."}[t.kind]
