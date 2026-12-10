"""Path planning on the BabyAI grid: A* and BFS.

The search state is (x, y, direction), because the robot cannot move sideways:
it must turn left/right (one action each) and then move forward.

A goal is reached when the robot *faces* the target cell. This is exactly how
BabyAI checks "go to X", and it is also where the robot must stand to pick up
an object or open a door.
"""

from __future__ import annotations

import heapq
import time
from collections import deque
from dataclasses import dataclass, field

from minigrid.core.constants import DIR_TO_VEC

# Action ids in MiniGrid
LEFT, RIGHT, FORWARD, PICKUP, DROP, TOGGLE, DONE = 0, 1, 2, 3, 4, 5, 6
ACTION_NAMES = {LEFT: "left", RIGHT: "right", FORWARD: "forward", PICKUP: "pickup",
                DROP: "drop", TOGGLE: "toggle", DONE: "done"}


@dataclass
class PlanResult:
    actions: list[int] | None  # None = no path
    target: tuple[int, int] | None
    expanded: int  # number of states taken from the frontier (search effort)
    plan_time: float  # seconds
    algorithm: str
    path: list[tuple[int, int, int]] = field(default_factory=list)

    @property
    def found(self) -> bool:
        return self.actions is not None


def _cell_kind(grid, x, y, carrying=None, ignore_locks=False) -> str:
    """'free', 'door' (closed, the robot can open it), or 'blocked'.

    A locked door can only be opened if the robot carries a key of the same
    colour. ignore_locks=True pretends every door can be opened: used to find
    out which locked door is in the way.
    """
    cell = grid.get(x, y)
    if cell is None:
        return "free"
    if cell.type == "door":
        if cell.is_open:
            return "free"
        if not cell.is_locked or ignore_locks:
            return "door"
        has_key = carrying is not None and carrying.type == "key" and carrying.color == cell.color
        return "door" if has_key else "blocked"
    if cell.type == "goal" or cell.type == "floor":
        return "free"
    return "blocked"  # walls, balls, boxes, keys, lava


def _successors(grid, state, carrying=None, ignore_locks=False):
    """Yield (actions, next_state). A closed door costs 2 (toggle + forward)."""
    x, y, d = state
    yield [LEFT], (x, y, (d - 1) % 4)
    yield [RIGHT], (x, y, (d + 1) % 4)
    dx, dy = DIR_TO_VEC[d]
    nx, ny = x + dx, y + dy
    if 0 <= nx < grid.width and 0 <= ny < grid.height:
        kind = _cell_kind(grid, nx, ny, carrying, ignore_locks)
        if kind == "free":
            yield [FORWARD], (nx, ny, d)
        elif kind == "door":
            yield [TOGGLE, FORWARD], (nx, ny, d)


def _faces(state, targets) -> tuple[int, int] | None:
    x, y, d = state
    dx, dy = DIR_TO_VEC[d]
    front = (x + dx, y + dy)
    return front if front in targets else None


def _heuristic(state, targets) -> int:
    """Admissible: Manhattan distance to the nearest cell next to a target,
    plus 1 turn if the robot is not yet facing toward the target."""
    x, y, d = state
    best = 10**9
    for tx, ty in targets:
        dist = abs(tx - x) + abs(ty - y) - 1  # we only need to be adjacent
        dx, dy = DIR_TO_VEC[d]
        # facing check: is the target in the half-plane the robot looks at?
        need_turn = 0 if (tx - x) * dx + (ty - y) * dy > 0 else 1
        best = min(best, max(dist, 0) + need_turn)
    return best


def _reconstruct(parents, end):
    actions, states = [], [end]
    s = end
    while parents[s] is not None:
        prev, acts = parents[s]
        actions[:0] = acts
        s = prev
        states.insert(0, s)
    return actions, states


def plan(grid, start, targets, algorithm: str = "astar", max_expanded: int = 200_000,
         carrying=None, ignore_locks: bool = False) -> PlanResult:
    """Find the shortest action sequence that ends with the robot facing a target.

    grid: env.unwrapped.grid; start: (x, y, dir); targets: list of (x, y);
    carrying: the object the robot holds (a key opens the locked door of its colour).
    """
    t0 = time.perf_counter()
    targets = set(map(tuple, targets))
    start = (int(start[0]), int(start[1]), int(start[2]))
    parents = {start: None}
    expanded = 0

    if not targets:
        return PlanResult(None, None, 0, time.perf_counter() - t0, algorithm)

    if algorithm == "bfs":
        # Plain BFS: every edge counts as one step (a door crossing is one edge),
        # so it is optimal in the number of moves but explores more states.
        frontier = deque([start])
        while frontier and expanded < max_expanded:
            s = frontier.popleft()
            expanded += 1
            hit = _faces(s, targets)
            if hit:
                acts, states = _reconstruct(parents, s)
                return PlanResult(acts, hit, expanded, time.perf_counter() - t0, "bfs", states)
            for acts, ns in _successors(grid, s, carrying, ignore_locks):
                if ns not in parents:
                    parents[ns] = (s, acts)
                    frontier.append(ns)
    elif algorithm == "astar":
        g = {start: 0}
        counter = 0  # tie-breaker so heapq never compares states
        frontier = [(_heuristic(start, targets), counter, start)]
        closed = set()
        while frontier and expanded < max_expanded:
            _, _, s = heapq.heappop(frontier)
            if s in closed:
                continue
            closed.add(s)
            expanded += 1
            hit = _faces(s, targets)
            if hit:
                acts, states = _reconstruct(parents, s)
                return PlanResult(acts, hit, expanded, time.perf_counter() - t0, "astar", states)
            for acts, ns in _successors(grid, s, carrying, ignore_locks):
                ng = g[s] + len(acts)
                if ng < g.get(ns, 10**9):
                    g[ns] = ng
                    parents[ns] = (s, acts)
                    counter += 1
                    heapq.heappush(frontier, (ng + _heuristic(ns, targets), counter, ns))
    else:
        raise ValueError(f"unknown algorithm {algorithm!r}")

    return PlanResult(None, None, expanded, time.perf_counter() - t0, algorithm)


def locked_doors_in_way(grid, start, targets, carrying=None):
    """Locked doors (that the robot cannot open now) on the shortest path to the
    targets, in the order the robot would meet them. Empty if none."""
    result = plan(grid, start, targets, "astar", ignore_locks=True)
    doors = []
    for x, y, _ in result.path:
        cell = grid.get(x, y)
        if cell is not None and cell.type == "door" and cell.is_locked and cell not in doors:
            if not (carrying is not None and carrying.type == "key" and carrying.color == cell.color):
                doors.append(cell)
    return doors
