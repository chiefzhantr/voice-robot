"""Story levels for the game: carry the treasure ball to the goal.

Rules of the world (they make the order of commands matter):
  * A locked door opens only with the key of the same colour.
  * The robot holds ONE object: with a key in hand it cannot carry the ball.
  * A key may be hidden inside a box ("open the yellow box").

Levels (colours and positions change with the seed):
  1. First key     - 2 rooms. Get the key, open the door, bring the ball to the goal.
  2. Hidden key    - the key is inside one of the boxes.
  3. Two locks     - 3 rooms, two locked doors, the ball waits in the middle room.
  4. Long way      - 4 rooms, a hidden key, two locks and extra objects to confuse you.

The rooms are built with MiniGrid's RoomGrid helpers (the simulator itself is
not ours, only the level layouts).
"""

from __future__ import annotations

from minigrid.core.constants import COLOR_NAMES
from minigrid.core.mission import MissionSpace
from minigrid.core.roomgrid import RoomGrid
from minigrid.core.world_object import Ball, Box, Goal, Key

LEVELS = {
    1: "First key",
    2: "Hidden key",
    3: "Two locks",
    4: "Long way",
}


class QuestEnv(RoomGrid):
    def __init__(self, level: int = 1, render_mode=None, **kwargs):
        assert level in LEVELS, f"levels: {list(LEVELS)}"
        self.level = level
        rows, cols = {1: (1, 2), 2: (1, 2), 3: (1, 3), 4: (2, 2)}[level]
        super().__init__(
            room_size=7, num_rows=rows, num_cols=cols, max_steps=10**9,
            mission_space=MissionSpace(mission_func=lambda: "bring the ball to the goal"),
            render_mode=render_mode, **kwargs,
        )

    # -- placement helpers ---------------------------------------------------
    def _doorways(self):
        """Cells next to a door: keep them free so nothing blocks a passage."""
        cells = set()
        for x in range(self.grid.width):
            for y in range(self.grid.height):
                c = self.grid.get(x, y)
                if c is not None and c.type == "door":
                    cells.update({(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)})
        return cells

    def _put(self, i, j, obj):
        room = self.get_room(i, j)
        blocked = self._doorways()

        def reject(env, pos):
            # not in a doorway, and not right next to another object
            if tuple(pos) in blocked:
                return True
            x, y = pos
            return any(env.grid.get(x + dx, y + dy) is not None and env.grid.get(x + dx, y + dy).type != "wall"
                       for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))

        self.place_obj(obj, room.top, room.size, reject_fn=reject, max_tries=2000)
        return obj

    def _start(self, i, j):
        room = self.get_room(i, j)
        blocked = self._doorways()
        while True:
            self.place_agent(i, j)
            if tuple(self.agent_pos) not in blocked:
                return

    # -- level layouts --------------------------------------------------------
    def _gen_grid(self, width, height):
        super()._gen_grid(width, height)  # rooms with walls, no doors yet
        colors = list(COLOR_NAMES)
        self.np_random.shuffle(colors)
        c1, c2, c3, c4, c5 = colors[:5]
        self.treasure = Ball(c3)

        if self.level == 1:
            self.add_door(0, 0, 0, color=c1, locked=True)
            self._put(0, 0, Key(c1))
            self._put(0, 0, Box(c4))
            self._put(1, 0, self.treasure)
            self._put(1, 0, Goal())
            self._start(0, 0)

        elif self.level == 2:
            self.add_door(0, 0, 0, color=c1, locked=True)
            self._put(0, 0, Box(c2, contains=Key(c1)))
            self._put(0, 0, Box(c4))  # empty decoy box
            self._put(0, 0, self.treasure)
            self._put(1, 0, Goal())
            self._start(0, 0)

        elif self.level == 3:
            self.add_door(0, 0, 0, color=c1, locked=True)
            self.add_door(1, 0, 0, color=c2, locked=True)
            self._put(0, 0, Key(c1))
            self._put(1, 0, Key(c2))
            self._put(1, 0, self.treasure)
            self._put(1, 0, Ball(c4))  # decoy ball
            self._put(2, 0, Goal())
            self._start(0, 0)

        else:  # level 4: rooms (i, j): start (0,0) -> treasure room (1,0) -> goal room (1,1)
            self.add_door(0, 0, 1, color=c5, locked=False)  # start <-> (0,1), just closed
            self.add_door(0, 0, 0, color=c1, locked=True)   # start <-> treasure room
            self.add_door(1, 0, 1, color=c2, locked=True)   # treasure room <-> goal room
            self._put(0, 0, Box(c4))                        # empty decoy box
            self._put(0, 1, Box(c5, contains=Key(c1)))      # key 1 hidden in the side room
            self._put(0, 1, Key(c4))                        # wrong key
            self._put(1, 0, self.treasure)
            self._put(1, 0, Key(c2))
            self._put(1, 0, Ball(c4))                       # decoy ball
            self._put(1, 1, Goal())
            self._start(0, 0)

        self.mission = f"Level {self.level}: bring the {self.treasure.color} ball to the goal"

    # -- game state -----------------------------------------------------------
    @property
    def won(self) -> bool:
        cell = self.grid.get(*self.agent_pos)
        return self.carrying is self.treasure and cell is not None and cell.type == "goal"


def make_level(level: int, seed: int | None = None, render_mode=None) -> QuestEnv:
    env = QuestEnv(level, render_mode=render_mode)
    env.reset(seed=seed)
    return env
