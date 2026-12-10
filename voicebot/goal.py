"""The structured goal that every command parser produces.

A spoken command like "go get that red ball" becomes
Goal(action="pickup", obj_type="ball", color="red", loc=None).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

ACTIONS = ["goto", "pickup", "open", "drop"]
OBJ_TYPES = ["ball", "box", "key", "door", "goal"]  # goal = the green finish square
COLORS = ["red", "green", "blue", "purple", "yellow", "grey"]
LOCS = ["front", "behind", "left", "right"]

# Label lists used by the DistilBERT heads. "none" means "not mentioned".
ACTION_LABELS = ACTIONS + ["unknown"]
OBJ_LABELS = OBJ_TYPES + ["none"]
COLOR_LABELS = COLORS + ["none"]
LOC_LABELS = LOCS + ["none"]


@dataclass
class Goal:
    action: str | None  # goto / pickup / open / drop, None if not understood
    obj_type: str | None  # ball / box / key / door / goal
    color: str | None = None
    loc: str | None = None  # relative to the robot's starting pose

    def is_valid(self) -> bool:
        if self.action == "drop":  # "drop it" needs no object
            return self.obj_type in (None, "ball", "box", "key")
        if self.action not in ACTIONS or self.obj_type not in OBJ_TYPES:
            return False
        if self.action == "open" and self.obj_type not in ("door", "box"):
            return False
        if self.action == "pickup" and self.obj_type in ("door", "goal"):
            return False
        return True

    def describe(self) -> str:
        """Short English description, used in voice replies and logs."""
        if self.obj_type == "goal":
            return "goal"
        parts = [p for p in (self.color, self.obj_type or "object") if p]
        s = " ".join(parts)
        if self.loc == "front":
            s += " in front of you"
        elif self.loc == "behind":
            s += " behind you"
        elif self.loc in ("left", "right"):
            s += f" on your {self.loc}"
        return s

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Goal":
        def clean(v):
            return None if v in (None, "", "none", "unknown", "null") else v

        return Goal(
            action=clean(d.get("action")),
            obj_type=clean(d.get("obj_type")),
            color=clean(d.get("color")),
            loc=clean(d.get("loc")),
        )
