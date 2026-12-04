"""Helpers around the BabyAI simulator (we do not build the simulator itself)."""

from __future__ import annotations

import gymnasium as gym
import minigrid  # noqa: F401  (registers the BabyAI environments)
from minigrid.envs.babyai.core.verifier import GoToInstr, ObjDesc, OpenInstr, PickupInstr

from voicebot.goal import Goal

DEFAULT_LEVEL = "BabyAI-GoToLocal-v0"

# Levels that only need one-step commands (go to / pick up / open).
SUPPORTED_LEVELS = [
    "BabyAI-GoToObj-v0",
    "BabyAI-GoToLocal-v0",
    "BabyAI-PickupLoc-v0",
    "BabyAI-GoToObjMaze-v0",
    "BabyAI-GoTo-v0",
    "BabyAI-Pickup-v0",
    "BabyAI-OpenDoor-v0",
    "BabyAI-GoToDoor-v0",
]


def make_env(level: str = DEFAULT_LEVEL, render_mode: str | None = "rgb_array", **kwargs):
    return gym.make(level, render_mode=render_mode, **kwargs)


def robot_state(env) -> tuple[int, int, int]:
    u = env.unwrapped
    return int(u.agent_pos[0]), int(u.agent_pos[1]), int(u.agent_dir)


def find_targets(env, goal: Goal) -> list[tuple[int, int]]:
    """Positions of all objects on the map that match the goal description.

    Uses BabyAI's own matching code, so colours and locations ("on your left")
    mean exactly the same thing as in the official missions.
    """
    desc = ObjDesc(goal.obj_type, goal.color, goal.loc)
    _, poss = desc.find_matching_objs(env)
    carrying = env.unwrapped.carrying
    return [p for p in poss if env.unwrapped.grid.get(*p) is not carrying]


def set_instruction(env, goal: Goal) -> None:
    """Replace the episode's mission with the user's goal, so the simulator itself
    tells us (reward / terminated) whether the robot really did what was asked."""
    desc = ObjDesc(goal.obj_type, goal.color, goal.loc)
    instr = {"goto": GoToInstr, "pickup": PickupInstr, "open": OpenInstr}[goal.action](desc)
    u = env.unwrapped
    instr.reset_verifier(u)
    u.instrs = instr
    u.mission = instr.surface(u)


def object_inventory(env) -> list[str]:
    """Human-readable list of objects on the map, e.g. ['red ball', 'grey door']."""
    u = env.unwrapped
    found = []
    for x in range(u.grid.width):
        for y in range(u.grid.height):
            c = u.grid.get(x, y)
            if c is not None and c.type in ("ball", "box", "key", "door"):
                found.append(f"{c.color} {c.type}")
    return sorted(set(found))
