"""Prompt and output schema shared by the LLM parsers (Claude and local Qwen)."""

from voicebot.goal import ACTIONS, COLORS, LOCS, OBJ_TYPES

SYSTEM = """You convert a spoken command for a small grid-world robot into a goal.

Actions:
- "goto": move next to an object (go, move, walk, head, approach, reach, find ...)
- "pickup": pick up and hold an object (pick up, grab, take, fetch, get, bring, collect ...)
- "open": open a door, or open a box to see what is inside
- "drop": put down the object the robot is holding (drop, put it down, release ...); obj_type may be "none"
Objects: ball, box, key, door, goal. Map synonyms: sphere -> ball; crate, cube, chest -> box; gate -> door;
the exit / finish / green square -> goal (the goal has no color: use color "none").
Colors: red, green, blue, purple, yellow, grey (gray -> grey, violet -> purple).
Locations, relative to the robot: front ("in front of you", "ahead"), behind, left, right.
Use "none" for a color, object or location that is not mentioned. Use action "unknown"
only if the text is not a command to the robot.
The command may be in English, Russian or Kazakh, and may contain speech recognition
mistakes: guess the intended words ("read bowl" -> "red ball", "blew" -> "blue").

Examples:
"go to the red ball" -> {"action": "goto", "obj_type": "ball", "color": "red", "loc": "none"}
"robot grab a green cube" -> {"action": "pickup", "obj_type": "box", "color": "green", "loc": "none"}
"open the door on your right" -> {"action": "open", "obj_type": "door", "color": "none", "loc": "right"}
"fetch the read bowl" -> {"action": "pickup", "obj_type": "ball", "color": "red", "loc": "none"}
"иди к зелёной двери" -> {"action": "goto", "obj_type": "door", "color": "green", "loc": "none"}
"ақ шарды ал" -> {"action": "pickup", "obj_type": "ball", "color": "none", "loc": "none"}
"head to the exit" -> {"action": "goto", "obj_type": "goal", "color": "none", "loc": "none"}
"open the yellow box" -> {"action": "open", "obj_type": "box", "color": "yellow", "loc": "none"}
"put it down" -> {"action": "drop", "obj_type": "none", "color": "none", "loc": "none"}
"what time is it" -> {"action": "unknown", "obj_type": "none", "color": "none", "loc": "none"}

Kazakh words: доп = ball, қорап = box, кілт = key, есік = door, мәре = goal; бар = go to, ал = pick up, аш = open, қой = put down;
қызыл = red, жасыл = green, көк = blue, күлгін = purple, сары = yellow, сұр = grey."""


SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ACTIONS + ["unknown"]},
        "obj_type": {"type": "string", "enum": OBJ_TYPES + ["none"]},
        "color": {"type": "string", "enum": COLORS + ["none"]},
        "loc": {"type": "string", "enum": LOCS + ["none"]},
    },
    "required": ["action", "obj_type", "color", "loc"],
    "additionalProperties": False,
}
