"""Method 1: a rule-based command parser (keywords + regular expressions).

Supports English (main), plus a small Russian and Kazakh vocabulary.
Fast, needs no training, but breaks on unusual phrasing.
"""

from __future__ import annotations

import re

from voicebot.goal import Goal

# Order matters: a sentence containing both "go" and "get" ("go get the ball")
# is a pickup, so pickup/open are checked before goto.
ACTION_PATTERNS = [
    ("open", [
        r"\bopen\w*", r"\bunlock\w*",
        r"открой\w*", r"открыть", r"отвори\w*",
        r"аш\b", r"ашыңыз", r"ашшы",
    ]),
    ("drop", [
        r"\bdrop\w*", r"\bput\s+(?:\w+\s+){0,4}down\b", r"\bput\s+down\b", r"\brelease\w*",
        r"\blet\s+go\b", r"\bset\s+(?:\w+\s+){0,3}down\b",
        r"положи\w*", r"брось\w*", r"отпусти\w*", r"поставь\w*",
        r"\bқой\b", r"қойыңыз", r"таста\w*",
    ]),
    ("pickup", [
        r"\bpick\w*\s+(?:\w+\s+){0,4}up\b", r"\bpick\s*up\b", r"\bgrab\w*", r"\btake\b",
        r"\bfetch\w*", r"\bget\b", r"\bcollect\w*", r"\blift\w*", r"\bbring\b",
        r"\bretrieve\w*", r"\bhold\b",
        r"возьми\w*", r"взять", r"подними\w*", r"принеси\w*", r"схвати\w*", r"забери\w*",
        r"\bал\b", r"алыңыз", r"алып\s+кел", r"көтер\w*",
    ]),
    ("goto", [
        r"\bgo\b", r"\bgoes\b", r"\bmove\w*", r"\bwalk\w*", r"\bnavigate\w*", r"\bhead\w*",
        r"\bapproach\w*", r"\breach\w*", r"\bdrive\w*", r"\btravel\w*", r"\bfind\b",
        r"\brun\b", r"\bproceed\w*", r"\bgoto\b", r"\bvisit\w*",
        r"иди\w*", r"пойди\w*", r"подойди\w*", r"двигайся", r"езжай", r"найди", r"направляйся",
        r"\bбар\b", r"барыңыз", r"жақында\w*", r"тап\b",
    ]),
]

COLOR_PATTERNS = {
    "red": [r"\bred\b", r"красн\w*", r"қызыл\w*"],
    "green": [r"\bgreen\b", r"зелен\w*", r"зелён\w*", r"жасыл\w*"],
    "blue": [r"\bblue\b", r"син\w*", r"голуб\w*", r"көк\w*"],
    "purple": [r"\bpurple\b", r"\bviolet\b", r"фиолет\w*", r"пурпур\w*", r"күлгін\w*"],
    "yellow": [r"\byellow\b", r"желт\w*", r"жёлт\w*", r"сары\w*"],
    "grey": [r"\bgr[ae]y\b", r"сер(?:ый|ая|ое|ого|ой|ую|ому)\b", r"сұр\w*"],
}

OBJ_PATTERNS = {
    "ball": [r"\bballs?\b", r"\bsphere\w*", r"\borb\b", r"мяч\w*", r"шар\w*", r"доп\w*"],
    "box": [r"\bbox(?:es)?\b", r"\bcrate\w*", r"\bcube\w*", r"\bchest\b", r"\bpackage\b",
            r"коробк\w*", r"ящик\w*", r"короб\w*", r"қорап\w*", r"жәшік\w*"],
    "key": [r"\bkeys?\b", r"ключ\w*", r"кілт\w*"],
    "door": [r"\bdoors?\b", r"\bgate\w*", r"двер\w*", r"есік\w*"],
    "goal": [r"\bgoal\b", r"\bexit\b", r"\bfinish\w*", r"\bsquare\b", r"\btarget\b",
             r"финиш\w*", r"выход\w*", r"цел[ьи]\b", r"мәре\w*", r"шығу\w*", r"мақсат\w*"],
}

LOC_PATTERNS = {
    "front": [r"in front of you", r"\bahead\b", r"in front", r"впереди", r"перед тобой", r"алдыңда\w*"],
    "behind": [r"\bbehind\b", r"\bback of you\b", r"сзади", r"позади", r"артыңда\w*"],
    "left": [r"\bleft\b", r"слева", r"налево", r"сол жағ\w*", r"солда"],
    "right": [r"\bright\b", r"справа", r"направо", r"оң жағ\w*", r"оңда"],
}


def _first_match(text: str, table: dict[str, list[str]]) -> str | None:
    """Return the label whose pattern appears earliest in the text."""
    best, best_pos = None, len(text) + 1
    for label, pats in table.items():
        for p in pats:
            m = re.search(p, text)
            if m and m.start() < best_pos:
                best, best_pos = label, m.start()
    return best


class RuleParser:
    name = "rules"

    def parse(self, text: str) -> Goal:
        t = text.lower().strip()
        t = re.sub(r"[^\w\s']", " ", t)

        action = None
        for label, pats in ACTION_PATTERNS:
            if any(re.search(p, t) for p in pats):
                action = label
                break

        obj = _first_match(t, OBJ_PATTERNS)
        color = _first_match(t, COLOR_PATTERNS)
        loc = _first_match(t, LOC_PATTERNS)

        # "open the red door" needs no verb guess; a bare object name ("the red ball")
        # is treated as "go to".
        if action is None and obj is not None:
            action = "open" if obj == "door" and "open" in t else "goto"
        if action == "drop" and obj in ("door", "goal"):
            obj = None
        if obj == "goal":  # "the green square" is the goal, not a green object
            color, loc = None, None
            if action == "pickup":  # "get to the exit"
                action = "goto"
        # "get to the door" / "get the door": you cannot pick up a door, so go to it.
        if action == "pickup" and obj == "door":
            action = "goto"
        return Goal(action=action, obj_type=obj, color=color, loc=loc)
