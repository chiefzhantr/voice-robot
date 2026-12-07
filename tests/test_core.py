"""Quick checks: python -m pytest -q"""

import pytest

from voicebot.agent import RobotAgent
from voicebot.goal import Goal
from voicebot.parsers.rules import RuleParser
from voicebot.planner import plan
from voicebot.world import find_targets, make_env, robot_state

P = RuleParser()


@pytest.mark.parametrize("text,expected", [
    ("go to the red ball", Goal("goto", "ball", "red")),
    ("fetch the red ball", Goal("pickup", "ball", "red")),
    ("go get that red ball", Goal("pickup", "ball", "red")),
    ("pick the grey key up", Goal("pickup", "key", "grey")),
    ("open the yellow door", Goal("open", "door", "yellow")),
    ("pick up a box on your left", Goal("pickup", "box", None, "left")),
    ("go to the door in front of you", Goal("goto", "door", None, "front")),
    ("иди к красному мячу", Goal("goto", "ball", "red")),
    ("возьми синий ключ", Goal("pickup", "key", "blue")),
    ("открой зелёную дверь", Goal("open", "door", "green")),
    ("қызыл допқа бар", Goal("goto", "ball", "red")),
    ("сары кілтті ал", Goal("pickup", "key", "yellow")),
])
def test_rule_parser(text, expected):
    assert P.parse(text) == expected


def test_astar_and_bfs_find_equally_short_paths():
    for seed in range(20):
        env = make_env("BabyAI-GoToLocal-v0", render_mode=None)
        env.reset(seed=seed)
        goal = P.parse(env.unwrapped.mission)
        targets = find_targets(env, goal)
        a = plan(env.unwrapped.grid, robot_state(env), targets, "astar")
        b = plan(env.unwrapped.grid, robot_state(env), targets, "bfs")
        assert a.found and b.found
        assert len(a.actions) == len(b.actions)
        assert a.expanded <= b.expanded


def test_missing_object_gets_voice_reply():
    env = make_env("BabyAI-GoToObj-v0", render_mode=None)
    env.reset(seed=0)
    log = RobotAgent(P).run(env, "go to the purple door")
    assert log.status == "no_object"
    assert "no purple door" in log.reply


@pytest.mark.parametrize("level", ["BabyAI-GoToLocal-v0", "BabyAI-PickupLoc-v0", "BabyAI-OpenDoor-v0"])
def test_end_to_end_success(level):
    for seed in range(10):
        env = make_env(level, render_mode=None)
        env.reset(seed=seed)
        log = RobotAgent(P).run(env, env.unwrapped.mission)
        assert log.env_success, (seed, log)


@pytest.mark.parametrize("text,expected", [
    ("drop it", Goal("drop", None)),
    ("put the red ball down", Goal("drop", "ball", "red")),
    ("положи ключ", Goal("drop", "key")),
])
def test_rule_parser_drop(text, expected):
    assert P.parse(text) == expected


def test_commands_chain_on_one_map():
    env = make_env("BabyAI-GoTo-v0", render_mode=None)
    env.reset(seed=2)
    env.unwrapped.max_steps = 10**9
    agent = RobotAgent(P)
    assert agent.run(env, "pick up the yellow ball").status == "success"
    log = agent.run(env, "pick up the blue key")  # hands full: drops the ball first
    assert log.status == "success" and "put down the yellow ball" in log.reply
    assert agent.run(env, "drop it").status == "success"
    assert agent.run(env, "drop it").status == "nothing_to_do"


def test_quests_are_winnable():
    import random

    from voicebot.game import Quest, generate_quest

    for seed in range(15):
        env = make_env("BabyAI-GoTo-v0", render_mode=None)
        env.reset(seed=seed)
        env.unwrapped.max_steps = 10**9
        q = Quest(generate_quest(env, 4, random.Random(seed)))
        assert len(q.tasks) == 4
        for _ in range(10):
            if q.done:
                break
            for cmd in q.hint().removeprefix("Try: ").rstrip(".").split(", then: "):
                q.update(env, RobotAgent(P).run(env, cmd))
        assert q.done, (seed, [t.text() for t in q.tasks])
