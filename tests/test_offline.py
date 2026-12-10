import pytest

from llm_policy_maker.offline import OfflineUnsupported, plan

OBJS = [{"iid": "a", "name": "mug 2", "xy": (-0.12, 0.02), "size": 0.08},
        {"iid": "b", "name": "hammer", "xy": (-0.3, 0.2), "size": 0.2},
        {"iid": "c", "name": "agent_box #1", "xy": (-0.26, -0.15), "size": 0.06},
        {"iid": "d", "name": "agent_box #2", "xy": (-0.35, 0.14), "size": 0.06}]
SKILLS = {"pick_up", "place_at"}


@pytest.mark.parametrize("text, code", [
    ("pick up the cube", "pick_up('agent_box #2')"),           # nearest to the robot base
    ("lift cube #1", "pick_up('agent_box #1')"),
    ("grab the second box", "pick_up('agent_box #2')"),
    ("pick up the hammer", "pick_up('hammer')"),
    ("pick up box 1 and place it at the target", "place_at('agent_box #1', [-0.28, 0.0])"),
    ("place the cube", "place_at('agent_box #2', [-0.28, 0.0])"),
])
def test_plans(text, code):
    assert plan(text, OBJS, SKILLS).code == f"result = {code}"


@pytest.mark.parametrize("text, why", [
    ("pick up the cube and place it inside the cup", "inside"),
    ("place the nearest cube on top of the other cube", "on top of"),
    ("wave hello", "no saved skill"),
    ("pick up the banana", "no object"),
    ("move the cube to 0.1, 0.2", "coordinates"),
])
def test_refusals(text, why):
    with pytest.raises(OfflineUnsupported, match=why):
        plan(text, OBJS, SKILLS)


def test_missing_skill_and_occupied_target():
    with pytest.raises(OfflineUnsupported, match="isn't saved"):
        plan("pick up the cube", OBJS, {"place_at"})
    crowded = OBJS + [{"iid": "e", "name": "agent_box #3", "xy": (-0.28, 0.01), "size": 0.06}]
    with pytest.raises(OfflineUnsupported, match="occupied by agent_box #3"):
        plan("place cube #1 at the target", crowded, SKILLS)


def test_pick_prefers_general_skill():
    p = plan("pick up the hammer", OBJS, SKILLS | {"pick_any"})
    assert p.code == "result = pick_any('hammer')" and p.task_id == "lift"
