"""place_on: the resting-on/in checker, two-object randomized layouts and the offline parser."""
import random
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from llm_policy_maker import learned_skills
from llm_policy_maker.agent.tasks import make_task
from llm_policy_maker.offline import OfflineUnsupported, plan

XML = """<mujoco><worldbody>
  <body name="table"><geom type="box" size=".5 .5 .375" pos="0 0 .375"/></body>
  <body name="bench_rec" pos="0 0 .8"><freejoint/><geom type="box" size=".04 .04 .05" mass=".2"/></body>
  <body name="bench_tgt" pos="{x} 0 {z}"><freejoint/><geom type="sphere" size=".02" mass=".05"/></body>
</worldbody></mujoco>"""


def _env(on_receiver: bool, still: bool = True):
    xml = XML.format(x=0.0 if on_receiver else 0.2, z=0.872 if on_receiver else 0.772)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    for _ in range(1500):
        mujoco.mj_step(model, data)
    tgt, rec = model.body("bench_tgt").id, model.body("bench_rec").id
    return SimpleNamespace(model=model, data=data, object_body=tgt,
                           initial_object_pos=np.array([0.2, 0.0, 0.77]),
                           initial_quats={rec: np.array([1.0, 0, 0, 0]), tgt: np.array([1.0, 0, 0, 0])},
                           rest_history=[still] * 20)


def test_checker_on_receiver():
    task = make_task("place_on", receiver_iid="rec")
    c = task.check(_env(on_receiver=True))
    assert c.success and c.reason == "resting on the receiver" and c.metrics["touching"] == ["bench_rec"]
    assert c.metrics["rise_m"] > 0.09


def test_checker_failures():
    task = make_task("place_on", receiver_iid="rec")
    assert task.check(_env(on_receiver=False)).reason == "not touching the receiver"
    assert task.check(_env(on_receiver=True, still=False)).reason == "not at rest"
    env = _env(on_receiver=True)
    rec = env.model.body("bench_rec").id
    env.initial_quats[rec] = np.array([np.cos(0.2), np.sin(0.2), 0, 0])  # started 23 deg away: "tipped"
    assert task.check(env).reason == "receiver knocked over"
    with pytest.raises(ValueError, match="receiver_iid"):
        make_task("place_on")


def test_randomized_bench_moves_receiver_within_reach():
    bench = [
        {"iid": "t", "placement": {"size_mm": 50, "x_mm": 0, "y_mm": 0},
         "settled": {"pos": [-0.2, 0.0, 0.77], "quat": [1, 0, 0, 0]}},
        {"iid": "r", "placement": {"size_mm": 70, "x_mm": 0, "y_mm": 0},
         "settled": {"pos": [-0.1, 0.05, 0.75], "quat": [1, 0, 0, 0]}},
    ]
    reach = ((-0.85, 0.0), 0.72)
    rng = random.Random(3)
    for _ in range(30):
        out, offset = learned_skills.randomized_bench(bench, "t", rng, also=("r",), reach=reach)
        t, r = (next(i for i in out if i["iid"] == k)["settled"]["pos"] for k in ("t", "r"))
        assert np.hypot(t[0] - r[0], t[1] - r[1]) >= 0.025 + 0.035 + learned_skills.GAP_M - 1e-9
        for p in (t, r):
            assert np.hypot(p[0] + 0.85, p[1]) <= 0.72 + 1e-9
        assert set(offset["also"]) == {"r"}
    assert bench[1]["settled"]["pos"] == [-0.1, 0.05, 0.75]  # input untouched


OBJS = [{"iid": "a", "name": "mug 2", "xy": (-0.12, 0.02), "size": 0.08},
        {"iid": "b", "name": "hammer", "xy": (-0.3, 0.2), "size": 0.2},
        {"iid": "c", "name": "agent_box #1", "xy": (-0.26, -0.15), "size": 0.06},
        {"iid": "d", "name": "agent_box #2", "xy": (-0.35, 0.14), "size": 0.06}]
SKILLS = {"pick_up", "place_at", "place_on"}


@pytest.mark.parametrize("text, code, receiver", [
    ("put the cube in the mug", "place_on('agent_box #2', 'mug 2')", "a"),
    ("pick up box 1 and place it on top of the hammer", "place_on('agent_box #1', 'hammer')", "b"),
    ("put cube #1 on cube #2", "place_on('agent_box #1', 'agent_box #2')", "d"),
    ("drop the hammer into the cup", "place_on('hammer', 'mug 2')", "a"),
])
def test_offline_place_on(text, code, receiver):
    p = plan(text, OBJS, SKILLS)
    assert p.code == f"result = {code}" and p.task_id == "place_on" and p.receiver_iid == receiver


def test_offline_place_on_refusals():
    with pytest.raises(OfflineUnsupported, match="in front of"):
        plan("place the cube in front of the hammer", OBJS, SKILLS)
    with pytest.raises(OfflineUnsupported, match="no saved skill"):
        plan("put the cube in the mug", OBJS, SKILLS - {"place_on"})
