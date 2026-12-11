"""Planner: plan validation, free-spot geometry, the plan-goal checker, and both ways a plan
reaches the sim (the API agent's one planning call, a Claude Code session's plan file).
Fake provider clients only; no paid calls."""
from __future__ import annotations

import json
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import trimesh

from llm_policy_maker import api_agent, bench, grasp_memory, inference, learned_skills, llm_connect, planner, uploads
from llm_policy_maker.agent.tasks import check_goal, make_task
from llm_policy_maker.planner import PlanError, beside_xy, goals_of, parse_plan, spot_problem

ROBOT = "franka_panda"
SKILLS = {"pick_any", "pick_up", "place_at", "place_on"}
OBJS = [{"iid": "a", "name": "cube #1", "xy": [-0.20, 0.10], "width_m": 0.04, "length_m": 0.06, "height_m": 0.06},
        {"iid": "b", "name": "cube #2", "xy": [-0.30, -0.10], "width_m": 0.04, "length_m": 0.06, "height_m": 0.06},
        {"iid": "c", "name": "mug", "xy": [-0.25, 0.00], "width_m": 0.07, "length_m": 0.10, "height_m": 0.09}]


def _step(action, obj, ref="", relation="", xy=()):
    return {"action": action, "object": obj, "ref": ref, "relation": relation, "xy": list(xy)}


# ------------------------------------------------------------- validation
def test_parse_plan_maps_names_and_goals():
    plan = parse_plan({"steps": [_step("place_beside", "Cube #1", "mug", "left_of"),
                                 _step("place_on", "cube #2", "cube #1"),
                                 _step("place_at", "mug", xy=(-0.3, 0.2)),
                                 _step("pick_up", "b")], "unsupported": ""}, OBJS, SKILLS, ROBOT)
    assert [s.describe() for s in plan.steps] == ["put cube #1 left of mug", "put cube #2 on cube #1",
                                                  "put mug at (-0.30, 0.20)", "pick up cube #2"]
    # Final goals: each object's last one; "cube #1 left of mug" is dropped because the mug moves later,
    # "cube #2 on cube #1" because cube #2 is picked up at the end.
    assert goals_of(plan) == [{"type": "at", "iid": "c", "xy": [-0.3, 0.2]}, {"type": "held", "iid": "b"}]


@pytest.mark.parametrize("steps, why", [
    ([], "no steps"),
    ([_step("wave", "mug")], "unknown action"),
    ([_step("pick_up", "banana")], "isn't on the table"),
    ([_step("pick_up", "mug"), _step("place_on", "cube #1", "mug")], "must be the last step"),
    ([_step("place_at", "mug")], "needs xy"),
    ([_step("place_at", "mug", xy=(0.9, 0.0))], "off the table"),
    ([_step("place_at", "mug", xy=(0.3, 0.3))], "beyond the robot's reach"),
    ([_step("place_on", "mug", "mug")], "relative to itself"),
    ([_step("place_beside", "mug", "cube #1", "above")], "needs a relation"),
    ([_step("pick_up", "mug")] * 9, "at most 8"),
])
def test_parse_plan_rejects(steps, why):
    with pytest.raises(PlanError, match=why):
        parse_plan({"steps": steps, "unsupported": ""}, OBJS, SKILLS, ROBOT)


def test_parse_plan_skills_and_unsupported():
    with pytest.raises(PlanError, match="no saved skill for place_on"):
        parse_plan({"steps": [_step("place_on", "mug", "cube #1")]}, OBJS, {"pick_any"}, "shadow_hand_x2")
    assert planner.available_actions({"pick_up", "place_at"}) == {"pick_up": "pick_up", "place_at": "place_at",
                                                                  "place_beside": "place_at"}
    assert planner.available_actions({"pick_any", "pick_up"}) == {"pick_up": "pick_any"}
    plan = parse_plan('{"steps": [], "unsupported": "needs pouring"}', OBJS, SKILLS, ROBOT)
    assert plan.steps == [] and plan.unsupported == "needs pouring"
    with pytest.raises(PlanError, match="valid JSON"):
        parse_plan("{steps", OBJS, SKILLS, ROBOT)


# --------------------------------------------------------------- geometry
def test_beside_xy_uses_the_robots_sides():
    cube, _, mug = OBJS
    gap = 0.03 + 0.03 + 0.05  # the two radii (half the lengths) + BESIDE_GAP_M
    others = [o for o in OBJS if o["name"] != "cube #1"]
    assert beside_xy(cube, mug, "left_of", others, ROBOT) == pytest.approx((-0.25, gap))      # +y
    assert beside_xy(cube, mug, "behind", others, ROBOT) == pytest.approx((-0.25 + gap, 0.0))  # +x, away from the robot
    assert beside_xy(cube, mug, "in_front_of", others, ROBOT) == pytest.approx((-0.25 - gap, 0.0))
    # right of the mug (-y) is where cube #2 sits: the spot moves off-axis but stays on that side
    x, y = beside_xy(cube, mug, "right_of", others, ROBOT)
    assert y < 0 and abs(x + 0.25) < abs(y) and spot_problem((x, y), cube, others, ROBOT) is None
    # next_to: the free side nearest where the cube is now (it sits up-left of the mug)
    nx, ny = beside_xy(cube, mug, "next_to", others, ROBOT)
    assert np.hypot(nx + 0.25, ny) == pytest.approx(gap, abs=1e-3) and ny > 0  # the spot is rounded to 0.1 mm


def test_beside_xy_refuses_when_nothing_is_free():
    cube, _, mug = OBJS
    edge = {**mug, "xy": [-0.25, 0.33]}  # 2 cm of table left beyond the mug
    with pytest.raises(PlanError, match="no free spot left of mug"):
        beside_xy(cube, edge, "left_of", [edge], ROBOT)
    assert spot_problem((-0.25, 0.01), cube, [mug], ROBOT) == "mug is in the way"


def test_beside_spots_are_free_on_that_side_and_nearest_first():
    cube, _, mug = OBJS
    others = [o for o in OBJS if o["name"] != "cube #1"]
    spots = planner.beside_spots(cube, mug, "left_of", others, ROBOT)
    assert spots[0] == beside_xy(cube, mug, "left_of", others, ROBOT) and len(spots) > 4
    assert all(y > 0 and spot_problem(s, cube, others, ROBOT) is None for s in spots for y in [s[1]])
    dist = [float(np.hypot(x + 0.25, y)) for x, y in spots]
    assert dist[0] == pytest.approx(min(dist), abs=1e-3) and dist[-1] == pytest.approx(max(dist), abs=1e-3)
    assert max(dist) - min(dist) == pytest.approx(planner.BESIDE_EXTRA_M[-1], abs=1e-3)


def test_pick_spot_prefers_all_clear_then_most_clear():
    def row(xy, clear, reached, why=None):
        return {"xy": xy, "clear": clear, "reached": reached, "why": why}

    hit = "collision predicted with bottle by panda_link7"
    # the first spot clear at every turn the wrist reaches wins, even when an earlier one is partly clear
    assert planner.pick_spot([row([0, 0], 2, 4, hit), row([1, 1], 3, 3)]) == ([1, 1], False, "")
    # none fully clear: the one clear at the most turns, flagged tight, with what was hit
    assert planner.pick_spot([row([0, 0], 1, 4, hit), row([1, 1], 3, 4, hit)]) == ([1, 1], True, hit)
    # nothing clear anywhere, a spot no turn reaches, or no rows at all: no spot
    assert planner.pick_spot([row([0, 0], 0, 4, hit)]) == (None, False, hit)
    assert planner.pick_spot([row([0, 0], 0, 0)]) == (None, False, "out of reach")
    assert planner.pick_spot([]) == (None, False, "out of reach")


# ------------------------------------------------------- the goal checker
XML = """<mujoco><worldbody>
  <body name="table"><geom type="box" size=".5 .5 .375" pos="0 0 .375"/></body>
  <body name="bench_ref" pos="0 0 .8"><freejoint/><geom type="box" size=".04 .04 .05" mass=".2"/></body>
  <body name="bench_obj" pos="{x} {y} {z}"><freejoint/><geom type="cylinder" size=".02 .03" mass=".05"/></body>
</worldbody></mujoco>"""


def _env(x, y, z=0.782, steps=1500):
    model = mujoco.MjModel.from_xml_string(XML.format(x=x, y=y, z=z))
    data = mujoco.MjData(model)
    for _ in range(steps):
        mujoco.mj_step(model, data)
    obj, ref = model.body("bench_obj").id, model.body("bench_ref").id
    upright = np.array([1.0, 0, 0, 0])
    return SimpleNamespace(model=model, data=data, initial_quats={obj: upright, ref: upright},
                           initial_positions={obj: np.array([x, y, 0.78]), ref: np.array([0, 0, 0.8])})


def test_goal_beside_checks_side_and_distance():
    left = _env(0.0, 0.10)  # +y of the reference: the robot's left; footprints 4 cm apart
    ok, reason, m = check_goal(left, {"type": "beside", "iid": "obj", "ref": "ref", "relation": "left_of"})
    assert ok and m["gap_m"] == pytest.approx(0.04, abs=0.004) and m["off_side_deg"] < 2, reason
    assert check_goal(left, {"type": "beside", "iid": "obj", "ref": "ref", "relation": "next_to"})[0]
    ok, reason, _ = check_goal(left, {"type": "beside", "iid": "obj", "ref": "ref", "relation": "right_of"})
    assert not ok and "wrong side" in reason
    far = _env(0.0, 0.30)
    ok, reason, _ = check_goal(far, {"type": "beside", "iid": "obj", "ref": "ref", "relation": "left_of"})
    assert not ok and "cm apart" in reason
    assert check_goal(_env(-0.10, 0.0), {"type": "beside", "iid": "obj", "ref": "ref", "relation": "in_front_of"})[0]


def test_goal_at_on_held_and_the_plan_task():
    env = _env(0.20, 0.10)
    assert check_goal(env, {"type": "at", "iid": "obj", "xy": [0.20, 0.10]})[0]
    ok, reason, _ = check_goal(env, {"type": "at", "iid": "obj", "xy": [0.25, 0.10]})
    assert not ok and reason == "5.0 cm from the spot"
    assert check_goal(env, {"type": "held", "iid": "obj"})[1] == "not in the gripper"
    assert check_goal(env, {"type": "on", "iid": "obj", "ref": "ref"})[1] == "not touching the receiver"
    assert check_goal(_env(0.0, 0.0, z=0.89), {"type": "on", "iid": "obj", "ref": "ref"})[0]
    assert check_goal(_env(0.20, 0.10, z=0.9, steps=40), {"type": "at", "iid": "obj", "xy": [0.2, 0.1]})[1] \
        == "still moving"  # mid-fall
    tipped = _env(0.20, 0.10)
    tipped.initial_quats[tipped.model.body("bench_obj").id] = np.array([np.cos(0.2), np.sin(0.2), 0, 0])
    assert "tipped over" in check_goal(tipped, {"type": "at", "iid": "obj", "xy": [0.20, 0.10]})[1]

    task = make_task("plan", instruction="x", goals=[{"type": "at", "iid": "obj", "xy": [0.20, 0.10]},
                                                    {"type": "beside", "iid": "obj", "ref": "ref",
                                                     "relation": "right_of"}])
    c = task.check(env)
    assert not c.success and c.reason.startswith("obj right of ref:") and [g["ok"] for g in c.metrics["goals"]] \
        == [True, False]
    assert not make_task("plan", instruction="x", goals=[]).check(env).success


# ------------------------------------------------------------ end to end
def _box_glb(extents=(.04, .06, .04)) -> bytes:
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation((0, extents[1] / 2, 0))
    return trimesh.Scene(mesh).export(file_type="glb")


@pytest.fixture
def table(tmp_path, monkeypatch):
    """Two cubes on a temp bench; the robot's real saved skills (learned_skills/) do the moving."""
    monkeypatch.setattr(uploads, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(inference, "ROOT", tmp_path / "inference")
    monkeypatch.setattr(llm_connect, "_CONN", None)
    # pick_any records each grasp's outcome; keep the test cubes out of the real grasp memory
    monkeypatch.setattr(grasp_memory, "PATH", tmp_path / "grasp_memory.jsonl")
    box = uploads.save_upload(_box_glb(), "cube", 60, 100)
    return [bench.add_instance(box["id"]), bench.add_instance(box["id"])]


class _Stream:
    def __init__(self, response):
        self.response = response

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self.response


class FakeAnthropic:
    """beta.messages.stream replaying scripted tool_use blocks (as in test_api_agent)."""

    def __init__(self, calls):
        self.calls, self.requests = list(calls), []
        self.beta = SimpleNamespace(messages=self)

    def stream(self, **kwargs):
        self.requests.append(kwargs)
        u = SimpleNamespace(input_tokens=3000, output_tokens=200, cache_read_input_tokens=0,
                            cache_creation_input_tokens=0)
        if not self.calls:
            return _Stream(SimpleNamespace(content=[SimpleNamespace(type="text", text="Finished.")],
                                           stop_reason="end_turn", stop_details=None, usage=u))
        name, args = self.calls.pop(0)
        block = SimpleNamespace(type="tool_use", id=f"tu_{len(self.requests)}", name=name, input=args)
        return _Stream(SimpleNamespace(content=[block], stop_reason="tool_use", stop_details=None, usage=u))


def _api_command(text):
    llm_connect.connect("anthropic", api_key="sk-ant-abcdefgh", validate=False)
    return inference.create_command(text, ROBOT, "upload_bench", "infer", agent="api")


def test_api_plans_once_then_runs_saved_skills(table):
    cmd = _api_command("put cube #1 to the left of cube #2")
    fake = FakeAnthropic([("submit_plan", {"steps": [_step("place_beside", "cube #1", "cube #2", "left_of")],
                                           "unsupported": ""})])
    done = api_agent.run(cmd["id"], client=fake)

    assert len(fake.requests) == 1  # the planning call is the only model call
    req = fake.requests[0]
    assert [t["name"] for t in req["tools"]] == ["submit_plan"] and req["tools"][0]["strict"] is True
    item = req["tools"][0]["input_schema"]["properties"]["steps"]["items"]
    assert item["additionalProperties"] is False and set(item["required"]) == set(item["properties"])
    assert "left is +y" in req["system"] and "place_beside" in req["system"]
    content = req["messages"][0]["content"]
    assert sum(part["type"] == "image" for part in content) == 2
    assert "cube #1: centre" in content[-1]["text"] and "to the left of cube #2" in content[-1]["text"]

    assert done["status"] == "done", done["result"]
    check = done["result"]["checker"]
    assert check["success"] and check["metrics"]["goals"][0]["goal"] == "cube #1 left of cube #2"
    assert check["metrics"]["goals"][0]["offset_xy_m"][1] > 0.05  # +y of cube #2
    assert done["task"] == "plan" and done["result"]["frames"] > 100
    assert "1 planning call" in done["result"]["summary"] and "no model calls while moving" in done["result"]["summary"]
    assert done["progress"]["turns"] == 1 and done["progress"]["steps"] == 1
    assert any(m["text"].startswith("Plan: 1. put cube #1 left of cube #2") for m in done["messages"])
    # The next command in the chat starts from where this left the cubes.
    moved = next(i for i in done["final_bench"] if i["iid"] == table[0]["iid"])["settled"]["pos"]
    still = next(i for i in done["final_bench"] if i["iid"] == table[1]["iid"])["settled"]["pos"]
    assert moved[1] - still[1] > 0.05


def test_api_bad_plan_stops_without_moving(table):
    cmd = _api_command("put the banana on cube #1")
    fake = FakeAnthropic([("submit_plan", {"steps": [_step("place_on", "banana", "cube #1")], "unsupported": ""})])
    done = api_agent.run(cmd["id"], client=fake)
    assert len(fake.requests) == 1 and done["status"] == "failed"
    assert "can't be run" in done["result"]["summary"] and "Nothing was moved" in done["result"]["summary"]
    assert not (inference.session_dir(cmd["id"]) / "session.json").exists()


def test_api_unsupported_plan_hands_over_to_the_agent(table):
    cmd = _api_command("push cube #1 off the table")
    fake = FakeAnthropic([("submit_plan", {"steps": [], "unsupported": "needs pushing"}),
                          ("run_python", {"code": "hold(0.2)\ndone(True, 'pushed')"})])
    done = api_agent.run(cmd["id"], client=fake)
    assert len(fake.requests) == 2
    assert [t["name"] for t in fake.requests[1]["tools"]] == ["run_python"]  # the step-by-step agent
    assert done["status"] == "done" and done["task"] == "free"
    assert "2 turns" in done["result"]["summary"]  # the planning call is counted and billed
    assert any("needs pushing" in m["text"] and m["role"] == "system" for m in done["messages"])


def test_failing_step_stops_and_reports(table, monkeypatch):
    """Step 2 fails (its skill raises): the run stops there, keeps step 1's result, and says why."""
    real = learned_skills.library_source

    def broken(robot="franka_panda"):
        return real(robot) + "\ndef place_on(name, receiver):\n    raise RuntimeError('missed ' + name)\n"
    monkeypatch.setattr(learned_skills, "library_source", broken)
    cmd = inference.create_command("stack them", ROBOT, "upload_bench", "infer")
    inference.claim_next()
    done = planner.submit(cmd["id"], {"steps": [_step("place_beside", "cube #1", "cube #2", "right_of"),
                                                _step("place_on", "cube #2", "cube #1"),
                                                _step("pick_up", "cube #1")]})
    assert done["status"] == "failed"
    summary = done["result"]["summary"]
    assert summary.startswith("Stopped at step 2 of 3 (put cube #2 on cube #1): RuntimeError: missed cube #2")
    assert "1 of 3 steps had finished" in summary
    moved = next(i for i in done["final_bench"] if i["iid"] == table[0]["iid"])["settled"]["pos"]
    other = next(i for i in done["final_bench"] if i["iid"] == table[1]["iid"])["settled"]["pos"]
    assert moved[1] - other[1] < -0.05  # step 1 stayed done: cube #1 is right (-y) of cube #2


def test_claude_code_session_plans_through_the_cli(table, capsys):
    cmd = inference.create_command("pick up cube #2", ROBOT, "upload_bench", "infer")
    inference.claim_next()
    cid = cmd["id"]
    assert inference.main(["scene", cid]) is None
    info = json.loads(capsys.readouterr().out)
    assert "submit_plan" in info["instructions"] and "cube #2: centre" in info["command"]
    assert len(info["images"]) == 2 and all(p.endswith(".png") for p in info["images"])
    assert len(inference.read_command(cid)["scene_objects"]) == 2

    plan_file = inference.session_dir(cid).parent / "plan.json"
    plan_file.write_text(json.dumps({"steps": [{"action": "pick_up", "object": "cube #3"}]}), encoding="utf-8")
    assert inference.main(["plan", cid, "--file", str(plan_file)]) == 2  # rejected before running
    assert "cube #3" in json.loads(capsys.readouterr().out)["error"]
    assert inference.read_command(cid)["status"] == "running"       # still open: fix the plan and resubmit

    plan_file.write_text(json.dumps({"steps": [{"action": "pick_up", "object": "cube #2"}]}), encoding="utf-8")
    assert inference.main(["plan", cid, "--file", str(plan_file)]) is None
    result = json.loads(capsys.readouterr().out)
    assert result["success"] and result["checker"]["metrics"]["goals"][0]["goal"] == "cube #2 held"
    assert inference.read_command(cid)["status"] == "done"
