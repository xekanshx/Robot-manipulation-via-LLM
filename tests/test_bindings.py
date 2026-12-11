"""Per-robot SDK bindings: every robot builds an agent env, moves its TCP, works its
gripper/hand; per-robot skill stores and robot-tagged grasp memory."""
import math

import mujoco
import numpy as np
import pytest

from llm_policy_maker import grasp_memory as GM
from llm_policy_maker import learned_skills
from llm_policy_maker.agent.bindings import BINDINGS, HAND_PRESHAPES, HAND_PINCH_FSN
from llm_policy_maker.agent.sdk import AgentSDK
from llm_policy_maker.agent.sim_env import AgentEnv

BOX = {"iid": "e0a1b2c3", "object_id": None, "settled": None,
       "placement": {"roll_deg": 0, "pitch_deg": 0, "yaw_deg": 0, "x_mm": -300, "y_mm": 0,
                     "size_mm": 60, "mass_g": 100}}


def _sdk(robot):
    from tools.grasp_eval import find_object
    try:
        obj = find_object("agent_box")
    except LookupError:
        pytest.skip("needs the uploaded agent_box")
    bench = [dict(BOX, object_id=obj["id"])]
    env = AgentEnv(bench=bench, target_iid=BOX["iid"], max_sim_seconds=20, robot_id=robot)
    return env, AgentSDK(env, memory_writes=False, capture_images=False)


@pytest.mark.parametrize("robot", sorted(BINDINGS))
def test_every_robot_moves_and_grips(robot):
    env, sdk = _sdk(robot)
    obs = sdk.observe()
    prof = sdk.profile()
    assert prof["sdk_supported"]
    assert set(obs["arm_bases"]) == set(prof["arms"])
    for arm in prof["arms"]:
        sdk.use_arm(arm)
        assert sdk.observe()["arm"] == arm
        p = np.array(sdk.observe()["tcp"]["pos"])
        q = sdk.observe()["tcp"]["quat"]
        target = p + np.array([0.0, 0.0, 0.02])
        sdk.execute([{"t": 1.0, "pos": target.tolist(), "quat": q}])
        assert np.linalg.norm(np.array(sdk.observe()["tcp"]["pos"]) - target) < 0.01
    if prof["end_effector"] == "dexterous_hand":
        sdk.gripper("wide")
        sdk.gripper("open")
        sdk.gripper("close")
    else:
        sdk.gripper("open")
        assert sdk.observe()["gripper_opening_m"] > 0.8 * prof["max_opening_m"]
        sdk.gripper("close")
    env.close()


def test_shadow_base_ik_palm_down_and_deflected_wrist():
    """Palm down needs a base hinge at exactly +-pi (allowed); a deflected wrist is accounted for."""
    env, sdk = _sdk("shadow_hand_x2")
    b = env.binding
    sdk.use_arm("right")
    wrj = [env.model.joint(n).qposadr[0] for n in ("right_rh_WRJ1", "right_rh_WRJ2")]
    env.data.qpos[wrj] = [0.05, -0.04]            # as a load would push it
    mujoco.mj_forward(env.model, env.data)
    R = np.column_stack([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])   # fingers +x, palm down
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    target = np.array([-0.30, 0.0, 0.80])
    plans = sdk._plan([{"t": 2.0, "pos": target.tolist(), "quat": q.tolist()}])
    work = mujoco.MjData(env.model)
    work.qpos[:] = env.data.qpos
    work.qpos[b.arm_qadr] = plans[0][1]
    mujoco.mj_forward(env.model, work)
    reached, _ = b.ik.ee_pose(work)
    assert np.linalg.norm(reached - target) < 1e-4
    assert math.isclose(abs(plans[0][1][3]), math.pi, abs_tol=1e-6)
    env.close()


def test_skill_stores_are_per_robot(tmp_path, monkeypatch):
    monkeypatch.setattr(learned_skills, "ROOT", tmp_path)
    src = 'def pick_any(name):\n    """Pick it."""\n    return name\n'
    ver = {"task": "lift", "trials": 5, "passed": 5, "pass_rate": 1.0}
    learned_skills.save("pick_any", src, "pick", "pick_any('x')", "lift", ver, robot="so101")
    assert "pick_any" in learned_skills.read_index("so101")
    assert "pick_any" not in learned_skills.read_index("franka_panda")
    assert "def pick_any" in learned_skills.library_source("so101")
    assert "def pick_any" not in learned_skills.library_source("franka_panda")
    assert {s["robot"] for s in learned_skills.list_skills()} == {"so101"}


def test_grasp_memory_prior_is_per_robot(tmp_path, monkeypatch):
    monkeypatch.setattr(GM, "PATH", tmp_path / "grasp_memory.jsonl")
    GM._CACHE.update(mtime=None, rows=[])
    bad = {"width": 0.6, "offset": 0.2, "angle": 0.7, "overlap": 0.9, "height": 0.85, "taper": 0.7}
    good = {"width": 0.5, "offset": 0.05, "angle": 1.0, "overlap": 1.0, "height": 0.3, "taper": 0.0}
    for _ in range(3):
        GM.record("mouse", bad, "slipped", "x", extra={"robot": "so101"})
        GM.record("cube", good, "success", extra={"robot": "so101"})
    assert GM.prior("mouse", bad, robot="so101") < -0.3
    assert GM.prior("mouse", bad) == 0.0          # the Panda sees none of the SO-101's rows


@pytest.mark.parametrize("robot", ["shadow_hand_x2", "unitree_g1"])
def test_hand_pinch_closes_only_thumb_and_index(robot, monkeypatch):
    env, sdk = _sdk(robot)
    sdk.use_arm("right")
    sdk.gripper("pinch")
    hand = env.binding.hand
    pre = HAND_PRESHAPES["pinch"]
    assert pre["grip"] == ("FF",)
    for finger in ("MF", "RF", "LF"):
        assert env.data.ctrl[hand.act[f"{finger}J3"]] == pytest.approx(pre["tuck"][finger][0])
        assert env.data.ctrl[hand.act[f"{finger}J0"]] == pytest.approx(pre["tuck"][finger][1])
    ff_before = float(env.data.ctrl[hand.act["FFJ0"]])
    thumb_before = float(env.data.ctrl[hand.act["THJ1"]])
    sdk.gripper("close")
    assert env.data.ctrl[hand.act["FFJ0"]] > ff_before
    assert env.data.ctrl[hand.act["THJ1"]] > thumb_before
    for finger in ("MF", "RF", "LF"):
        assert env.data.ctrl[hand.act[f"{finger}J3"]] == pytest.approx(pre["tuck"][finger][0])
        assert env.data.ctrl[hand.act[f"{finger}J0"]] == pytest.approx(pre["tuck"][finger][1])
    monkeypatch.setattr(hand, "digit_contacts", lambda data: {1: {"TH", "MF"}})
    assert not env.binding.grasped(env)
    monkeypatch.setattr(hand, "digit_contacts", lambda data: {1: {"TH", "FF"}})
    assert env.binding.grasped(env)
    monkeypatch.setattr(hand, "digit_contacts", lambda data: {1: {"TH"}, 2: {"FF"}})
    assert not env.binding.grasped(env)
    env.close()


@pytest.mark.parametrize("side", ["left", "right"])
def test_pinch_offset_tracks_thumb_index_pad_midpoint(side):
    env, sdk = _sdk("shadow_hand_x2")
    sdk.use_arm(side)
    hand = env.binding.hand
    pre = HAND_PRESHAPES["pinch"]
    hand.set(env.data, 1.4, 2.4, (1.0, 1.22, 1.4, -0.05), grip=pre["grip"], tuck=pre["tuck"])
    for _ in range(600):
        mujoco.mj_step(env.model, env.data)
    obs = sdk.observe()
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, np.asarray(obs["tcp"]["quat"]))
    predicted = np.asarray(obs["tcp"]["pos"]) + rot.reshape(3, 3) @ obs["pinch_tcp_offset_m"]
    letter = "lh" if side == "left" else "rh"
    tips = []
    for finger in ("ff", "th"):
        body = env.model.body(f"{side}_{letter}_{finger}distal").id
        geom = next(i for i in range(env.model.ngeom) if env.model.geom_bodyid[i] == body)
        tips.append(env.data.geom_xpos[geom].copy())
    assert np.linalg.norm(predicted - np.mean(tips, axis=0)) < 0.008
    assert HAND_PINCH_FSN[0] < 0.09
    env.close()


def test_panda_gripper_interface_unchanged_by_pinch():
    env, sdk = _sdk("franka_panda")
    with pytest.raises(Exception):
        sdk.gripper("pinch")
    sdk.gripper("open")
    sdk.gripper("close")
    env.close()
