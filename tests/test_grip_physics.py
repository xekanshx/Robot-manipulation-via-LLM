"""Panda grip physics (robots.tune_panda), the robot profile and SDK gripper semantics."""
from __future__ import annotations

import mujoco
import numpy as np
import pytest
import trimesh

from llm_policy_maker import profiles, uploads
from llm_policy_maker.agent.sdk import AgentSDK, MotionRefused
from llm_policy_maker.agent.sim_env import AgentEnv
from llm_policy_maker.robots import PANDA_GRIP_FORCE_N, build, set_panda_grip


def _rod(radius, half_len):  # axis along y; x is the finger closing axis
    return [c for y in (-half_len, half_len) for a in np.linspace(0, 2*np.pi, 32, endpoint=False)
            for c in (radius*np.cos(a), y, radius*np.sin(a))]


def _box(hx, hy, hz):
    return [c for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1) for c in (sx*hx, sy*hy, sz*hz)]


def _hold(verts, mass, force=PANDA_GRIP_FORCE_N):
    """Put an object between the open pads, close, release gravity; return
    (mean squeeze per finger, its std, opening, slip relative to the pads)."""
    def hook(spec):
        spec.add_mesh(name="probe_mesh", uservert=verts)
        body = spec.worldbody.add_body(name="probe", pos=[0, 0, 2.0])
        body.add_freejoint()
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="probe_mesh", mass=mass, friction=[1, .005, .0001])
    model, data, _ = build("franka_panda", "upload_bench", None, hook)
    set_panda_grip(model, force)
    probe = model.body("probe").id
    pads = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
            and "finger" in model.body(model.geom_bodyid[g]).name and abs(model.geom_size[g][0] - .0085) < 1e-6]

    def pad_mid():
        return (data.geom_xpos[pads[0]] + data.geom_xpos[pads[1]]) / 2

    mid = pad_mid()
    closing = data.geom_xpos[pads[1]] - data.geom_xpos[pads[0]]
    closing[2] = 0
    closing /= np.linalg.norm(closing)
    rot = np.column_stack((closing, np.cross((0, 0, 1), closing), (0, 0, 1)))
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, rot.ravel())
    adr = model.jnt_qposadr[model.body_jntadr[probe]]
    data.qpos[adr:adr+3], data.qpos[adr+3:adr+7] = mid, quat
    model.body_gravcomp[probe] = 1.0
    data.ctrl[7] = 0.0
    for _ in range(500):
        mujoco.mj_step(model, data)
    rel0 = data.xpos[probe][2] - pad_mid()[2]
    model.body_gravcomp[probe] = 0.0
    squeeze, force_vec = [], np.zeros(6)
    for _ in range(1000):
        mujoco.mj_step(model, data)
        total = 0.0
        for i, c in enumerate(data.contact):
            bodies = {model.body(model.geom_bodyid[g]).name for g in (c.geom1, c.geom2)}
            if "probe" in bodies and "panda_left_finger" in bodies:
                mujoco.mj_contactForce(model, data, i, force_vec)
                total += force_vec[0]
        squeeze.append(total)
    opening = sum(data.qpos[model.joint(f"panda_finger_joint{i}").qposadr[0]] for i in (1, 2))
    slip = rel0 - (data.xpos[probe][2] - pad_mid()[2])
    tail = np.array(squeeze[-250:])
    return tail.mean(), tail.std(), opening, slip


@pytest.mark.parametrize("name,verts,mass", [
    ("cube 6 cm", _box(.03, .03, .03), 1.0),
    ("rod 2 cm", _rod(.01, .06), 1.0),
    ("slab 8 mm", _box(.004, .075, .0375), 0.3),
    ("tube 1 cm, 6 g", _rod(.005, .0375), 0.006),
])
def test_force_limited_grip_holds_steadily(name, verts, mass):
    mean, std, opening, slip = _hold(verts, mass)
    assert abs(mean - PANDA_GRIP_FORCE_N) < 3, name
    assert std < 0.5, f"{name}: squeeze chatters ({std:.2f} N)"
    assert abs(slip) < 0.002, f"{name}: slipped {slip*1000:.1f} mm"
    width = 2 * max(abs(v) for v in verts[0::3])
    assert opening > width - 0.003, f"{name}: pads sank {(width-opening)*1000:.1f} mm in"


@pytest.fixture(scope="module")
def box_id(tmp_path_factory):
    original = uploads.UPLOADS_DIR
    uploads.UPLOADS_DIR = tmp_path_factory.mktemp("grip_uploads")
    try:
        mesh = trimesh.creation.box(extents=(.04, .06, .04))
        mesh.apply_translation((0, .03, 0))
        meta = uploads.save_upload(trimesh.Scene(mesh).export(file_type="glb"), "agent_box", 60, 100)
        yield meta["id"]
    finally:
        uploads.UPLOADS_DIR = original


def test_profile_gripper_and_settle(box_id, tmp_path):
    env = AgentEnv(box_id, resolution=(64, 64), video_resolution=(64, 64))
    try:
        assert env.settle_report["at_rest"] and env.settle_report["moved"] == []
        assert env.data.time > env.start_time - 1e-9 and env.start_time >= 0.3 - 1e-9
        sdk = AgentSDK(env, tmp_path/"memory")
        prof = sdk.profile()
        assert prof == profiles.get("franka_panda").as_dict()
        # The TCP is the pad centre: it sits between the two big pad boxes.
        pads = [g for g in range(env.model.ngeom) if env.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
                and "finger" in env.model.body(env.model.geom_bodyid[g]).name
                and abs(env.model.geom_size[g][0] - .0085) < 1e-6]
        mid = (env.data.geom_xpos[pads[0]] + env.data.geom_xpos[pads[1]]) / 2
        assert np.linalg.norm(np.array(sdk.observe()["tcp"]["pos"]) - mid) < 1e-3
        with pytest.raises(MotionRefused, match="force"):
            sdk.gripper("close", force=prof["grip_force_max_n"] + 1)
        assert sdk.gripper("close") < 0.001
        assert not sdk.observe()["grasped"]  # closed on nothing
        assert sdk.gripper("open") > 0.079
        # Gravity compensation: the arm holds a pose to well under a millimetre.
        quat = sdk.observe()["tcp"]["quat"]
        target = [-0.15, 0.25, 0.86]  # far side of the reach, where the stock arm sagged 11 mm
        sdk.execute([{"t": 4.0, "pos": target, "quat": quat}])
        sdk.hold(1.0)
        assert np.linalg.norm(np.array(sdk.observe()["tcp"]["pos"]) - target) < 0.001
    finally:
        env.close()
