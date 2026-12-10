"""Offline uploaded-object placement and gravity integration checks."""
from __future__ import annotations

import base64
import json
import math

from fastapi.testclient import TestClient
import mujoco
import numpy as np
import pytest
import trimesh

from llm_policy_maker import app as app_module, uploads
from llm_policy_maker.agent.llm_loop import FakeClient
from llm_policy_maker.agent.run import run_episode
from llm_policy_maker.agent.sim_env import AgentEnv
from llm_policy_maker.export import export
from llm_policy_maker.placement import settle
from llm_policy_maker.robots import build
from llm_policy_maker.uploads import Placement


@pytest.fixture(scope="module")
def box_id(tmp_path_factory):
    original = uploads.UPLOADS_DIR
    uploads.UPLOADS_DIR = tmp_path_factory.mktemp("placement_uploads")
    app_module._load.cache_clear()
    try:
        # GLB Y-up becomes a 40 x 40 x 60 mm Z-up box with its origin at the base.
        mesh = trimesh.creation.box(extents=(.04, .06, .04))
        mesh.apply_translation((0, .03, 0))
        meta = uploads.save_upload(trimesh.Scene(mesh).export(file_type="glb"), "placement_box", 60, 100)
        assert meta["placeable"]
        yield meta["id"]
    finally:
        app_module._load.cache_clear()
        uploads.UPLOADS_DIR = original


def _body(model, object_id):
    return model.body(f"uploaded_{object_id[:12]}").id


def _visual_bbox(model, data, object_id):
    scene = export(model, data)
    item = next(g for g in scene["geoms"] if g["body"] == _body(model, object_id) and g["type"] == "mesh")
    vertices = np.frombuffer(base64.b64decode(scene["meshes"][str(item["mesh"])]["v"]), np.float32).reshape(-1, 3)
    return np.ptp(vertices, axis=0)


def test_scale_mass_inertia_and_web_export(box_id):
    m1, d1, _ = build("franka_panda", "upload_bench", box_id, placement_override=Placement(size_mm=60))
    m2, d2, _ = build("franka_panda", "upload_bench", box_id, placement_override=Placement(size_mm=120))
    mo, _, _ = build("franka_panda", "upload_bench", box_id,
                     placement_override=Placement(size_mm=120, mass_g=321))
    b1, b2, bo = _body(m1, box_id), _body(m2, box_id), _body(mo, box_id)
    assert np.allclose(_visual_bbox(m2, d2, box_id), 2 * _visual_bbox(m1, d1, box_id), rtol=.001)
    assert m2.body_mass[b2] == pytest.approx(8 * m1.body_mass[b1])
    assert mo.body_mass[bo] == pytest.approx(.321)
    assert np.allclose(m2.body_inertia[b2], 32 * m1.body_inertia[b1], rtol=.001)
    print("scale_2x_inertia_ratio", m2.body_inertia[b2] / m1.body_inertia[b1])


def test_roll_90_rests_on_side(box_id):
    out = settle(box_id, "franka_panda", Placement(size_mm=60, roll_deg=90))
    print("roll90", out["status"], out["settle_report"])
    assert out["status"] == "settled"
    assert out["settled"]["pos"][2] - uploads.TABLE_TOP_Z == pytest.approx(.02, abs=.001)


def test_edge_topples_flat(box_id):
    out = settle(box_id, "franka_panda", Placement(size_mm=60, roll_deg=30))
    print("tilt30", out["status"], out["settle_report"])
    assert out["status"] == "settled"
    mat = np.empty(9)
    mujoco.mju_quat2Mat(mat, np.array(out["settled"]["quat"]))
    face_tilt = math.degrees(math.acos(min(1, max(abs(mat.reshape(3, 3)[2])))))
    assert face_tilt < 2


def test_fall_and_robot_overlap(box_id):
    client = TestClient(app_module.app)
    def drop(robot, placement):
        response = client.post(f"/api/objects/{box_id}/drop",
            json={"scene": "upload_bench", "robot": robot, "placement": placement.model_dump()})
        assert response.status_code == 200, response.text
        return response.json()
    fall = drop("franka_panda", Placement(size_mm=60, x_mm=550))
    overlap = drop("so101", Placement(size_mm=200, x_mm=-450, y_mm=0))
    print("past_edge", fall["status"], fall["settle_report"])
    print("robot_overlap", overlap["status"], overlap["settle_report"])
    assert fall["status"] == "fell_off_table"
    assert overlap["status"] == "robot_overlap"
    assert overlap["settle_report"]["sim_seconds"] == 0
    assert overlap["settle_report"]["contacting_geoms"]
    assert client.get(f"/api/objects/{box_id}/placement").json()["status"] == "default"


def test_api_saved_pose_agent_start_and_reset(box_id):
    client = TestClient(app_module.app)
    endpoint = f"/api/objects/{box_id}"
    default = client.get(endpoint + "/placement").json()
    assert default["status"] == "default" and default["settled"] is None
    before = client.get("/api/load", params={"scene": "upload_bench", "robot": "franka_panda", "object": box_id}).json()
    p = Placement(size_mm=50, yaw_deg=30)
    response = client.post(endpoint + "/drop", json={"scene": "upload_bench", "robot": "franka_panda",
                                                    "placement": p.model_dump()})
    assert response.status_code == 200, response.text
    out = response.json()
    assert out["status"] == "settled"
    saved = client.get(endpoint + "/placement").json()
    assert saved["placement"] == p.model_dump()
    after = client.get("/api/load", params={"scene": "upload_bench", "robot": "franka_panda", "object": box_id}).json()
    assert before["scene"]["poses"] != after["scene"]["poses"]
    model, data, _ = build("franka_panda", "upload_bench", box_id)
    bid = _body(model, box_id)
    assert np.allclose(data.xpos[bid], out["settled"]["pos"], atol=1e-6)
    env = AgentEnv(box_id, resolution=(64, 64), video_resolution=(64, 64))
    try:
        assert np.allclose(env.initial_object_pos, out["settled"]["pos"], atol=1e-6)
        assert np.allclose(env.initial_object_quat, out["settled"]["quat"], atol=1e-6)
    finally:
        env.close()
    start = data.xpos[bid].copy()
    for _ in range(round(1 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    assert np.linalg.norm(data.xpos[bid] - start) < .001
    assert client.delete(endpoint + "/placement").json()["status"] == "default"
    reset = client.get("/api/load", params={"scene": "upload_bench", "robot": "franka_panda", "object": box_id}).json()
    assert reset["scene"]["poses"] == before["scene"]["poses"]
    # Restore the changed object for the scripted lift test.
    response = client.post(endpoint + "/drop", json={"scene": "upload_bench", "robot": "franka_panda",
                                                    "placement": p.model_dump()})
    assert response.json()["status"] == "settled"


def test_scripted_lift_changed_box(box_id, tmp_path):
    code = '''
box = next(o for o in objects() if o["label"].startswith("uploaded_"))
points, colors = cloud(["cam_left", "cam_right"])
assert len(points) > 0
x, y, z = box["centroid"]
q = observe()["tcp"]["quat"]
execute([{"t":5.0,"pos":[x,y,z+.004],"quat":q,"allow_object_contact":True}])
gripper("close")
execute([{"t":3.0,"pos":[x,y,z+.154],"quat":q,"allow_object_contact":True}])
hold(1.2)
done(True,"object lifted")
'''
    result = run_episode(box_id, client=FakeClient([code]), dataset=tmp_path / "lift",
                         memory_dir=tmp_path / "memory", resolution=(160, 120), video_resolution=(64, 64))
    print("changed_lift", result["check"], result["sim_seconds"])
    assert result["check"].success
