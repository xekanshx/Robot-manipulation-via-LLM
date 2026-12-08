"""Offline Phase 3b integration tests with a programmatic GLB and FakeClient."""
from __future__ import annotations

import json
import math
import time

import imageio.v2 as imageio
import numpy as np
import pyarrow.parquet as pq
import pytest
import trimesh

from llm_policy_maker import uploads
from llm_policy_maker.agent.interpreter import Interpreter
from llm_policy_maker.agent.llm_loop import FakeClient, bedrock_client, request_kwargs
from llm_policy_maker.agent.drive import start_session, step_session, status_session, finish_session
from llm_policy_maker.agent.recorder import filter_successful
from llm_policy_maker.agent.run import run_episode
from llm_policy_maker.agent.sdk import AgentSDK, MotionRefused
from llm_policy_maker.agent.sim_env import AgentEnv


@pytest.fixture(scope="module")
def box_id(tmp_path_factory):
    original = uploads.UPLOADS_DIR
    uploads.UPLOADS_DIR = tmp_path_factory.mktemp("agent_uploads")
    try:
        mesh = trimesh.creation.box(extents=(.04, .06, .04))
        mesh.apply_translation((0, .03, 0))
        meta = uploads.save_upload(trimesh.Scene(mesh).export(file_type="glb"), "agent_box", 60, 100)
        assert meta["placeable"]
        yield meta["id"]
    finally:
        uploads.UPLOADS_DIR = original


def test_perception_and_interpreter(box_id, tmp_path):
    env = AgentEnv(box_id, resolution=(320, 240), video_resolution=(64, 64))
    try:
        sdk = AgentSDK(env, tmp_path/"memory")
        candidates = [o for o in sdk.objects() if o["label"].startswith("uploaded_")]
        assert candidates
        # The upload body's origin is on the mesh bottom; compare geometric center.
        actual = env.data.xpos[env.object_body] + [0, 0, .03]
        assert np.linalg.norm(np.array(candidates[0]["centroid"])-actual) < .01
        interpreter = Interpreter(sdk)
        assert interpreter.run("x=41; raise ValueError('sample')")["error"].find("sample") >= 0
        assert "42" in interpreter.run("print(x+1)")["stdout"]
        assert len(interpreter.run("observe(); show(rgb('cam_left'), 'view')")["images"]) == 4
        assert interpreter.run("observe()")["images"][0]["source"]["type"] == "base64"
        sdk.remember("approach from above")
        sdk.save_skill("double", "def double(x):\n    return 2*x\n", "test helper")
        restarted = Interpreter(AgentSDK(env, tmp_path/"memory"))
        assert restarted.run("print(double(21))")["stdout"].strip() == "42"
        assert "approach from above" in (tmp_path/"memory/notes.md").read_text()
    finally:
        env.close()


def test_default_observe_benchmark(box_id, tmp_path):
    env = AgentEnv(box_id)
    try:
        sdk = AgentSDK(env, tmp_path/"memory")
        start = time.perf_counter()
        sdk.observe()
        elapsed = time.perf_counter()-start
        print(f"DEFAULT OBSERVE wall_s={elapsed:.3f} render_s={env.render_seconds:.3f} images={len(sdk.images)}")
        assert len(sdk.images) == 3
    finally:
        env.close()


def test_refusals(box_id, tmp_path):
    env = AgentEnv(box_id, resolution=(64, 64), video_resolution=(64, 64))
    try:
        sdk = AgentSDK(env, tmp_path/"memory")
        initial = env.data.qpos.copy()
        with pytest.raises(MotionRefused, match="unreachable"):
            sdk.move_to([9, 9, 9])
        assert np.array_equal(initial, env.data.qpos)
        with pytest.raises(MotionRefused, match="collision predicted with table"):
            sdk.execute([{"t": 5.0, "pos": [-.17, .12, .75]}])
        assert np.array_equal(initial, env.data.qpos)
    finally:
        env.close()


def test_scripted_episode_and_recorder(box_id, tmp_path):
    dataset = tmp_path/"dataset"
    code = "print(objects()); print(observe()); done(False, 'offline smoke')"
    a = run_episode(box_id, client=FakeClient([code]), dataset=dataset,
                    resolution=(64, 64), video_resolution=(64, 64), memory_dir=tmp_path/"memory")
    b = run_episode(box_id, client=FakeClient([code]), dataset=dataset,
                    resolution=(64, 64), video_resolution=(64, 64), memory_dir=tmp_path/"memory")
    info = json.loads((dataset/"meta/info.json").read_text())
    assert info["total_episodes"] == 2
    for i in range(2):
        table = pq.read_table(dataset/f"data/chunk-000/episode_{i:06d}.parquet")
        assert set(table.column_names) == set(info["features"])-{f"observation.images.{cam}" for cam in ("cam_left","cam_right","cam_wrist")}
        video = dataset/f"videos/chunk-000/observation.images.cam_left/episode_{i:06d}.mp4"
        with imageio.get_reader(video) as reader:
            assert reader.count_frames() == len(table)
    assert filter_successful(dataset, tmp_path/"successful") == 0


def test_fake_lift(box_id, tmp_path):
    code = '''
box = next(o for o in objects() if o["label"].startswith("uploaded_"))
points, colors = cloud(["cam_left", "cam_right"])
assert len(points) > 0
x, y, z = box["centroid"]
q = observe()["tcp"]["quat"]
execute([{"t":5.0,"pos":[x,y,z+.067],"quat":q,"allow_object_contact":True}])
gripper("close")
execute([{"t":3.0,"pos":[x,y,z+.217],"quat":q,"allow_object_contact":True}])
hold(1.2)
done(True,"object lifted")
'''
    result = run_episode(box_id, client=FakeClient([code]), dataset=tmp_path/"lift",
                         memory_dir=tmp_path/"memory")
    print("FAKE LIFT", result["check"], result["loop"].transcript[0]["results"], result["sim_seconds"],result["wall_seconds"])
    print("LIFT METRICS", {"ticks": result["ticks"], "sim_s": result["sim_seconds"],
          "wall_s": result["wall_seconds"], "render_s": result["render_seconds"],
          "bytes": sum(p.stat().st_size for p in (tmp_path/"lift").rglob("*") if p.is_file())})
    assert result["check"].success
    assert result["check"].metrics["rise_m"] >= .08
    assert filter_successful(tmp_path/"lift", tmp_path/"lift_success") == 1
    table = pq.read_table(tmp_path/"lift_success/data/chunk-000/episode_000000.parquet")
    assert len(table) == result["ticks"]


def test_fake_place(box_id, tmp_path):
    code = '''
box = next(o for o in objects() if o["label"].startswith("uploaded_"))
points, colors = cloud(["cam_left", "cam_right"])
assert len(points) > 0
x, y, z = box["centroid"]
q = observe()["tcp"]["quat"]
execute([{"t":5.0,"pos":[x,y,z+.067],"quat":q,"allow_object_contact":True}])
gripper("close")
execute([{"t":3.0,"pos":[x,y,z+.217],"quat":q,"allow_object_contact":True}])
execute([{"t":2.5,"pos":[-.28,0,z+.217],"quat":q,"allow_object_contact":True}])
execute([{"t":2.5,"pos":[-.28,0,z+.067],"quat":q,"allow_object_contact":True}])
gripper("open")
hold(.7)
done(True,"object placed")
'''
    result = run_episode(box_id, task_id="place_at", client=FakeClient([code]), dataset=tmp_path/"place",
                         resolution=(160, 120), video_resolution=(64, 64), memory_dir=tmp_path/"memory")
    print("FAKE PLACE", result["check"], result["loop"].transcript[0]["results"], result["sim_seconds"],result["wall_seconds"])
    assert result["check"].success


def test_bedrock_request_is_offline_and_has_no_server_fallback():
    client = bedrock_client("offline-fake", "eu-west-1", skip_auth=True)
    try:
        assert client.aws_profile == "offline-fake"
        assert client.aws_region == "eu-west-1"
        kwargs = request_kwargs("anthropic.claude-opus-5-5", "prompt", [], "high")
        assert "fallbacks" not in kwargs and "betas" not in kwargs
        assert kwargs["thinking"] == {"type": "adaptive"}
        assert kwargs["tools"][0]["strict"] and kwargs["tools"][0]["eager_input_streaming"]
    finally:
        client.close()


def test_driver_replay_error_memory_and_lift(box_id, tmp_path):
    session, dataset, memory = tmp_path/"session", tmp_path/"dataset", tmp_path/"memory"
    start = start_session(box_id, session, memory_dir=memory)
    assert len(start["images"]) == 3
    assert all(__import__("pathlib").Path(p).exists() for p in start["images"])
    first = step_session(session, '''
box = next(o for o in objects() if o["label"].startswith("uploaded_"))
points, colors = cloud(["cam_left", "cam_right"])
assert len(points) > 0
x, y, z = box["centroid"]
q = observe()["tcp"]["quat"]
''')
    assert len(first["images"]) == 3
    failed = step_session(session, "remember('once only'); save_skill('identity', 'def identity(x):\\n    return x', 'saved once'); raise ValueError('intentional step error')")
    assert "intentional step error" in failed["error"]
    third = step_session(session, '''
execute([{"t":5.0,"pos":[x,y,z+.067],"quat":q,"allow_object_contact":True}])
gripper("close")
''')
    assert third["error"] is None
    fourth = step_session(session, '''
execute([{"t":3.0,"pos":[x,y,z+.217],"quat":q,"allow_object_contact":True}])
hold(1.2)
done(True,"object lifted")
''')
    assert fourth["error"] is None
    print("DRIVER STEP WALL_S", [round(item["wall_seconds"], 3) for item in (first, failed, third, fourth)])
    status = status_session(session)
    assert status["step_count"] == 4 and status["done"]["success"]
    assert "metrics" not in status and "object_pos" not in status
    result = finish_session(session, dataset=dataset, policy_label="offline-test")
    assert result["success"]
    assert (memory/"notes.md").read_text().splitlines() == ["once only"]
    assert (memory/"library.py").read_text().count("def identity") == 1
    assert (dataset/"meta/info.json").exists()
    episode = json.loads((dataset/"meta/episodes.jsonl").read_text().splitlines()[0])
    assert episode["policy"] == "driver" and episode["model"] is None and episode["cost"] == 0
    tampered = json.loads((session/"session.json").read_text())
    tampered["steps"][1]["state_hash"] = "0" * 64
    (session/"session.json").write_text(json.dumps(tampered))
    with pytest.raises(RuntimeError, match="step 2"):
        status_session(session)
