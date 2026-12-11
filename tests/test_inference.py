"""Unique object names, numbered table copies, and the inference command queue."""
from __future__ import annotations

import json

from fastapi.testclient import TestClient
import trimesh

from llm_policy_maker import app as app_module
from llm_policy_maker import bench, inference, uploads
from llm_policy_maker.agent.drive import step_session


def _box_glb(extents=(.04, .06, .04)) -> bytes:
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation((0, extents[1] / 2, 0))
    return trimesh.Scene(mesh).export(file_type="glb")


def test_names_unique_and_copies_numbered(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "UPLOADS_DIR", tmp_path / "uploads")
    a = uploads.save_upload(_box_glb(), "Box", 60, 100)
    b = uploads.save_upload(_box_glb((.05, .05, .05)), "box", 50, 100)
    c = uploads.save_upload(_box_glb((.03, .05, .03)), "Box", 50, 100)
    assert (a["name"], b["name"], c["name"]) == ("Box", "box 2", "Box 3")
    # Re-uploading the same object is a cache hit and keeps its name.
    assert uploads.save_upload(_box_glb(), "Box", 60, 100)["name"] == "Box"

    # Older duplicates (made before names were enforced) get renumbered, oldest first.
    path = uploads.object_dir(c["id"]) / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["name"] = "box 2"
    path.write_text(json.dumps(meta), encoding="utf-8")
    assert uploads.dedupe_names() == [(c["id"], "box 2", "box 2 2")]
    assert uploads.dedupe_names() == []

    one = bench.add_instance(a["id"])
    two = bench.add_instance(a["id"])
    solo = bench.add_instance(b["id"])
    names = bench.display_names(bench.read_bench())
    assert names == {one["iid"]: "Box #1", two["iid"]: "Box #2", solo["iid"]: "box 2"}


def test_inference_queue_runs_on_the_bench(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(inference, "ROOT", tmp_path / "inference")
    box = uploads.save_upload(_box_glb(), "cube", 60, 100)
    first = bench.add_instance(box["id"])
    second = bench.add_instance(box["id"])
    client = TestClient(app_module.app)

    # No Claude Code session watching: refused, nothing queued.
    body = {"text": "pick up cube #2", "robot": "franka_panda", "scene": "upload_bench"}
    refused = client.post("/api/inference/commands", json=body)
    assert refused.status_code == 409 and refused.json()["detail"] == "Claude Code not connected."
    assert inference.wait(timeout_s=0) is None  # also starts the watcher heartbeat
    bad = client.post("/api/inference/commands",
                      json={"text": "pick up the cube", "robot": "franka_panda", "scene": "chem_lab"})
    assert bad.status_code == 422
    learn = client.post("/api/inference/commands", json={**body, "mode": "learn"})
    assert learn.status_code == 200, learn.text
    assert inference.wait(timeout_s=0)["id"] == learn.json()["id"]  # learn panel, same rule
    sent = client.post("/api/inference/commands", json=body)
    assert sent.status_code == 200, sent.text
    cid = sent.json()["id"]
    assert sent.json()["watcher"] is True
    assert client.get(f"/api/inference/commands/{cid}").json()["status"] == "queued"

    claimed = inference.wait(timeout_s=0)
    assert claimed["id"] == cid and claimed["status"] == "running"
    assert inference.watcher_alive()
    assert inference.wait(timeout_s=0) is None  # nothing else queued

    started = inference.start(cid, "lift", second["iid"])
    assert "pick up cube #2" in started["system_prompt"]
    out = step_session(inference.session_dir(cid),
                       "print(sorted(o['name'] for o in objects() if o.get('movable'))); hold(0.5)")
    assert out["error"] is None, out["error"]
    assert "['cube #1', 'cube #2']" in out["stdout"]
    inference.say(cid, "Looking at the table.")

    done = inference.finish(cid, False, "Did not grasp it.")
    assert done["status"] == "failed"
    assert done["result"]["checker"]["success"] is False
    polled = client.get(f"/api/inference/commands/{cid}").json()
    assert [m["text"] for m in polled["messages"]][-2:] == ["Looking at the table.", "Did not grasp it."]
    assert [o["iid"] for o in polled["objects"]] == [first["iid"], second["iid"]]

    frames = client.get(f"/api/inference/commands/{cid}/frames").json()
    assert len(frames["frames"]) == 10  # 0.5 s at 20 Hz
    # Frames index bodies the same way the browser's bench load does.
    loaded = client.get("/api/load", params={"scene": "upload_bench", "robot": "franka_panda",
                                             "bench_layout": "true"}).json()
    assert len(frames["bodies"]) == len(loaded["scene"]["poses"])
    body = {e["iid"]: e["body"] for e in loaded["bench"]}[second["iid"]]
    assert frames["bodies"][body] == bench.body_name(second["iid"])


def test_next_command_continues_from_where_the_last_left_the_table(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(inference, "ROOT", tmp_path / "inference")
    box = uploads.save_upload(_box_glb(), "cube", 60, 100)
    first = bench.add_instance(box["id"])
    second = bench.add_instance(box["id"])

    one = inference.create_command("look", "franka_panda", "upload_bench")
    inference.wait(timeout_s=0)
    inference.start(one["id"], "free")
    step_session(inference.session_dir(one["id"]), "hold(0.3)")
    done = inference.finish(one["id"], True, "ok")
    final = {i["iid"]: i["settled"] for i in done["final_bench"]}
    assert set(final) == {first["iid"], second["iid"]}
    assert all(len(p["pos"]) == 3 and len(p["quat"]) == 4 for p in final.values())
    assert abs(final[first["iid"]]["pos"][2] - 0.75) < 0.01  # base resting on the table top

    # Pretend the run carried cube #1 somewhere else.
    moved = {"pos": [-0.3, 0.2, 0.78], "quat": [1.0, 0.0, 0.0, 0.0]}
    inference._update(one["id"], lambda c: c["final_bench"][0].update(settled=moved))

    two = inference.create_command("again", "franka_panda", "upload_bench", continue_from=one["id"])
    assert two["continued_from"] == one["id"] and two["messages"] == []
    assert {i["iid"]: i["settled"] for i in two["bench"]}[first["iid"]] == moved
    # The saved layout itself is untouched.
    assert {i["iid"]: i["settled"] for i in bench.read_bench()}[first["iid"]] != moved

    # A command that never ran (still queued) can't be continued from.
    three = inference.create_command("x", "franka_panda", "upload_bench", continue_from=two["id"])
    assert three["continued_from"] is None and "not finished" in three["messages"][0]["text"]

    # Editing the table breaks the chain: start from the saved layout.
    bench.add_instance(box["id"])
    four = inference.create_command("y", "franka_panda", "upload_bench", continue_from=one["id"])
    assert four["continued_from"] is None and "edited" in four["messages"][0]["text"]
    assert len(four["bench"]) == 3
