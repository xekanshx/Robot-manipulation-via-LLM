"""A Drop in a chat saves the last run's table and can restore the original."""
from __future__ import annotations

import json
import math

from fastapi.testclient import TestClient

from llm_policy_maker import app as app_module
from llm_policy_maker import bench, inference, uploads
from tests.test_inference import _box_glb


def _finished_command(instances):
    cmd = inference.create_command("move", "franka_panda", "upload_bench")
    return inference._update(cmd["id"], lambda c: c.update(status="done", final_bench=instances))


def test_chained_drop_snapshot_restore_and_stale_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(inference, "ROOT", tmp_path / "inference")
    obj = uploads.save_upload(_box_glb(), "cube", 60, 100)
    a = bench.add_instance(obj["id"])
    b = bench.add_instance(obj["id"])
    client = TestClient(app_module.app)
    assert client.post("/api/bench/restore").status_code == 404
    original = (uploads.UPLOADS_DIR / "bench.json").read_bytes()

    moved = {"pos": [-0.3, 0.2, 0.75], "quat": [1.0, 0.0, 0.0, 0.0]}
    final = bench.read_bench()
    final[0]["settled"] = moved
    first = _finished_command(final)
    dropped = client.post(f"/api/bench/instances/{b['iid']}/drop", json={
        "robot": "franka_panda", "placement": b["placement"], "continue_from": first["id"]})
    assert dropped.status_code == 200, dropped.text[:500]
    assert dropped.json()["status"] == "settled", dropped.json()["settle_report"]
    saved = {i["iid"]: i for i in bench.read_bench()}
    assert math.dist(saved[a["iid"]]["settled"]["pos"][:2], moved["pos"][:2]) < .005
    snapshot = uploads.UPLOADS_DIR / "bench_snapshot.json"
    assert snapshot.read_bytes() == original
    assert client.get("/api/bench").json()["has_snapshot"] is True

    second = _finished_command(bench.read_bench())
    again = client.post(f"/api/bench/instances/{b['iid']}/drop", json={
        "robot": "franka_panda", "placement": b["placement"], "continue_from": second["id"]})
    assert again.status_code == 200 and again.json()["status"] == "settled"
    assert snapshot.read_bytes() == original

    settle = app_module.settle_bench
    bases = []
    def capture_base(robot, iid, placement, instances=None):
        bases.append(instances)
        return settle(robot, iid, placement, instances)
    monkeypatch.setattr(app_module, "settle_bench", capture_base)
    stale = client.post(f"/api/bench/instances/{b['iid']}/drop", json={
        "robot": "franka_panda", "placement": b["placement"], "continue_from": first["id"]})
    assert stale.status_code == 200, stale.text[:500]
    assert "edited" in stale.json()["chain_note"]
    assert bases == [None]  # the ordinary saved-table settle path
    assert snapshot.read_bytes() == original

    restored = client.post("/api/bench/restore")
    assert restored.status_code == 200
    assert restored.json()["instances"] == json.loads(original)["instances"]
    assert (uploads.UPLOADS_DIR / "bench.json").read_bytes() == original
    assert not snapshot.exists()
    assert client.get("/api/bench").json()["has_snapshot"] is False
    assert client.post("/api/bench/restore").status_code == 404


def test_plain_drop_does_not_make_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "UPLOADS_DIR", tmp_path / "uploads")
    obj = uploads.save_upload(_box_glb(), "cube", 60, 100)
    inst = bench.add_instance(obj["id"])
    client = TestClient(app_module.app)
    dropped = client.post(f"/api/bench/instances/{inst['iid']}/drop", json={
        "robot": "franka_panda", "placement": inst["placement"]})
    assert dropped.status_code == 200, dropped.text[:500]
    assert dropped.json()["status"] == "settled"
    assert bench.read_bench()[0]["settled"] == dropped.json()["poses"][inst["iid"]]
    assert not bench.has_snapshot()
