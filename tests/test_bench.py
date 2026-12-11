"""Multi-object upload bench: copies, joint settle, removal, persistence."""
from __future__ import annotations

import io
import math

from fastapi.testclient import TestClient

from llm_policy_maker import app as app_module
from llm_policy_maker import bench, uploads
from tests.test_upload import _sample_glb


def test_bench_copies_settle_together_and_remove(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "UPLOADS_DIR", tmp_path / "uploads")
    app_module._load_bench.cache_clear()
    client = TestClient(app_module.app)
    uploaded = client.post("/api/upload",
                           files={"file": ("sample.glb", io.BytesIO(_sample_glb()), "model/gltf-binary")},
                           data={"name": "sample", "longest_dimension_mm": "85", "mass_g": "100"})
    assert uploaded.status_code == 200, uploaded.text
    object_id = uploaded.json()["object_id"]

    assert client.get("/api/bench").json() == {"instances": [], "has_snapshot": False}
    assert client.post("/api/bench/instances", json={"object_id": "0" * 64}).status_code == 404
    a = client.post("/api/bench/instances", json={"object_id": object_id}).json()
    b = client.post("/api/bench/instances", json={"object_id": object_id}).json()
    assert a["iid"] != b["iid"]
    # A second copy is placed clear of the first, not on top of it.
    gap = math.hypot(a["placement"]["x_mm"] - b["placement"]["x_mm"],
                     a["placement"]["y_mm"] - b["placement"]["y_mm"])
    assert gap >= 85

    loaded = client.get("/api/load", params={"scene": "upload_bench", "robot": "franka_panda",
                                             "bench_layout": "true"})
    assert loaded.status_code == 200, loaded.text[:500]
    entries = loaded.json()["bench"]
    assert [e["iid"] for e in entries] == [a["iid"], b["iid"]]
    assert len({e["body"] for e in entries}) == 2
    assert client.get("/api/load", params={"scene": "empty", "robot": "franka_panda",
                                           "bench_layout": "true"}).status_code == 422

    placement = {**a["placement"], "size_mm": 60}
    dropped = client.post(f"/api/bench/instances/{a['iid']}/drop",
                          json={"robot": "franka_panda", "placement": placement})
    assert dropped.status_code == 200, dropped.text[:500]
    out = dropped.json()
    assert out["status"] == "settled", out["settle_report"]
    assert set(out["poses"]) == {a["iid"], b["iid"]}  # both were simulated
    saved = {i["iid"]: i for i in bench.read_bench()}
    assert saved[a["iid"]]["placement"]["size_mm"] == 60
    assert all(saved[k]["settled"] is not None for k in saved)
    assert not bench.has_snapshot()

    # Reload reflects the new layout (cache keyed by layout contents).
    reloaded = client.get("/api/load", params={"scene": "upload_bench", "robot": "franka_panda",
                                               "bench_layout": "true"}).json()
    assert reloaded["bench"][0]["settled"] == saved[a["iid"]]["settled"]

    reset = client.post(f"/api/bench/instances/{a['iid']}/reset").json()
    assert reset["settled"] is None and reset["placement"]["size_mm"] == 85

    assert client.delete(f"/api/bench/instances/{a['iid']}").status_code == 200
    assert client.delete(f"/api/bench/instances/{a['iid']}").status_code == 404
    assert client.delete("/api/bench/instances/NOT-AN-ID").status_code == 404
    left = client.get("/api/load", params={"scene": "upload_bench", "robot": "franka_panda",
                                           "bench_layout": "true"}).json()["bench"]
    assert [e["iid"] for e in left] == [b["iid"]]
    app_module._load_bench.cache_clear()
