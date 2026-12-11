"""Mesh repair before CoACD (2026-12-11) and deleting uploaded objects."""
from __future__ import annotations

import io
import os
import stat

from fastapi.testclient import TestClient
import numpy as np
import trimesh

from llm_policy_maker import app as app_module
from llm_policy_maker import collision_proxy, uploads
from llm_policy_maker.collision_proxy import DecompositionResult, prepare_for_decomposition


# ---------------------------------------------------------------- mesh repair

def test_overlapping_shells_are_unioned_and_skip_coacd_remesh():
    a = trimesh.creation.box(extents=(0.04, 0.04, 0.04))
    b = trimesh.creation.box(extents=(0.04, 0.04, 0.04))
    b.apply_translation((0.02, 0, 0))  # half overlap: union is 0.06 x 0.04 x 0.04
    both = trimesh.util.concatenate([a, b])
    prepared, mode = prepare_for_decomposition(both)
    assert mode == "off"
    assert prepared.is_watertight
    assert np.isclose(prepared.volume, 0.06 * 0.04 * 0.04, rtol=1e-3)


def test_open_mesh_keeps_coacd_remesh():
    box = trimesh.creation.box(extents=(0.04, 0.04, 0.04))
    open_box = trimesh.Trimesh(box.vertices, box.faces[:-1], process=False)
    prepared, mode = prepare_for_decomposition(open_box)
    assert mode == "auto"
    assert prepared is open_box


def test_dense_mesh_is_decimated_before_decomposition():
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=0.03)  # 5120 faces
    prepared, mode = prepare_for_decomposition(sphere, max_faces=500)
    assert mode == "off"
    assert prepared.is_watertight
    assert len(prepared.faces) <= 520
    assert np.isclose(prepared.volume, sphere.volume, rtol=0.05)


def test_decompose_passes_mode_to_coacd(monkeypatch):
    seen = {}

    class Done:
        def result(self, timeout):
            return [(np.asarray(seen["v"]), np.asarray(seen["f"]))]

    class FakePool:
        def __init__(self, max_workers):
            self._processes = {}

        def submit(self, fn, vertices, faces, kwargs):
            seen.update(v=vertices, f=faces, kwargs=kwargs)
            return Done()

        def shutdown(self, **_):
            pass

    monkeypatch.setattr(collision_proxy, "ProcessPoolExecutor", FakePool)
    result = collision_proxy.decompose(trimesh.creation.box(extents=(0.04, 0.04, 0.04)))
    assert isinstance(result, DecompositionResult) and result.ok
    assert seen["kwargs"]["preprocess_mode"] == "off"
    assert "preprocess_resolution" not in seen["kwargs"]
    assert seen["kwargs"]["mcts_iterations"] == 40


# ---------------------------------------------------------------- delete

def _box_glb() -> bytes:
    scene = trimesh.Scene()
    scene.add_geometry(trimesh.creation.box(extents=(0.04, 0.06, 0.04)))
    return scene.export(file_type="glb")


def test_delete_object_removes_files_and_table_copies(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "UPLOADS_DIR", tmp_path / "uploads")
    app_module._load.cache_clear()
    client = TestClient(app_module.app)
    up = client.post("/api/upload", files={"file": ("box.glb", io.BytesIO(_box_glb()), "model/gltf-binary")},
                     data={"name": "box", "longest_dimension_mm": "60", "mass_g": "50"})
    assert up.status_code == 200, up.text
    oid = up.json()["object_id"]
    assert client.post("/api/bench/instances", json={"object_id": oid}).status_code == 200
    assert client.post("/api/bench/instances", json={"object_id": oid}).status_code == 200
    assert len(client.get("/api/bench").json()["instances"]) == 2
    # A read-only file must not block deletion on Windows.
    glb = uploads.object_dir(oid) / "object.glb"
    os.chmod(glb, stat.S_IREAD)

    res = client.delete(f"/api/objects/{oid}")
    assert res.status_code == 200, res.text
    assert res.json() == {"deleted": oid, "instances": []}
    assert not uploads.object_dir(oid).exists()
    assert client.get("/api/bench").json()["instances"] == []
    assert all(obj["id"] != oid for obj in client.get("/api/objects").json())

    assert client.delete(f"/api/objects/{oid}").status_code == 404
    assert client.delete("/api/objects/not-a-hash").status_code == 422
    sentinel = tmp_path / "keep"
    sentinel.mkdir()
    assert client.delete("/api/objects/..%2Fkeep").status_code != 200
    assert sentinel.is_dir()
