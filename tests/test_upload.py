"""Phase 2 upload contract and real MuJoCo placement checks."""
from __future__ import annotations

import io
import json
import math
import struct
import time
import zlib

from fastapi.testclient import TestClient
import mujoco
import numpy as np
import trimesh

from llm_policy_maker import app as app_module
from llm_policy_maker import collision_proxy, uploads
from llm_policy_maker.robots import build
from llm_policy_maker.collision_proxy import DecompositionResult, add_generated_body, load_and_validate
from llm_policy_maker.scenes import base_spec
from llm_policy_maker.export import export


def _sample_glb() -> bytes:
    # GLB source is Y-up: a 50 mm wide base supports a 10 x 75 mm cylinder.
    base = trimesh.creation.box(extents=(0.05, 0.01, 0.05))
    base.apply_translation((0, -0.005, 0))
    stem = trimesh.creation.cylinder(radius=0.005, height=0.075, sections=16)
    stem.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2, (1, 0, 0)))
    stem.apply_translation((0, 0.0375, 0))
    scene = trimesh.Scene()
    scene.add_geometry(base)
    scene.add_geometry(stem)
    return scene.export(file_type="glb")


def test_upload_cache_load_and_settle(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "UPLOADS_DIR", tmp_path / "uploads")
    app_module._load.cache_clear()
    client = TestClient(app_module.app)
    payload = _sample_glb()

    def post(**fields):
        return client.post("/api/upload", files={"file": ("sample.glb", io.BytesIO(payload), "model/gltf-binary")},
                           data={"name": "sample", **fields})

    assert post(mass_g="100").status_code == 422
    assert post(longest_dimension_mm="85").status_code == 422
    assert post(longest_dimension_mm="0", mass_g="100").status_code == 422
    assert post(longest_dimension_mm="85", mass_g="nan").status_code == 422
    assert client.post("/api/upload", files={"file": ("sample.glb", payload)},
                       data={"name": "../escape", "longest_dimension_mm": "85",
                             "mass_g": "100"}).status_code == 422
    assert client.post("/api/upload", files={"file": ("sample.glb", payload)},
                       data={"longest_dimension_mm": "85", "mass_g": "100"}).status_code == 422
    assert client.post("/api/upload", files={"file": ("sample.glb", payload)},
                       data={"name": "../escape", "longest_dimension_mm": "85", "mass_g": "100"}).status_code == 422
    assert client.post("/api/upload", files={"file": ("bad.glb", b"not a glb")},
                       data={"name": "bad", "longest_dimension_mm": "85", "mass_g": "100"}).status_code == 422
    bad = client.post("/api/upload", files={"file": ("bad.glb", b"glTF" + b"0" * 20)},
                      data={"name": "bad", "longest_dimension_mm": "85", "mass_g": "100"})
    assert bad.status_code == 200
    assert not bad.json()["placeable"]
    assert bad.json()["qa"]["categories"]["load"]["status"] == "fail"
    fields = {"longest_dimension_mm": "85", "mass_g": "100"}
    t0 = time.perf_counter()
    first = post(**fields)
    first_s = time.perf_counter() - t0
    assert first.status_code == 200, first.text
    result = first.json()
    assert not result["cache_hit"]
    assert result["placeable"], result["qa"]
    assert result["piece_count"] > 0
    assert set(result["qa"]["categories"]) >= {"load", "decomposition", "geometry", "cavity", "physics", "interaction"}
    assert result["qa"]["categories"]["interaction"]["status"] == "unknown"
    object_id = result["object_id"]
    assert len(object_id) == 64
    assert math.isclose(next(item for item in client.get("/api/objects").json()
                             if item["id"] == object_id)["assumed_scale"], 1.0, rel_tol=0.2)

    t0 = time.perf_counter()
    def unexpected_decompose(*args, **kwargs):
        raise AssertionError("CoACD reran on identical upload")
    monkeypatch.setattr(collision_proxy, "decompose", unexpected_decompose)
    second = post(**fields)
    second_s = time.perf_counter() - t0
    assert second.status_code == 200
    assert second.json()["cache_hit"]
    assert second.json()["object_id"] == object_id
    assert second_s < first_s
    assert any(item["id"] == object_id for item in client.get("/api/objects").json())
    print(f"upload_first_s={first_s:.3f} upload_cache_s={second_s:.3f} pieces={result['piece_count']}")

    for robot in ("shadow_hand_x2", "unitree_g1", "so101", "franka_panda"):
        response = client.get("/api/load", params={"scene": "upload_bench", "robot": robot, "object": object_id})
        assert response.status_code == 200, (robot, response.text[:1000])
        exported = response.json()
        assert exported["object_id"] == object_id
        model, data, _ = build(robot, "upload_bench", object_id)
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"uploaded_{object_id[:12]}")
        assert bid >= 0
        # The visual geom is emitted in the exported scene at the body's id.
        assert any(g["body"] == bid and g["type"] == "mesh" for g in exported["scene"]["geoms"])
        before = data.xpos[bid].copy()
        initial_quat = data.xquat[bid].copy()
        for _ in range(round(2 / model.opt.timestep)):
            mujoco.mj_step(model, data)
        dz = abs(float(data.xpos[bid, 2] - before[2]))
        tilt = math.degrees(2 * math.acos(min(1.0, abs(float(np.dot(data.xquat[bid], initial_quat))))))
        print(f"robot={robot} z_drift_mm={dz * 1000:.3f} tilt_deg={tilt:.3f}")
        assert dz < 0.002
        assert tilt < 2

    for scene in ("empty", "chem_lab"):
        response = client.get("/api/load", params={"scene": scene, "robot": "so101"})
        assert response.status_code == 200, (scene, response.text[:1000])

    assert client.get("/api/load", params={"scene": "upload_bench", "robot": "so101", "object": "../x"}).status_code == 404
    app_module._load.cache_clear()


def test_unreadable_glb_returns_qa_without_placement(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "UPLOADS_DIR", tmp_path / "uploads")
    client = TestClient(app_module.app)
    response = client.post("/api/upload",
                           files={"file": ("broken.glb", b"glTF" + b"\0" * 20, "model/gltf-binary")},
                           data={"name": "broken", "longest_dimension_mm": "75", "mass_g": "8"})
    assert response.status_code == 200
    result = response.json()
    assert not result["placeable"]
    assert result["qa"]["status"] == "fail"
    assert result["qa"]["categories"]["load"]["status"] == "fail"
    assert client.get("/api/load", params={"scene": "upload_bench", "robot": "so101",
                                           "object": result["object_id"]}).status_code == 422


def test_upload_size_limit(monkeypatch):
    monkeypatch.setattr(app_module, "MAX_UPLOAD_BYTES", 16)
    client = TestClient(app_module.app)
    response = client.post("/api/upload", files={"file": ("large.glb", b"glTF" + b"0" * 20)},
                           data={"name": "large", "longest_dimension_mm": "75", "mass_g": "8"})
    assert response.status_code == 413


def test_textured_glb_obj_round_trip_loses_texture(tmp_path):
    """Document the current visual limitation with a real embedded PNG GLB."""
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff))

    source = trimesh.Scene(trimesh.creation.box(extents=(.02, .04, .02))).export(file_type="glb")
    json_length = struct.unpack_from("<I", source, 12)[0]
    gltf = json.loads(source[20:20 + json_length])
    binary_offset = 20 + json_length
    binary_length = struct.unpack_from("<I", source, binary_offset)[0]
    binary = bytearray(source[binary_offset + 8:binary_offset + 8 + binary_length])
    pixel = b"\x00\xff\x00\x00\xff"  # filter byte + one red RGBA pixel
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(pixel)) + chunk(b"IEND", b""))
    offset = len(binary)
    binary.extend(png)
    binary.extend(b"\0" * (-len(binary) % 4))
    gltf["buffers"][0]["byteLength"] = len(binary)
    gltf["bufferViews"].append({"buffer": 0, "byteOffset": offset, "byteLength": len(png)})
    gltf["images"] = [{"bufferView": len(gltf["bufferViews"]) - 1, "mimeType": "image/png"}]
    gltf["textures"] = [{"source": 0}]
    gltf["materials"] = [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}]
    gltf["meshes"][0]["primitives"][0]["material"] = 0
    encoded = json.dumps(gltf, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 4)
    glb = (struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(encoded) + 8 + len(binary))
           + struct.pack("<I4s", len(encoded), b"JSON") + encoded
           + struct.pack("<I4s", len(binary), b"BIN\0") + binary)
    path = tmp_path / "textured.glb"
    path.write_bytes(glb)
    loaded = load_and_validate(path, 1.0)
    assert loaded.mesh.visual.kind == "texture"
    hull = trimesh.Trimesh(vertices=loaded.mesh.vertices, faces=loaded.mesh.faces, process=False)
    spec = base_spec()
    add_generated_body(spec, "textured_object", loaded,
                       DecompositionResult(True, [hull], 1, float(hull.volume)), .01, tmp_path / "body")
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    output = export(model, data)
    assert model.ntex == 0 and not output["tmeshes"]


def test_glb_material_is_lost_in_obj_visual_round_trip(tmp_path):
    mesh = trimesh.creation.box(extents=(0.02, 0.02, 0.02))
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=np.zeros((len(mesh.vertices), 2)),
        material=trimesh.visual.material.PBRMaterial(baseColorFactor=[255, 0, 0, 255]))
    glb = tmp_path / "colored.glb"
    glb.write_bytes(trimesh.Scene(mesh).export(file_type="glb"))
    loaded = load_and_validate(glb, 1.0)
    assert getattr(loaded.mesh.visual, "material", None) is not None
    hull = loaded.mesh.copy()  # The source is already a convex box; SciPy is optional.
    decomposition = DecompositionResult(True, [hull], 1, float(hull.volume))
    spec = base_spec()
    add_generated_body(spec, "colored", loaded, decomposition, 0.01, tmp_path / "body")
    model = spec.compile()
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "colored_visual_geom")
    assert model.geom_matid[gid] == -1
