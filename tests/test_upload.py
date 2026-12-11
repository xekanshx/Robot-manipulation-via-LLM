"""Phase 2 upload contract and real MuJoCo placement checks."""
from __future__ import annotations

import io
import math
import time

from fastapi.testclient import TestClient
import mujoco
import numpy as np
import trimesh
from PIL import Image

from llm_policy_maker import app as app_module
from llm_policy_maker import collision_proxy, uploads
from llm_policy_maker.robots import build
from llm_policy_maker.collision_proxy import DecompositionResult, LoadedMesh, add_generated_body, load_and_validate
from llm_policy_maker.scenes import base_spec
from llm_policy_maker.export import export, texture_files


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


def _visual_spec(tmp_path, meshes):
    spec = base_spec()
    for name, mesh in meshes:
        glb = tmp_path / f"{name}.glb"
        glb.write_bytes(trimesh.Scene(mesh).export(file_type="glb"))
        loaded = load_and_validate(glb, 1.0)
        hull = trimesh.Trimesh(vertices=loaded.mesh.vertices, faces=loaded.mesh.faces, process=False)
        add_generated_body(spec, name, loaded,
                           DecompositionResult(True, [hull], 1, float(hull.volume)),
                           .01, tmp_path / "body")
    return spec, spec.compile()


def _textured_box():
    mesh = trimesh.creation.box(extents=(.02, .02, .02))
    pixels = np.array([[[255, 0, 0], [0, 255, 0]],
                       [[0, 0, 255], [255, 255, 0]]], dtype=np.uint8)
    uv = mesh.vertices[:, :2] / .02 + .5
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=uv, material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.fromarray(pixels, "RGB"),
            baseColorFactor=[255, 255, 255, 128]))
    return mesh


def test_textured_glb_keeps_texture_in_mujoco_and_export(tmp_path):
    spec, model = _visual_spec(tmp_path, [("textured", _textured_box())])
    gid = model.geom("textured_visual_geom").id
    mat = int(model.geom_matid[gid])
    assert mat >= 0
    rgb = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
    tex = int(model.mat_texid[mat, rgb])
    assert tex >= 0
    assert model.mesh_texcoordadr[model.geom_dataid[gid]] >= 0
    assert "\nvt " in (tmp_path / "body" / "textured.obj").read_text()
    files = texture_files(spec)
    texname = model.texture(tex).name
    assert files[texname].is_file() and files[texname].suffix == ".png"
    output = export(model, mujoco.MjData(model))
    assert any(item.get("tex") == texname and "tmesh" in item
               and np.isclose(item["rgba"][3], 128 / 255, atol=.001)
               for item in output["geoms"])


def test_base_color_factor_and_vertex_colors(tmp_path):
    red = trimesh.creation.box(extents=(.02, .02, .02))
    red.visual = trimesh.visual.TextureVisuals(
        uv=np.zeros((len(red.vertices), 2)),
        material=trimesh.visual.material.PBRMaterial(baseColorFactor=[255, 0, 0, 255]))
    colored = trimesh.creation.box(extents=(.02, .02, .02))
    colors = np.tile([255, 0, 0, 255], (len(colored.vertices), 1))
    colors[len(colors) // 2:] = [0, 0, 255, 255]
    colored.visual.vertex_colors = colors
    plain = trimesh.creation.box(extents=(.02, .02, .02))
    _, model = _visual_spec(tmp_path, [("red", red), ("colored", colored), ("plain", plain)])
    assert np.allclose(model.geom_rgba[model.geom("red_visual_geom").id], [1, 0, 0, 1])
    assert model.geom_matid[model.geom("colored_visual_geom").id] >= 0
    assert model.geom_matid[model.geom("plain_visual_geom").id] == -1


def test_two_textured_instances_compile(tmp_path):
    spec, model = _visual_spec(tmp_path, [("first", _textured_box()),
                                        ("second", _textured_box())])
    assert model.geom_matid[model.geom("first_visual_geom").id] >= 0
    assert model.geom_matid[model.geom("second_visual_geom").id] >= 0
    assert len(texture_files(spec)) == 2


def test_face_colors_compile_without_scipy(tmp_path):
    mesh = trimesh.creation.box(extents=(.02, .02, .02))
    colors = np.tile([255, 0, 0, 255], (len(mesh.faces), 1))
    colors[0] = [0, 0, 255, 255]
    mesh.visual.face_colors = colors
    loaded = LoadedMesh(mesh, True, float(mesh.volume), 1, False)
    hull = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=False)
    spec = base_spec()
    add_generated_body(spec, "faces", loaded,
                       DecompositionResult(True, [hull], 1, float(hull.volume)),
                       .01, tmp_path)
    model = spec.compile()
    assert model.geom_matid[model.geom("faces_visual_geom").id] >= 0


def test_existing_hammer_upload_is_textured():
    hammer = next(uploads.UPLOADS_DIR.glob("c1ed865e*/object.glb"), None)
    if hammer is None:
        return
    spec = base_spec()
    uploads.add_saved_object(spec, hammer.parent.name)
    model = spec.compile()
    gid = model.geom(f"uploaded_{hammer.parent.name[:12]}_visual_geom").id
    mat = int(model.geom_matid[gid])
    assert mat >= 0
    rgb = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
    assert model.mat_texid[mat, rgb] >= 0


def test_old_upload_note_is_removed_in_memory(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "UPLOADS_DIR", tmp_path)
    object_id = "a" * 64
    folder = tmp_path / object_id
    folder.mkdir()
    old_note = "GLB materials and textures are lost in the generated OBJ visual round-trip."
    path = folder / "meta.json"
    path.write_text('{"qa":{"notes":["' + old_note + '","keep"]}}')
    assert uploads.read_object(object_id)["qa"]["notes"] == ["keep"]
    assert old_note in path.read_text()


def test_upload_job_reports_stages_and_result(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "UPLOADS_DIR", tmp_path / "uploads")
    client = TestClient(app_module.app)
    assert client.get("/api/upload_jobs/nope").status_code == 404
    bad = client.post("/api/upload_jobs", files={"file": ("x.txt", b"glTF")},
                      data={"name": "x", "longest_dimension_mm": "85", "mass_g": "100"})
    assert bad.status_code == 422
    started = client.post("/api/upload_jobs",
                          files={"file": ("sample.glb", io.BytesIO(_sample_glb()), "model/gltf-binary")},
                          data={"name": "sample", "longest_dimension_mm": "85", "mass_g": "100"})
    assert started.status_code == 200, started.text
    job_id = started.json()["job_id"]
    seen = set()
    deadline = time.time() + 300
    while time.time() < deadline:
        job = client.get(f"/api/upload_jobs/{job_id}").json()
        seen.add(job["stage"])
        if job["done"]:
            break
        time.sleep(0.05)
    assert job["done"] and "error" not in job, job
    assert job["result"]["placeable"] and job["result"]["piece_count"] > 0
    assert job["stage"] == "interaction"  # last stage the pipeline reported
    assert job["elapsed_s"] >= 0
