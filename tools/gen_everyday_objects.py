"""Generate GLB stand-ins for everyday objects (grasp generalization tests).

Run ``python -m tools.gen_everyday_objects [--upload]`` from the repository root.
Real-world sizes and masses; geometry is built Z-up in meters and rotated to
glTF's Y-up on export (same convention as tools/gen_test_objects.py).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import trimesh

OUT = Path(__file__).resolve().parents[1] / "assets" / "everyday_objects"


def _upright(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2, (1, 0, 0)))
    return mesh


def _box(x, y, z, bevel=0.0) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents=(x, y, z))
    m.apply_translation((0, 0, z / 2))
    return m


def _mouse() -> trimesh.Trimesh:
    """110 x 60 x 38 mm dome with a flat base."""
    m = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    v = m.vertices.copy()
    v[:, 2] = np.maximum(v[:, 2], -0.15)          # flat underside
    v *= (0.055, 0.030, 0.038 / 1.15)
    v[:, 2] += 0.15 * 0.038 / 1.15
    m.vertices = v
    m.merge_vertices()
    return m


def _bottle() -> trimesh.Trimesh:
    """65 mm diameter, 220 mm tall bottle with a 26 mm neck."""
    prof = [(0, 0), (.0325, 0), (.0325, .15), (.013, .185), (.013, .22), (0, .22)]
    return trimesh.creation.revolve(np.asarray(prof), sections=32)


def _build():
    return [
        ("phone", _box(0.150, 0.075, 0.008), 180, "flat slab: 8 mm tall, 75 mm wide"),
        ("book", _box(0.230, 0.150, 0.025), 400, "flat and wider than the gripper in every direction"),
        ("mouse", _mouse(), 90, "smooth dome, 60 mm wide"),
        ("bottle", _bottle(), 350, "tall, 65 mm body, narrow neck"),
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--upload", action="store_true", help="send each GLB through save_upload")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, mesh, mass_g, challenge in _build():
        longest_mm = round(float(max(mesh.extents)) * 1000, 3)
        scene = trimesh.Scene()
        scene.add_geometry(_upright(mesh.copy()), node_name=f"everyday_{name}")
        (OUT / f"{name}.glb").write_bytes(scene.export(file_type="glb"))
        manifest.append({"name": name, "longest_mm": longest_mm, "mass_g": mass_g, "challenge": challenge})
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if args.upload:
        from llm_policy_maker import uploads
        for item in manifest:
            res = uploads.save_upload((OUT / f"{item['name']}.glb").read_bytes(),
                                      item["name"], item["longest_mm"], item["mass_g"])
            print(json.dumps({"name": res.get("name", item["name"]), "id": res["id"],
                              "hulls": res.get("piece_count"), "placeable": res.get("placeable")}), flush=True)


if __name__ == "__main__":
    main()
