"""Generate the deterministic Y-up Phase 4b GLB grasp test set.

Run ``python -m tools.gen_test_objects`` from the repository root.  Geometry is
constructed in Z-up meters, then rotated to glTF's Y-up convention on export.
No random sampling or external mesh assets are used.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import trimesh


OUT = Path(__file__).resolve().parents[1] / "assets" / "test_objects"
SECTIONS = 32


def _upright(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2, (1, 0, 0)))
    return mesh


def _revolve(profile: list[tuple[float, float]]) -> trimesh.Trimesh:
    """Revolve a closed radial section in (radius, height), including cavities."""
    mesh = trimesh.creation.revolve(np.asarray(profile, dtype=float), sections=SECTIONS)
    return mesh


def _torus(major: float, minor: float, center: tuple[float, float, float]) -> trimesh.Trimesh:
    """Closed tube surface around a circle in the X-Z plane."""
    n, m = 40, 12
    vertices = []
    for i in range(n):
        a = 2 * math.pi * i / n
        for j in range(m):
            b = 2 * math.pi * j / m
            radius = major + minor * math.cos(b)
            vertices.append((center[0] + radius * math.cos(a),
                             center[1] + minor * math.sin(b),
                             center[2] + radius * math.sin(a)))
    faces = []
    for i in range(n):
        for j in range(m):
            a, b = i * m + j, i * m + (j + 1) % m
            c, d = ((i + 1) % n) * m + j, ((i + 1) % n) * m + (j + 1) % m
            faces.extend(((a, c, b), (b, c, d)))
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def _build() -> list[tuple[str, list[trimesh.Trimesh], float, str]]:
    cylinder = trimesh.creation.cylinder(radius=.015, height=.09, sections=SECTIONS)
    cylinder.apply_translation((0, 0, .045))
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=.025)
    sphere.apply_translation((0, 0, .025))

    # A hollow cup with a 4 mm wall and floor.  The ring is a separate closed
    # component, touching the outside of the cup at its leftmost point.
    mug = _revolve([(0, 0), (.035, 0), (.035, .085),
                    (.031, .085), (.031, .004), (0, .004)])
    handle = _torus(.018, .004, (.053, 0, .046))

    # Single hollow surface of revolution: wide foot, 5 mm stem and open bowl.
    wine = _revolve([(0, 0), (.030, 0), (.030, .004), (.003, .006),
                     (.0025, .012), (.0025, .095), (.012, .102),
                     (.028, .115), (.0325, .135), (.0325, .15),
                     (.030, .15), (.030, .137), (.025, .119),
                     (.009, .106), (0, .101)])

    tube = trimesh.creation.cylinder(radius=.005, height=.075, sections=SECTIONS)
    tube.apply_translation((0, 0, .0375))
    disc = trimesh.creation.cylinder(radius=.035, height=.012, sections=SECTIONS)
    disc.apply_translation((0, 0, .006))
    return [
        ("cylinder", [cylinder], 80, "90 mm tall side grasp"),
        ("sphere", [sphere], 60, "rolls before and during grasp"),
        ("mug", [mug, handle], 150, "concave cup and ring handle; hull count"),
        ("wine_glass", [wine], 120, "tippy bowl with a 5 mm stem"),
        ("thin_tube", [tube], 6, "topples when touched"),
        ("disc", [disc], 50, "flat, low grasp target"),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upload", action="store_true", help="send each GLB through save_upload")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, components, mass_g, challenge in _build():
        combined = trimesh.util.concatenate(components)
        longest_mm = round(float(max(combined.extents)) * 1000, 3)
        scene = trimesh.Scene()
        for index, component in enumerate(components):
            scene.add_geometry(_upright(component), node_name=f"phase4b_{name}_{index}")
        (OUT / f"{name}.glb").write_bytes(scene.export(file_type="glb"))
        manifest.append({"name": name, "longest_mm": longest_mm,
                         "mass_g": mass_g, "challenge": challenge})
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if args.upload:
        from llm_policy_maker import uploads

        for item in manifest:
            start = time.perf_counter()
            result = uploads.save_upload((OUT / f"{item['name']}.glb").read_bytes(),
                                         item["name"], item["longest_mm"], item["mass_g"])
            print(json.dumps({"name": item["name"], "id": result["id"],
                              "hulls": result["piece_count"],
                              "qa": {k: v["status"] for k, v in result["qa"]["categories"].items()},
                              "placeable": result["placeable"], "cache_hit": result["cache_hit"],
                              "elapsed_s": round(time.perf_counter() - start, 3)}), flush=True)


if __name__ == "__main__":
    main()
