"""Generate box collision proxies for the purple tube rack.

MuJoCo collides a mesh as its convex hull, which turns the rack's 77 cavities
into solid material, so a test tube placed in a cavity gets pushed out. The
rack's cavity grid is irregular (a generated mesh), so instead of hand-placing
boxes we measure it directly:

1. Compile the rack at its real chem-lab scale/orientation, resting on z=0.
2. Raycast straight down on a RES-spaced grid to get a heightmap of the top.
3. Columns more than HOLE_DEPTH below the top surface are cavity, everything
   else (that the ray hits at all) is wall.
4. Collision = one base slab (bottom -> median cavity floor) + the wall layer
   (cavity floor -> top) covered greedily by axis-aligned rectangles.

Output is in the rack BODY frame (same frame as the visual mesh geom), written
to assets/chem_lab/collision/purple_tube_rack_boxes.json. Re-run only if the
rack's mesh, scale or orientation in sim/chem_scene_builder.py changes:

    .venv\\Scripts\\python.exe -m tools.gen_rack_collision
"""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

import sim.chem_scene_builder as csb

RES = 0.001          # heightmap spacing (m)
HOLE_DEPTH = 0.006   # deeper than this below the top surface = cavity
OUT = Path(__file__).resolve().parents[1] / "assets" / "chem_lab" / "collision" / "purple_tube_rack_boxes.json"


def heightmap() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    spec = mujoco.MjSpec()
    csb.add_object(spec, "purple_tube_rack", np.zeros(2), 0.0)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    geom = model.geom("purple_tube_rack_geom").id
    body_pos = data.body("purple_tube_rack").xpos.copy()

    half, _ = csb.object_footprint("purple_tube_rack")
    xs = np.arange(-half[0], half[0] + 1e-9, RES)
    ys = np.arange(-half[1], half[1] + 1e-9, RES)
    H = np.full((len(ys), len(xs)), np.nan)
    hit = np.array([-1], dtype=np.int32)
    down = np.array([0.0, 0.0, -1.0])
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            dist = mujoco.mj_ray(model, data, np.array([x, y, 1.0]), down, None, 1, -1, hit)
            if hit[0] == geom:
                H[j, i] = 1.0 - dist
    return xs, ys, H, body_pos


def majority_smooth(mask: np.ndarray, passes: int = 2) -> np.ndarray:
    """3x3 majority filter: removes single-cell jaggies from the raycast mask
    (each one would otherwise become its own sliver box)."""
    m = mask.copy()
    for _ in range(passes):
        p = np.pad(m.astype(np.int8), 1)
        votes = sum(p[1 + dj : p.shape[0] - 1 + dj, 1 + di : p.shape[1] - 1 + di]
                    for dj in (-1, 0, 1) for di in (-1, 0, 1))
        m = votes >= 5
    return m


def greedy_rectangles(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Cover True cells with axis-aligned rectangles (j0, i0, j1, i1), inclusive.
    Grows each rectangle along x first, then along y while the full row fits."""
    mask = mask.copy()
    rects = []
    rows, cols = mask.shape
    for j in range(rows):
        i = 0
        while i < cols:
            if not mask[j, i]:
                i += 1
                continue
            i1 = i
            while i1 + 1 < cols and mask[j, i1 + 1]:
                i1 += 1
            j1 = j
            while j1 + 1 < rows and mask[j1 + 1, i : i1 + 1].all():
                j1 += 1
            mask[j : j1 + 1, i : i1 + 1] = False
            rects.append((j, i, j1, i1))
            i = i1 + 1
    return rects


def main() -> None:
    xs, ys, H, body_pos = heightmap()
    top = float(np.nanpercentile(H, 95))
    hole = np.nan_to_num(H, nan=-1.0) < top - HOLE_DEPTH
    solid = majority_smooth(~np.isnan(H) & ~hole)
    floor = float(np.nanmedian(H[hole & ~np.isnan(H)]))

    boxes = []
    # Base slab across the whole footprint, from the table up to the cavity floor.
    half_x = (xs[-1] - xs[0]) / 2 + RES / 2
    half_y = (ys[-1] - ys[0]) / 2 + RES / 2
    boxes.append({"pos": [0.0, 0.0, floor / 2], "size": [half_x, half_y, floor / 2]})
    # Wall layer.
    wall_half_z = (top - floor) / 2
    for j0, i0, j1, i1 in greedy_rectangles(solid):
        cx = (xs[i0] + xs[i1]) / 2
        cy = (ys[j0] + ys[j1]) / 2
        boxes.append({
            "pos": [cx, cy, floor + wall_half_z],
            "size": [(i1 - i0 + 1) * RES / 2, (j1 - j0 + 1) * RES / 2, wall_half_z],
        })

    # Heightmap is world-frame with the rack resting on z=0 at the origin; shift into body frame.
    for b in boxes:
        b["pos"] = [round(float(p - o), 6) for p, o in zip(b["pos"], body_pos)]
        b["size"] = [round(float(s), 6) for s in b["size"]]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "source": "tools/gen_rack_collision.py",
        "frame": "purple_tube_rack body frame (world-axis aligned: rack body quat is applied to the mesh geom only)",
        "res_m": RES, "top_z_world": top, "cavity_floor_z_world": floor,
        "n_cavity_cells": int(hole.sum()),
        "boxes": boxes,
    }, indent=1))
    print(f"top={top:.4f} floor={floor:.4f} boxes={len(boxes)} -> {OUT}")


if __name__ == "__main__":
    main()
