"""Run the six Phase 1 collision-proxy verification targets.

Writes a JSON record under collision_proxy_out. Run with the project venv.
The fixture meshes are generated locally; no source assets are modified.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import trimesh

from llm_policy_maker.collision_proxy import (
    DecompositionParams, DecompositionResult, LoadedMesh, Probe, cavity_qa,
    decompose, geometry_qa, interaction_qa, load_and_validate, physics_qa,
    run_pipeline,
)
from llm_policy_maker.scenes.chem_lab import (
    BOTTLE_BODY_R, BOTTLE_BODY_TOP, BOTTLE_FLOOR_TOP, BOTTLE_INNER_R,
    BOTTLE_NECK_R, BOTTLE_NECK_TOP, BOTTLE_RING_SEGMENTS,
)
from sim.chem_scene_builder import ROT_Y_TO_Z, object_scale


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "collision_proxy_out" / "verification"
BOTTLE = ROOT / "assets/chem_lab/objects/reagent_bottle_open/reagent_bottle_open.obj"
RACK = ROOT / "assets/chem_lab/objects/purple_tube_rack/purple_tube_rack.obj"


def serialized(result):
    return json.loads(json.dumps(asdict(result), default=str))


def summary(label, loaded, decomp, mass, probes=None, measure=True):
    geometry = geometry_qa(loaded, decomp)
    cavity = cavity_qa(loaded, decomp, probes)
    physics = physics_qa(loaded, decomp, mass, out_dir=OUT / label) if measure else None
    interaction = interaction_qa(loaded, decomp, probes or [], mass, OUT / label) if measure else None
    statuses = [x.status for x in (geometry, cavity, physics, interaction) if x]
    overall = "fail" if "fail" in statuses else "unknown" if "unknown" in statuses else "pass"
    return {"piece_count": decomp.piece_count, "geometry": serialized(geometry),
            "cavity": serialized(cavity), "physics": serialized(physics) if physics else None,
            "interaction": serialized(interaction) if interaction else None,
            "overall": overall}


def upright_asset(path, name, scale):
    loaded = load_and_validate(path, scale)
    transform = np.eye(4)
    transform[:3, :3] = ROT_Y_TO_Z
    loaded.mesh.apply_transform(transform)
    target = OUT / f"{name}_upright.obj"
    loaded.mesh.export(target)
    return target, load_and_validate(target)


def bottle_proxies(loaded):
    z_bottom = float(loaded.mesh.bounds[0, 2])
    floor = trimesh.creation.cylinder(radius=BOTTLE_BODY_R, height=BOTTLE_FLOOR_TOP, sections=32)
    floor.apply_translation([0, 0, z_bottom + BOTTLE_FLOOR_TOP / 2])
    pieces = [floor]
    for r_out, z0, z1 in ((BOTTLE_BODY_R, BOTTLE_FLOOR_TOP, BOTTLE_BODY_TOP),
                          (BOTTLE_NECK_R, BOTTLE_BODY_TOP, BOTTLE_NECK_TOP)):
        r_mid = (r_out + BOTTLE_INNER_R) / 2
        half_t = (r_out - BOTTLE_INNER_R) / 2
        half_len = r_out * np.tan(np.pi / BOTTLE_RING_SEGMENTS)
        for i in range(BOTTLE_RING_SEGMENTS):
            a = 2 * np.pi * i / BOTTLE_RING_SEGMENTS
            box = trimesh.creation.box([2 * half_t, 2 * half_len, z1 - z0])
            transform = trimesh.transformations.rotation_matrix(a, [0, 0, 1])
            box.apply_transform(transform)
            box.apply_translation([r_mid * np.cos(a), r_mid * np.sin(a), z_bottom + (z0 + z1) / 2])
            pieces.append(box)
    return DecompositionResult(True, pieces, len(pieces), float(sum(p.volume for p in pieces)))


def record_pipeline(path, mass, label, probes=None, scale=1.0, max_hulls=-1):
    result = run_pipeline(path, mass, OUT / label, probes=probes,
                          params=DecompositionParams(max_convex_hull=max_hulls, timeout_s=300),
                          assumed_scale=scale, cache_dir=OUT / "cache", name=label)
    return serialized(result)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}

    # The raw OBJ meshes are Y-up. Transform test copies so the floor and
    # known hand-tuned baseline both see an upright bottle and rack.
    bottle_path, bottle = upright_asset(BOTTLE, "bottle", float(object_scale("reagent_bottle_open")[0]))
    bottle_probes = [Probe("mouth_center", (0, 0, float(bottle.mesh.bounds[1, 2] - 0.006)), 0.005, True),
                     Probe("wall", (0.024, 0, float(bottle.mesh.bounds[0, 2] + 0.04)), 0.003, False)]
    results["1_generated_bottle"] = record_pipeline(bottle_path, 0.12, "generated_bottle", bottle_probes)

    baseline = bottle_proxies(bottle)
    results["2_hand_tuned_bottle_baseline"] = summary("baseline_bottle", bottle, baseline, 0.12, bottle_probes)

    concave = trimesh.creation.annulus(r_min=0.02, r_max=0.04, height=0.05)
    concave_path = OUT / "synthetic_annulus.obj"
    concave.export(concave_path)
    results["3_synthetic_concave_generated"] = record_pipeline(concave_path, 0.1, "concave")
    # An enclosing cylinder is the annulus's single-piece convex envelope.
    enclosed = trimesh.creation.cylinder(radius=0.04, height=0.05, sections=32)
    concave_loaded = LoadedMesh(concave, True, float(concave.volume), 1.0, False)
    sealed = DecompositionResult(True, [enclosed], 1, float(enclosed.volume))
    results["3_synthetic_intentionally_sealed"] = summary("sealed_concave", concave_loaded, sealed, 0.1, measure=False)

    rack_path, rack = upright_asset(RACK, "rack", float(object_scale("purple_tube_rack")[0]))
    results["4_tube_rack"] = record_pipeline(rack_path, 0.15, "tube_rack")
    results["4_tube_rack"]["semantic_cavity_note"] = "The generic check does not verify every tube insertion hole; named probes are required for that."

    box = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
    box_path = OUT / "convex_box.obj"
    box.export(box_path)
    box_probes = [Probe("outside", (0.08, 0, 0), 0.005, True),
                  Probe("center", (0, 0, 0), 0.005, False)]
    results["5_convex_generated"] = record_pipeline(box_path, 0.1, "convex_box", box_probes)
    box_loaded = LoadedMesh(box, True, float(box.volume), 1.0, False)
    box_decomp = DecompositionResult(True, [box], 1, float(box.volume))
    results["5_convex_control"] = summary("convex_control", box_loaded, box_decomp, 0.1, box_probes)

    empty = OUT / "invalid_empty.obj"
    empty.write_text("")
    coincident = OUT / "invalid_coincident.obj"
    coincident.write_text("v 0 0 0\nv 0 0 0\nv 0 0 0\nf 1 2 3\n")
    corrupt = OUT / "invalid_truncated.glb"
    corrupt.write_bytes(b"glTF\x02\x00")
    for kind, path in (("empty", empty), ("coincident", coincident), ("truncated", corrupt)):
        results[f"6_invalid_{kind}"] = record_pipeline(path, 0.1, f"invalid_{kind}")

    destination = OUT / "results.json"
    destination.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    for name, result in results.items():
        print(f"{name}: {result['overall'] if 'overall' in result else result['status']} ")
    print(destination)


if __name__ == "__main__":
    main()
