"""Preview a Phase 1 generated cylinder proxy in a real Shadow Hand grasp.

    .venv\\Scripts\\python.exe -m tools.preview_generated_cylinder
    .venv\\Scripts\\python.exe -m tools.preview_generated_cylinder --viewer

The cylinder is a 10 x 75 mm solid, supported by the existing tube rack.
This is a contact demonstration, not a general grasp planner. No welds are
used. The script prints proxy QA, finger contacts, lift, and release results.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import mujoco
import numpy as np
import trimesh

from llm_policy_maker.collision_proxy import (
    DecompositionResult, Probe, add_generated_body, load_and_validate, run_pipeline,
)
from llm_policy_maker.robots import attach_shadow_hand_x2, pose_shadow_hand_x2
from llm_policy_maker.scenes import Mount, base_spec
from llm_policy_maker.scenes.chem_lab import RACK_POS_XY, add_rack, add_snug_cavity
from llm_policy_maker.skills.shadow_hand_hold_test_tube import (
    DIGIT_CLOSE_ACTUATORS, GripParams, ShadowHand, grasp_frame,
)
from sim.chem_scene_builder import TABLE_HEIGHT, add_table, tube_rack_cavity_world_pose


RADIUS_M = 0.005
HEIGHT_M = 0.075
MASS_KG = 0.008
MOUNT = Mount((-0.80, 0.0, 0.95))


def build_scene(mesh_path: Path, report, out: Path):
    loaded = load_and_validate(mesh_path)
    pieces = [trimesh.load_mesh(Path(report.output_dir) / f"qa_object_proxy_{i}.obj", process=False)
              for i in range(report.piece_count)]
    decomp = DecompositionResult(True, pieces, len(pieces), float(sum(p.volume for p in pieces)))
    spec = base_spec()
    add_table(spec)
    rack = add_rack(spec, RACK_POS_XY)
    cylinder_xy, _ = tube_rack_cavity_world_pose(RACK_POS_XY)
    add_snug_cavity(rack, RACK_POS_XY, cylinder_xy, "cylinder_cavity")
    attach_shadow_hand_x2(spec, MOUNT)
    body = add_generated_body(spec, "cylinder", loaded, decomp, MASS_KG, out / "scene_meshes")
    import json
    from llm_policy_maker.scenes.chem_lab import COLLISION_DIR
    cavity_floor_z = TABLE_HEIGHT + json.loads(
        (COLLISION_DIR / "purple_tube_rack_boxes.json").read_text())["cavity_floor_z_world"]
    body.pos = [*cylinder_xy, cavity_floor_z - float(loaded.mesh.bounds[0, 2])]
    model = spec.compile()
    data = mujoco.MjData(model)
    pose_shadow_hand_x2(model, data, MOUNT)
    mujoco.mj_forward(model, data)
    return model, data, cylinder_xy


def run_grasp(model, data, viewer=None):
    hand = ShadowHand(model, data, "left")
    obj = model.body("cylinder").id
    tick = 0
    wall_start = time.monotonic()

    def step():
        nonlocal tick
        mujoco.mj_step(model, data)
        tick += 1
        if viewer and tick % 10 == 0:
            viewer.sync()
            # Keep the optional interactive preview near simulation time.
            target = wall_start + data.time
            if target > time.monotonic():
                time.sleep(target - time.monotonic())

    def hold(duration):
        for _ in range(round(duration / model.opt.timestep)):
            step()

    def move(q_from, q_to, duration, finger_fn=None):
        n = max(1, round(duration / model.opt.timestep))
        for i in range(1, n + 1):
            t = i / n
            s = t * t * (3 - 2 * t)
            data.ctrl[hand.base_act] = q_from + (q_to - q_from) * s
            if finger_fn:
                finger_fn(s)
            step()

    hold(1.0)
    rest_z = float(data.xpos[obj, 2])
    params = GripParams()
    axis = np.array([0.0, 0.0, 1.0])
    fsn = grasp_frame(axis, params)
    top = data.xpos[obj] + axis * HEIGHT_M / 2
    grasp_point = top - axis * params.grip_below_top
    palm_rot, palm_pos = hand.palm_pose_for_grasp(fsn, grasp_point, params)
    q_grasp = hand.base_qpos_for_palm(palm_rot, palm_pos)
    q_pre = hand.base_qpos_for_palm(palm_rot, palm_pos - fsn[:, 2] * params.backoff)
    q_now = data.qpos[hand.base_qadr].copy()
    pre_thumb = (params.th5, params.th4_pre, params.th1_pre, params.th2_pre)
    closed_thumb = (params.th5, params.th4_close, params.th1_close, params.th2_close)
    hand.set_fingers(params.pre_j3, params.pre_j0, params, pre_thumb)

    # Move high before rotating the hand, as the existing tube skill does.
    z_safe = max(q_pre[2], q_now[2]) + 0.25
    q_up = q_now.copy()
    q_up[2] = z_safe
    q_rot = q_up.copy()
    q_rot[3:] = q_pre[3:]
    q_above = q_pre.copy()
    q_above[2] = z_safe
    for a, b, duration in ((q_now, q_up, 0.5), (q_up, q_rot, 0.75),
                           (q_rot, q_above, 0.625), (q_above, q_pre, 0.625)):
        move(a, b, duration)
    move(q_pre, q_grasp, 0.8)
    approach_contacts = sorted(hand.digit_contacts("cylinder"))

    frozen = {}

    def freeze_on_contact():
        for digit in hand.digit_contacts("cylinder") & DIGIT_CLOSE_ACTUATORS.keys():
            if digit not in frozen:
                frozen[digit] = {}
                for short in DIGIT_CLOSE_ACTUATORS[digit]:
                    actuator = hand.act(short)
                    lo, hi = model.actuator_ctrlrange[actuator]
                    frozen[digit][actuator] = float(np.clip(
                        data.actuator_length[actuator] + params.squeeze, lo, hi))
        for targets in frozen.values():
            for actuator, target in targets.items():
                data.ctrl[actuator] = target

    def close_thumb(s):
        thumb = tuple(a + (b - a) * s for a, b in zip(pre_thumb, closed_thumb))
        hand.set_fingers(params.pre_j3, params.pre_j0, params, thumb)
        freeze_on_contact()

    def close_fingers(s):
        j3 = params.pre_j3 + (params.close_j3 - params.pre_j3) * s
        j0 = params.pre_j0 + (params.close_j0 - params.pre_j0) * s
        hand.set_fingers(j3, j0, params, closed_thumb)
        freeze_on_contact()

    move(q_grasp, q_grasp, 0.5, close_thumb)
    move(q_grasp, q_grasp, 1.0, close_fingers)
    close_contacts = sorted(hand.digit_contacts("cylinder"))
    q_lift = q_grasp.copy()
    q_lift[2] += 0.10
    move(q_grasp, q_lift, 1.2)
    hold(1.0)
    lift_contacts = sorted(hand.digit_contacts("cylinder"))
    rise_m = float(data.xpos[obj, 2] - rest_z)
    grasp_pass = (rise_m >= 0.08 and "TH" in lift_contacts
                  and len(set(lift_contacts) & {"FF", "MF", "RF", "LF"}) >= 2)

    # Open the fingers while holding the hand up. The free object should fall.
    hand.set_fingers(0.0, 0.0, params, (params.th5, 0.0, -0.2, -0.5))
    hold(1.5)
    release_height_m = float(data.xpos[obj, 2] - rest_z)
    release_pass = release_height_m < 0.015
    return {
        "approach_contacts": approach_contacts,
        "close_contacts": close_contacts,
        "lift_contacts": lift_contacts,
        "rise_mm": round(rise_m * 1000, 1),
        "grasp_pass": grasp_pass,
        "height_after_release_mm": round(release_height_m * 1000, 1),
        "release_pass": release_pass,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer", action="store_true", help="show the live MuJoCo preview")
    parser.add_argument("--out", type=Path, default=Path("collision_proxy_out/cylinder_preview"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mesh_path = args.out / "cylinder.obj"
    trimesh.creation.cylinder(radius=RADIUS_M, height=HEIGHT_M, sections=32).export(mesh_path)
    probes = [Probe("side_contact", (RADIUS_M + 0.001, 0, 0), 0.003, False),
              Probe("outside_clear", (0.03, 0, 0), 0.003, True)]
    report = run_pipeline(mesh_path, MASS_KG, args.out / "proxy_qa", probes=probes,
                          cache_dir=args.out / "cache", name="cylinder")
    print("Proxy QA:", {k: getattr(report, k).status for k in
                        ("load", "decomposition", "geometry", "cavity", "physics", "interaction")})
    print("Proxy pieces:", report.piece_count, "overall:", report.status)
    if report.status != "pass":
        for category in ("load", "decomposition", "geometry", "cavity", "physics", "interaction"):
            result = getattr(report, category)
            if result.status != "pass":
                print(f"{category}: {result.detail} {result.metrics}")
        return 1
    model, data, cylinder_xy = build_scene(mesh_path, report, args.out)
    if args.viewer:
        import mujoco.viewer

        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.lookat[:] = [*cylinder_xy, TABLE_HEIGHT + 0.05]
            viewer.cam.distance = 0.55
            viewer.cam.azimuth = 145
            viewer.cam.elevation = -20
            viewer.sync()
            print("Viewer ready. Press Enter here to start the grasp preview.")
            input()
            result = run_grasp(model, data, viewer)
            print(result)
            print("Preview finished. Close the MuJoCo viewer to exit.")
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.05)
    else:
        result = run_grasp(model, data)
        print(result)
    return 0 if result["grasp_pass"] and result["release_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
