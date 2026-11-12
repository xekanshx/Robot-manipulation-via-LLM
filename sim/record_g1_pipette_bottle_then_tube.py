"""G1 analog of sim/record_pipette_bottle_then_tube.py: the SAME 3-phase
choreography shape sim/pipette_bottle_tube_skill.plan_pipette_bottle_then_tube
plans for the Shadow Hand, but built on sim/g1_pipette_pickup_skill.py's
G1-specific phase-A pickup instead (no reorientation leg -- see that
module's docstring for why the Shadow version's "rest lying flat, then
reorient to nozzle-down" leg doesn't work on G1's joint-limited wrist),
rendered on a single fixed-pelvis G1 using its right arm (pipette) and left
arm (test tube) instead of two separate Shadow Hand instances.

    Phase A -- right arm only: pick up the pipette resting at PIPETTE_REST_XY,
               carry it to the OPEN reagent bottle, dip the tip in, hold, lift
               back above. Left arm holds its own open-hand "parked over the
               rack" pose the whole time.
    Phase B -- left arm only: reach into the purple tube rack, grasp the test
               tube, lift it out, hold it upright. Right arm holds its
               post-bottle-dip pose steady.
    Phase C -- right arm only: carry the still-held pipette from above the
               bottle to above the now-held test tube, dip the tip in, hold,
               lift back above. Left arm holds the tube steady throughout.

Unlike the two independent Shadow Hand instances (told apart by a body-name
prefix, each with its own compiled model), both arms here are joints on the
SAME G1 body -- so there are only 4 scene variants to cache ((pipette_
attached, tube_attached) combinations), not 2 separate robot instances, and
each arm's pose is solved via sim/g1_scene_builder.ArmIK (numerical IK)
rather than placed as a rigid forearm.

    .venv\\Scripts\\python.exe -m sim.record_g1_pipette_bottle_then_tube [out.mp4]
"""
import os
import subprocess
import sys
import tempfile

import mujoco
import numpy as np
import PIL.Image

import sim.chem_scene_builder as csb
import sim.g1_scene_builder as g1sb
import sim.g1_pipette_pickup_skill as g1pick
import sim.pipette_pickup_skill as pipette_skill
from sim.record_dual_arm_pickup import _sample_at, _sample_track

FPS = 30
# All 4 object positions below (plus the decorative capped reagent_bottle/
# yellow_tipbox in _bench) are pulled in tight to the table edge nearest
# DUAL_ARM_PELVIS_POS ((-0.65, 0.0, 0.65), standing clear of the table's own
# x=-0.55 edge -- see that constant's comment) -- NOT the Shadow Hand
# layout's positions (which spread objects across the table's full width,
# fine for a disembodied forearm with no standing-position constraint at
# all, but unreachable by a real standing arm from any point clear of the
# table). PIPETTE_REST_XY was re-swept against the FULL warm-started
# keyframe sequence (not just each target in isolation -- isolated checks
# missed that a bad early solve, from the "hover above the resting pipette"
# keyframe, poisons every later warm-started solve even when those targets
# converge fine on their own) and confirmed to hold the whole sequence under
# 1mm of IK residual, down from the hundreds-of-mm glitch the previous
# cluster had on the hover-above-rest and carry-to-tube legs.
RACK_POS_XY = np.array([-0.45, 0.15])
# y=-0.02 (near the body centerline) forced the right arm through a
# contorted, forearm-across-torso elbow path to reach this near-vertical
# pickup orientation with the Shadow Hand's anatomically-correct wrist
# orientation (confirmed directly: traced per-frame IK reach error through
# this phase and it stayed 60-120mm even after every retry seed, not just a
# retry-selection glitch) -- swept y with reach-error as the only criterion
# and -0.26 (pulling the target toward the right arm's own shoulder offset,
# g1_scene_builder's right shoulder sits at y=-0.10 relative to the pelvis)
# brought that same phase's worst-case error down to 2mm.
PIPETTE_REST_XY = np.array([-0.25, -0.26])
BOTTLE_OPEN_XY = np.array([-0.35, -0.15])

PIPETTE_ANCHOR_LOCAL = np.array([0.0, 0.0, csb.PIPETTE_GRASP_ANCHOR_Z])
TUBE_ANCHOR_LOCAL = np.array([0.0, csb.TUBE_GRASP_ANCHOR_Y, 0.0])


def _bench(spec: mujoco.MjSpec, include_tube: bool) -> None:
    """Static bench furniture. include_tube=False once the test-tube hand
    has grasped it (fixed child of the left wrist instead of its own body)
    -- same pattern record_dual_arm_pickup.py's _add_bench uses."""
    spec.option.timestep = 0.002
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    spec.worldbody.add_light(name="overhead", pos=[0.0, 0.0, 2.0], dir=[0.0, 0.0, -1.0], diffuse=[0.8, 0.8, 0.8])
    csb.add_table(spec)
    z = csb.TABLE_HEIGHT
    csb.add_object(spec, "purple_tube_rack", RACK_POS_XY, z)
    if include_tube:
        tube_xy, tube_floor_z = csb.tube_rack_cavity_world_pose(RACK_POS_XY)
        csb.add_object(spec, "test_tube", tube_xy, tube_floor_z, freejoint=True)
    csb.add_object(spec, "reagent_bottle_open", BOTTLE_OPEN_XY, z)
    # Purely decorative (never targeted by either skill) -- pulled in next
    # to the rest of the cluster for the same reach-from-outside-the-table
    # reason, not because anything needs to reach them.
    csb.add_object(spec, "reagent_bottle", np.array([-0.52, 0.35]), z)
    csb.add_object(spec, "yellow_tipbox", np.array([-0.50, -0.32]), z)


def build_model(pipette_attached: bool, tube_attached: bool) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """One combined G1 scene for a given (pipette_attached, tube_attached)
    combination -- cached by the caller (see main()). Both hands are always
    present (they're part of the one G1 body); only whether the pipette/
    tube are fixed children of a wrist vs. free-standing bench objects
    changes between variants, same role Shadow's build_model has but
    without needing a second hand instance."""
    spec = mujoco.MjSpec()
    _bench(spec, include_tube=not tube_attached)
    g1sb._attach_fixed_g1(spec, pelvis_pos=g1sb.DUAL_ARM_PELVIS_POS)

    if not pipette_attached:
        g1pick.add_resting_pipette_vertical(spec, PIPETTE_REST_XY)
    else:
        scale = csb.object_scale("pippette")
        spec.add_mesh(name="pippette", file=str(csb.OBJECTS_DIR / "pippette" / "pippette.obj"), scale=scale.tolist())
        material = csb._add_texture_material(spec, "pippette")
        pipette_pos_wrist = g1sb.WRIST_GRASP_ANCHOR_LOCAL - csb.PIPETTE_GRASP_ANCHOR_Z * g1sb.R_WRIST_PIPETTE[:, 2]
        pipette_quat_wrist = g1sb._mat_to_quat(g1sb.R_WRIST_PIPETTE)
        wrist = spec.body(f"g1_{g1sb.WRIST_BODY_RIGHT}")
        body = wrist.add_body(name="pippette", pos=pipette_pos_wrist.tolist(), quat=pipette_quat_wrist.tolist())
        body.add_geom(name="pippette_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="pippette", material=material)

    if tube_attached:
        scale = csb.object_scale("test_tube")
        spec.add_mesh(name="test_tube", file=str(csb.OBJECTS_DIR / "test_tube" / "test_tube.obj"), scale=scale.tolist())
        material = csb._add_texture_material(spec, "test_tube")
        tube_pos_wrist = g1sb.WRIST_GRASP_ANCHOR_LOCAL_LEFT - csb.TUBE_GRASP_ANCHOR_Y * g1sb.R_WRIST_TUBE[:, 1]
        tube_quat_wrist = g1sb._mat_to_quat(g1sb.R_WRIST_TUBE)
        wrist = spec.body(f"g1_{g1sb.WRIST_BODY_LEFT}")
        body = wrist.add_body(name="test_tube", pos=tube_pos_wrist.tolist(), quat=tube_quat_wrist.tolist())
        body.add_geom(name="test_tube_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="test_tube", material=material)

    model = spec.compile()
    return model, mujoco.MjData(model)


def main() -> None:
    out_path = sys.argv[1] if len(sys.argv) > 1 else "g1_pipette_bottle_then_tube.mp4"

    pipette_kfs, tube_kfs = g1pick.plan_pipette_bottle_then_tube_vertical(
        PIPETTE_REST_XY, RACK_POS_XY, BOTTLE_OPEN_XY,
    )

    total_duration = max(sum(k.duration_s for k in pipette_kfs), sum(k.duration_s for k in tube_kfs))
    pipette_segments = _sample_track(pipette_kfs, total_duration)
    tube_segments = _sample_track(tube_kfs, total_duration)

    # azimuth=95 (viewing roughly from the robot's front-right) hid the left
    # arm behind the torso for most of the sequence -- confirmed directly by
    # rendering an exaggerated, obviously-away-from-the-body left-arm pose
    # from several angles; azimuth~180 (front-on) keeps both arms and both
    # work areas (bottle on the right, rack on the left) in frame throughout.
    camera = mujoco.MjvCamera()
    camera.lookat = [-0.45, 0.0, 0.85]
    camera.distance = 1.6
    camera.azimuth = 180
    camera.elevation = -18

    frame_dir = tempfile.mkdtemp(prefix="g1_pipette_bottle_tube_frames_")
    frame_idx = 0
    n_total_frames = max(1, round(total_duration * FPS))

    model_cache: dict[tuple[bool, bool], tuple] = {}
    # Carried across model-variant switches (see get_model) so each new
    # variant's arm picks up exactly where the previous one left off,
    # instead of resetting to HOME_QPOS_RIGHT/LEFT cold -- confirmed
    # directly to matter: a target that tracks to <1mm when warm-started
    # continuously through the whole sequence landed ~250-300mm off when
    # solved fresh from HOME at the exact frame a (pipette_attached,
    # tube_attached) transition first created a new cached model/data pair,
    # since the previous model/data's own qpos (the actual warm start)
    # was simply never carried over to the new one.
    last_qpos_right = g1sb.HOME_QPOS_RIGHT.copy()
    last_qpos_left = g1sb.HOME_QPOS_LEFT.copy()

    def get_model(pipette_attached: bool, tube_attached: bool):
        key = (pipette_attached, tube_attached)
        if key not in model_cache:
            model, data = build_model(pipette_attached, tube_attached)
            ik_r = g1sb.make_arm_ik(model, side="right")
            ik_l = g1sb.make_arm_ik(model, side="left")
            data.qpos[ik_r.qpos_adr] = last_qpos_right
            data.qpos[ik_l.qpos_adr] = last_qpos_left
            mujoco.mj_forward(model, data)
            renderer = mujoco.Renderer(model, height=720, width=960)
            model_cache[key] = (model, data, ik_r, ik_l, renderer)
        return model_cache[key]

    worst_reach_err_mm = 0.0

    for i in range(n_total_frames):
        t_now = i / FPS

        p_prev, p_kf, p_t = _sample_at(pipette_segments, t_now)
        p_mat = pipette_skill.slerp_rotation(p_prev.pipette_world_mat, p_kf.pipette_world_mat, p_t)
        p_pos = p_prev.pipette_world_pos + (p_kf.pipette_world_pos - p_prev.pipette_world_pos) * p_t
        p_wrap = p_prev.wrap_frac + (p_kf.wrap_frac - p_prev.wrap_frac) * p_t
        p_pinch = p_prev.pinch_frac + (p_kf.pinch_frac - p_prev.pinch_frac) * p_t
        pipette_attached = p_kf.attached

        u_prev, u_kf, u_t = _sample_at(tube_segments, t_now)
        u_pos = u_prev.tube_world_pos + (u_kf.tube_world_pos - u_prev.tube_world_pos) * u_t
        u_wrap = u_prev.wrap_frac + (u_kf.wrap_frac - u_prev.wrap_frac) * u_t
        u_pinch = u_prev.pinch_frac + (u_kf.pinch_frac - u_prev.pinch_frac) * u_t
        tube_attached = u_kf.attached

        model, data, ik_r, ik_l, renderer = get_model(pipette_attached, tube_attached)

        wrist_mat_r, anchor_r = g1sb.solve_wrist_for_object_pose(p_mat, p_pos, g1sb.R_WRIST_PIPETTE, PIPETTE_ANCHOR_LOCAL)
        g1sb.solve_arm(ik_r, data, anchor_r, g1sb._mat_to_quat(wrist_mat_r))
        g1sb.set_g1_grip(data, model, max(p_wrap, p_pinch), side="right")

        tube_mat = csb.TEST_TUBE_ROTATION
        wrist_mat_l, anchor_l = g1sb.solve_wrist_for_object_pose(tube_mat, u_pos, g1sb.R_WRIST_TUBE, TUBE_ANCHOR_LOCAL)
        g1sb.solve_arm(ik_l, data, anchor_l, g1sb._mat_to_quat(wrist_mat_l))
        g1sb.set_g1_grip(data, model, max(u_wrap, u_pinch), side="left")

        mujoco.mj_forward(model, data)

        last_qpos_right = data.qpos[ik_r.qpos_adr].copy()
        last_qpos_left = data.qpos[ik_l.qpos_adr].copy()

        pt_r, _ = ik_r.ee_pose(data)
        pt_l, _ = ik_l.ee_pose(data)
        worst_reach_err_mm = max(worst_reach_err_mm, float(np.linalg.norm(pt_r - anchor_r)) * 1000, float(np.linalg.norm(pt_l - anchor_l)) * 1000)

        renderer.update_scene(data, camera=camera)
        pixels = renderer.render()
        path = os.path.join(frame_dir, f"frame_{frame_idx:05d}.png")
        PIL.Image.fromarray(pixels).save(path)
        frame_idx += 1
        if frame_idx % 15 == 0:
            print(f"rendered through frame {frame_idx}/{n_total_frames}", end="\r")

    print(f"\nworst-case IK reach error over the whole sequence: {worst_reach_err_mm:.1f} mm")
    print(f"rendered {frame_idx} frames to {frame_dir}, encoding with ffmpeg...")
    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(FPS),
        "-i", os.path.join(frame_dir, "frame_%05d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        out_path,
    ]
    subprocess.run(cmd, check=True)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
