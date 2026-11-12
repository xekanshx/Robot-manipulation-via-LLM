"""Record sim/pipette_bottle_tube_skill.py's 3-phase choreography on the
chem-lab bench: pipette hand dips into the open reagent bottle, the
test-tube hand then picks up the test tube, then the pipette hand dips into
the now-held test tube. Both Shadow Hands share one scene (same two-hand-
instance plumbing as sim/record_dual_arm_pickup.py, prefix="" for the
pipette hand, "h2_" for the test-tube hand) -- this module is purely the
rendering driver: scene layout + per-frame playback, no choreography/
keyframe-planning logic of its own (that's the skill module's job, same
division as record_dual_arm_pickup.py vs. pipette_pickup_skill.py /
test_tube_pickup_skill.py).

    .venv\\Scripts\\python.exe -m sim.record_pipette_bottle_then_tube [out.mp4]
"""
import os
import subprocess
import sys
import tempfile

import mujoco
import numpy as np
import PIL.Image

import sim.chem_scene_builder as csb
import sim.pipette_bottle_tube_skill as choreography
import sim.pipette_pickup_skill as pipette_skill
from sim.record_dual_arm_pickup import _sample_at, _sample_track

FPS = 30
RACK_POS_XY = np.array([-0.12, 0.08])
PIPETTE_REST_XY = np.array([-0.05, -0.18])   # open table space south of the rack
BOTTLE_OPEN_XY = np.array([0.08, -0.12])     # within easy reach of PIPETTE_REST_XY, clear of the rack/tipbox


def _add_bench(spec: mujoco.MjSpec, include_tube: bool) -> None:
    """Static bench furniture. include_tube=False once the test-tube hand
    has grasped it (fixed child of that hand instead of its own body) --
    same pattern record_dual_arm_pickup.py's _add_bench uses."""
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
    csb.add_object(spec, "reagent_bottle", np.array([0.22, 0.12]), z)
    csb.add_object(spec, "yellow_tipbox", np.array([0.12, -0.08]), z)


def build_model(
    pipette_attached: bool,
    tube_attached: bool,
    pipette_pos: np.ndarray,
    pipette_mat: np.ndarray,
    tube_pos: np.ndarray,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    spec = mujoco.MjSpec()
    _add_bench(spec, include_tube=not tube_attached)

    if not pipette_attached:
        csb.add_resting_pipette(spec, PIPETTE_REST_XY)
    forearm1_pos, forearm1_rot = csb.forearm_pose_for_pipette_pose(pipette_mat, pipette_pos)
    if pipette_attached:
        csb.attach_hand_with_pipette(spec, forearm1_pos, csb._mat_to_quat(forearm1_rot), prefix="")
    else:
        csb.add_bare_shadow_hand(spec, forearm1_pos, csb._mat_to_quat(forearm1_rot), prefix="")

    tube_mat = csb.TEST_TUBE_ROTATION
    forearm2_pos, forearm2_rot = csb.forearm_pose_for_tube_pose(tube_mat, tube_pos)
    if tube_attached:
        csb.attach_hand_with_tube(spec, forearm2_pos, csb._mat_to_quat(forearm2_rot), prefix="h2_")
    else:
        csb.add_bare_shadow_hand(spec, forearm2_pos, csb._mat_to_quat(forearm2_rot), prefix="h2_")

    model = spec.compile()
    return model, mujoco.MjData(model)


def main() -> None:
    out_path = sys.argv[1] if len(sys.argv) > 1 else "pipette_bottle_then_tube.mp4"

    pipette_kfs, tube_kfs = choreography.plan_pipette_bottle_then_tube(
        PIPETTE_REST_XY, RACK_POS_XY, BOTTLE_OPEN_XY,
    )

    total_duration = max(
        sum(k.duration_s for k in pipette_kfs),
        sum(k.duration_s for k in tube_kfs),
    )
    pipette_segments = _sample_track(pipette_kfs, total_duration)
    tube_segments = _sample_track(tube_kfs, total_duration)

    camera = mujoco.MjvCamera()
    camera.lookat = [0.0, -0.02, 0.85]
    camera.distance = 1.55
    camera.azimuth = 95
    camera.elevation = -30

    frame_dir = tempfile.mkdtemp(prefix="pipette_bottle_tube_frames_")
    frame_idx = 0
    n_total_frames = max(1, round(total_duration * FPS))

    model_cache: dict[tuple[bool, bool], tuple] = {}

    def get_model(pipette_attached, tube_attached, pipette_pos, pipette_mat, tube_pos):
        key = (pipette_attached, tube_attached)
        if key not in model_cache:
            model, data = build_model(pipette_attached, tube_attached, pipette_pos, pipette_mat, tube_pos)
            renderer = mujoco.Renderer(model, height=720, width=960)
            model_cache[key] = (model, data, renderer)
        return model_cache[key]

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

        model, data, renderer = get_model(pipette_attached, tube_attached, p_pos, p_mat, u_pos)

        forearm1_pos, forearm1_rot = csb.forearm_pose_for_pipette_pose(p_mat, p_pos)
        forearm1 = model.body("rh_forearm").id
        model.body_pos[forearm1] = forearm1_pos
        model.body_quat[forearm1] = csb._mat_to_quat(forearm1_rot)
        csb.set_grip_curl(data, model, p_wrap, p_pinch, prefix="")

        tube_mat = csb.TEST_TUBE_ROTATION
        forearm2_pos, forearm2_rot = csb.forearm_pose_for_tube_pose(tube_mat, u_pos)
        forearm2 = model.body("h2_rh_forearm").id
        model.body_pos[forearm2] = forearm2_pos
        model.body_quat[forearm2] = csb._mat_to_quat(forearm2_rot)
        csb.set_grip_curl(data, model, u_wrap, u_pinch, prefix="h2_",
                           wrap_curl=csb.TUBE_WRAP_CURL, pinch_curl=csb.TUBE_PINCH_CURL,
                           digits=csb.TUBE_PINCH_DIGITS)

        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=camera)
        pixels = renderer.render()
        path = os.path.join(frame_dir, f"frame_{frame_idx:05d}.png")
        PIL.Image.fromarray(pixels).save(path)
        frame_idx += 1
        if frame_idx % 15 == 0:
            print(f"rendered through frame {frame_idx}/{n_total_frames}", end="\r")

    print(f"\nrendered {frame_idx} frames to {frame_dir}, encoding with ffmpeg...")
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
