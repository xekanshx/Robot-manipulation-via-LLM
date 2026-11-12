"""Record a video of TWO Shadow Hands working the chem-lab bench at once:
one hand picks up the pipette from its resting pose and carries it to a
cavity in the purple tube rack (sim/pipette_pickup_skill.py, unchanged), while
the OTHER hand simultaneously reaches into a different cavity of the same
rack, grasps the test tube already seated there, lifts it out, and holds it
upright (sim/test_tube_pickup_skill.py) -- two independent kinematic plans
replayed in parallel against a shared scene.

Each hand is its own instance of the vendored (single) Shadow Hand asset,
told apart by a body/joint-name prefix (chem_scene_builder's prefix
plumbing -- see add_bare_shadow_hand's docstring): "" for the pipette hand,
"h2_" for the test-tube hand. The test-tube hand's grasp rotation
(R_PALM_TUBE) was deliberately chosen (and confirmed directly, by rendering
this scene's "both hands carrying/holding" phase) so its forearm trails
south of the rack -- the pipette hand's own forearm trails south only
briefly, during its early PRE_GRASP reach where the two hands' palms are
still ~26cm apart; for the rest of its trajectory, once it's carrying the
pipette, its forearm swings to trailing NORTH instead (see R_PALM_TUBE's
comment), which is also when the test-tube hand is closest to the rack --
so keeping the test-tube hand's forearm on the south side keeps the two
forearms apart for the whole overlap window.

    .venv\\Scripts\\python.exe -m sim.record_dual_arm_pickup [out.mp4]
"""
import os
import subprocess
import sys
import tempfile

import mujoco
import numpy as np
import PIL.Image

import sim.chem_scene_builder as csb
import sim.pipette_pickup_skill as pipette_skill
import sim.test_tube_pickup_skill as tube_skill

FPS = 30
RACK_POS_XY = np.array([-0.12, 0.08])
PIPETTE_REST_XY = np.array([-0.05, -0.18])  # open table space south of the rack
PIPETTE_PENETRATION = -0.008                # nozzle goes 8mm below the rack's top surface


def _add_bench(spec: mujoco.MjSpec, include_tube: bool) -> None:
    """Static bench furniture common to every phase. include_tube=False once
    the test-tube hand has grasped it (it's then a fixed child of that hand
    instead of its own separate body) -- mirrors record_pipette_pickup.py's
    add_resting_pipette being skipped post-grasp."""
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
    csb.add_object(spec, "reagent_bottle", np.array([0.22, 0.12]), z)
    csb.add_object(spec, "yellow_tipbox", np.array([0.12, -0.08]), z)


def build_model(
    pipette_attached: bool,
    tube_attached: bool,
    pipette_pos: np.ndarray,
    pipette_mat: np.ndarray,
    tube_pos: np.ndarray,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """One combined scene with both hands, built fresh for each of the (up
    to) 4 (pipette_attached, tube_attached) combinations the two
    independent, differently-timed skills can be in -- cached by the caller
    (see main()), same lazy-build-per-phase pattern record_pipette_pickup.py
    uses for its single hand."""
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


def ease(t: float) -> float:
    return t * t * (3 - 2 * t)


def _sample_track(keyframes, total_duration: float) -> list[tuple]:
    """Flatten a list of (pipette or tube) Keyframes into a per-segment
    timeline: (t_start, t_end, kf_prev, kf) tuples covering [0, total_duration],
    holding at the last keyframe's pose/attached state for any time beyond
    the track's own last keyframe (so the two independently-timed skills can
    be driven off one shared clock)."""
    segments = []
    t = 0.0
    for kf_prev, kf in zip(keyframes[:-1], keyframes[1:]):
        segments.append((t, t + kf.duration_s, kf_prev, kf))
        t += kf.duration_s
    if t < total_duration:
        last = keyframes[-1]
        segments.append((t, total_duration, last, last))
    return segments


def _sample_at(segments, t_now: float):
    for t_start, t_end, kf_prev, kf in segments:
        if t_now <= t_end + 1e-9:
            span = max(t_end - t_start, 1e-9)
            frac = ease(min(max((t_now - t_start) / span, 0.0), 1.0))
            return kf_prev, kf, frac
    kf = segments[-1][3]
    return kf, kf, 0.0


def main() -> None:
    out_path = sys.argv[1] if len(sys.argv) > 1 else "dual_arm_pickup.mp4"
    z = csb.TABLE_HEIGHT

    half_extents, _ = csb.object_footprint("purple_tube_rack")
    top_z = z + 2 * half_extents[2]
    cavity_xy = RACK_POS_XY + np.array([0.35 * half_extents[0], 0.4 * half_extents[1]])
    pipette_target_tip = np.array([cavity_xy[0], cavity_xy[1], top_z + PIPETTE_PENETRATION])

    pipette_kfs = pipette_skill.plan_pickup_and_deliver(PIPETTE_REST_XY, pipette_target_tip)
    tube_kfs = tube_skill.plan_pickup_and_hold(RACK_POS_XY)

    total_duration = max(sum(k.duration_s for k in pipette_kfs), sum(k.duration_s for k in tube_kfs))
    pipette_segments = _sample_track(pipette_kfs, total_duration)
    tube_segments = _sample_track(tube_kfs, total_duration)

    camera = mujoco.MjvCamera()
    camera.lookat = [-0.1, 0.0, 0.85]
    camera.distance = 1.45
    camera.azimuth = 100
    camera.elevation = -32

    frame_dir = tempfile.mkdtemp(prefix="dual_arm_frames_")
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
