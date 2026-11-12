"""Record a video of the Shadow Hand picking up the pipette from its natural
resting pose on the table, gripping it the way we decided (sim/chem_scene_
builder.py's PIPETTE_GRASP_ANCHOR_Z / _WRAP_CURL / _PINCH_CURL), carrying it
to a target cavity in the (2x-scaled) purple tube rack, dipping the tip in,
and lifting back above -- using sim/pipette_pickup_skill.py's generic
pickup-and-deliver plan (works for any rest position / any target, not
hardcoded to one spot).

    .venv\\Scripts\\python.exe -m sim.record_pipette_pickup [out.mp4]
"""
import os
import subprocess
import sys
import tempfile

import mujoco
import numpy as np
import PIL.Image

import sim.chem_scene_builder as csb
import sim.pipette_pickup_skill as skill

FPS = 30
RACK_POS_XY = np.array([-0.12, 0.08])
REST_XY = np.array([-0.05, -0.18])  # open table space, away from every other object
PENETRATION = -0.008               # nozzle goes 8mm below the rack's top surface


def _add_bench(spec: mujoco.MjSpec) -> None:
    spec.option.timestep = 0.002
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    spec.worldbody.add_light(name="overhead", pos=[0.0, 0.0, 2.0], dir=[0.0, 0.0, -1.0], diffuse=[0.8, 0.8, 0.8])
    csb.add_table(spec)
    z = csb.TABLE_HEIGHT
    csb.add_object(spec, "purple_tube_rack", RACK_POS_XY, z)
    tube_xy, tube_floor_z = csb.tube_rack_cavity_world_pose(RACK_POS_XY)
    csb.add_object(spec, "test_tube", tube_xy, tube_floor_z, freejoint=True)
    csb.add_object(spec, "reagent_bottle", np.array([0.22, 0.12]), z)
    csb.add_object(spec, "yellow_tipbox", np.array([0.12, -0.08]), z)


def build_bare_model(initial_pos: np.ndarray, initial_mat: np.ndarray) -> tuple[mujoco.MjModel, mujoco.MjData]:
    spec = mujoco.MjSpec()
    _add_bench(spec)
    csb.add_resting_pipette(spec, REST_XY)
    forearm_pos, forearm_rot = csb.forearm_pose_for_pipette_pose(initial_mat, initial_pos)
    csb.add_bare_shadow_hand(spec, forearm_pos, csb._mat_to_quat(forearm_rot))
    model = spec.compile()
    return model, mujoco.MjData(model)


def build_attached_model(initial_pos: np.ndarray, initial_mat: np.ndarray) -> tuple[mujoco.MjModel, mujoco.MjData]:
    spec = mujoco.MjSpec()
    _add_bench(spec)
    # attach_hand_with_pipette (not add_shadow_hand_holding_pipette, which
    # always bakes in the fixed nozzle-down orientation) so the hand-off
    # frame, where the pipette is still in its RESTING orientation with the
    # grip just closed, renders correctly.
    forearm_pos, forearm_rot = csb.forearm_pose_for_pipette_pose(initial_mat, initial_pos)
    csb.attach_hand_with_pipette(spec, forearm_pos, csb._mat_to_quat(forearm_rot))
    model = spec.compile()
    return model, mujoco.MjData(model)


def ease(t: float) -> float:
    return t * t * (3 - 2 * t)


def render_hold(renderer, camera, model, data, forearm_id, pos, mat, wrap, pinch, frame_dir, frame_idx, n_frames):
    forearm_pos, forearm_rot = csb.forearm_pose_for_pipette_pose(mat, pos)
    model.body_pos[forearm_id] = forearm_pos
    model.body_quat[forearm_id] = csb._mat_to_quat(forearm_rot)
    csb.set_grip_curl(data, model, wrap, pinch)
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera=camera)
    pixels = renderer.render()
    for _ in range(n_frames):
        path = os.path.join(frame_dir, f"frame_{frame_idx:05d}.png")
        PIL.Image.fromarray(pixels).save(path)
        frame_idx += 1
    return frame_idx


def main() -> None:
    out_path = sys.argv[1] if len(sys.argv) > 1 else "pipette_pickup.mp4"
    z = csb.TABLE_HEIGHT
    half_extents, _ = csb.object_footprint("purple_tube_rack")
    top_z = z + 2 * half_extents[2]
    cavity_xy = RACK_POS_XY + np.array([0.35 * half_extents[0], 0.4 * half_extents[1]])
    target_tip_world = np.array([cavity_xy[0], cavity_xy[1], top_z + PENETRATION])

    keyframes = skill.plan_pickup_and_deliver(REST_XY, target_tip_world)

    camera = mujoco.MjvCamera()
    camera.lookat = [-0.05, 0.0, 0.85]
    camera.distance = 1.35
    camera.azimuth = 100
    camera.elevation = -34

    frame_dir = tempfile.mkdtemp(prefix="pipette_frames_")
    frame_idx = 0

    # --- static bare-hand "arrival" hold (keyframes[0]) ---
    bare_model, bare_data = build_bare_model(keyframes[0].pipette_world_pos, keyframes[0].pipette_world_mat)
    bare_forearm_id = bare_model.body("rh_forearm").id
    bare_renderer = mujoco.Renderer(bare_model, height=720, width=960)
    n_hold = max(1, round(keyframes[0].duration_s * FPS))
    frame_idx = render_hold(
        bare_renderer, camera, bare_model, bare_data, bare_forearm_id,
        keyframes[0].pipette_world_pos, keyframes[0].pipette_world_mat,
        keyframes[0].wrap_frac, keyframes[0].pinch_frac, frame_dir, frame_idx, n_hold,
    )

    # Each segment (keyframes[i-1] -> keyframes[i]) is rendered with the
    # bare model for as long as the target keyframe is still un-grasped
    # (attached=False), then switches permanently to the attached model the
    # moment a keyframe says attached=True -- built lazily, from the
    # segment's own starting pose, so the hand-off frame lines up exactly
    # (both models solve the same forearm pose from the same
    # pipette_world_mat/pos, see forearm_pose_for_pipette_pose).
    att_model = att_data = att_forearm_id = att_renderer = None

    for kf_prev, kf in zip(keyframes[:-1], keyframes[1:]):
        if kf.attached and att_model is None:
            att_model, att_data = build_attached_model(kf_prev.pipette_world_pos, kf_prev.pipette_world_mat)
            att_forearm_id = att_model.body("rh_forearm").id
            att_renderer = mujoco.Renderer(att_model, height=720, width=960)

        if kf.attached:
            model, data, forearm_id, renderer = att_model, att_data, att_forearm_id, att_renderer
        else:
            model, data, forearm_id, renderer = bare_model, bare_data, bare_forearm_id, bare_renderer

        n_frames = max(1, round(kf.duration_s * FPS))
        for i in range(n_frames):
            t = ease((i + 1) / n_frames)
            mat = skill.slerp_rotation(kf_prev.pipette_world_mat, kf.pipette_world_mat, t)
            pos = kf_prev.pipette_world_pos + (kf.pipette_world_pos - kf_prev.pipette_world_pos) * t
            wrap = kf_prev.wrap_frac + (kf.wrap_frac - kf_prev.wrap_frac) * t
            pinch = kf_prev.pinch_frac + (kf.pinch_frac - kf_prev.pinch_frac) * t

            forearm_pos, forearm_rot = csb.forearm_pose_for_pipette_pose(mat, pos)
            model.body_pos[forearm_id] = forearm_pos
            model.body_quat[forearm_id] = csb._mat_to_quat(forearm_rot)
            csb.set_grip_curl(data, model, wrap, pinch)
            mujoco.mj_forward(model, data)

            renderer.update_scene(data, camera=camera)
            pixels = renderer.render()
            path = os.path.join(frame_dir, f"frame_{frame_idx:05d}.png")
            PIL.Image.fromarray(pixels).save(path)
            frame_idx += 1
        print(f"rendered through frame {frame_idx}", end="\r")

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
