import numpy as np
import mujoco
import sim.chem_scene_builder as csb
import sim.g1_scene_builder as g1sb
import sim.g1_pipette_pickup_skill as g1pick
import sim.pipette_pickup_skill as pipette_skill
from sim.record_dual_arm_pickup import _sample_at, _sample_track
from sim.record_g1_pipette_bottle_then_tube import (
    RACK_POS_XY, PIPETTE_REST_XY, BOTTLE_OPEN_XY, PIPETTE_ANCHOR_LOCAL, TUBE_ANCHOR_LOCAL, build_model, FPS,
)

pipette_kfs, tube_kfs = g1pick.plan_pipette_bottle_then_tube_vertical(PIPETTE_REST_XY, RACK_POS_XY, BOTTLE_OPEN_XY)
total_duration = max(sum(k.duration_s for k in pipette_kfs), sum(k.duration_s for k in tube_kfs))
pipette_segments = _sample_track(pipette_kfs, total_duration)
tube_segments = _sample_track(tube_kfs, total_duration)

last_qpos_right = g1sb.HOME_QPOS_RIGHT.copy()
last_qpos_left = g1sb.HOME_QPOS_LEFT.copy()
model_cache = {}

def get_model(pipette_attached, tube_attached):
    key = (pipette_attached, tube_attached)
    if key not in model_cache:
        model, data = build_model(pipette_attached, tube_attached)
        ik_r = g1sb.make_arm_ik(model, side="right")
        ik_l = g1sb.make_arm_ik(model, side="left")
        data.qpos[ik_r.qpos_adr] = last_qpos_right
        data.qpos[ik_l.qpos_adr] = last_qpos_left
        mujoco.mj_forward(model, data)
        model_cache[key] = (model, data, ik_r, ik_l)
    return model_cache[key]

orig_solve_arm = g1sb.solve_arm
def traced_solve_arm(ik, data, target_pos, target_quat):
    warm = ik.current_qpos(data).copy()
    out = orig_solve_arm(ik, data, target_pos, target_quat)
    jump = np.linalg.norm(out - warm)
    pt, _ = ik.ee_pose(data)
    err = np.linalg.norm(pt - target_pos) * 1000
    return out, jump, err
g1sb.solve_arm = traced_solve_arm

n_total_frames = max(1, round(total_duration * FPS))
for i in range(min(15, n_total_frames)):
    t_now = i / FPS
    p_prev, p_kf, p_t = _sample_at(pipette_segments, t_now)
    p_mat = pipette_skill.slerp_rotation(p_prev.pipette_world_mat, p_kf.pipette_world_mat, p_t)
    p_pos = p_prev.pipette_world_pos + (p_kf.pipette_world_pos - p_prev.pipette_world_pos) * p_t
    pipette_attached = p_kf.attached

    u_prev, u_kf, u_t = _sample_at(tube_segments, t_now)
    u_pos = u_prev.tube_world_pos + (u_kf.tube_world_pos - u_prev.tube_world_pos) * u_t
    tube_attached = u_kf.attached

    model, data, ik_r, ik_l = get_model(pipette_attached, tube_attached)

    wrist_mat_r, anchor_r = g1sb.solve_wrist_for_object_pose(p_mat, p_pos, g1sb.R_WRIST_PIPETTE, PIPETTE_ANCHOR_LOCAL)
    qpos_r, jump_r, err_r = traced_solve_arm(ik_r, data, anchor_r, g1sb._mat_to_quat(wrist_mat_r))
    g1sb.set_g1_grip(data, model, 0.0, side="right")

    tube_mat = csb.TEST_TUBE_ROTATION
    wrist_mat_l, anchor_l = g1sb.solve_wrist_for_object_pose(tube_mat, u_pos, g1sb.R_WRIST_TUBE, TUBE_ANCHOR_LOCAL)
    qpos_l, jump_l, err_l = traced_solve_arm(ik_l, data, anchor_l, g1sb._mat_to_quat(wrist_mat_l))
    g1sb.set_g1_grip(data, model, 0.0, side="left")

    mujoco.mj_forward(model, data)
    print(f"frame {i} t={t_now:.2f} right: err={err_r:.1f}mm jump={jump_r:.2f} | left: err={err_l:.1f}mm jump={jump_l:.2f} | pipette_target={p_pos}")
