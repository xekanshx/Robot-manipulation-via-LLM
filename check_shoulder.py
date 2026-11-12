import mujoco
import numpy as np
import sim.g1_scene_builder as g1sb

spec = mujoco.MjSpec()
g1sb._attach_fixed_g1(spec, pelvis_pos=g1sb.DUAL_ARM_PELVIS_POS)
model = spec.compile()
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
print("right shoulder:", data.body("g1_right_shoulder_pitch_link").xpos)
print("left shoulder:", data.body("g1_left_shoulder_pitch_link").xpos)
print("right wrist home:", data.body("g1_right_wrist_yaw_link").xpos)
