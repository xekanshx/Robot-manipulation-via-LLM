"""Panda physics session with fixed RGB/depth/segmentation cameras."""
from __future__ import annotations

import time
from typing import Callable

import mujoco
import numpy as np

from llm_policy_maker.robots import build

CAMERAS = {
    "cam_left": ((-0.68, 0.48, 1.48), (-0.17, 0.12, 0.78)),
    "cam_right": ((-0.68, -0.48, 1.48), (-0.17, 0.12, 0.78)),
}
WRIST_CAMERA_POS = (0.0, 0.0, 0.035)
CAMERA_FOVY = 55.0
CONTROL_HZ = 20
TCP_LOCAL = (0.0, 0.0, 0.04)


def _look_quat(eye, target):
    back = np.asarray(eye, float) - np.asarray(target, float)
    back /= np.linalg.norm(back)
    right = np.cross((0, 0, 1), back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    mat = np.column_stack((right, up, back))
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, mat.ravel())
    return quat.tolist()


class AgentEnv:
    def __init__(self, object_id: str, *, resolution=(640, 480), video_resolution=(256, 256),
                 max_sim_seconds=30.0, recorder_hook: Callable | None = None,
                 target_xy: tuple[float, float] | None = None):
        self.object_id = object_id
        self.resolution = tuple(resolution)
        self.video_resolution = tuple(video_resolution)
        self.max_sim_seconds = float(max_sim_seconds)
        self.recorder_hook = recorder_hook

        def add_cameras(spec):
            for name, (eye, target) in CAMERAS.items():
                spec.worldbody.add_camera(name=name, pos=eye, quat=_look_quat(eye, target), fovy=CAMERA_FOVY)
            spec.body("panda_hand").add_camera(name="cam_wrist", pos=WRIST_CAMERA_POS,
                                                quat=[0, 1, 0, 0], fovy=CAMERA_FOVY)
            if target_xy is not None:
                spec.worldbody.add_geom(name="agent_target", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=[*target_xy, 0.751], size=[0.02, 0.001, 0],
                    rgba=[0.1, 0.9, 0.2, 0.8], contype=0, conaffinity=0)
            spec.visual.global_.offwidth = max(640, *self.resolution, *self.video_resolution)
            spec.visual.global_.offheight = max(480, *self.resolution, *self.video_resolution)

        self.model, self.data, self.spec = build("franka_panda", "upload_bench", object_id, add_cameras)
        self.camera_names = tuple(CAMERAS) + ("cam_wrist",)
        self._renderers = {}
        self.joints = [self.model.joint(f"panda_joint{i}").qposadr[0] for i in range(1, 8)]
        self.grip_joints = [self.model.joint(f"panda_finger_joint{i}").qposadr[0] for i in (1, 2)]
        self.object_body = self.model.body(f"uploaded_{object_id[:12]}").id
        self.hand_body = self.model.body("panda_hand").id
        self.initial_object_pos = self.data.xpos[self.object_body].copy()
        self.initial_object_quat = self.data.xquat[self.object_body].copy()
        self.start_time = float(self.data.time)
        self.ticks = 0
        self.render_seconds = 0.0

    @property
    def remaining(self):
        return max(0.0, self.max_sim_seconds - (self.data.time - self.start_time))

    def _renderer(self, resolution):
        resolution = tuple(resolution)
        if resolution not in self._renderers:
            self._renderers[resolution] = mujoco.Renderer(self.model, height=resolution[1], width=resolution[0])
        return self._renderers[resolution]

    def render(self, cam, mode="rgb", resolution=None):
        if cam not in self.camera_names:
            raise ValueError(f"unknown camera {cam!r}")
        resolution = resolution or self.resolution
        renderer = self._renderer(resolution)
        if mode == "rgb":
            renderer.disable_depth_rendering()
            renderer.disable_segmentation_rendering()
        elif mode == "depth":
            renderer.disable_segmentation_rendering()
            renderer.enable_depth_rendering()
        elif mode == "segment":
            renderer.disable_depth_rendering()
            renderer.enable_segmentation_rendering()
        else:
            raise ValueError(mode)
        start = time.perf_counter()
        renderer.update_scene(self.data, camera=cam)
        result = renderer.render().copy()
        self.render_seconds += time.perf_counter() - start
        return result

    def calibration(self, cam, resolution=None):
        width, height = resolution or self.resolution
        cid = self.model.camera(cam).id
        fy = height / (2 * np.tan(np.deg2rad(self.model.cam_fovy[cid]) / 2))
        fx = fy
        mat = np.eye(4)
        mat[:3, :3] = self.data.cam_xmat[cid].reshape(3, 3)
        mat[:3, 3] = self.data.cam_xpos[cid]
        return {"fx": float(fx), "fy": float(fy), "cx": (width-1)/2,
                "cy": (height-1)/2, "width": width, "height": height,
                "world_from_camera": mat.tolist()}

    def points(self, cam, depth=None, mask=None, frame="world"):
        depth = self.render(cam, "depth") if depth is None else depth
        height, width = depth.shape
        cal = self.calibration(cam, (width, height))
        yy, xx = np.indices(depth.shape)
        valid = np.isfinite(depth) & (depth > 0)
        if mask is not None:
            valid &= mask
        z = depth[valid]
        points = np.column_stack(((xx[valid]-cal["cx"])*z/cal["fx"],
                                  -(yy[valid]-cal["cy"])*z/cal["fy"], -z))
        if frame == "world":
            pose = np.asarray(cal["world_from_camera"])
            points = points @ pose[:3, :3].T + pose[:3, 3]
        elif frame != "camera":
            raise ValueError("frame must be world or camera")
        return points

    def state(self):
        return np.array([*self.data.qpos[self.joints], sum(self.data.qpos[self.grip_joints])], dtype=np.float32)

    def tick(self, arm_targets=None, grip_ctrl=None):
        if self.remaining < 1 / CONTROL_HZ - 1e-8:
            raise RuntimeError("budget exhausted")
        if arm_targets is not None:
            self.data.ctrl[:7] = arm_targets
        if grip_ctrl is not None:
            self.data.ctrl[7] = grip_ctrl
        action = np.array([*self.data.ctrl[:7], self.data.ctrl[7] / 255 * 0.08], dtype=np.float32)
        for _ in range(round(1 / CONTROL_HZ / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)
        self.ticks += 1
        if self.recorder_hook:
            self.recorder_hook(self, self.state(), action)

    def close(self):
        for renderer in self._renderers.values():
            renderer.close()
