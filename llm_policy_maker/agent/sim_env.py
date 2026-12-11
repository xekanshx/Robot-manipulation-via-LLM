"""Robot physics session with fixed RGB/depth/segmentation cameras (any robot with a binding)."""
from __future__ import annotations

import time
from typing import Callable

import mujoco
import numpy as np

from llm_policy_maker import profiles
from llm_policy_maker.bench import body_name, display_names
from llm_policy_maker.robots import build
from llm_policy_maker.uploads import read_object

CAMERAS = {
    "cam_left": ((-0.68, 0.48, 1.48), (-0.17, 0.12, 0.78)),
    "cam_right": ((-0.68, -0.48, 1.48), (-0.17, 0.12, 0.78)),
}
WRIST_CAMERA_POS = (0.0, 0.0, 0.035)
CAMERA_FOVY = 55.0
CONTROL_HZ = 20
ROBOT_ID = "franka_panda"  # the default robot
PROFILE = profiles.get(ROBOT_ID)
# The Panda's TCP is the finger-pad centre (2026-12-10; was 4 cm below the hand, 63 mm above the pads).
TCP_LOCAL = PROFILE.tcp_local
# Before the first observation the table runs with the robot held still until
# every movable object is at rest (an unstable pose shows up here, not mid-task).
SETTLE_MIN_S = 0.3
SETTLE_MAX_S = 2.0
SETTLE_SPEED_M_S = 0.005
SETTLE_SPIN_RAD_S = 0.05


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


def entered_mass_g(inst: dict) -> float | None:
    """A bench instance's mass as the user entered it: the placement override, else the
    upload's mass scaled with the placement size (uploads.placement_mass, in grams)."""
    p = inst["placement"]
    if p.get("mass_g") is not None:
        return float(p["mass_g"])
    try:
        meta = read_object(inst["object_id"])
    except Exception:  # noqa: BLE001 - an object without metadata has no entered mass
        return None
    return float(meta["mass_g"]) * (float(p["size_mm"]) / float(meta["longest_mm"])) ** 3


class AgentEnv:
    def __init__(self, object_id: str | None = None, *, resolution=(640, 480), video_resolution=(256, 256),
                 max_sim_seconds=30.0, recorder_hook: Callable | None = None,
                 target_xy: tuple[float, float] | None = None,
                 bench: list[dict] | None = None, target_iid: str | None = None,
                 robot_id: str = ROBOT_ID):
        """`robot_id`: any robot with an agent binding (agent/bindings.py).
        Either one legacy object (`object_id`, body uploaded_<id12>) or the
        saved upload-bench layout (`bench` instances, bodies bench_<iid>).
        `target_iid` names the bench object the privileged checker watches;
        without it (a free-form command) there is no tracked object."""
        if (object_id is None) == (bench is None):
            raise ValueError("give exactly one of object_id or bench")
        self.object_id = object_id
        self.resolution = tuple(resolution)
        self.video_resolution = tuple(video_resolution)
        self.max_sim_seconds = float(max_sim_seconds)
        self.recorder_hook = recorder_hook
        self.robot_id = robot_id
        from .bindings import BINDINGS
        if robot_id not in BINDINGS:
            raise ValueError(f"no agent SDK binding for robot {robot_id!r}")
        wrist = BINDINGS[robot_id].wrist_camera

        def add_cameras(spec):
            for name, (eye, target) in CAMERAS.items():
                spec.worldbody.add_camera(name=name, pos=eye, quat=_look_quat(eye, target), fovy=CAMERA_FOVY)
            if wrist is not None:
                spec.body(wrist[0]).add_camera(name="cam_wrist", pos=list(wrist[1]),
                                               quat=list(wrist[2]), fovy=CAMERA_FOVY)
            if target_xy is not None:
                spec.worldbody.add_geom(name="agent_target", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=[*target_xy, 0.751], size=[0.02, 0.001, 0],
                    rgba=[0.1, 0.9, 0.2, 0.8], contype=0, conaffinity=0)
            spec.visual.global_.offwidth = max(640, *self.resolution, *self.video_resolution)
            spec.visual.global_.offheight = max(480, *self.resolution, *self.video_resolution)

        if bench is None:
            self.model, self.data, self.spec = build(robot_id, "upload_bench", object_id, add_cameras)
            meta = read_object(object_id)
            object_names = {f"uploaded_{object_id[:12]}": meta["name"]}
            object_mass_g = {f"uploaded_{object_id[:12]}": float(meta["mass_g"])}
            target_body = f"uploaded_{object_id[:12]}"
        else:
            self.model, self.data, self.spec = build(robot_id, "upload_bench", None, add_cameras,
                                                     bench=bench)
            names = display_names(bench)
            object_names = {body_name(inst["iid"]): names[inst["iid"]] for inst in bench}
            object_mass_g = {body_name(inst["iid"]): entered_mass_g(inst) for inst in bench}
            target_body = body_name(target_iid) if target_iid else None
        # Movable objects on the table: body name -> name shown to the agent.
        self.object_names = object_names
        # The mass the user entered at upload (or the per-placement override), in grams. Cameras
        # can't weigh things; skill limits (learned_skills.check_accepts) use this number.
        self.object_mass_g = object_mass_g
        self.object_bodies = [self.model.body(n).id for n in object_names]
        self.camera_names = tuple(CAMERAS) + (("cam_wrist",) if wrist is not None else ())
        self._renderers = {}
        from .bindings import make_binding
        self.binding = make_binding(robot_id, self.model, self.data)
        if hasattr(self.binding, "set_targets"):
            self.binding.set_targets(self.object_bodies)
        self.object_body = self.model.body(target_body).id if target_body else None
        self.binding.prepare(self.data)
        self.settle_report = self._settle()
        # Every movable object's resting orientation (checkers: did it tip?).
        self.initial_quats = {b: self.data.xquat[b].copy() for b in self.object_bodies}
        # ... and where it rested (plan goals: was it lifted?).
        self.initial_positions = {b: self.data.xpos[b].copy() for b in self.object_bodies}
        if self.object_body is not None:
            self.initial_object_pos = self.data.xpos[self.object_body].copy()
            self.initial_object_quat = self.data.xquat[self.object_body].copy()
        self.start_time = float(self.data.time)
        self.ticks = 0
        self.render_seconds = 0.0

    def _settle(self) -> dict:
        """Step physics with the robot holding its pose until the objects rest.
        Returns the settle time and every object that moved more than 5 mm or
        tipped more than 5 degrees (e.g. a mug saved in an unstable pose)."""
        start = {b: (self.data.xpos[b].copy(), self.data.xmat[b].reshape(3, 3)[:, 2].copy())
                 for b in self.object_bodies}
        dofs = [self.model.jnt_dofadr[self.model.body_jntadr[b]] for b in self.object_bodies
                if self.model.body_jntadr[b] >= 0]
        steps_per_check = round(0.05 / self.model.opt.timestep)
        t0 = self.data.time
        while True:
            for _ in range(steps_per_check):
                mujoco.mj_step(self.model, self.data)
            elapsed = self.data.time - t0
            resting = all(np.linalg.norm(self.data.qvel[d:d+3]) < SETTLE_SPEED_M_S
                          and np.linalg.norm(self.data.qvel[d+3:d+6]) < SETTLE_SPIN_RAD_S for d in dofs)
            if (elapsed >= SETTLE_MIN_S and resting) or elapsed >= SETTLE_MAX_S:
                break
        moved = []
        for b, (pos, up) in start.items():
            shift = float(np.linalg.norm(self.data.xpos[b] - pos))
            tilt = float(np.degrees(np.arccos(np.clip(up @ self.data.xmat[b].reshape(3, 3)[:, 2], -1, 1))))
            if shift > 0.005 or tilt > 5:
                moved.append({"name": self.object_names[self.model.body(b).name],
                              "shift_mm": round(shift * 1000, 1), "tilt_deg": round(tilt, 1)})
        return {"seconds": round(float(elapsed), 2), "at_rest": bool(resting), "moved": moved}

    def is_object(self, body_name: str) -> bool:
        return body_name in self.object_names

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

    @property
    def joints(self):
        """qpos addresses of the active arm's joints."""
        return self.binding.arm_qadr

    def state(self):
        return self.binding.state(self.data)

    def tick(self, arm_targets=None, grip_ctrl=None):
        if self.remaining < 1 / CONTROL_HZ - 1e-8:
            raise RuntimeError("budget exhausted")
        b = self.binding
        if arm_targets is not None:
            self.data.ctrl[b.arm_act] = arm_targets
        if grip_ctrl is not None:
            b.apply_grip(self.data, grip_ctrl)
        action = b.action(self.data)
        for _ in range(round(1 / CONTROL_HZ / self.model.opt.timestep)):
            b.substep(self.data)
            mujoco.mj_step(self.model, self.data)
        self.ticks += 1
        if self.recorder_hook:
            self.recorder_hook(self, self.state(), action)

    def close(self):
        for renderer in self._renderers.values():
            renderer.close()
