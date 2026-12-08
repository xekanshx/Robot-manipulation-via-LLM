"""Small camera-first robot SDK exposed to generated Python."""
from __future__ import annotations

import io
import base64
from pathlib import Path

import imageio.v3 as iio
import mujoco
import numpy as np

from sim.arm_ik import ArmIK
from .sim_env import CONTROL_HZ, TCP_LOCAL


class MotionRefused(RuntimeError):
    """A requested trajectory failed safety checks before live motion began."""


class AgentSDK:
    def __init__(self, env, memory_dir="agent_memory", *, memory_writes=True, capture_images=True):
        self.env = env
        self.memory_dir = Path(memory_dir)
        self.images = []
        self.memory_writes = memory_writes
        self.capture_images = capture_images
        self.done_decision = None
        self.ik = ArmIK(env.model, [f"panda_joint{i}" for i in range(1, 8)],
                        "panda_hand", TCP_LOCAL, env.data.qpos[env.joints].copy())
        self.work = mujoco.MjData(env.model)

    def _image(self, array, caption=""):
        array = np.asarray(array)
        if array.dtype != np.uint8:
            a = array.astype(float)
            lo, hi = np.nanpercentile(a, [2, 98])
            array = (255 * np.clip((a-lo)/(hi-lo+1e-9), 0, 1)).astype(np.uint8)
        if array.ndim == 2:
            array = np.repeat(array[:, :, None], 3, axis=2)
        encoded = base64.b64encode(iio.imwrite("<bytes>", array, extension=".png")).decode("ascii")
        if self.capture_images:
            self.images.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": encoded}})
        return {"caption": caption, "shape": list(array.shape)}

    def observe(self):
        """Return robot joints, world TCP pose, gripper width, time and three RGB views."""
        for cam in self.env.camera_names:
            self._image(self.env.render(cam), cam)
        pos, quat = self.ik.ee_pose(self.env.data)
        return {"joints": self.env.data.qpos[self.env.joints].tolist(),
                "tcp": {"pos": pos.tolist(), "quat": quat.tolist()},
                "gripper_opening_m": float(sum(self.env.data.qpos[self.env.grip_joints])),
                "time_used_s": float(self.env.data.time-self.env.start_time),
                "remaining_s": self.env.remaining, "images": list(self.env.camera_names)}

    def rgb(self, cam):
        """Return a camera RGB image as an HxWx3 numpy array."""
        return self.env.render(cam)

    def depth(self, cam):
        """Return metric camera depth as an HxW numpy array."""
        return self.env.render(cam, "depth")

    def calibration(self):
        """Return intrinsics and world-from-camera extrinsics for each camera."""
        return {cam: self.env.calibration(cam) for cam in self.env.camera_names}

    def segment(self, cam):
        """Return body-name labels for each pixel, using renderer geom segmentation."""
        seg = self.env.render(cam, "segment")
        names = np.full(seg.shape[:2], "background", dtype=object)
        for gid in np.unique(seg[:, :, 0]):
            if gid >= 0:
                names[seg[:, :, 0] == gid] = self.env.model.body(self.env.model.geom_bodyid[gid]).name
        return names

    def cloud(self, cams=None, frame="world"):
        """Return fused (Nx3 points, Nx3 RGB colors) from rendered depth and RGB."""
        cams = self.env.camera_names if cams is None else ([cams] if isinstance(cams, str) else cams)
        points, colors = [], []
        for cam in cams:
            d = self.depth(cam)
            rgb = self.rgb(cam)
            valid = np.isfinite(d) & (d > 0)
            points.append(self.env.points(cam, d, frame=frame))
            colors.append(rgb[valid])
        return np.concatenate(points), np.concatenate(colors)

    def objects(self):
        """Visible bodies from rendered geom IDs. The perfect segmenter label is the one deliberate perception privilege."""
        groups = {}
        for cam in self.env.camera_names:
            seg = self.env.render(cam, "segment")[:, :, 0]
            dep = self.depth(cam)
            for gid in np.unique(seg):
                if gid < 0:
                    continue
                body = self.env.model.body(self.env.model.geom_bodyid[gid]).name
                if body.startswith("panda_") or body in ("world", "floor", "robot_pedestal"):
                    continue
                mask = seg == gid
                pts = self.env.points(cam, dep, mask)
                if len(pts):
                    item = groups.setdefault(body, {"points": [], "counts": {}})
                    item["points"].append(pts)
                    count = item["counts"].setdefault(cam, {"pixels": 0, "points": 0})
                    count["pixels"] += int(np.count_nonzero(mask))
                    count["points"] += len(pts)
        result = []
        for name, item in groups.items():
            pts = np.concatenate(item["points"])
            # Transparent marker pixels can alias a mesh segid at their edge.
            # Keep the visible object cluster without relying on true bounds.
            if name.startswith("uploaded_") and len(pts) > 10:
                median = np.median(pts, axis=0)
                distances = np.linalg.norm(pts-median, axis=1)
                radius = max(.035, 3*np.median(distances))
                pts = pts[distances <= radius]
            # Downsample before covariance to keep even the table inexpensive.
            sampled = pts[::max(1, len(pts)//20000)]
            center = (np.min(pts, axis=0)+np.max(pts, axis=0))/2
            _, axes = np.linalg.eigh(np.cov(sampled.T))
            result.append({"label": name, "counts": item["counts"], "points": len(pts),
                           "centroid": center.tolist(), "extents": np.ptp(pts, axis=0).tolist(),
                           "min_z": float(np.min(pts[:, 2])), "max_z": float(np.max(pts[:, 2])),
                           "principal_axes": axes[:, ::-1].T.tolist()})
        return result

    def show(self, image_or_array, caption=""):
        """Attach an image or annotated crop to the current tool result."""
        return self._image(image_or_array, caption)

    def _plan(self, waypoints):
        q0 = self.env.data.qpos[self.env.joints].copy()
        self.work.qpos[:] = self.env.data.qpos
        self.work.qvel[:] = 0
        mujoco.mj_forward(self.env.model, self.work)
        plans = []
        prev_t, prev_q = 0.0, q0
        for waypoint in waypoints:
            t = float(waypoint["t"])
            if not np.isfinite(t) or t <= prev_t:
                raise MotionRefused("waypoint times must increase")
            if round((t-prev_t)*CONTROL_HZ) < 1:
                raise MotionRefused("waypoint duration below one control tick")
            pos = np.asarray(waypoint["pos"], float)
            if pos.shape != (3,) or not np.isfinite(pos).all():
                raise MotionRefused("invalid target position")
            quat = waypoint.get("quat")
            if quat is not None:
                quat = np.asarray(quat, float)
            if "yaw" in waypoint:
                if quat is None:
                    quat = self.ik.ee_pose(self.work)[1]
                half = float(waypoint["yaw"])/2
                turn = np.array([np.cos(half), 0, 0, np.sin(half)])
                rotated = np.empty(4)
                mujoco.mju_mulQuat(rotated, turn, quat)
                quat = rotated
            q = self.ik.solve(self.work, pos, quat, max_iters=100, tol=1e-3)
            reached, _ = self.ik.ee_pose(self.work)
            if np.linalg.norm(reached-pos) > 0.003:
                raise MotionRefused(f"unreachable target {pos.tolist()} (error {np.linalg.norm(reached-pos):.3f} m)")
            if quat is not None:
                _, reached_quat = self.ik.ee_pose(self.work)
                angular_error = 2*np.arccos(np.clip(abs(np.dot(reached_quat, quat)), 0, 1))
                if angular_error > .05:
                    raise MotionRefused(f"unreachable orientation (error {angular_error:.3f} rad)")
            if np.any(q < self.ik.jnt_range[:, 0]+1e-5) or np.any(q > self.ik.jnt_range[:, 1]-1e-5):
                raise MotionRefused("joint limit")
            # Quintic interpolation peaks at 1.875 times its average slope.
            if 1.875*np.max(np.abs(q-prev_q))/(t-prev_t) > 2.0:
                raise MotionRefused("joint speed limit")
            if "gripper" in waypoint:
                self._grip_ctrl(waypoint["gripper"])
            plans.append((t, q.copy(), waypoint.get("gripper"), bool(waypoint.get("allow_object_contact", False))))
            prev_t, prev_q = t, q
        actual_duration = sum(round((p[0]-(plans[i-1][0] if i else 0))*CONTROL_HZ)
                              for i, p in enumerate(plans))/CONTROL_HZ
        if actual_duration > self.env.remaining + 1e-8:
            raise MotionRefused("budget exhausted")
        return plans

    def preview(self, waypoints):
        """Check IK, limits and speed without moving; return a per-waypoint report."""
        reports = []
        for i in range(len(waypoints)):
            try:
                self._plan(waypoints[:i+1])
                reports.append({"ok": True})
            except (MotionRefused, ValueError, KeyError) as exc:
                reports.append({"ok": False, "reason": str(exc)})
                return {"ok": False, "reason": str(exc), "per_waypoint": reports}
        return {"ok": True, "reason": "", "per_waypoint": reports}

    def check_collision(self, waypoints):
        """Check planned robot/table, robot/object and self contacts in copied kinematics."""
        plans = self._plan(waypoints)
        copy = mujoco.MjData(self.env.model)
        copy.qpos[:] = self.env.data.qpos
        initial_tcp, _ = self.ik.ee_pose(self.env.data)
        object_adr = self.env.model.jnt_qposadr[self.env.model.body_jntadr[self.env.object_body]]
        carried = any(self.env.object_body in (self.env.model.geom_bodyid[c.geom1], self.env.model.geom_bodyid[c.geom2])
                      and any("finger" in self.env.model.body(self.env.model.geom_bodyid[g]).name for g in (c.geom1, c.geom2))
                      for c in self.env.data.contact)
        prev = self.env.data.qpos[self.env.joints].copy()
        for index, (_, target, _, allowed) in enumerate(plans):
            for alpha in np.linspace(0, 1, 11)[1:]:
                copy.qpos[self.env.joints] = prev + alpha*(target-prev)
                mujoco.mj_forward(self.env.model, copy)
                if carried:
                    tcp, _ = self.ik.ee_pose(copy)
                    copy.qpos[object_adr:object_adr+3] = self.env.data.qpos[object_adr:object_adr+3] + tcp-initial_tcp
                    mujoco.mj_forward(self.env.model, copy)
                for c in copy.contact:
                    b1, b2 = [self.env.model.body(self.env.model.geom_bodyid[g]).name for g in (c.geom1, c.geom2)]
                    robot = [b for b in (b1, b2) if b.startswith("panda_")]
                    if not robot:
                        continue
                    other = b2 if robot[0] == b1 else b1
                    if other == "robot_pedestal" or other == "floor":
                        continue
                    if other.startswith("panda_") and b1 != b2:
                        return {"ok": False, "reason": f"collision predicted with self ({b1}, {b2})", "per_waypoint": index}
                    if other == "table" or other.startswith("uploaded_"):
                        final_grasp = index == len(plans)-1 and alpha >= .9
                        if allowed and (carried or final_grasp) and other.startswith("uploaded_") and ("finger" in robot[0] or robot[0] == "panda_hand"):
                            continue
                        return {"ok": False, "reason": f"collision predicted with {other} by {robot[0]}", "per_waypoint": index}
            prev = target
        return {"ok": True, "reason": "", "per_waypoint": len(plans)}

    def execute(self, waypoints):
        """Execute timed TCP waypoints through joint position targets and real mj_step physics."""
        plans = self._plan(waypoints)
        collision = self.check_collision(waypoints)
        if not collision["ok"]:
            raise MotionRefused(collision["reason"])
        start_q = self.env.data.ctrl[:7].copy()
        previous_t = 0.0
        for t, target, grip, _ in plans:
            ticks = round((t-previous_t)*CONTROL_HZ)
            if ticks <= 0:
                raise MotionRefused("waypoint duration below one control tick")
            for k in range(1, ticks+1):
                x = k/ticks
                blend = 10*x**3-15*x**4+6*x**5
                self.env.tick(start_q+(target-start_q)*blend,
                              None if grip is None else self._grip_ctrl(grip))
            start_q, previous_t = target, t
        return self.observe()

    def move_to(self, pos, quat=None, yaw=None, speed=0.1):
        """Move TCP to world xyz, optionally setting quaternion or yaw, at a Cartesian speed."""
        current, _ = self.ik.ee_pose(self.env.data)
        distance = np.linalg.norm(np.asarray(pos)-current)
        t = max(0.5, distance/float(speed))
        waypoint = {"t": t, "pos": pos}
        if quat is not None:
            waypoint["quat"] = quat
        if yaw is not None:
            waypoint["yaw"] = yaw
        return self.execute([waypoint])

    @staticmethod
    def _grip_ctrl(width):
        if width == "open":
            width = .08
        elif width == "close":
            width = 0.0
        width = float(width)
        if not 0 <= width <= .08:
            raise MotionRefused("gripper width must be 0..0.08 m")
        return width/.08*255

    def gripper(self, width_m, force=None):
        """Command parallel gripper width in meters or 'open'/'close'."""
        ctrl = self._grip_ctrl(width_m)
        if force is not None and not 0 < float(force) <= 100:
            raise MotionRefused("gripper force must be 0..100 N")
        if force is not None:
            self.env.model.actuator_forcerange[7] = [-float(force), float(force)]
        for _ in range(10):
            self.env.tick(grip_ctrl=ctrl)
        return float(sum(self.env.data.qpos[self.env.grip_joints]))

    def home(self):
        """Return to Panda's home TCP pose with an open gripper."""
        key = self.env.model.key("panda_home")
        self.work.qpos[:] = self.env.data.qpos
        self.work.qpos[self.env.joints] = key.qpos[self.env.joints]
        mujoco.mj_forward(self.env.model, self.work)
        pos, quat = self.ik.ee_pose(self.work)
        return self.execute([{"t": 4.0, "pos": pos.tolist(), "quat": quat.tolist(), "gripper": "open"}])

    def hold(self, seconds):
        """Hold actuator targets while physics advances for the given seconds."""
        ticks = round(float(seconds)*CONTROL_HZ)
        if ticks/CONTROL_HZ > self.env.remaining:
            raise MotionRefused("budget exhausted")
        for _ in range(ticks):
            self.env.tick()
        return self.observe()

    def done(self, success: bool, note: str):
        """Declare completion; the privileged checker independently labels success."""
        self.done_decision = {"success": bool(success), "note": str(note)}
        return self.done_decision

    def remember(self, note: str):
        """Append an episode-independent note to agent_memory/notes.md."""
        if not self.memory_writes:
            return
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        with (self.memory_dir/"notes.md").open("a", encoding="utf-8") as file:
            file.write(str(note).rstrip()+"\n")

    def save_skill(self, name: str, source: str, doc: str):
        """Append a reusable Python function to agent_memory/library.py."""
        import ast
        tree = ast.parse(source)
        if len(tree.body) != 1 or not isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)) or tree.body[0].name != name:
            raise ValueError("source must contain exactly the named function")
        if not self.memory_writes:
            return
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        with (self.memory_dir/"library.py").open("a", encoding="utf-8") as file:
            file.write(f"\n# {doc}\n{source.rstrip()}\n")

    def namespace(self):
        names = ("observe", "rgb", "depth", "cloud", "calibration", "objects", "segment", "show",
                 "preview", "check_collision", "move_to", "execute", "gripper", "home", "hold",
                 "done", "remember", "save_skill")
        return {name: getattr(self, name) for name in names}
