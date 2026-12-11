"""Small camera-first robot SDK exposed to generated Python."""
from __future__ import annotations

import io
import base64
from pathlib import Path

import imageio.v3 as iio
import mujoco
import numpy as np

from .bindings import GRIP_SETTLE_TICKS, GRIP_STILL_M, MotionRefused  # noqa: F401 - re-exported
from .sim_env import CONTROL_HZ


class AgentSDK:
    def __init__(self, env, memory_dir="agent_memory", *, memory_writes=True, capture_images=True):
        self.env = env
        self.memory_dir = Path(memory_dir)
        self.images = []
        self.memory_writes = memory_writes
        self.capture_images = capture_images
        self.done_decision = None
        self.robot = env.binding  # per-robot arm, IK and gripper (agent/bindings.py)
        self.robot.make_ik(env.data)
        self.work = mujoco.MjData(env.model)
        # Robot contacts present at the start (a base resting on the table, touching
        # links) are not collisions to refuse a motion over.
        m = env.model
        self._initial_pairs = set()
        for c in env.data.contact[:env.data.ncon]:
            b1, b2 = (m.body(m.geom_bodyid[g]).name for g in (c.geom1, c.geom2))
            if self.robot.is_robot(b1) or self.robot.is_robot(b2):
                if not (env.is_object(b1) or env.is_object(b2)):
                    self._initial_pairs.add(frozenset((b1, b2)))

    @property
    def ik(self):
        return self.robot.ik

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
        """Return robot joints, world TCP pose (Panda: the finger-pad centre; see profile()), gripper
        width (None for a hand), whether the gripper holds something ("grasped"), time and the RGB views.
        Also the active "arm" (two-armed robots: use_arm) and each arm's base/shoulder position ("arm_bases").
        Dexterous hands include "pinch_tcp_offset_m": the thumb/index pad midpoint relative to TCP,
        expressed in TCP axes; rotate it by a planned TCP quaternion to place a pinch grasp."""
        for cam in self.env.camera_names:
            self._image(self.env.render(cam), cam)
        b = self.robot
        pos, quat = b.tcp_pose(self.env.data)
        out = {"joints": self.env.data.qpos[b.arm_qadr].tolist(),
               "tcp": {"pos": pos.tolist(), "quat": quat.tolist()},
               "gripper_opening_m": b.opening(self.env.data), "grasped": b.grasped(self.env),
               "time_used_s": float(self.env.data.time-self.env.start_time),
               "remaining_s": self.env.remaining, "images": list(self.env.camera_names)}
        out["arm"] = b.arm
        out["arm_bases"] = b.arm_bases(self.env.data)
        if hasattr(b, "pinch_tcp_offset"):
            out["pinch_tcp_offset_m"] = b.pinch_tcp_offset(b.arm).tolist()
        return out

    def profile(self):
        """Robot numbers for writing robot-independent skills (meters, newtons, kg): tcp_to_fingertip_m
        (the fingertips reach this far below the TCP), pad_height_m, max_opening_m, grip_force_default_n,
        grip_force_max_n, grip_speed_m_s, payload_kg, reach_m, end_effector, arms."""
        return self.robot.profile.as_dict()

    def use_arm(self, side):
        """Two-armed robots (profile()["arms"], e.g. "right"/"left"): drive this arm from now on.
        The other arm holds its pose."""
        self.robot.use_arm(self.env.data, side)
        return side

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
        """Visible bodies from rendered geom IDs. The perfect segmenter label is the one deliberate perception privilege.
        Movable objects also carry "name" (e.g. "cup #2") and "movable": True."""
        groups = {}
        for cam in self.env.camera_names:
            seg = self.env.render(cam, "segment")[:, :, 0]
            dep = self.depth(cam)
            for gid in np.unique(seg):
                if gid < 0:
                    continue
                body = self.env.model.body(self.env.model.geom_bodyid[gid]).name
                if self.robot.is_robot(body) or body in ("world", "floor", "robot_pedestal"):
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
            if self.env.is_object(name) and len(pts) > 10:
                median = np.median(pts, axis=0)
                distances = np.linalg.norm(pts-median, axis=1)
                radius = max(.035, 3*np.median(distances))
                pts = pts[distances <= radius]
            # Downsample before covariance to keep even the table inexpensive.
            sampled = pts[::max(1, len(pts)//20000)]
            center = (np.min(pts, axis=0)+np.max(pts, axis=0))/2
            _, axes = np.linalg.eigh(np.cov(sampled.T))
            extra = ({"name": self.env.object_names[name], "movable": True}
                     if self.env.is_object(name) else {})
            result.append({"label": name, **extra, "counts": item["counts"], "points": len(pts),
                           "centroid": center.tolist(), "extents": np.ptp(pts, axis=0).tolist(),
                           "min_z": float(np.min(pts[:, 2])), "max_z": float(np.max(pts[:, 2])),
                           "principal_axes": axes[:, ::-1].T.tolist()})
        return result

    def measure(self, name):
        """Measure a movable object (its "name" from objects()) from the cameras, in meters, plus its
        mass as entered at upload. Returns height_m (top above the table), width_m and length_m (the
        footprint's thinnest and longest horizontal extent, seen from above) and mass_g (None if not
        entered). Narrow necks, stems and handles are not measured separately: cameras see only the
        near half of a round slice, so per-height widths would read about half the true value."""
        body = next((b for b, n in self.env.object_names.items() if n == name), None)
        if body is None:
            raise ValueError(f"no movable object named {name!r}; names: {sorted(self.env.object_names.values())}")
        pts, table = [], []
        for cam in self.env.camera_names:
            d = self.depth(cam)
            valid = np.isfinite(d) & (d > 0)
            p = self.env.points(cam, d, frame="world")
            labels = self.segment(cam)[valid]
            pts.append(p[labels == body])
            table.append(p[labels == "table"][:, 2])
        P, tz = np.concatenate(pts), np.concatenate(table)
        if len(P) < 30:
            raise ValueError(f"{name}: too few camera points to measure ({len(P)})")
        table_z = float(np.median(tz[tz > np.percentile(tz, 50)])) if len(tz) > 100 else float(np.min(P[:, 2]))
        P = P[P[:, 2] > table_z + 0.0015]
        if len(P) > 30:  # drop stray edge pixels far from the object (as objects() does)
            dist = np.linalg.norm(P - np.median(P, axis=0), axis=1)
            P = P[dist <= max(0.035, 3 * np.median(dist))]
        angles = np.radians(np.arange(0, 180, 3))
        dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)

        def extents(xy):  # thinnest and longest extent over 60 horizontal directions
            proj = xy @ dirs.T
            span = np.percentile(proj, 99.5, axis=0) - np.percentile(proj, 0.5, axis=0)
            return float(span.min()), float(span.max())

        top = float(np.percentile(P[:, 2], 99.5))
        width, length = extents(P[:, :2])
        mass = self.env.object_mass_g.get(body)
        return {"name": name, "height_m": round(top - table_z, 4), "width_m": round(width, 4),
                "length_m": round(length, 4),
                "mass_g": None if mass is None else round(float(mass), 1)}

    def skill_gate(self, fn, skill, robot, accepts):
        """Wrap a learned skill so a call on an object outside its accepted measurements
        (learned_skills index.json "accepts") raises SkillRejected before anything moves."""
        import functools
        from llm_policy_maker.learned_skills import SkillRejected, check_accepts

        @functools.wraps(fn)
        def gated(*args, **kwargs):
            name = args[0] if args else kwargs.get("name")
            if isinstance(name, str):
                m = self.measure(name)
                problems = check_accepts(m, accepts)
                if problems:
                    raise SkillRejected(f"{skill} on {robot} can't handle {name}: " + "; ".join(problems)
                                        + ". Nothing was moved.")
            return fn(*args, **kwargs)
        gated.accepts = accepts
        return gated

    def show(self, image_or_array, caption=""):
        """Attach an image or annotated crop to the current tool result."""
        return self._image(image_or_array, caption)

    def _plan(self, waypoints):
        b = self.robot
        q0 = self.env.data.qpos[b.arm_qadr].copy()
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
            q = b.solve(self.work, pos, quat)
            reached, _ = self.ik.ee_pose(self.work)
            if np.linalg.norm(reached-pos) > b.pos_tol:
                raise MotionRefused(f"unreachable target {pos.tolist()} (error {np.linalg.norm(reached-pos):.3f} m)")
            if quat is not None:
                _, reached_quat = self.ik.ee_pose(self.work)
                angular_error = 2*np.arccos(np.clip(abs(np.dot(reached_quat, quat)), 0, 1))
                if angular_error > b.ang_tol:
                    raise MotionRefused(f"unreachable orientation (error {angular_error:.3f} rad)")
            margin = b.limit_margin
            if np.any(q < self.ik.jnt_range[:, 0]+margin) or np.any(q > self.ik.jnt_range[:, 1]-margin):
                raise MotionRefused("joint limit")
            # Quintic interpolation peaks at 1.875 times its average slope.
            if np.max(1.875*np.abs(q-prev_q)/b.speed_limit)/(t-prev_t) > 1.0:
                raise MotionRefused("joint speed limit")
            grip = b.grip_value(waypoint["gripper"]) if "gripper" in waypoint else None
            plans.append((t, q.copy(), grip, bool(waypoint.get("allow_object_contact", False))))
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
        rb = self.robot
        copy = mujoco.MjData(self.env.model)
        copy.qpos[:] = self.env.data.qpos
        initial_tcp, _ = self.ik.ee_pose(self.env.data)
        model = self.env.model
        # Objects currently in finger contact are assumed to move with the TCP.
        carried_bodies = {b for c in self.env.data.contact
                          for b in (model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2])
                          if b in self.env.object_bodies
                          and any(rb.is_finger(model.body(model.geom_bodyid[g]).name) for g in (c.geom1, c.geom2))}
        carried_adrs = [model.jnt_qposadr[model.body_jntadr[b]] for b in sorted(carried_bodies)]
        carried = bool(carried_adrs)
        # Digits touching each other now (a closed hand, thumb on finger) keep that contact: the
        # plan moves only the arm joints, so it is not a new collision.
        touching_now = set()
        for c in self.env.data.contact:
            names = [model.body(model.geom_bodyid[g]).name for g in (c.geom1, c.geom2)]
            if all(rb.is_finger(n) for n in names):
                touching_now.add(frozenset(names))
        prev = self.env.data.qpos[rb.arm_qadr].copy()
        for index, (_, target, _, allowed) in enumerate(plans):
            for alpha in np.linspace(0, 1, 11)[1:]:
                copy.qpos[rb.arm_qadr] = prev + alpha*(target-prev)
                mujoco.mj_forward(self.env.model, copy)
                if carried:
                    tcp, _ = self.ik.ee_pose(copy)
                    for adr in carried_adrs:
                        copy.qpos[adr:adr+3] = self.env.data.qpos[adr:adr+3] + tcp-initial_tcp
                    mujoco.mj_forward(self.env.model, copy)
                for c in copy.contact:
                    b1, b2 = [self.env.model.body(self.env.model.geom_bodyid[g]).name for g in (c.geom1, c.geom2)]
                    robot = [b for b in (b1, b2) if rb.is_robot(b)]
                    if not robot:
                        continue
                    other = b2 if robot[0] == b1 else b1
                    if other == "robot_pedestal" or other == "floor":
                        continue
                    if frozenset((b1, b2)) in self._initial_pairs or frozenset((b1, b2)) in touching_now:
                        continue
                    if rb.is_robot(other) and b1 != b2:
                        return {"ok": False, "reason": f"collision predicted with self ({b1}, {b2})", "per_waypoint": index}
                    if other == "table" or self.env.is_object(other):
                        final_grasp = index == len(plans)-1 and alpha >= .9
                        if allowed and (carried or final_grasp) and self.env.is_object(other) and rb.is_gripper(robot[0]):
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
        start_q = self.env.data.ctrl[self.robot.arm_act].copy()
        previous_t = 0.0
        for t, target, grip, _ in plans:
            ticks = round((t-previous_t)*CONTROL_HZ)
            if ticks <= 0:
                raise MotionRefused("waypoint duration below one control tick")
            for k in range(1, ticks+1):
                x = k/ticks
                blend = 10*x**3-15*x**4+6*x**5
                self.env.tick(start_q+(target-start_q)*blend, grip)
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

    def gripper(self, width_m, force=None, speed=None):
        """Move the fingers to a width in meters, or 'open'/'close', and wait until they stop
        (at most 2 s). Each finger pushes with at most `force` newtons (profile(): grip_force_default_n,
        grip_force_max_n) at `speed` m/s; the force stays in effect, e.g. while carrying, until the next
        gripper() call. Returns the opening in meters; observe()["grasped"] tells if it stopped on
        an object. A hand (end_effector "dexterous_hand") takes 'open' (preshape), 'wide' (thumb parked
        back, for objects thicker than ~2.5 cm), 'pinch' (thumb and index only; other fingers tucked),
        or 'close' (thumb, then the gripping fingers, each stopping just past first contact) and
        returns None."""
        return self.robot.gripper(self.env, width_m, force, speed)

    def home(self):
        """Return to the robot's (active arm's) home TCP pose with an open gripper."""
        self.work.qpos[:] = self.env.data.qpos
        self.work.qpos[self.robot.arm_qadr] = self.robot.home_q()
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
        names = ("observe", "profile", "use_arm", "rgb", "depth", "cloud", "calibration", "objects", "measure", "segment", "show",
                 "preview", "check_collision", "move_to", "execute", "gripper", "home", "hold",
                 "done", "remember", "save_skill")
        return {name: getattr(self, name) for name in names}
