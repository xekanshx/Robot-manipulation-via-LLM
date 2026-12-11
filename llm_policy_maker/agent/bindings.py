"""Per-robot bindings: what the camera-first agent SDK needs to drive each robot.

The SDK (`sdk.py`) and the physics session (`sim_env.py`) talk to a robot only
through a binding: its arm joints and actuators, an IK solver for the TCP (the
grasp point), the gripper or hand procedure, and which bodies are the robot's
own (for perception, collision checks and the checkers). One SDK API therefore
runs every robot; a learned skill is still per robot (learned_skills/<robot>/).

TCP frame convention, shared by all robots (2026-12-11):
- parallel and jaw grippers: TCP z = approach direction (down for a top-down
  grasp), TCP y = the fingers' closing axis. Panda: TCP = finger-pad centre.
  SO-101: TCP = the fixed jaw's inner face at the pad centre; the moving jaw
  closes onto it from +y.
- Shadow hands (Shadow Hand x2, G1): TCP frame = [f, s, n] of the Phase 3a
  side grasp (skills/shadow_hand_hold_test_tube.grasp_frame): f along the
  fingers, s across them, n out of the palm toward the object. The TCP point
  is where thumb and fingers meet when closed (grasp_f/s/n).

Robots with two arms (Shadow Hand x2, G1) drive one at a time: `use_arm`.
The Panda binding reproduces the pre-binding SDK exactly (same IK call, same
gripper code), so saved Panda skills and their verifications are unchanged.
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from llm_policy_maker import profiles
from llm_policy_maker.robots import (PANDA_FINGER_JOINTS, PANDA_GRIP_ACTUATOR, SHADOW_LEFT_XML,
                                     SHADOW_RIGHT_XML, set_panda_grip, shadow_base_names,
                                     so101_grip_torque)
from sim.arm_ik import ArmIK

GRIP_SETTLE_TICKS = 40      # gripper() waits at most 2 s for the fingers to stop
GRIP_STILL_M = 0.0002       # opening change per tick below which the fingers count as stopped


class MotionRefused(RuntimeError):
    """A requested trajectory failed safety checks before live motion began."""


class FrameIK(ArmIK):
    """ArmIK for a TCP frame rigidly attached to a body: local position and rotation."""

    def __init__(self, model, joint_names, body_name, local_point, local_rot=None, home_qpos=None):
        super().__init__(model, joint_names, body_name, local_point, home_qpos)
        self.local_rot = np.eye(3) if local_rot is None else np.asarray(local_rot, float)

    def ee_pose(self, data):
        R = data.xmat[self.body_id].reshape(3, 3)
        point = data.xpos[self.body_id] + R @ self.local_point
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, (R @ self.local_rot).ravel())
        return point, quat


def _angle(q1, q2) -> float:
    return float(2 * np.arccos(np.clip(abs(np.dot(q1, q2)), 0, 1)))


def solve_seeded(ik: ArmIK, work: mujoco.MjData, pos, quat, seeds=(), pos_tol=0.002, ang_tol=0.03):
    """Position-only solve, then the full pose, from the current joints first and
    then from each seed; keeps the closest result (sim/g1_scene_builder.solve_arm
    found a single 6D solve often lands in the wrong elbow configuration)."""
    start = work.qpos[ik.qpos_adr].copy()
    best = None
    for seed in [start, *seeds]:
        work.qpos[ik.qpos_adr] = np.clip(seed, ik.jnt_range[:, 0], ik.jnt_range[:, 1])
        ik.solve(work, pos, None, max_iters=60, tol=1e-4)
        q = ik.solve(work, pos, quat, max_iters=200, tol=1e-5)
        p, r = ik.ee_pose(work)
        perr = float(np.linalg.norm(p - pos))
        aerr = _angle(r, quat) if quat is not None else 0.0
        # Prefer solutions near the current joints (smooth, short motions).
        cost = perr + 0.05 * aerr + 0.002 * float(np.linalg.norm(q - start))
        if best is None or cost < best[0]:
            best = (cost, q.copy())
        if perr < pos_tol and aerr < ang_tol:
            break
    work.qpos[ik.qpos_adr] = best[1]
    mujoco.mj_kinematics(ik.model, work)
    mujoco.mj_comPos(ik.model, work)
    return best[1]


class Binding:
    """Base class. Subclasses set the arm (joints, actuators, IK) in `_set_arm`."""
    robot_id = ""
    prefixes: tuple[str, ...] = ()
    wrist_camera: tuple[str, tuple, tuple] | None = None  # (body, pos, quat)
    arms: tuple[str, ...] = ("main",)
    pos_tol, ang_tol = 0.003, 0.05  # IK result must be this close (m, rad)
    limit_margin = 1e-5  # a joint target this close to a range end counts as hitting the limit

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.profile = profiles.get(self.robot_id)
        self.arm = self.arms[0]

    def prepare(self, data) -> None:
        """Before the scene settles: put the robot in its start pose, holding it."""

    # ---- bodies
    def is_robot(self, name: str) -> bool:
        return name.startswith(self.prefixes)

    def is_finger(self, name: str) -> bool:
        """Bodies that hold an object (carried-object check, lift/place checkers)."""
        raise NotImplementedError

    def is_gripper(self, name: str) -> bool:
        """Bodies allowed to touch the object at the grasp (collision check)."""
        return self.is_finger(name)

    # ---- arm
    def use_arm(self, data, side: str) -> None:
        if side not in self.arms:
            raise ValueError(f"{self.robot_id} has arms {list(self.arms)}, not {side!r}")
        self.arm = side
        self._set_arm(data)

    def _set_arm(self, data) -> None:
        raise NotImplementedError

    def arm_bases(self, data) -> dict:
        """World position of each arm's base/shoulder (to pick the nearest arm)."""
        raise NotImplementedError

    def tcp_pose(self, data):
        return self.ik.ee_pose(data)

    def solve(self, work, pos, quat):
        raise NotImplementedError

    def home_q(self) -> np.ndarray:
        raise NotImplementedError

    # ---- gripper / hand
    def grip_value(self, width):
        """A waypoint's "gripper" entry -> the value apply_grip sets."""
        raise NotImplementedError

    def apply_grip(self, data, value) -> None:
        raise NotImplementedError

    def substep(self, data) -> None:
        """Called before every physics step (hands freeze digits on contact)."""

    def gripper(self, env, width, force=None, speed=None):
        raise NotImplementedError

    def opening(self, data):
        return None

    def grasped(self, env) -> bool:
        raise NotImplementedError

    def state(self, data) -> np.ndarray:
        return np.array(data.qpos[self.arm_qadr], dtype=np.float32)

    def action(self, data) -> np.ndarray:
        return np.array(data.ctrl[self.arm_act], dtype=np.float32)


# --------------------------------------------------------------------------- Panda

class PandaBinding(Binding):
    robot_id = "franka_panda"
    prefixes = ("panda_",)
    wrist_camera = ("panda_hand", (0.0, 0.0, 0.035), (0, 1, 0, 0))

    def __init__(self, model, data):
        super().__init__(model)
        self.arm_joint_names = [f"panda_joint{i}" for i in range(1, 8)]
        self.arm_qadr = np.array([model.joint(n).qposadr[0] for n in self.arm_joint_names])
        self.arm_act = np.array([model.actuator(f"panda_actuator{i}").id for i in range(1, 8)])
        self.grip_act = model.actuator(PANDA_GRIP_ACTUATOR).id
        self.grip_qadr = np.array([model.joint(n).qposadr[0] for n in PANDA_FINGER_JOINTS])
        self.grip_dof = np.array([model.joint(n).dofadr[0] for n in PANDA_FINGER_JOINTS])
        self.speed_limit = np.full(7, 2.0)
        self.ik = None

    def make_ik(self, data):
        self.ik = ArmIK(self.model, self.arm_joint_names, "panda_hand", self.profile.tcp_local,
                        data.qpos[self.arm_qadr].copy())

    def _set_arm(self, data):
        pass

    def arm_bases(self, data):
        return {"main": data.xpos[self.model.body("panda_link1").id].tolist()}

    def is_finger(self, name):
        return name.startswith("panda_") and "finger" in name

    def is_gripper(self, name):
        return self.is_finger(name) or name == "panda_hand"

    def solve(self, work, pos, quat):
        return self.ik.solve(work, pos, quat, max_iters=100, tol=1e-3)

    def home_q(self):
        return self.model.key("panda_home").qpos[self.arm_qadr].copy()

    def grip_value(self, width):
        top = self.profile.max_opening_m
        if width == "open":
            width = top
        elif width == "close":
            width = 0.0
        width = float(width)
        if not 0 <= width <= top:
            raise MotionRefused(f"gripper width must be 0..{top} m")
        return width / top * 255

    def apply_grip(self, data, value):
        data.ctrl[self.grip_act] = value

    def opening(self, data):
        return float(sum(data.qpos[self.grip_qadr]))

    def grasped(self, env):
        """Proprioception only: the fingers are commanded narrower than they are, and not moving."""
        data = env.data
        commanded = data.ctrl[self.grip_act] / 255 * self.profile.max_opening_m
        speed = float(np.abs(data.qvel[self.grip_dof]).max())
        opening = self.opening(data)
        return bool(opening > 0.001 and opening > commanded + 0.002 and speed < 0.01)

    def gripper(self, env, width, force=None, speed=None):
        ctrl = self.grip_value(width)
        force = self.profile.grip_force_default_n if force is None else float(force)
        speed = self.profile.grip_speed_m_s if speed is None else float(speed)
        if not 0 < force <= self.profile.grip_force_max_n:
            raise MotionRefused(f"gripper force must be in (0, {self.profile.grip_force_max_n:g}] N per finger")
        if not 0.005 <= speed <= 0.2:
            raise MotionRefused("gripper speed must be 0.005..0.2 m/s")
        set_panda_grip(env.model, force, speed)
        return _wait_fingers(env, self, ctrl)

    def state(self, data):
        return np.array([*data.qpos[self.arm_qadr], sum(data.qpos[self.grip_qadr])], dtype=np.float32)

    def action(self, data):
        return np.array([*data.ctrl[self.arm_act], data.ctrl[self.grip_act] / 255 * 0.08], dtype=np.float32)


def _wait_fingers(env, binding, value):
    last, still = binding.opening(env.data), 0
    now = last
    for _ in range(GRIP_SETTLE_TICKS):
        env.tick(grip_ctrl=value)
        now = binding.opening(env.data)
        # Two quiet ticks in a row: the fingers bounce ~1 mm off a hard face first.
        still = still + 1 if abs(now - last) < GRIP_STILL_M else 0
        if still >= 2:
            break
        last = now
    return now


# --------------------------------------------------------------------------- SO-101

# Measured 2026-12-11 on the MJCF's convex hulls, in the gripperframe site's frame
# (x along the jaws toward the tip, z = closing axis, moving jaw on +z). At the pad
# centre (x = -15 mm, the fixed jaw's tip is at x = +5 mm) the fixed jaw's face is
# at z = 8 mm; it tapers ~22 deg toward the tip. Gap to the moving jaw by angle:
SO101_PAD_X = -0.015
SO101_FIXED_FACE_Z = 0.008
SO101_GAP_ANGLES = np.array([-0.17, 0.0, 0.2, 0.4, 0.6, 0.8])
SO101_GAP_M = np.array([-0.002, 0.008, 0.020, 0.032, 0.046, 0.064])
# The jaws point straight down only low over the table: wrist_flex hits its 1.66 rad
# limit above ~10 cm (and r 0.12-0.27 m from the shoulder at 3 cm). With 5 joints the
# approach axis stays in the vertical plane through the base; tilting it away from the
# base by 35-65 deg reaches 0.11-0.38 m (measured 2026-12-11). Home: TCP 16 cm out,
# 20 cm over the table, approach tilted 45 deg, clear of objects and the cameras.
SO101_HOME = np.array([0.0, -0.896, 0.175, 1.507, 1.619])
SO101_SEEDS = [np.array(s) for s in ([0.0, -1.256, 0.625, 1.416, 1.619], [0.0, -0.857, 0.489, 1.414, 1.619],
                                     [0.0, 0.0, 0.0, 1.5, 1.57], [0.0, -1.0, 1.2, 1.2, 1.57],
                                     [0.0, 0.5, 0.2, 0.9, 1.57], [0.0, 0.9, -1.0, 1.5, 1.57])]


class SO101Binding(Binding):
    robot_id = "so101"
    prefixes = ("so101_",)
    ang_tol = 0.06

    def __init__(self, model, data):
        super().__init__(model)
        self.arm_joint_names = [f"so101_{n}" for n in ("shoulder_pan", "shoulder_lift", "elbow_flex",
                                                        "wrist_flex", "wrist_roll")]
        self.arm_qadr = np.array([model.joint(n).qposadr[0] for n in self.arm_joint_names])
        self.arm_act = np.array([model.actuator(n).id for n in self.arm_joint_names])
        self.grip_act = model.actuator("so101_gripper").id
        self.grip_qadr = model.joint("so101_gripper").qposadr[0]
        self.grip_dof = model.joint("so101_gripper").dofadr[0]
        self.speed_limit = np.full(5, 2.0)
        site = model.site("so101_gripperframe")
        R_bs = np.empty(9)
        mujoco.mju_quat2Mat(R_bs, site.quat)
        R_bs = R_bs.reshape(3, 3)
        R_st = np.column_stack([[0, 1, 0], [0, 0, 1], [1, 0, 0]])  # TCP x,y,z = site y,z,x
        local = site.pos + R_bs @ np.array([SO101_PAD_X, 0.0, SO101_FIXED_FACE_Z])
        self.ik_args = (self.arm_joint_names, "so101_gripper", local, R_bs @ R_st)
        self.ik = None

    def make_ik(self, data):
        self.ik = FrameIK(self.model, *self.ik_args, home_qpos=SO101_HOME)

    def prepare(self, data):
        """Start top-down over the table (the MJCF's zero pose points the jaws forward)."""
        data.qpos[self.arm_qadr] = SO101_HOME
        data.ctrl[self.arm_act] = SO101_HOME
        data.ctrl[self.grip_act] = data.qpos[self.grip_qadr]
        mujoco.mj_forward(self.model, data)

    def _set_arm(self, data):
        pass

    def arm_bases(self, data):
        return {"main": data.xpos[self.model.body("so101_shoulder").id].tolist()}

    def is_finger(self, name):
        return name in ("so101_gripper", "so101_moving_jaw_so101_v1")

    def solve(self, work, pos, quat):
        return solve_seeded(self.ik, work, pos, quat, SO101_SEEDS + [SO101_HOME])

    def home_q(self):
        return SO101_HOME.copy()

    def grip_value(self, width):
        top = self.profile.max_opening_m
        if width == "open":
            width = top
        elif width == "close":
            return float(SO101_GAP_ANGLES[0])
        width = float(width)
        if not 0 <= width <= top:
            raise MotionRefused(f"gripper width must be 0..{top} m")
        return float(np.interp(width, SO101_GAP_M, SO101_GAP_ANGLES))

    def apply_grip(self, data, value):
        data.ctrl[self.grip_act] = value

    def opening(self, data):
        return float(max(0.0, np.interp(data.qpos[self.grip_qadr], SO101_GAP_ANGLES, SO101_GAP_M)))

    def grasped(self, env):
        data = env.data
        commanded = float(np.interp(data.ctrl[self.grip_act], SO101_GAP_ANGLES, SO101_GAP_M))
        opening = self.opening(data)
        return bool(opening > 0.002 and opening > commanded + 0.003 and abs(data.qvel[self.grip_dof]) < 0.05)

    def gripper(self, env, width, force=None, speed=None):
        value = self.grip_value(width)
        force = self.profile.grip_force_default_n if force is None else float(force)
        if not 0 < force <= self.profile.grip_force_max_n:
            raise MotionRefused(f"gripper force must be in (0, {self.profile.grip_force_max_n:g}] N")
        so101_grip_torque(env.model, force)
        return _wait_fingers(env, self, value)

    def state(self, data):
        return np.array([*data.qpos[self.arm_qadr], self.opening(data)], dtype=np.float32)

    def action(self, data):
        return np.array([*data.ctrl[self.arm_act], data.ctrl[self.grip_act]], dtype=np.float32)


# --------------------------------------------------------------------------- Shadow hands

# Phase 3a grip (skills/shadow_hand_hold_test_tube.GripParams defaults, verified on
# the left hand). The right hand is its mirror image: s flips sign.
HAND_GRASP_FSN = (0.093, 0.010, 0.058)
# Midpoint of the thumb and index distal pads at their closed, unloaded pose.
# The s coordinate mirrors with the hand; the offset is relative to HAND_GRASP_FSN.
HAND_PINCH_FSN = (0.0772, 0.0356, 0.0510)
HAND_PRE = dict(j3=0.2, j0=0.3, th=(1.0, 1.22, 0.5, -0.5))      # (THJ5, THJ4, THJ1, THJ2)
# "wide" preshape (2026-12-11) for objects thicker than ~2.5 cm: Phase 3a's thumb sits 11 mm
# behind the TCP plane, inside such objects. Less opposition (THJ4 0.3) parks the thumb tip
# 29 mm behind and 52 mm along s; the fingers start straight.
HAND_PRESHAPES = {"open": HAND_PRE, "wide": dict(j3=0.0, j0=0.0, th=(1.0, 0.3, -0.2, -0.6)),
                  "pinch": dict(j3=1.0, j0=1.5, th=(1.0, 1.22, 0.5, -0.5),
                                grip=("FF",), tuck={f: (1.2, 2.4) for f in ("MF", "RF", "LF")})}
HAND_CLOSED = dict(j3=1.4, j0=2.4, th=(1.0, 1.22, 1.4, -0.05))
# A preshape may also give (2026-12-11, cup handle grip): "grip" = the fingers that close (default
# HAND_GRIP_FINGERS), "tuck" = {finger: (J3, J0)} held there throughout (curled out of the way),
# "closed" = the close's end pose dict(j3, j0, th) (default HAND_CLOSED).
# all four fingers grip: a straight little finger hangs below a side grasp, and a tucked one curls
# into the space the object goes into
HAND_GRIP_FINGERS = ("FF", "MF", "RF", "LF")
HAND_CLOSE_THUMB_S, HAND_CLOSE_FINGERS_S = 0.5, 1.0
HAND_OPEN_S = 0.6
DIGITS = {"FF": ("FFJ3", "FFJ0"), "MF": ("MFJ3", "MFJ0"), "RF": ("RFJ3", "RFJ0"), "LF": ("LFJ3", "LFJ0"),
          "TH": ("THJ4", "THJ2", "THJ1")}
# Hands have no squeeze force setting: `force` (N, nominal) sets how far past the
# contact angle a digit's target freezes. 20 N -> 0.10 rad, the Phase 3a squeeze.
HAND_SQUEEZE_RAD_PER_N = 0.10 / 20.0


def _palm_feature_rotation(xml: Path, palm: str) -> np.ndarray:
    """Palm rotation when the grasp frame [f s n] is the world frame (hand model alone)."""
    spec = mujoco.MjSpec.from_file(str(xml))
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return d.xmat[m.body(palm).id].reshape(3, 3).copy()


_PALM_FEAT: dict[str, np.ndarray] = {}


def palm_feature_rotation(side: str) -> np.ndarray:
    if side not in _PALM_FEAT:
        xml, palm = (SHADOW_LEFT_XML, "lh_palm") if side == "left" else (SHADOW_RIGHT_XML, "rh_palm")
        _PALM_FEAT[side] = _palm_feature_rotation(xml, palm)
    return _PALM_FEAT[side]


class HandDigits:
    """Digit control for one Shadow Hand: preshape, close with freeze-on-contact, open."""

    def __init__(self, model, act_prefix: str, body_prefix: str, has_wrist: bool):
        self.m = model
        self.body_prefix = body_prefix
        self.act = {s: model.actuator(f"{act_prefix}A_{s}").id
                    for s in ("FFJ4", "FFJ3", "FFJ0", "MFJ4", "MFJ3", "MFJ0", "RFJ4", "RFJ3", "RFJ0",
                              "LFJ4", "LFJ3", "LFJ0", "THJ5", "THJ4", "THJ3", "THJ2", "THJ1")}
        if has_wrist:
            self.act.update(WRJ1=model.actuator(f"{act_prefix}A_WRJ1").id,
                            WRJ2=model.actuator(f"{act_prefix}A_WRJ2").id)
        self.has_wrist = has_wrist
        self.frozen: dict[str, dict[int, float]] = {}
        self.freeze_on = False
        self.squeeze = 0.10
        self.targets: set[int] = set()  # movable object body ids

    def set(self, data, j3, j0, th, grip=HAND_GRIP_FINGERS, tuck=None):
        for f in ("FF", "MF", "RF", "LF"):
            gripping = f in grip
            t3, t0 = (tuck or {}).get(f, (0.0, 0.0))
            data.ctrl[self.act[f"{f}J3"]] = j3 if gripping else t3
            data.ctrl[self.act[f"{f}J0"]] = j0 if gripping else t0
            data.ctrl[self.act[f"{f}J4"]] = 0.0
        th5, th4, th1, th2 = th
        for k, v in (("THJ5", th5), ("THJ4", th4), ("THJ3", 0.0), ("THJ2", th2), ("THJ1", th1)):
            data.ctrl[self.act[k]] = v
        if self.has_wrist:
            data.ctrl[self.act["WRJ1"]] = 0.0
            data.ctrl[self.act["WRJ2"]] = 0.0
        for targets in self.frozen.values():
            for a, v in targets.items():
                data.ctrl[a] = v

    def digit_contacts(self, data, bodies=None) -> dict[int, set[str]]:
        """Movable body id -> digits ('TH', 'FF', ...) or 'palm' touching it."""
        bodies = self.targets if bodies is None else bodies
        out: dict[int, set[str]] = {}
        n = len(self.body_prefix)
        for c in data.contact[:data.ncon]:
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            for obj, other in ((b1, b2), (b2, b1)):
                if obj in bodies:
                    name = self.m.body(other).name
                    if name.startswith(self.body_prefix):
                        part = name[n:]
                        out.setdefault(int(obj), set()).add(
                            part[:2].upper() if part[:2] in ("th", "ff", "mf", "rf", "lf") else part)
        return out

    def freeze(self, data):
        touching = set().union(*self.digit_contacts(data).values()) if self.targets else set()
        for dg in touching & DIGITS.keys():
            if dg not in self.frozen:
                self.frozen[dg] = {}
                for short in DIGITS[dg]:
                    a = self.act[short]
                    lo, hi = self.m.actuator_ctrlrange[a]
                    self.frozen[dg][a] = float(np.clip(data.actuator_length[a] + self.squeeze, lo, hi))
                    data.ctrl[a] = self.frozen[dg][a]


def _digits(pre: dict) -> dict:
    """A preshape's finger roles for HandDigits.set."""
    return {"grip": pre.get("grip", HAND_GRIP_FINGERS), "tuck": pre.get("tuck")}


class HandBinding(Binding):
    """Shared by Shadow Hand x2 (virtual 6-DOF bases) and G1 (7-DOF arms)."""
    arms = ("right", "left")
    pos_tol, ang_tol = 0.004, 0.06

    def _hand_init(self, data):
        self.digits = {side: self._make_digits(side) for side in self.arms}
        self.speed_limit = None
        self.pre = {side: HAND_PRE for side in self.arms}  # the preshape a close starts from

    def set_targets(self, bodies):
        for h in self.digits.values():
            h.targets = set(bodies)

    @property
    def hand(self) -> HandDigits:
        return self.digits[self.arm]

    def is_finger(self, name):
        return any(name.startswith(h.body_prefix) for h in self.digits.values())

    def tcp_local(self, side):
        """TCP position and rotation in the palm body's frame."""
        R_feat = palm_feature_rotation(side)
        f, s, n = HAND_GRASP_FSN
        offset = np.array([f, s if side == "left" else -s, n])
        return R_feat.T @ offset, R_feat.T

    def pinch_tcp_offset(self, side):
        """Pinch pad midpoint relative to the normal TCP, in TCP [f, s, n] axes."""
        sign = 1 if side == "left" else -1
        return np.array([HAND_PINCH_FSN[0] - HAND_GRASP_FSN[0],
                         sign * (HAND_PINCH_FSN[1] - HAND_GRASP_FSN[1]),
                         HAND_PINCH_FSN[2] - HAND_GRASP_FSN[2]])

    def grip_value(self, width):
        if width not in HAND_PRESHAPES:
            raise MotionRefused(f"a hand waypoint takes gripper={list(HAND_PRESHAPES)}; close with gripper('close')")
        return width

    def apply_grip(self, data, value):
        """"open" (a waypoint's preshape) or a (stage, ...) tuple from gripper()."""
        h = self.hand
        if isinstance(value, str):
            pre = self.pre[self.arm] = HAND_PRESHAPES[value]
            h.frozen.clear()
            h.freeze_on = False
            h.set(data, pre["j3"], pre["j0"], pre["th"], **_digits(pre))
            return
        pre = self.pre[self.arm]
        closed = pre.get("closed", HAND_CLOSED)
        kind = value[0]
        if kind == "blend":
            _, start, s = value
            h.set(data, pre["j3"], pre["j0"], pre["th"], **_digits(pre))
            for a, v0 in start.items():
                data.ctrl[a] = v0 + (data.ctrl[a] - v0) * s
        elif kind == "thumb":
            s = value[1]
            th = tuple(a + (b - a) * s for a, b in zip(pre["th"], closed["th"]))
            h.set(data, pre["j3"], pre["j0"], th, **_digits(pre))
        elif kind == "fingers":
            s = value[1]
            j3 = pre["j3"] + (closed["j3"] - pre["j3"]) * s
            j0 = pre["j0"] + (closed["j0"] - pre["j0"]) * s
            h.set(data, j3, j0, closed["th"], **_digits(pre))
        if h.freeze_on:
            h.freeze(data)

    def substep(self, data):
        h = self.hand
        if h.freeze_on:
            h.freeze(data)

    def opening(self, data):
        return None

    def grasped(self, env):
        """Touch: the thumb and at least one finger of the active hand on the same movable object."""
        fingers = {"FF"} if self.pre[self.arm] is HAND_PRESHAPES["pinch"] else {"FF", "MF", "RF", "LF"}
        for digits in self.hand.digit_contacts(env.data).values():
            if "TH" in digits and digits & fingers:
                return True
        return False

    def gripper(self, env, width, force=None, speed=None):
        """'open': preshape (fingers slightly curled, thumb opposed); 'wide': thumb parked back and
        up, fingers straight, for thicker objects. 'pinch': only thumb and index close; middle,
        ring and little fingers stay tucked. 'close': thumb first, then the gripping fingers,
        from the last preshape; each digit freezes just past first object contact."""
        h = self.hand
        if width in HAND_PRESHAPES:
            h.frozen.clear()
            h.freeze_on = False
            self.pre[self.arm] = HAND_PRESHAPES[width]
            pre_from = self._current_pose(env.data)
            ticks = max(1, round(HAND_OPEN_S * 20))
            for k in range(1, ticks + 1):
                s = k / ticks
                env.tick(grip_ctrl=("blend", pre_from, s))
            return None
        if width != "close":
            raise MotionRefused(f"a hand takes {list(HAND_PRESHAPES)} or 'close', not a width")
        force = self.profile.grip_force_default_n if force is None else float(force)
        if not 0 < force <= self.profile.grip_force_max_n:
            raise MotionRefused(f"grip force must be in (0, {self.profile.grip_force_max_n:g}] N (nominal)")
        h.squeeze = force * HAND_SQUEEZE_RAD_PER_N
        h.frozen.clear()
        h.freeze_on = True
        for dur, stage in ((HAND_CLOSE_THUMB_S, "thumb"), (HAND_CLOSE_FINGERS_S, "fingers")):
            ticks = max(1, round(dur * 20))
            for k in range(1, ticks + 1):
                env.tick(grip_ctrl=(stage, k / ticks))
        return None

    def _current_pose(self, data):
        h = self.hand
        return {a: float(data.ctrl[a]) for a in h.act.values()}

    def state(self, data):
        h = self.hand
        return np.array([*data.qpos[self.arm_qadr], *[data.ctrl[a] for a in h.act.values()]], dtype=np.float32)

    def action(self, data):
        h = self.hand
        return np.array([*data.ctrl[self.arm_act], *[data.ctrl[a] for a in h.act.values()]], dtype=np.float32)


def _mat_to_xyz_euler(R):
    b = np.arcsin(np.clip(R[0, 2], -1, 1))
    a = np.arctan2(-R[1, 2], R[2, 2])
    c = np.arctan2(-R[0, 1], R[0, 0])
    return np.array([a, b, c])


class ShadowX2Binding(HandBinding):
    """Two Shadow Hands, each on a 6-DOF virtual base (3 slides, then 3 hinges)."""
    robot_id = "shadow_hand_x2"
    # The closed-form base IK never stops short at a limit (reach and orientation errors are
    # checked separately), and a palm-down hand needs a hinge at exactly +-pi, its range end.
    limit_margin = -1e-9
    prefixes = ("left_", "right_")

    def __init__(self, model, data):
        super().__init__(model)
        self._hand_init(data)
        self.base = {}
        d0 = mujoco.MjData(model)
        mujoco.mj_forward(model, d0)
        for side in self.arms:
            letter = "lh" if side == "left" else "rh"
            names = shadow_base_names(side)
            palm = model.body(f"{side}_{letter}_palm").id
            self.base[side] = dict(
                joints=names, palm=palm, body=model.body(f"{side}_base").id,
                qadr=np.array([model.joint(n).qposadr[0] for n in names]),
                act=np.array([model.actuator(n).id for n in names]),
                origin0=d0.xpos[model.body(f"{side}_base").id].copy(),
                R_palm0=d0.xmat[palm].reshape(3, 3).copy(),
                r_palm0=d0.xpos[palm] - d0.xpos[model.body(f"{side}_base").id],
                range=np.array([model.jnt_range[model.joint(n).id] for n in names]))
        self.ik = None
        self._set_arm(data)

    def _make_digits(self, side):
        letter = "lh" if side == "left" else "rh"
        return HandDigits(self.model, f"{side}_{letter}_", f"{side}_{letter}_", has_wrist=True)

    def make_ik(self, data):
        pass

    def _set_arm(self, data):
        b = self.base[self.arm]
        self.arm_joint_names = b["joints"]
        self.arm_qadr, self.arm_act = b["qadr"], b["act"]
        self.speed_limit = np.array([1.0, 1.0, 1.0, 3.0, 3.0, 3.0])
        self.ik = _BaseIK(self, self.arm)

    def arm_bases(self, data):
        return {s: (data.xpos[self.model.body(f"{s}_base").id]).tolist() for s in self.arms}

    def solve(self, work, pos, quat):
        return self.ik.solve(work, pos, quat)

    def home_q(self):
        return np.zeros(6)


class _BaseIK:
    """Closed-form 'IK' of a Shadow virtual base: the palm pose fixes the base pose."""

    def __init__(self, binding: ShadowX2Binding, side: str):
        self.b = binding.base[side]
        self.model = binding.model
        local, rot = binding.tcp_local(side)
        self.local_point, self.local_rot = local, rot
        self.qpos_adr = self.b["qadr"]
        self.jnt_range = self.b["range"]

    def ee_pose(self, data):
        R = data.xmat[self.b["palm"]].reshape(3, 3)
        point = data.xpos[self.b["palm"]] + R @ self.local_point
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, (R @ self.local_rot).ravel())
        return point, quat

    def solve(self, work, pos, quat):
        if quat is None:
            _, quat = self.ee_pose(work)
        R_tcp = np.empty(9)
        mujoco.mju_quat2Mat(R_tcp, np.asarray(quat, float))
        R_palm = R_tcp.reshape(3, 3) @ self.local_rot.T
        p_palm = np.asarray(pos, float) - R_palm @ self.local_point
        # base -> palm as the wrist is now (a load deflects WRJ1/WRJ2 off their zero targets)
        body, palm = self.b["body"], self.b["palm"]
        R_b = work.xmat[body].reshape(3, 3)
        R_bp = R_b.T @ work.xmat[palm].reshape(3, 3)
        r_bp = R_b.T @ (work.xpos[palm] - work.xpos[body])
        R_base = R_palm @ R_bp.T
        p_base = p_palm - R_base @ r_bp
        a, b, c = _mat_to_xyz_euler(R_base)
        cur = work.qpos[self.qpos_adr]
        lo, hi = self.jnt_range[3:, 0], self.jnt_range[3:, 1]
        best = None
        # XYZ Euler angles have two solutions; each is unwrapped toward the current hinge angles (no
        # needless spins). Prefer one inside the ±pi hinge ranges, then the one nearest the current pose.
        for e in (np.array([a, b, c]), np.array([a + np.pi, np.pi - b, c + np.pi])):
            e = e + 2 * np.pi * np.round((cur[3:] - e) / (2 * np.pi))
            for k in range(3):  # a wrap that lands outside the range: take the other turn
                if e[k] > hi[k]:
                    e[k] -= 2 * np.pi
                elif e[k] < lo[k]:
                    e[k] += 2 * np.pi
            key = (bool(np.any(e < lo - 1e-9) or np.any(e > hi + 1e-9)), float(np.sum(np.abs(e - cur[3:]))))
            if best is None or key < best[0]:
                best = (key, e)
        q = np.concatenate([p_base - self.b["origin0"], best[1]])
        q = np.clip(q, self.jnt_range[:, 0], self.jnt_range[:, 1])
        work.qpos[self.qpos_adr] = q
        mujoco.mj_kinematics(self.model, work)
        mujoco.mj_comPos(self.model, work)
        return q.copy()


# G1: the Shadow Hand is welded to each wrist (no WRJ joints), 7 arm joints per side.
G1_ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
G1_HOME = {"right": np.array([0.2, -0.2, 0.0, 1.28, 0.0, 0.0, 0.0]),
           "left": np.array([0.2, 0.2, 0.0, 1.28, 0.0, 0.0, 0.0])}
# The scene's arm pose (hand_policy's home) hangs the hands beside the hips, below the table top;
# every straight joint path from there to the table sweeps through the table edge or the hips.
# The agent starts (and home() returns) at this ready pose instead: palm facing inward, fingers
# forward, the TCP over the near table edge at (-0.55, +-0.20, 0.92) (IK-solved; the joint path
# from the hanging pose is collision-free).
G1_READY = {"right": np.array([1.764, -0.223, -1.003, -1.013, 1.319, -0.15, 0.645]),
            "left": np.array([1.589, 0.169, 1.185, -1.001, 1.777, -0.09, 0.68])}
G1_SEED_OFFSETS = [np.array(s) for s in (
    [0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.0], [-0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.5, -0.4, 0.8, -0.6, -1.0, 0.4, 0.0], [-0.4, 0.5, -0.8, 1.0, 1.0, -0.4, 0.5],
    [0.8, 0.2, -0.6, -1.0, 0.6, 1.0, -0.4], [-0.8, -0.2, 0.6, 1.2, -0.6, -1.0, 0.4],
    [-1.0, 0.8, 1.5, 0.4, 1.2, -0.8, -0.6], [0.3, -0.9, -1.2, 1.5, 0.8, 0.3, -1.0])]


class G1Binding(HandBinding):
    robot_id = "unitree_g1"
    prefixes = ("g1_",)

    def __init__(self, model, data):
        super().__init__(model)
        self._hand_init(data)
        self.iks = {}
        for side in self.arms:
            letter = "lh" if side == "left" else "rh"
            local, rot = self.tcp_local(side)
            joints = [f"g1_{side}_{j}_joint" for j in G1_ARM]
            self.iks[side] = FrameIK(model, joints, f"g1_{side}_sh_{letter}_palm", local, rot, G1_HOME[side])
        self._set_arm(data)

    def prepare(self, data):
        """Arms to G1_READY; robots.pose_g1 sets joint positions only, so hold every actuator there."""
        from llm_policy_maker.robots import hold_current_pose
        for side in self.arms:
            joints = [f"g1_{side}_{j}_joint" for j in G1_ARM]
            for name, q in zip(joints, G1_READY[side]):
                data.qpos[self.model.joint(name).qposadr[0]] = q
        mujoco.mj_forward(self.model, data)
        hold_current_pose(self.model, data)

    def _make_digits(self, side):
        letter = "lh" if side == "left" else "rh"
        p = f"g1_{side}_sh_{letter}_"
        return HandDigits(self.model, p, p, has_wrist=False)

    def make_ik(self, data):
        pass

    def is_finger(self, name):
        return any(name.startswith(h.body_prefix) for h in self.digits.values())

    def _set_arm(self, data):
        side = self.arm
        self.arm_joint_names = [f"g1_{side}_{j}_joint" for j in G1_ARM]
        self.arm_qadr = np.array([self.model.joint(n).qposadr[0] for n in self.arm_joint_names])
        self.arm_act = np.array([self.model.actuator(n).id for n in self.arm_joint_names])
        self.speed_limit = np.full(7, 2.0)
        self.ik = self.iks[side]

    def arm_bases(self, data):
        return {s: data.xpos[self.model.body(f"g1_{s}_shoulder_pitch_link").id].tolist() for s in self.arms}

    def solve(self, work, pos, quat):
        ready, home = G1_READY[self.arm], G1_HOME[self.arm]
        return solve_seeded(self.ik, work, pos, quat, [ready] + [ready + o for o in G1_SEED_OFFSETS]
                            + [home + o for o in G1_SEED_OFFSETS[:3]])

    def home_q(self):
        return G1_READY[self.arm].copy()


BINDINGS = {"franka_panda": PandaBinding, "so101": SO101Binding,
            "shadow_hand_x2": ShadowX2Binding, "unitree_g1": G1Binding}


def make_binding(robot_id: str, model, data) -> Binding:
    if robot_id not in BINDINGS:
        raise ValueError(f"no agent SDK binding for robot {robot_id!r}")
    return BINDINGS[robot_id](model, data)
