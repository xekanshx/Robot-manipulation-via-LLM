"""Skill: Shadow Hand picks the test tube out of the rack and holds it.

Robot: shadow_hand_x2 (left hand by default, the one nearest the rack).
Scene: chem_lab. Simulation: real contact physics. The tube is lifted by
finger friction only (no welds), so the skill can genuinely fail.

Reference grip (user's photo, 2026-11-13): tube upright, held on its upper
part; index, middle and ring fingers lie side by side across it (index on
top), the thumb presses from the opposite side, the palm faces the tube, and
the pinky stays out of the way.

Hand frame (measured on this model, see CLAUDE.md): with the 6-DOF base at
zero, finger direction f = +x, stacking direction s (pinky -> index) = +y,
palm normal n = +z (fingers curl toward +z), and f x s = n. So putting the
hand's (f, s, n) at a world frame `fsn` is just base rotation = fsn. The grip is specified in a frame built
from the tube's actual axis (it leans in the rack), so the same parameters
work wherever the tube is.

Phases (each is plain position-actuator targets, stepped with mj_step):
  pregrasp  base moves to the grasp pose, backed off along -n, hand preshaped
  approach  base moves along +n until the tube is between thumb and fingers
  close     fingers and thumb close until contact stops them (force-limited)
  lift      base rises LIFT_HEIGHT
  straighten  hand rotates about the grip so the (initially leaning) tube is upright
  hold      base holds still; success is checked at the end
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import mujoco
import numpy as np

from llm_policy_maker.robots import shadow_base_names



@dataclass
class GripParams:
    """Grip geometry relative to the tube, and finger targets. Lengths in m."""
    # Direction n points (palm -> tube), measured from the RACK's long axis:
    # -90 = palm faces the rack's -y side, i.e. the hand sits beside the rack's
    # +y edge. Relative to the rack so the palm-past-the-edge trick survives
    # the rack being rotated.
    approach_azimuth_deg: float = -90.0
    tilt_deg: float = -10.0              # rotation of f/s about n; negative = fingertips slope down (photo)
    grip_below_top: float = 0.018        # tube top -> grasp point along the tube axis
    # Grasp point (on the tube axis) in palm-relative f/s/n coordinates. Chosen
    # from the measured fingertip/thumb sweep: half-curled fingertips reach
    # f~95-105 mm, n~45-60 mm; the opposed thumb tip reaches f~80-86, n~40-57.
    # The tube sits where they meet, between index (s=28 mm) and middle (s=9).
    # grasp_n puts the palm just past the rack's side edge (rack half-width
    # 42 mm), so the hand can sit low enough for the photo's grip instead of
    # hovering over the rack top.
    grasp_f: float = 0.0930              # along the fingers from the palm origin
    grasp_s: float = 0.010               # across the fingers (toward index)
    grasp_n: float = 0.0580              # in front of the palm
    # (grasp_f, grasp_n) = (93, 58) mm is the max-margin point of a 2D physics
    # sweep: the valid region is a diagonal band (further out along the fingers
    # needs the palm closer), and every neighbour within +/-1.5 mm, +/-2 mm passes.
    backoff: float = 0.05                # pregrasp distance along -n
    # Preshape (open) and closed targets for each finger's J3 (knuckle) and J0 (coupled J1+J2).
    pre_j3: float = 0.2
    pre_j0: float = 0.3
    close_j3: float = 1.4
    close_j0: float = 2.4
    grip_fingers: tuple[str, ...] = ("FF", "MF", "RF")
    # Pinky: "open" (straight, beside the rack edge), "tuck" (curled into the
    # palm) or "follow" (closes with the gripping fingers).
    pinky: str = "open"
    # Wrist (WRJ1 flexion, WRJ2 deviation), held throughout. Cocking the wrist
    # angles the thick forearm housing up and away from the rack edge.
    wrj1: float = 0.0
    wrj2: float = 0.0
    # Thumb, opposed, pressing from the palm/wrist side directly opposite the
    # fingers at grip height (joint-space search: THJ5=1.0, THJ4=1.22, THJ2=-0.5,
    # THJ1~1.0 puts the pad on the tube). It closes by curling THJ1 and THJ2
    # together until contact; curling THJ2 too (to -0.05) lets the pad reach
    # the tube even when it sits a few mm further out than nominal.
    th5: float = 1.0      # rotation toward the palm
    th4_pre: float = 1.22  # opposition
    th4_close: float = 1.22
    th2_pre: float = -0.5
    th2_close: float = -0.05
    th1_pre: float = 0.5
    th1_close: float = 1.4
    # Once a digit touches the tube its targets freeze this far (rad) past the
    # contact position: a gentle, balanced squeeze instead of full actuator force.
    squeeze: float = 0.10


@dataclass
class Timing:
    pregrasp: float = 2.5
    approach: float = 0.8
    close_thumb: float = 0.5  # thumb first, as a backstop the fingers press the tube into
    close: float = 1.0
    lift: float = 1.2
    straighten: float = 0.8
    hold: float = 1.0


LIFT_HEIGHT = 0.10
# Actuators that close each digit (all close toward larger values).
DIGIT_CLOSE_ACTUATORS = {
    "FF": ("FFJ3", "FFJ0"), "MF": ("MFJ3", "MFJ0"), "RF": ("RFJ3", "RFJ0"), "LF": ("LFJ3", "LFJ0"),
    "TH": ("THJ4", "THJ2", "THJ1"),
}
MAX_RACK_DISTURBANCE = 0.003  # the rack must stay put (m)
SAFE_CLEARANCE = 0.25  # extra base height while rotating/travelling to the pregrasp pose


@dataclass
class Result:
    success: bool
    detail: str
    metrics: dict = field(default_factory=dict)


# ---------------------------------------------------------------- geometry
def _tube_axis_local(model: mujoco.MjModel) -> tuple[np.ndarray, float, float]:
    """(unit axis in tube body frame, min, max projection) from the mesh vertices."""
    g = model.geom("test_tube_geom").id
    mid = model.geom_dataid[g]
    v = model.mesh_vert[model.mesh_vertadr[mid] : model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, model.geom_quat[g])
    pts = model.geom_pos[g] + v @ R.reshape(3, 3).T  # body frame
    c = pts - pts.mean(0)
    axis = np.linalg.svd(c, full_matrices=False)[2][0]
    proj = pts @ axis
    return axis, float(proj.min()), float(proj.max())


def tube_axis_world(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(unit axis pointing up, top point, bottom point) of the tube in world."""
    axis_l, lo, hi = _tube_axis_local(model)
    b = model.body("test_tube").id
    R = data.xmat[b].reshape(3, 3)
    a = R @ axis_l
    p_lo = data.xpos[b] + a * lo
    p_hi = data.xpos[b] + a * hi
    if a[2] < 0:
        a, p_lo, p_hi = -a, p_hi, p_lo
    return a, p_hi, p_lo


def grasp_frame(axis: np.ndarray, p: GripParams, rack_yaw: float = 0.0) -> np.ndarray:
    """World [f s n] for the grip: s along the tube axis, n toward the tube from
    the approach azimuth (relative to the rack's yaw), then f/s rotated by tilt about n."""
    s0 = axis / np.linalg.norm(axis)
    az = rack_yaw + np.radians(p.approach_azimuth_deg)
    n = np.array([np.cos(az), np.sin(az), 0.0])
    n -= (n @ s0) * s0
    n /= np.linalg.norm(n)
    f0 = np.cross(s0, n)
    t = np.radians(p.tilt_deg)
    f = np.cos(t) * f0 + np.sin(t) * s0
    s = -np.sin(t) * f0 + np.cos(t) * s0
    return np.column_stack([f, s, n])


def _mat_to_xyz_euler(R: np.ndarray) -> np.ndarray:
    """R = Rx(a) @ Ry(b) @ Rz(c) -> (a, b, c); matches the base's joint order."""
    b = np.arcsin(np.clip(R[0, 2], -1, 1))
    a = np.arctan2(-R[1, 2], R[2, 2])
    c = np.arctan2(-R[0, 1], R[0, 0])
    return np.array([a, b, c])


class ShadowHand:
    """Name lookup + control helpers for one hand of the shadow_hand_x2 robot."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, side: str = "left",
                 wrist: tuple[float, float] = (0.0, 0.0)):
        self.m, self.d, self.side = model, data, side
        self.p = f"{side}_{'lh' if side == 'left' else 'rh'}_"
        self.wrist = wrist  # (WRJ1 flexion, WRJ2 deviation) held during the skill
        self.base_joints = shadow_base_names(side)
        self.base_qadr = np.array([model.joint(j).qposadr[0] for j in self.base_joints])
        self.base_act = np.array([model.actuator(j).id for j in self.base_joints])
        self.palm = model.body(f"{self.p}palm").id
        self._calibrate()

    def act(self, short: str) -> int:
        return self.m.actuator(f"{self.p}A_{short}").id

    def _calibrate(self) -> None:
        """Palm pose at base zero, relative to the base origin.

        R_palm_feat: palm rotation with the wrist straight. The hand-feature
        frame (f, s, n) is attached to the palm and equals the world frame at
        base zero with a straight wrist, so it maps fsn to palm rotation.
        R_palm0 / r_palm0: palm pose with the wrist at `self.wrist`, used to
        solve the base for a desired palm pose."""
        d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, d)
        self.base_origin0 = d.xpos[self.m.body(f"{self.side}_base").id].copy()
        self.R_palm_feat = d.xmat[self.palm].reshape(3, 3).copy()
        for name, q in zip(("WRJ1", "WRJ2"), self.wrist):
            d.qpos[self.m.joint(f"{self.p}{name}").qposadr[0]] = q
        mujoco.mj_forward(self.m, d)
        self.R_palm0 = d.xmat[self.palm].reshape(3, 3).copy()
        self.r_palm0 = d.xpos[self.palm] - self.base_origin0

    def base_qpos_for_palm(self, R_palm: np.ndarray, p_palm: np.ndarray) -> np.ndarray:
        R_base = R_palm @ self.R_palm0.T
        p_base = p_palm - R_base @ self.r_palm0
        return np.concatenate([p_base - self.base_origin0, _mat_to_xyz_euler(R_base)])

    def palm_pose_for_grasp(self, fsn: np.ndarray, grasp_point: np.ndarray, p: GripParams):
        R_palm = fsn @ self.R_palm_feat
        offset_fsn = np.array([p.grasp_f, p.grasp_s, p.grasp_n])
        p_palm = grasp_point - fsn @ offset_fsn
        return R_palm, p_palm

    def set_fingers(self, j3: float, j0: float, p: GripParams, thumb: tuple[float, ...]) -> None:
        for f in ("FF", "MF", "RF", "LF"):
            gripping = f in p.grip_fingers or (f == "LF" and p.pinky == "follow")
            if f == "LF" and p.pinky == "tuck":
                tj3, tj0 = 1.5, 2.6  # curled into the palm, out of the way
            elif gripping:
                tj3, tj0 = j3, j0
            else:
                tj3, tj0 = 0.0, 0.0
            self.d.ctrl[self.act(f"{f}J3")] = tj3
            self.d.ctrl[self.act(f"{f}J0")] = tj0
            self.d.ctrl[self.act(f"{f}J4")] = 0.0
        th5, th4, th1, th2 = thumb
        self.d.ctrl[self.act("THJ5")] = th5
        self.d.ctrl[self.act("THJ4")] = th4
        self.d.ctrl[self.act("THJ3")] = 0.0
        self.d.ctrl[self.act("THJ2")] = th2
        self.d.ctrl[self.act("THJ1")] = th1
        self.d.ctrl[self.act("WRJ1")] = self.wrist[0]
        self.d.ctrl[self.act("WRJ2")] = self.wrist[1]

    def digit_contacts(self, body_name: str = "test_tube") -> set[str]:
        """Which digits ('TH', 'FF', ...) / 'palm' currently touch the given body."""
        target = self.m.body(body_name).id
        out = set()
        for c in self.d.contact[: self.d.ncon]:
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            other = b2 if b1 == target else b1 if b2 == target else None
            if other is None:
                continue
            name = self.m.body(other).name
            if not name.startswith(self.p):
                continue
            part = name[len(self.p):]
            out.add(part[:2].upper() if part[:2] in ("th", "ff", "mf", "rf", "lf") else part)
        return out


def _straighten_qpos(hand: "ShadowHand", d: mujoco.MjData, q_now: np.ndarray) -> np.ndarray:
    """Base target that rotates the hand about the tube's grip point so the
    tube axis becomes vertical (minimal rotation)."""
    m = hand.m
    axis, top, bottom = tube_axis_world(m, d)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(axis, z)
    sin, cos = np.linalg.norm(v), float(axis @ z)
    if sin < 1e-6:
        return q_now.copy()
    k = v / sin
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R_align = np.eye(3) + sin * K + (1 - cos) * K @ K
    pivot = (top + bottom) / 2
    R_palm = d.xmat[hand.palm].reshape(3, 3)
    p_palm = d.xpos[hand.palm]
    return hand.base_qpos_for_palm(R_align @ R_palm, pivot + R_align @ (p_palm - pivot))


def _run(m, d, steps: int, on_step: Callable | None) -> None:
    for _ in range(steps):
        mujoco.mj_step(m, d)
        if on_step:
            on_step(m, d)


def _move_base(hand: ShadowHand, q_from: np.ndarray, q_to: np.ndarray, duration: float,
               on_step: Callable | None, finger_fn: Callable[[float], None] | None = None) -> None:
    m, d = hand.m, hand.d
    n = max(1, int(round(duration / m.opt.timestep)))
    for i in range(1, n + 1):
        t = i / n
        s = t * t * (3 - 2 * t)  # smoothstep
        d.ctrl[hand.base_act] = q_from + (q_to - q_from) * s
        if finger_fn:
            finger_fn(s)
        mujoco.mj_step(m, d)
        if on_step:
            on_step(m, d)


def hold_test_tube(model: mujoco.MjModel, data: mujoco.MjData, side: str = "left",
                   params: GripParams | None = None, timing: Timing | None = None,
                   on_step: Callable[[mujoco.MjModel, mujoco.MjData], None] | None = None) -> Result:
    """Run the skill from the current state. Steps physics; returns a verified Result."""
    p, T = params or GripParams(), timing or Timing()
    m, d = model, data
    hand = ShadowHand(m, d, side, wrist=(p.wrj1, p.wrj2))

    axis, top, bottom = tube_axis_world(m, d)
    tube_len = float(np.linalg.norm(top - bottom))
    R_rack = d.xmat[m.body("purple_tube_rack").id].reshape(3, 3)
    rack_yaw = float(np.arctan2(R_rack[1, 0], R_rack[0, 0]))
    fsn = grasp_frame(axis, p, rack_yaw)
    grasp_point = top - axis * p.grip_below_top
    R_palm, p_palm = hand.palm_pose_for_grasp(fsn, grasp_point, p)
    q_grasp = hand.base_qpos_for_palm(R_palm, p_palm)
    q_pre = hand.base_qpos_for_palm(R_palm, p_palm - fsn[:, 2] * p.backoff)
    q_now = d.qpos[hand.base_qadr].copy()
    rack = m.body("purple_tube_rack").id
    rack0 = d.xpos[rack].copy()

    pre_thumb = (p.th5, p.th4_pre, p.th1_pre, p.th2_pre)
    closed_thumb = (p.th5, p.th4_close, p.th1_close, p.th2_close)
    hand.set_fingers(p.pre_j3, p.pre_j0, p, pre_thumb)

    # pregrasp. The base rotates about the forearm root, ~0.3 m behind the
    # fingers, so rotating near the bench sweeps the fingers through it. Rise to
    # a safe height, rotate there, travel above the pregrasp pose, then descend.
    z_safe = max(q_pre[2], q_now[2]) + SAFE_CLEARANCE
    q_up = q_now.copy()
    q_up[2] = z_safe
    q_up_rot = q_up.copy()
    q_up_rot[3:] = q_pre[3:]
    q_above = q_pre.copy()
    q_above[2] = z_safe
    for a, b, frac in ((q_now, q_up, 0.2), (q_up, q_up_rot, 0.3), (q_up_rot, q_above, 0.25), (q_above, q_pre, 0.25)):
        _move_base(hand, a, b, T.pregrasp * frac, on_step)
    # approach
    _move_base(hand, q_pre, q_grasp, T.approach, on_step)
    pre_contact = hand.digit_contacts()
    # close: thumb first (fingers stay preshaped), then the fingers press the
    # tube into it. Closing both at once let the ring finger flick the loosely
    # seated 8 g tube over before a pinch formed.
    # Each digit closes until it touches the tube, then its targets freeze just
    # past the contact position (+squeeze). Driving every digit to the far
    # closed target saturated the finger actuators (~20 N at the tip), and the
    # unbalanced squeeze shoved the tube into the cavity wall, dragging the rack.
    frozen: dict[str, dict[int, float]] = {}

    def freeze_on_contact() -> None:
        for dg in hand.digit_contacts() & DIGIT_CLOSE_ACTUATORS.keys():
            if dg not in frozen:
                frozen[dg] = {}
                for short in DIGIT_CLOSE_ACTUATORS[dg]:
                    a = hand.act(short)
                    lo, hi = m.actuator_ctrlrange[a]
                    frozen[dg][a] = float(np.clip(d.actuator_length[a] + p.squeeze, lo, hi))
        for targets in frozen.values():
            for a, v in targets.items():
                d.ctrl[a] = v

    def closing_thumb(s: float) -> None:
        th = tuple(a + (b - a) * s for a, b in zip(pre_thumb, closed_thumb))
        hand.set_fingers(p.pre_j3, p.pre_j0, p, th)
        freeze_on_contact()

    def closing_fingers(s: float) -> None:
        j3 = p.pre_j3 + (p.close_j3 - p.pre_j3) * s
        j0 = p.pre_j0 + (p.close_j0 - p.pre_j0) * s
        hand.set_fingers(j3, j0, p, closed_thumb)
        freeze_on_contact()
    _move_base(hand, q_grasp, q_grasp, T.close_thumb, on_step, closing_thumb)
    _move_base(hand, q_grasp, q_grasp, T.close, on_step, closing_fingers)
    grip_contacts = hand.digit_contacts()
    tube_bottom0 = bottom[2]
    # lift
    q_lift = q_grasp.copy()
    q_lift[2] += LIFT_HEIGHT
    _move_base(hand, q_grasp, q_lift, T.lift, on_step)
    # straighten: the tube was gripped at its in-rack lean (~15 deg); rotate the
    # hand about the grip point until the tube is upright, as in the reference.
    q_up = _straighten_qpos(hand, d, q_lift)
    _move_base(hand, q_lift, q_up, T.straighten, on_step)
    # hold
    _run(m, d, int(round(T.hold / m.opt.timestep)), on_step)

    axis2, top2, bottom2 = tube_axis_world(m, d)
    final_contacts = hand.digit_contacts()
    rise = float(bottom2[2] - tube_bottom0)
    tilt = float(np.degrees(np.arccos(np.clip(axis2[2], -1, 1))))
    fingers_on = sorted(c for c in final_contacts if c in ("FF", "MF", "RF", "LF"))
    rack_moved = float(np.linalg.norm(d.xpos[rack] - rack0))
    ok = (rise > 0.8 * LIFT_HEIGHT and "TH" in final_contacts and len(fingers_on) >= 2
          and rack_moved < MAX_RACK_DISTURBANCE)
    metrics = {
        "rise_m": round(rise, 4), "rack_moved_mm": round(rack_moved * 1000, 1), "tube_tilt_deg": round(tilt, 1), "tube_len_m": round(tube_len, 4),
        "contacts_after_approach": sorted(pre_contact), "contacts_after_close": sorted(grip_contacts),
        "contacts_final": sorted(final_contacts),
    }
    detail = (f"lifted {rise * 1000:.0f} mm (need {0.8 * LIFT_HEIGHT * 1000:.0f}), tilt {tilt:.0f} deg, "
              f"rack moved {rack_moved * 1000:.1f} mm (max {MAX_RACK_DISTURBANCE * 1000:.0f}), "
              f"touching: {', '.join(sorted(final_contacts)) or 'nothing'}")
    return Result(ok, detail, metrics)
