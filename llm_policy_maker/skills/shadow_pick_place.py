"""Parameterized, contact-only left Shadow Hand pick, lift, and place for uploads.

The geometry and every grip target are measured/validated before stepping.  A
fresh upload_bench model is built for every call, including sweep cases.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Callable, Literal

import mujoco
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from llm_policy_maker.collision_proxy import load_and_validate
from llm_policy_maker.robots import build
from llm_policy_maker.uploads import object_dir, read_object
from llm_policy_maker.skills.shadow_hand_hold_test_tube import (
    DIGIT_CLOSE_ACTUATORS, SAFE_CLEARANCE, GripParams, ShadowHand,
    _move_base, grasp_frame,
)

MAX_PREGRASP_TILT_DEG = 10.0
MIN_LIFT_M = 0.080
MAX_PLACE_OFFSET_M = 0.010
MAX_PLACE_TILT_DEG = 5.0
MAX_PLACE_ORIENTATION_DEG = 5.0
SETTLE_S = 0.5
INITIAL_SETTLE_S = 1.0
SWEEP_PASS_FRACTION = 0.80


class PickPlaceParams(BaseModel):
    """All angles are degrees, lengths meters, and phase times seconds."""

    model_config = ConfigDict(extra="forbid")

    approach_azimuth_deg: float = Field(-90, ge=-180, le=180, description="Horizontal palm-to-object approach azimuth in degrees from world +X.")
    tilt_deg: float = Field(-10, ge=-45, le=45, description="Finger slope about the palm normal in degrees; negative slopes fingertips down.")
    grasp_height_fraction: float = Field(0.70, ge=0.10, le=0.95, description="Grasp point height as a fraction of the visual object's principal-axis height above its bottom.")
    grasp_f: float = Field(0.093, ge=0.03, le=0.16, description="Object grasp point offset from palm along the fingers, meters.")
    grasp_s: float = Field(0.010, ge=-0.06, le=0.06, description="Object grasp point offset from palm toward the index finger, meters.")
    grasp_n: float = Field(0.058, ge=0.015, le=0.12, description="Object grasp point offset in front of the palm, meters.")
    backoff: float = Field(0.05, ge=0.01, le=0.15, description="Pregrasp and retreat distance opposite the palm normal, meters.")
    grip_fingers: tuple[Literal["FF", "MF", "RF", "LF"], ...] = Field(("FF", "MF", "RF"), min_length=2, max_length=4, description="Two to four fingers commanded to grip, in addition to the thumb; units: digit names.")
    pinky: Literal["open", "tuck", "follow"] = Field("open", description="Little-finger behavior: straight, curled away, or gripping; units: mode.")
    closing_order: Literal["thumb_first", "fingers_first"] = Field("thumb_first", description="Which side closes first; units: order.")
    release_order: Literal["fingers_first", "thumb_first"] = Field("fingers_first", description="Which side opens first while the object rests on the table; units: order.")
    squeeze_rad: float = Field(0.10, ge=0, le=0.30, description="Extra actuator target after first digit contact, radians.")
    pre_j3_rad: float = Field(0.2, ge=0, le=1.0, description="Open finger J3 preshape target, radians.")
    pre_j0_rad: float = Field(0.3, ge=0, le=1.2, description="Open finger J0 preshape target, radians.")
    close_j3_rad: float = Field(1.4, ge=0.5, le=1.6, description="Finger J3 closing target before contact freeze, radians.")
    close_j0_rad: float = Field(2.4, ge=0.8, le=2.8, description="Finger J0 closing target before contact freeze, radians.")
    th5_rad: float = Field(1.0, ge=-0.5, le=1.4, description="Thumb THJ5 opposition target throughout, radians.")
    th4_pre_rad: float = Field(1.22, ge=0, le=1.3, description="Thumb THJ4 preshape target, radians.")
    th4_close_rad: float = Field(1.22, ge=0, le=1.3, description="Thumb THJ4 close target, radians.")
    th2_pre_rad: float = Field(-0.5, ge=-0.7, le=0.6, description="Thumb THJ2 preshape target, radians.")
    th2_close_rad: float = Field(-0.05, ge=-0.7, le=0.6, description="Thumb THJ2 closing target, radians.")
    th1_pre_rad: float = Field(0.5, ge=-0.25, le=1.5, description="Thumb THJ1 preshape target, radians.")
    th1_close_rad: float = Field(1.4, ge=-0.25, le=1.5, description="Thumb THJ1 closing target, radians.")
    release_j3_rad: float = Field(0, ge=0, le=1.0, description="Finger J3 target after release, radians.")
    release_j0_rad: float = Field(0, ge=0, le=1.2, description="Finger J0 target after release, radians.")
    th4_release_rad: float = Field(0, ge=0, le=1.3, description="Thumb THJ4 target after release, radians.")
    th2_release_rad: float = Field(-0.5, ge=-0.7, le=0.6, description="Thumb THJ2 target after release, radians.")
    th1_release_rad: float = Field(-0.2, ge=-0.25, le=1.5, description="Thumb THJ1 target after release, radians.")
    wrj1_rad: float = Field(0, ge=-0.7, le=0.5, description="Held wrist flexion WRJ1 target, radians.")
    wrj2_rad: float = Field(0, ge=-0.5, le=0.5, description="Held wrist deviation WRJ2 target, radians.")
    pregrasp_s: float = Field(2.5, ge=0.4, le=8, description="Safe-height rise, rotate, travel, and descent duration, seconds.")
    approach_s: float = Field(0.8, ge=0.1, le=4, description="Palm-normal approach duration, seconds.")
    close_first_s: float = Field(0.5, ge=0.1, le=3, description="First side of the grip closing duration, seconds.")
    close_second_s: float = Field(1.0, ge=0.1, le=4, description="Second side of the grip closing duration, seconds.")
    lift_s: float = Field(1.2, ge=0.2, le=5, description="Lift travel duration, seconds.")
    hold_s: float = Field(1.0, ge=0.2, le=5, description="Stationary hold duration, seconds.")
    lift_height_m: float = Field(0.10, ge=0.08, le=0.25, description="Commanded object lift height, meters.")
    place_descent_speed_m_s: float = Field(0.05, ge=0.01, le=0.20, description="Mean hand descent speed during placement, meters per second.")
    place_xy_gain: float = Field(1.0, ge=0, le=2, description="Proportional hand XY correction per meter of observed object XY error during lowering; unitless.")
    release_s: float = Field(0.6, ge=0.2, le=4, description="Total ordered digit opening duration, seconds.")
    retreat_s: float = Field(0.8, ge=0.2, le=4, description="Palm-normal retreat duration, seconds.")
    retreat_lift_m: float = Field(0.06, ge=0, le=0.15, description="Vertical hand clearance before moving away from the released object, meters.")

    @model_validator(mode="after")
    def check_digits(self):
        if len(set(self.grip_fingers)) != len(self.grip_fingers):
            raise ValueError("grip_fingers must be unique")
        if "LF" in self.grip_fingers and self.pinky != "follow":
            raise ValueError("LF grip requires pinky='follow'")
        return self

    def grip(self) -> GripParams:
        return GripParams(approach_azimuth_deg=self.approach_azimuth_deg, tilt_deg=self.tilt_deg,
                          grasp_f=self.grasp_f, grasp_s=self.grasp_s, grasp_n=self.grasp_n,
                          backoff=self.backoff, grip_fingers=self.grip_fingers, pinky=self.pinky,
                          squeeze=self.squeeze_rad, pre_j3=self.pre_j3_rad, pre_j0=self.pre_j0_rad,
                          close_j3=self.close_j3_rad, close_j0=self.close_j0_rad,
                          th5=self.th5_rad, th4_pre=self.th4_pre_rad, th4_close=self.th4_close_rad,
                          th2_pre=self.th2_pre_rad, th2_close=self.th2_close_rad,
                          th1_pre=self.th1_pre_rad, th1_close=self.th1_close_rad,
                          wrj1=self.wrj1_rad, wrj2=self.wrj2_rad)


@dataclass
class ObjectGeometry:
    object_id: str
    dimensions_mm: tuple[float, float, float]
    principal_axis_local: tuple[float, float, float]
    center_of_mass_height_mm: float
    footprint_mm: tuple[float, float]
    aspect_ratio: float
    piece_count: int
    mass_g: float


@dataclass
class Result:
    success: bool
    detail: str
    metrics: dict = field(default_factory=dict)
    failure_phase: str | None = None
    failure_reason: str | None = None


def _mesh_geometry(object_id: str):
    meta = read_object(object_id)
    if not meta["placeable"]:
        raise ValueError("uploaded object is not placeable")
    mesh = load_and_validate(object_dir(object_id) / "object.glb", meta["assumed_scale"]).mesh
    vertices = np.asarray(mesh.vertices)
    centered = vertices - vertices.mean(axis=0)
    _, _, vectors = np.linalg.svd(centered, full_matrices=False)
    axis = vectors[0]
    if axis[2] < 0:
        axis = -axis
    # Near-symmetric meshes can have an arbitrary principal direction.  The
    # upright dimension is the one relevant to pregrasp and placement.
    if abs(axis[2]) < 0.7:
        axis = np.array([0., 0., 1.])
    axis /= np.linalg.norm(axis)
    return meta, mesh, axis


def describe_object(object_id: str) -> ObjectGeometry:
    """Return mesh-derived dimensions and support geometry for an uploaded id."""
    meta, mesh, axis = _mesh_geometry(object_id)
    bounds = np.asarray(mesh.bounds)
    dimensions = bounds[1] - bounds[0]
    com = np.asarray(mesh.center_mass if mesh.is_volume else (bounds[0] + bounds[1]) / 2)
    footprint = dimensions[:2]
    return ObjectGeometry(object_id, tuple(float(v * 1000) for v in dimensions),
                          tuple(float(v) for v in axis), float((com[2] - bounds[0, 2]) * 1000),
                          tuple(float(v * 1000) for v in footprint),
                          float(dimensions[2] / max(footprint)), int(meta["piece_count"]),
                          float(meta["mass_g"]))


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(float(a @ b), -1, 1))))


def _object_points(data, bid: int, points: np.ndarray) -> np.ndarray:
    return data.xpos[bid] + points @ data.xmat[bid].reshape(3, 3).T


def _step_count(model, seconds: float) -> int:
    return max(1, round(seconds / model.opt.timestep))


class _Abort(Exception):
    pass


def pick_place(object_id: str, params: PickPlaceParams | dict | None = None,
               *, shift_xy: tuple[float, float] = (0, 0), yaw_rad: float = 0,
               on_step: Callable[[mujoco.MjModel, mujoco.MjData], None] | None = None) -> Result:
    """Build a fresh upload bench and run the complete physics skill."""
    p = params if isinstance(params, PickPlaceParams) else PickPlaceParams.model_validate(params or {})
    geometry = describe_object(object_id)
    _, mesh, axis_local = _mesh_geometry(object_id)
    # Every visual vertex is used for the exact bottom support measurement.
    # Trimesh's convex-hull shortcut needs scipy, which is not installed here.
    points = np.asarray(mesh.vertices)
    model, data, _ = build("shadow_hand_x2", "upload_bench", object_id)
    name = f"uploaded_{object_id[:12]}"
    bid = model.body(name).id
    joint = next(j for j in range(model.njnt) if model.jnt_bodyid[j] == bid and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE)
    qadr = model.jnt_qposadr[joint]
    data.qpos[qadr:qadr + 2] += shift_xy
    data.qpos[qadr + 3:qadr + 7] = [math.cos(yaw_rad / 2), 0, 0, math.sin(yaw_rad / 2)]
    mujoco.mj_forward(model, data)
    wall0, sim0 = time.perf_counter(), float(data.time)
    phase = "settle"
    failure = None
    max_tilt_before_close = 0.0
    min_hold_rise = float("inf")
    peak_rise = -float("inf")
    start_axis = None
    start_bottom = None
    start_center = None
    start_quat = None
    hand = None
    table_contact = None
    checkpoints = {}

    def state():
        rotation = data.xmat[bid].reshape(3, 3)
        axis = rotation @ axis_local
        bottom = float(data.xpos[bid, 2] + np.min(points @ rotation[2]))
        return axis, bottom

    def tick(m, d):
        nonlocal failure, max_tilt_before_close, min_hold_rise, peak_rise, table_contact
        if on_step:
            on_step(m, d)
        axis, bottom = state()
        if start_axis is None:
            if _angle_deg(axis, np.array([0., 0., 1.])) > MAX_PREGRASP_TILT_DEG:
                failure = ("settle", "toppled_before_grasp")
                raise _Abort
            return
        rise = bottom - start_bottom
        if phase in ("pregrasp", "approach", "close"):
            tilt = _angle_deg(axis, start_axis)
            max_tilt_before_close = max(max_tilt_before_close, tilt)
            if tilt > MAX_PREGRASP_TILT_DEG:
                failure = (phase, "toppled_before_grasp")
                raise _Abort
        if phase in ("lift", "hold"):
            peak_rise = max(peak_rise, rise)
            if phase == "hold":
                min_hold_rise = min(min_hold_rise, rise)
        if hand and phase in ("pregrasp", "approach", "close", "lift", "hold", "lower", "release", "retreat"):
            for c in d.contact[:d.ncon]:
                b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
                if ((m.body(b1).name.startswith(hand.p) and m.body(b2).name == "table") or
                    (m.body(b2).name.startswith(hand.p) and m.body(b1).name == "table")):
                    table_contact = {"body1": m.body(b1).name, "body2": m.body(b2).name,
                                     "distance_mm": round(float(c.dist) * 1000, 2),
                                     "sim_time_s": round(float(d.time), 3)}
                    failure = (phase, "hand_collision_with_table")
                    raise _Abort

    try:
        for _ in range(_step_count(model, INITIAL_SETTLE_S)):
            mujoco.mj_step(model, data)
            tick(model, data)
        start_axis, start_bottom = state()
        start_center = data.xpos[bid].copy()
        start_quat = data.xquat[bid].copy()
        # Use the mesh's central principal-axis line.  Extreme vertices are on
        # a box corner or cylinder rim and would bias every grasp sideways.
        mesh_center = np.asarray(mesh.bounds).mean(axis=0)
        local_projections = (points - mesh_center) @ axis_local
        lo, hi = float(local_projections.min()), float(local_projections.max())
        top, bottom_point = _object_points(
            data, bid, np.array([mesh_center + axis_local * hi,
                                 mesh_center + axis_local * lo]))
        grasp_point = bottom_point + p.grasp_height_fraction * (top - bottom_point)
        hand = ShadowHand(model, data, "left", wrist=(p.wrj1_rad, p.wrj2_rad))
        grip = p.grip()
        object_rotation = data.xmat[bid].reshape(3, 3)
        object_yaw = float(math.atan2(object_rotation[1, 0], object_rotation[0, 0]))
        fsn = grasp_frame(start_axis, grip, object_yaw)
        R_palm, palm_pos = hand.palm_pose_for_grasp(fsn, grasp_point, grip)
        q_grasp = hand.base_qpos_for_palm(R_palm, palm_pos)
        q_pre = hand.base_qpos_for_palm(R_palm, palm_pos - fsn[:, 2] * p.backoff)
        q_now = data.qpos[hand.base_qadr].copy()
        pre_thumb = (p.th5_rad, p.th4_pre_rad, p.th1_pre_rad, p.th2_pre_rad)
        close_thumb = (p.th5_rad, p.th4_close_rad, p.th1_close_rad, p.th2_close_rad)
        release_thumb = (p.th5_rad, p.th4_release_rad, p.th1_release_rad, p.th2_release_rad)
        hand.set_fingers(p.pre_j3_rad, p.pre_j0_rad, grip, pre_thumb)
        z_safe = max(q_pre[2], q_now[2]) + SAFE_CLEARANCE
        q_up = q_now.copy(); q_up[2] = z_safe
        q_rot = q_up.copy(); q_rot[3:] = q_pre[3:]
        q_above = q_pre.copy(); q_above[2] = z_safe
        phase = "pregrasp"
        for a, b, frac in ((q_now, q_up, .2), (q_up, q_rot, .3),
                           (q_rot, q_above, .25), (q_above, q_pre, .25)):
            _move_base(hand, a, b, p.pregrasp_s * frac, tick)
        phase = "approach"
        _move_base(hand, q_pre, q_grasp, p.approach_s, tick)
        approach_contacts = sorted(hand.digit_contacts(name))
        frozen: dict[str, dict[int, float]] = {}

        def freeze():
            for digit in hand.digit_contacts(name) & DIGIT_CLOSE_ACTUATORS.keys():
                if digit not in frozen:
                    frozen[digit] = {}
                    for short in DIGIT_CLOSE_ACTUATORS[digit]:
                        act = hand.act(short)
                        lo, hi = model.actuator_ctrlrange[act]
                        frozen[digit][act] = float(np.clip(data.actuator_length[act] + p.squeeze_rad, lo, hi))
            for targets in frozen.values():
                for act, target in targets.items():
                    data.ctrl[act] = target

        def thumb_motion(s, fingers_closed):
            thumb = tuple(a + (b - a) * s for a, b in zip(pre_thumb, close_thumb))
            j3, j0 = (p.close_j3_rad, p.close_j0_rad) if fingers_closed else (p.pre_j3_rad, p.pre_j0_rad)
            hand.set_fingers(j3, j0, grip, thumb)
            freeze()

        def finger_motion(s, thumb_closed):
            j3 = p.pre_j3_rad + (p.close_j3_rad - p.pre_j3_rad) * s
            j0 = p.pre_j0_rad + (p.close_j0_rad - p.pre_j0_rad) * s
            hand.set_fingers(j3, j0, grip, close_thumb if thumb_closed else pre_thumb)
            freeze()

        phase = "close"
        if p.closing_order == "thumb_first":
            _move_base(hand, q_grasp, q_grasp, p.close_first_s, tick, lambda s: thumb_motion(s, False))
            _move_base(hand, q_grasp, q_grasp, p.close_second_s, tick, lambda s: finger_motion(s, True))
        else:
            _move_base(hand, q_grasp, q_grasp, p.close_first_s, tick, lambda s: finger_motion(s, False))
            _move_base(hand, q_grasp, q_grasp, p.close_second_s, tick, lambda s: thumb_motion(s, True))
        close_contacts = sorted(hand.digit_contacts(name))
        if not close_contacts or "TH" not in close_contacts or len(set(close_contacts) & set(p.grip_fingers)) < 2:
            failure = ("close", "no_contact")
            raise _Abort
        q_lift = q_grasp.copy(); q_lift[2] += p.lift_height_m
        phase = "lift"
        _move_base(hand, q_grasp, q_lift, p.lift_s, tick)
        if state()[1] - start_bottom < MIN_LIFT_M:
            failure = ("lift", "slipped_during_lift")
            raise _Abort
        phase = "hold"
        for _ in range(_step_count(model, p.hold_s)):
            mujoco.mj_step(model, data); tick(model, data)
        hold_contacts = sorted(hand.digit_contacts(name))
        if min_hold_rise < MIN_LIFT_M:
            failure = ("hold", "dropped_during_hold")
            raise _Abort
        if "TH" not in hold_contacts or len(set(hold_contacts) & {"FF", "MF", "RF", "LF"}) < 2:
            failure = ("hold", "lost_contact_during_hold")
            raise _Abort
        phase = "lower"
        lower_steps = _step_count(model, p.lift_height_m / p.place_descent_speed_m_s)
        q_lower = q_grasp.copy()
        for i in range(1, lower_steps + 1):
            t = i / lower_steps
            s = t * t * (3 - 2 * t)
            desired = q_lift + (q_grasp - q_lift) * s
            correction = np.clip(p.place_xy_gain * (start_center[:2] - data.xpos[bid, :2]), -.025, .025)
            desired[:2] += correction
            q_lower[:2] = desired[:2]
            data.ctrl[hand.base_act] = desired
            mujoco.mj_step(model, data); tick(model, data)
        checkpoints["after_lower"] = (float(np.linalg.norm(data.xpos[bid, :2] - start_center[:2])) * 1000,
                                       (state()[1] - start_bottom) * 1000)

        def open_fingers(s, thumb_open):
            j3 = p.close_j3_rad + (p.release_j3_rad - p.close_j3_rad) * s
            j0 = p.close_j0_rad + (p.release_j0_rad - p.close_j0_rad) * s
            hand.set_fingers(j3, j0, grip, release_thumb if thumb_open else close_thumb)

        def open_thumb(s, fingers_open):
            th = tuple(a + (b - a) * s for a, b in zip(close_thumb, release_thumb))
            hand.set_fingers(p.release_j3_rad if fingers_open else p.close_j3_rad,
                             p.release_j0_rad if fingers_open else p.close_j0_rad, grip, th)

        phase = "release"
        if p.release_order == "fingers_first":
            _move_base(hand, q_lower, q_lower, p.release_s / 2, tick, lambda s: open_fingers(s, False))
            _move_base(hand, q_lower, q_lower, p.release_s / 2, tick, lambda s: open_thumb(s, True))
        else:
            _move_base(hand, q_lower, q_lower, p.release_s / 2, tick, lambda s: open_thumb(s, False))
            _move_base(hand, q_lower, q_lower, p.release_s / 2, tick, lambda s: open_fingers(s, True))
        checkpoints["after_release"] = (float(np.linalg.norm(data.xpos[bid, :2] - start_center[:2])) * 1000,
                                         (state()[1] - start_bottom) * 1000)
        phase = "retreat"
        q_retreat = q_pre.copy(); q_retreat[:2] += q_lower[:2] - q_grasp[:2]
        q_clear = q_lower.copy(); q_clear[2] += p.retreat_lift_m
        q_retreat[2] += p.retreat_lift_m
        _move_base(hand, q_lower, q_clear, p.retreat_s / 2, tick)
        _move_base(hand, q_clear, q_retreat, p.retreat_s / 2, tick)
        phase = "settle_after_release"
        for _ in range(_step_count(model, SETTLE_S)):
            mujoco.mj_step(model, data); tick(model, data)
        final_axis, _ = state()
        offset = float(np.linalg.norm(data.xpos[bid, :2] - start_center[:2]))
        tilt = _angle_deg(final_axis, start_axis)
        orientation = float(np.degrees(2 * np.arccos(np.clip(abs(float(np.dot(data.xquat[bid], start_quat))), 0, 1))))
        contacts_final = sorted(hand.digit_contacts(name))
        if tilt > MAX_PLACE_TILT_DEG:
            failure = ("settle_after_release", "tipped_on_release")
        elif orientation > MAX_PLACE_ORIENTATION_DEG:
            failure = ("settle_after_release", "place_orientation")
        elif offset > MAX_PLACE_OFFSET_M:
            failure = ("settle_after_release", "place_offset")
        elif contacts_final:
            failure = ("settle_after_release", "hand_contact_after_retreat")
    except _Abort:
        pass
    wall = time.perf_counter() - wall0
    sim = float(data.time - sim0)
    metrics = {"piece_count": geometry.piece_count, "sim_time_s": round(sim, 3),
               "wall_time_s": round(wall, 3), "steps_per_sec": round(sim / wall, 3) if wall else 0,
               "max_pregrasp_tilt_deg": round(max_tilt_before_close, 3),
               "peak_rise_mm": round(peak_rise * 1000, 2) if math.isfinite(peak_rise) else None,
               "min_hold_rise_mm": round(min_hold_rise * 1000, 2) if math.isfinite(min_hold_rise) else None}
    if start_center is not None:
        axis, bottom = state()
        orientation_deg = float(np.degrees(2 * np.arccos(np.clip(abs(float(np.dot(data.xquat[bid], start_quat))), 0, 1))))
        metrics.update({"final_offset_mm": round(float(np.linalg.norm(data.xpos[bid, :2] - start_center[:2])) * 1000, 2),
                        "final_tilt_deg": round(_angle_deg(axis, start_axis), 2),
                        "final_orientation_deg": round(orientation_deg, 2),
                        "final_bottom_delta_mm": round((bottom - start_bottom) * 1000, 2)})
    if hand is not None:
        metrics["contacts_final"] = sorted(hand.digit_contacts(name))
    if table_contact is not None:
        metrics["table_contact"] = table_contact
    if checkpoints:
        metrics["checkpoints_offset_bottom_mm"] = checkpoints
    for key in ("approach_contacts", "close_contacts", "hold_contacts"):
        if key in locals():
            metrics[key] = locals()[key]
    return Result(failure is None, "completed pick, lift, place, release, and retreat" if failure is None
                  else f"{failure[0]}: {failure[1]}", metrics,
                  failure[0] if failure else None, failure[1] if failure else None)


def sweep(object_id: str, params: PickPlaceParams | dict | None = None) -> dict:
    """Nominal plus twelve independent scene/parameter perturbations."""
    p = params if isinstance(params, PickPlaceParams) else PickPlaceParams.model_validate(params or {})
    cases = [("nominal", {}, p)]
    for axis in (0, 1):
        for sign in (-1, 1):
            xy = [0., 0.]; xy[axis] = sign * .01
            cases.append((f"shift_{'xy'[axis]}_{sign:+d}", {"shift_xy": tuple(xy)}, p))
    for sign in (-1, 1):
        cases.append((f"yaw_{sign:+d}", {"yaw_rad": sign * .3}, p))
    for key, delta in (("grasp_f", .003), ("grasp_n", .003), ("approach_azimuth_deg", 5.)):
        for sign in (-1, 1):
            try:
                nudged = PickPlaceParams.model_validate({**p.model_dump(), key: getattr(p, key) + sign * delta})
            except ValidationError:
                nudged = None
            cases.append((f"{key}_{sign:+d}", {}, nudged))
    wall0 = time.perf_counter()
    reports = []
    for label, perturb, case_params in cases:
        if case_params is None:
            reports.append({"case": label, "success": False,
                            "failure_phase": "parameters", "failure_reason": "params_out_of_bounds",
                            "metrics": {}})
            continue
        r = pick_place(object_id, case_params, **perturb)
        reports.append({"case": label, "success": r.success,
                        "failure_phase": r.failure_phase, "failure_reason": r.failure_reason,
                        "metrics": r.metrics})
    passed = sum(r["success"] for r in reports)
    return {"success": reports[0]["success"] and passed / len(reports) >= SWEEP_PASS_FRACTION,
            "passed": passed, "total": len(reports), "wall_time_s": round(time.perf_counter() - wall0, 3),
            "cases": reports}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("object_id")
    parser.add_argument("--params", type=Path)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args()
    p = PickPlaceParams.model_validate_json(args.params.read_text(encoding="utf-8")) if args.params else PickPlaceParams()
    print(json.dumps(asdict(describe_object(args.object_id)), indent=2))
    if args.viewer:
        # The viewer needs the same model that the skill steps.  The CLI's
        # callback receives that model on its first physics step.
        import mujoco.viewer
        viewer = None
        def sync(m, d):
            nonlocal viewer
            if viewer is None:
                viewer = mujoco.viewer.launch_passive(m, d)
                viewer.cam.lookat[:] = d.xpos[m.body(f"uploaded_{args.object_id[:12]}").id]
                viewer.cam.distance = 0.6
            viewer.sync()
        result = pick_place(args.object_id, p, on_step=sync)
        if viewer is not None:
            viewer.close()
    else:
        result = pick_place(args.object_id, p)
    print(json.dumps(asdict(result), indent=2))
    sweep_result = None
    if args.sweep:
        sweep_result = sweep(args.object_id, p)
        print(json.dumps(sweep_result, indent=2))
    return 0 if result.success and (sweep_result is None or sweep_result["success"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
