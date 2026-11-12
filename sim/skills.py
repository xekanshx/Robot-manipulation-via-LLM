"""Shadow Hand skill primitives: open_hand(), hold_knife(), release_knife().

hold_knife() implements a chef's blade/pinch grip, not a power/dagger grip
(reference: a standard "choke up" chef's knife hold -- all four fingers,
including index, curl fully around the handle; only the thumb stays mostly
extended, laid along the blade's flat side near the bolster and pressing
down rather than curling in to meet the fingers, see THUMB_* below and
scene_builder.KNIFE_GRASP_ANCHOR_LOCAL for where that bolster anchor is).
An earlier version of this also held the index finger back at the thumb's
reduced curl (meant to "pinch" opposite the thumb) -- corrected after
comparing against a reference photo: the index finger is not a second pinch
point, it wraps the handle exactly like middle/ring/pinky. Only the thumb
is held back. This -- "every digit wraps the handle except the thumb,
which presses the blade instead" -- is what actually distinguishes "how you
hold a knife to chop vegetables" from "how you hold a knife in a fight".

The hand is *positioned* by scene_builder.place_hand_for_knife_grasp() (this
hand's own measured grasp geometry + knife-geometry-anchored translation --
still only approximate, see that function's docstring), then each finger is
closed by a scripted, contact-driven routine here: curl every finger
together in small increments, physically stepping between each one, and
freeze any finger the instant it actually touches the knife -- rather than
trusting a precomputed target angle, since no finger-joint-level retarget
data exists yet for this hand (real2sim's pipeline only produced a
wrist-frame knife offset, not per-joint angles -- see
06b_align/canonical_grasp.py). This is the same "never trust the model/data
blindly, verify via real contact" pattern so_arm100/skills.py's
pick()/_has_grasp_contact() uses, adapted to a multi-finger hand (closing is
independent per digit, not a single open/close DOF).
"""
from __future__ import annotations

import numpy as np
import mujoco

CLOSE_STEPS = 60          # curl increments swept from open to fully closed
STEPS_PER_INCREMENT = 15  # physics steps settled between each increment

# (knuckle actuator, proximal actuator, curl/tendon actuator, distal body to
# watch for contact, proximal joint's own range, curl tendon actuator's own
# ctrlrange, curl_scale) for each of the 4 fingers. Knuckle (side-to-side)
# is left at 0 throughout -- only proximal + curl do the closing motion.
# curl_scale caps how much of the full range the sweep ever commands (1.0 =
# full wrap); all 4 fingers, including "ff" (index), wrap fully -- only the
# thumb (below) is held back to a reduced curl, see module docstring.
PINCH_CURL_SCALE = 0.85  # thumb only: press against the blade, don't curl in to meet the fingers
WRAP_CURL_SCALE = 1.0    # all 4 fingers: wrap the handle fully

FINGERS = {
    "ff": dict(knuckle="rh_A_FFJ4", proximal="rh_A_FFJ3", curl="rh_A_FFJ0",
               distal_body="rh_ffdistal", proximal_range=(-0.261799, 1.5708), curl_range=(0.0, 3.1415),
               curl_scale=WRAP_CURL_SCALE),
    "mf": dict(knuckle="rh_A_MFJ4", proximal="rh_A_MFJ3", curl="rh_A_MFJ0",
               distal_body="rh_mfdistal", proximal_range=(-0.261799, 1.5708), curl_range=(0.0, 3.1415),
               curl_scale=WRAP_CURL_SCALE),
    "rf": dict(knuckle="rh_A_RFJ4", proximal="rh_A_RFJ3", curl="rh_A_RFJ0",
               distal_body="rh_rfdistal", proximal_range=(-0.261799, 1.5708), curl_range=(0.0, 3.1415),
               curl_scale=WRAP_CURL_SCALE),
    "lf": dict(knuckle="rh_A_LFJ4", proximal="rh_A_LFJ3", curl="rh_A_LFJ0",
               distal_body="rh_lfdistal", proximal_range=(-0.261799, 1.5708), curl_range=(0.0, 3.1415),
               metacarpal="rh_A_LFJ5", metacarpal_range=(0.0, 0.785398),
               curl_scale=WRAP_CURL_SCALE),
}

# Thumb: THJ5 (base rotation) and THJ4 (spread) are set once, up front, to
# swing the thumb across to lay it against the blade's flat side near the
# bolster (see module docstring) -- not swept with the rest of the closing
# loop, since they position the thumb rather than curl it. THJ3 (hub) is
# left at 0. THJ2 (middle) and THJ1 (distal) do the actual closing, same
# contact-driven sweep as the fingers, but capped at PINCH_CURL_SCALE so
# the thumb presses against the blade rather than curling in to meet the
# wrapped fingers.
THUMB_BASE_ACT, THUMB_BASE_TARGET = "rh_A_THJ5", 1.0
THUMB_SPREAD_ACT, THUMB_SPREAD_TARGET = "rh_A_THJ4", 0.6
THUMB_MIDDLE_ACT, THUMB_MIDDLE_RANGE = "rh_A_THJ2", (-0.698132, 0.698132)
THUMB_DISTAL_ACT, THUMB_DISTAL_RANGE = "rh_A_THJ1", (-0.261799, 1.5708)
THUMB_DISTAL_BODY = "rh_thdistal"

MIN_FINGERS_FOR_HOLD = 3  # thumb + at least 2 others, to call it a real hold

# chop(): the hand's base is fixed (see scene_builder's docstring), so the
# only DOF that can move a *held* knife at all is whichever wrist joint
# survives rh_forearm being pinned -- rh_WRJ1 (wrist_x, actuator
# rh_A_WRJ1) and rh_WRJ2 (wrist_y, rh_A_WRJ2). Measured directly (weld
# knife to palm via hold_knife(), then sweep each wrist ctrl alone and
# read the knife body's world z): rh_WRJ1 moves the knife from z=0.088
# (ctrl=-0.6) down to z=0.056 (ctrl=+0.489, its range max) -- a 3cm vertical
# stroke that actually reaches and contacts the board (confirmed via
# data.contact, not just distance) once ctrl exceeds ~+0.4; rh_WRJ2 moved
# knife z by under 1mm across its whole range in the same test, i.e. it's
# not a vertical-chop axis for this grip at all. So chop() drives rh_WRJ1
# between a raised and a lowered ctrl value and holds rh_WRJ2 at 0 (straight
# up-down chop, no side-to-side rock).
WRIST_LIFT_ACT = "rh_A_WRJ1"
WRIST_TILT_ACT = "rh_A_WRJ2"
WRIST_RAISED_CTRL = -0.6    # clears the blade off the board
WRIST_LOWERED_CTRL = 0.488692  # == wrist_x's range max; this is what reaches the board
CHOP_RAMP_STEPS = 40        # increments per up-stroke or down-stroke

# A downstroke is scored as a strike by the *welded* knife body's world z,
# not by polling data.contact for a knife/board geom pair: measured directly
# (same ramp, 4 repeated cycles) that mujoco's broad-phase only ever
# generated a knife/board contact candidate on the very first downstroke
# (dist -0.00033) and never again on strokes 2-4, even though the knife's
# final z each time (0.0565-0.0568) was identical within noise -- i.e. the
# contact pair goes stale/excluded on repeat strikes with this weld setup,
# so polling it would make chop() falsely report only 1/3 strikes when the
# blade demonstrably reached the board every time. z <= STRIKE_HEIGHT_M is
# a direct, reliable stand-in: raised z measures ~0.083-0.084, lowered/struck
# z measures ~0.056-0.057, so this sits roughly halfway between with margin
# both ways.
STRIKE_HEIGHT_M = 0.065


class HandGraspFailure(RuntimeError):
    """Raised when hold_knife() closes every finger without enough real
    contact to call it a hold."""


def weld_name_for(object_name: str) -> str:
    return f"weld_{object_name}"


def add_grasp_weld(spec: mujoco.MjSpec, object_name: str = "knife", parent_body: str = "rh_palm") -> str:
    """Inactive weld between the palm and the knife, same pattern as
    so_arm100/scene_builder.add_grasp_welds -- activated only once
    hold_knife() has confirmed real contact, so normal contact physics
    (not an artificial rigid attach) governs the approach and closing."""
    name = weld_name_for(object_name)
    spec.add_equality(
        name=name,
        type=mujoco.mjtEq.mjEQ_WELD,
        name1=parent_body,
        name2=object_name,
        objtype=mujoco.mjtObj.mjOBJ_BODY,
        active=0,
    )
    return name


class ShadowHand:
    """Holds the persistent sim state for one Shadow Hand session and
    exposes the LLM-facing skill primitives."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, on_step=None):
        self.model = model
        self.data = data
        self._held_object: str | None = None
        # Optional callback invoked after every single mj_step (e.g. a
        # passive-viewer sync + real-time sleep) so a live viewer window can
        # actually show hold_knife()/chop()'s motion happening, instead of
        # those methods running to completion before the viewer ever opens
        # and the window just showing the final frozen pose -- see demo.py.
        self._on_step = on_step

    def _step(self, n: int = STEPS_PER_INCREMENT) -> None:
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
            if self._on_step is not None:
                self._on_step()

    def _set_ctrl(self, actuator_name: str, value: float) -> None:
        self.data.ctrl[self.model.actuator(actuator_name).id] = value

    def open_hand(self) -> None:
        """Straight fingers, slightly abducted thumb -- the approach pose
        before closing, not a resting/relaxed pose (knuckles at 0 keeps
        fingers pointed straight ahead rather than splayed, so they sweep a
        predictable path toward the knife instead of catching on it)."""
        for finger in FINGERS.values():
            self._set_ctrl(finger["knuckle"], 0.0)
            self._set_ctrl(finger["proximal"], 0.0)
            self._set_ctrl(finger["curl"], 0.0)
            if "metacarpal" in finger:
                self._set_ctrl(finger["metacarpal"], 0.0)
        self._set_ctrl(THUMB_BASE_ACT, 0.0)
        self._set_ctrl(THUMB_SPREAD_ACT, 0.0)
        self._set_ctrl(THUMB_MIDDLE_ACT, 0.0)
        self._set_ctrl(THUMB_DISTAL_ACT, 0.0)
        self._step(n=STEPS_PER_INCREMENT * 4)

    def _has_contact(self, body_name: str, other_body_name: str) -> bool:
        body_id = self.model.body(body_name).id
        other_id = self.model.body(other_body_name).id
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            b1 = self.model.geom_bodyid[c.geom1]
            b2 = self.model.geom_bodyid[c.geom2]
            if (b1 == body_id and b2 == other_id) or (b2 == body_id and b1 == other_id):
                return True
        return False

    def hold_knife(self, object_name: str = "knife") -> int:
        """Curl every finger + the thumb together in small increments,
        freezing each one the instant its distal body actually contacts the
        knife. Returns the number of digits (of 5) that made contact;
        raises HandGraspFailure if that's below MIN_FINGERS_FOR_HOLD.

        Position scene_builder.place_hand_for_knife_grasp() got the hand
        into first -- this is purely the closing motion, same spirit as
        so_arm100.skills.Robot.pick()'s open->approach->close->verify
        sequence, but per-digit instead of a single gripper DOF."""
        self.open_hand()
        self._set_ctrl(THUMB_BASE_ACT, THUMB_BASE_TARGET)
        self._set_ctrl(THUMB_SPREAD_ACT, THUMB_SPREAD_TARGET)
        self._step(n=STEPS_PER_INCREMENT * 4)

        contacted: set[str] = set()
        for i in range(1, CLOSE_STEPS + 1):
            alpha = i / CLOSE_STEPS
            for name, finger in FINGERS.items():
                if name in contacted:
                    continue
                scaled_alpha = alpha * finger["curl_scale"]
                lo, hi = finger["proximal_range"]
                self._set_ctrl(finger["proximal"], lo + scaled_alpha * (hi - lo))
                clo, chi = finger["curl_range"]
                self._set_ctrl(finger["curl"], clo + scaled_alpha * (chi - clo))
                if "metacarpal" in finger:
                    mlo, mhi = finger["metacarpal_range"]
                    self._set_ctrl(finger["metacarpal"], mlo + scaled_alpha * (mhi - mlo))
            if "thumb" not in contacted:
                thumb_alpha = alpha * PINCH_CURL_SCALE
                mlo, mhi = THUMB_MIDDLE_RANGE
                self._set_ctrl(THUMB_MIDDLE_ACT, mlo + thumb_alpha * (mhi - mlo))
                dlo, dhi = THUMB_DISTAL_RANGE
                self._set_ctrl(THUMB_DISTAL_ACT, dlo + thumb_alpha * (dhi - dlo))

            self._step()

            for name, finger in FINGERS.items():
                if name not in contacted and self._has_contact(finger["distal_body"], object_name):
                    contacted.add(name)
            if "thumb" not in contacted and self._has_contact(THUMB_DISTAL_BODY, object_name):
                contacted.add("thumb")

            if len(contacted) == len(FINGERS) + 1:
                break

        if len(contacted) < MIN_FINGERS_FOR_HOLD:
            raise HandGraspFailure(
                f"only {len(contacted)}/5 digits ({sorted(contacted)}) contacted '{object_name}' "
                f"after a full closing sweep -- grasp placement needs correction, not just more sweep steps"
            )

        if weld_name_for(object_name) in [self.model.equality(i).name for i in range(self.model.neq)]:
            self._activate_weld(object_name)
        self._held_object = object_name
        return len(contacted)

    def _activate_weld(self, object_name: str, parent_body: str = "rh_palm") -> None:
        """Same relpos/relquat-at-activation-time pattern as
        so_arm100.skills.Robot._activate_weld -- rigidly holds the knife at
        whatever pose contact-based closing actually achieved, rather than a
        pre-baked one."""
        eq_id = self.model.equality(weld_name_for(object_name)).id
        parent_id = self.model.body(parent_body).id
        object_id = self.model.body(object_name).id

        p_pos, p_quat = self.data.xpos[parent_id], self.data.xquat[parent_id]
        o_pos, o_quat = self.data.xpos[object_id], self.data.xquat[object_id]

        p_mat = np.zeros(9)
        mujoco.mju_quat2Mat(p_mat, p_quat)
        rel_pos = p_mat.reshape(3, 3).T @ (o_pos - p_pos)

        p_quat_inv = np.zeros(4)
        mujoco.mju_negQuat(p_quat_inv, p_quat)
        rel_quat = np.zeros(4)
        mujoco.mju_mulQuat(rel_quat, p_quat_inv, o_quat)

        self.model.eq_data[eq_id] = [0.0, 0.0, 0.0, *rel_pos, *rel_quat, 1.0]
        self.data.eq_active[eq_id] = 1

    def _ramp_ctrl(self, actuator_name: str, target: float, steps: int = CHOP_RAMP_STEPS) -> None:
        start = self.data.ctrl[self.model.actuator(actuator_name).id]
        for i in range(1, steps + 1):
            alpha = i / steps
            self._set_ctrl(actuator_name, start + alpha * (target - start))
            self._step()

    def chop(self, n_chops: int = 3, object_name: str = "knife") -> int:
        """Raise the held knife clear of the board, then strike it back
        down, n_chops times -- pivoting at rh_WRJ1, the only DOF that
        actually moves a welded-to-palm object since the base is fixed
        (see module docstring for the direct measurement behind that).

        Must be called after hold_knife() has already welded the knife to
        the palm; raises HandGraspFailure if nothing is currently held.
        Each downstroke is scored by the held knife's own measured world
        height against the board, not an assumed "it must have landed" --
        see STRIKE_HEIGHT_M's comment for why that's the height check and
        not a data.contact poll. Returns how many of the n_chops strokes
        actually reached striking height.
        """
        if self._held_object != object_name:
            raise HandGraspFailure(
                f"cannot chop with '{object_name}': it isn't currently held (call hold_knife() first)"
            )

        object_id = self.model.body(object_name).id

        self._set_ctrl(WRIST_TILT_ACT, 0.0)  # straight chop, no side-to-side rock
        self._step(n=STEPS_PER_INCREMENT * 2)

        strikes = 0
        for _ in range(n_chops):
            self._ramp_ctrl(WRIST_LIFT_ACT, WRIST_RAISED_CTRL)

            struck = False
            for i in range(1, CHOP_RAMP_STEPS + 1):
                alpha = i / CHOP_RAMP_STEPS
                self._set_ctrl(
                    WRIST_LIFT_ACT,
                    WRIST_RAISED_CTRL + alpha * (WRIST_LOWERED_CTRL - WRIST_RAISED_CTRL),
                )
                self._step()
                if not struck and self.data.xpos[object_id][2] <= STRIKE_HEIGHT_M:
                    struck = True
            if struck:
                strikes += 1

        return strikes

    def release_knife(self, object_name: str = "knife") -> None:
        if weld_name_for(object_name) in [self.model.equality(i).name for i in range(self.model.neq)]:
            eq_id = self.model.equality(weld_name_for(object_name)).id
            self.data.eq_active[eq_id] = 0
        if self._held_object == object_name:
            self._held_object = None
        self.open_hand()
