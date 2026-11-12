"""Pipette pickup-and-deliver skill: plans a kinematic trajectory for the
Shadow Hand to approach a pipette resting on the table (sim/chem_scene_
builder.py's pipette_rest_world_pose -- lying on its side, a real resting
pose, not balanced on its nozzle), close the established grip around it
(PIPETTE_GRASP_ANCHOR_Z / _WRAP_CURL / _PINCH_CURL), lift and reorient it to
the "nozzle straight down" held pose, carry it to any target point, dip the
tip in, and lift back above.

Generic over position: every keyframe is solved from chem_scene_builder's
forearm_pose_for_pipette_pose primitive, so pick_up_and_deliver() takes the
pipette's resting (x, y) and the target tip location as plain arguments --
"any position works" is the whole point of pulling this out of
record_pipette_pickup.py's old hardcoded numbers into a reusable function.

Two pieces, because a fixed-child-body pipette (see
add_shadow_hand_holding_pipette's docstring for why there's no real contact
physics here) can't be "not yet grasped": the plan is in two segments,
PRE_GRASP (bare hand + a separate resting pipette body, open fingers) and
POST_GRASP (the hand's own attached pipette, closed fingers) -- see
Keyframe.attached. The hand pose is made to land on the SAME point at the
hand-off (confirmed numerically in record_pipette_pickup.py) so the switch
is invisible.
"""
from dataclasses import dataclass

import numpy as np

import sim.chem_scene_builder as csb


@dataclass
class Keyframe:
    duration_s: float
    pipette_world_mat: np.ndarray
    pipette_world_pos: np.ndarray
    wrap_frac: float   # 0 = open hand, 1 = the final decided grip
    pinch_frac: float
    attached: bool      # False = bare hand + separate resting pipette body


def slerp_rotation(mat_a: np.ndarray, mat_b: np.ndarray, t: float) -> np.ndarray:
    """Spherical-linear-ish interpolation between two rotation matrices via
    their quaternions (good enough for a short reorientation sweep)."""
    import mujoco
    qa, qb = np.zeros(4), np.zeros(4)
    mujoco.mju_mat2Quat(qa, mat_a.reshape(-1))
    mujoco.mju_mat2Quat(qb, mat_b.reshape(-1))
    if np.dot(qa, qb) < 0:
        qb = -qb
    q = qa + (qb - qa) * t
    q /= np.linalg.norm(q)
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, q)
    return mat.reshape(3, 3)


def _pos_for_tip(tip_world: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """Back out the pipette BODY ORIGIN's world position so its nozzle
    (local +Z extreme, see chem_scene_builder's corrected docstring) lands
    at tip_world, under the given world rotation. Module-level (not nested
    in plan_pickup_and_deliver) so plan_carry_and_deliver -- a second,
    already-holding-the-pipette delivery leg to a different target, used
    when a single recording visits more than one target with the same
    already-grasped pipette -- can reuse the identical math."""
    mx = csb._RAW_BOUNDS["pippette"][2]
    scale = csb.object_scale("pippette")
    nozzle_local = np.array([0.0, 0.0, mx[2]]) * scale
    return tip_world - mat @ nozzle_local


def plan_carry_and_deliver(target_tip_world: np.ndarray, hover_clearance: float = 0.02) -> list[Keyframe]:
    """Continue an ALREADY-attached, already-held (nozzle-down) pipette on to
    a new target: carry to hover above it -> dip the tip in -> hold -> lift
    back above. No pickup leg (the pipette is already grasped) and no
    reorientation (held_mat never changes once grasped) -- this is exactly
    plan_pickup_and_deliver's back half, generalized to start from wherever
    the pipette currently is rather than always from a fresh pickup's
    lifted_tip. The caller supplies that starting position implicitly: the
    first returned Keyframe's duration_s is measured from whatever pose
    immediately precedes it in the caller's own combined keyframe list (same
    kf_prev/kf convention every Keyframe list in this module uses)."""
    held_mat = csb.PIPETTE_HELD_ROTATION
    hover_tip = target_tip_world + np.array([0.0, 0.0, hover_clearance])
    pos_hover = _pos_for_tip(hover_tip, held_mat)
    pos_penetrate = _pos_for_tip(target_tip_world, held_mat)

    return [
        Keyframe(1.2, held_mat, pos_hover, 1.0, 1.0, attached=True),      # carry to above the new target
        Keyframe(0.8, held_mat, pos_penetrate, 1.0, 1.0, attached=True),  # dip the tip in
        Keyframe(0.5, held_mat, pos_penetrate, 1.0, 1.0, attached=True),  # hold
        Keyframe(0.8, held_mat, pos_hover, 1.0, 1.0, attached=True),      # lift back above
    ]


def plan_pickup_and_deliver(
    rest_xy: np.ndarray,
    target_tip_world: np.ndarray,
    hover_clearance: float = 0.02,
    lift_height: float = 0.15,
    pickup_hover_height: float = 0.12,
) -> list[Keyframe]:
    """Build the ordered list of Keyframes for: hover above the pipette
    resting at rest_xy (open hand) -> descend to it -> close the grip ->
    lift & reorient to nozzle-down -> carry to above target_tip_world ->
    dip the tip in (penetrating -- target_tip_world is the actual desired
    nozzle position, e.g. already a few mm below a cavity's surface) ->
    hold -> lift back to hover above it.

    The initial hover-then-descend (rather than the hand simply appearing
    already down at the pipette) matters because the hand's own forearm is
    large relative to the pipette: starting right at resting height put a
    good fraction of the forearm mesh below the table surface (confirmed
    directly via a close-up render -- visibly clipping through the
    tabletop), since nothing elevates the assembly the way the final held
    pose's vertical hand-above-rack geometry does.

    Every position argument is a plain world-space point; nothing here is
    tied to the rack's specific layout or a single hardcoded hand pose --
    callers pick any rest_xy / target_tip_world.
    """
    rest_mat = csb.PIPETTE_REST_ROTATION
    held_mat = csb.PIPETTE_HELD_ROTATION

    lifted_tip = np.array([rest_xy[0], rest_xy[1], csb.TABLE_HEIGHT + lift_height])
    hover_tip = target_tip_world + np.array([0.0, 0.0, hover_clearance])

    # The resting pose's body-origin position comes straight from
    # pipette_rest_world_pose (the SAME function add_resting_pipette uses
    # to place the separate, not-yet-grasped pipette body) -- not
    # _pos_for_tip, which assumes the held (nozzle-down) orientation's
    # nozzle-at-local-+Z geometry; this guarantees the bare hand's
    # (invisible, not-yet-attached) grip exactly coincides with the real
    # resting pipette at the hand-off frame.
    pos_rest, _ = csb.pipette_rest_world_pose(rest_xy)
    pos_rest_hover = pos_rest + np.array([0.0, 0.0, pickup_hover_height])
    pos_lifted = _pos_for_tip(lifted_tip, held_mat)
    pos_hover = _pos_for_tip(hover_tip, held_mat)
    pos_penetrate = _pos_for_tip(target_tip_world, held_mat)

    keyframes = [
        Keyframe(0.5, rest_mat, pos_rest_hover, 0.0, 0.0, attached=False),  # bare hand arrives, hovering, open
        Keyframe(0.5, rest_mat, pos_rest, 0.0, 0.0, attached=False),        # descend to the pipette
        Keyframe(0.7, rest_mat, pos_rest, 1.0, 1.0, attached=True),        # grip closes (hand-off to attached pipette)
        Keyframe(0.9, held_mat, pos_lifted, 1.0, 1.0, attached=True),      # lift + reorient to nozzle-down
        Keyframe(1.2, held_mat, pos_hover, 1.0, 1.0, attached=True),   # carry to above the target
        Keyframe(0.8, held_mat, pos_penetrate, 1.0, 1.0, attached=True),  # dip the tip in
        Keyframe(0.5, held_mat, pos_penetrate, 1.0, 1.0, attached=True),  # hold
        Keyframe(0.8, held_mat, pos_hover, 1.0, 1.0, attached=True),   # lift back above
    ]
    return keyframes
