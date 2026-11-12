"""Test-tube pickup-and-hold skill: plans a kinematic trajectory for a
Shadow Hand to approach the test tube already seated upright in the purple
tube rack's cavity (sim/chem_scene_builder.py's test_tube_in_rack_world_pose),
close the established two-finger pinch grip around its exposed barrel
(TUBE_GRASP_ANCHOR_Y / TUBE_WRAP_CURL / TUBE_PINCH_CURL / TUBE_PINCH_DIGITS --
thumb + index only, not the pipette's full 4-finger wrap), lift it straight up
out of the cavity, and hold it there -- upright the whole time, since the
tube is already vertical at rest (unlike the pipette, there's no
reorientation leg: tube_world_mat is TEST_TUBE_ROTATION, constant,
throughout).

Same two-piece structure as sim/pipette_pickup_skill.py and for the same
reason: a fixed-child-body held object can't represent "not yet grasped", so
the plan is PRE_GRASP (bare hand + the separate, already-placed test tube
body, open fingers) then POST_GRASP (the hand's own attached tube, closed
fingers) -- see Keyframe.attached. Generic over the rack's position, via
chem_scene_builder.test_tube_in_rack_world_pose /
forearm_pose_for_tube_pose -- callers pass any rack_pos_xy.
"""
from dataclasses import dataclass

import numpy as np

import sim.chem_scene_builder as csb


@dataclass
class Keyframe:
    duration_s: float
    tube_world_pos: np.ndarray
    wrap_frac: float   # 0 = open hand, 1 = the final decided grip
    pinch_frac: float
    attached: bool      # False = bare hand + separate resting test-tube body


def plan_pickup_and_hold(
    rack_pos_xy: np.ndarray,
    lift_height: float = 0.12,
    pickup_hover_height: float = 0.08,
) -> list[Keyframe]:
    """Build the ordered list of Keyframes for: hover above the test tube
    seated in rack_pos_xy's cavity (open hand) -> descend to it -> close the
    grip -> lift straight up, staying upright -> hold.

    The hover-then-descend lead-in mirrors pipette_pickup_skill's reasoning:
    starting the hand already down at the tube would put a good fraction of
    the forearm/palm mesh through the rack's own geometry, since nothing
    elevates the assembly the way the final lifted pose's height does.
    """
    pos_rest, _ = csb.test_tube_in_rack_world_pose(rack_pos_xy)
    pos_hover = pos_rest + np.array([0.0, 0.0, pickup_hover_height])
    pos_lifted = pos_rest + np.array([0.0, 0.0, lift_height])

    keyframes = [
        Keyframe(0.5, pos_hover, 0.0, 0.0, attached=False),   # bare hand arrives, hovering, open
        Keyframe(0.5, pos_rest, 0.0, 0.0, attached=False),    # descend to the seated tube
        Keyframe(0.7, pos_rest, 1.0, 1.0, attached=True),     # grip closes (hand-off to attached tube)
        Keyframe(0.9, pos_lifted, 1.0, 1.0, attached=True),   # lift straight up, out of the cavity
        Keyframe(1.2, pos_lifted, 1.0, 1.0, attached=True),   # hold, upright
    ]
    return keyframes
