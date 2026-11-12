"""Pipette-to-bottle-then-tube skill: plans the two hands' full 3-phase
Keyframe tracks for the "dip the pipette in the open bottle, then pick up a
test tube with the other hand, then dip the pipette in that tube" bench
routine -- composed entirely out of the two existing single-object skills
(sim/pipette_pickup_skill.py, sim/test_tube_pickup_skill.py), the same way
those compose chem_scene_builder.py's grasp primitives.

  Phase A -- pipette hand only: pick up the pipette from its resting pose,
             carry it to the OPEN reagent bottle, dip the tip a little into
             its mouth, hold, lift back above (pipette_pickup_skill.
             plan_pickup_and_deliver, unchanged). The test-tube hand sits
             parked (open, hovering over the rack) the whole time.
  Phase B -- test-tube hand only: reach into the purple tube rack, grasp the
             test tube, lift it out, hold it upright (test_tube_pickup_
             skill.plan_pickup_and_hold, unchanged). The pipette hand holds
             steady above the bottle the whole time.
  Phase C -- pipette hand only: carry the (still-held, still nozzle-down)
             pipette from above the bottle over to above the now-held test
             tube, dip the tip a little into ITS mouth, hold, lift back
             above (pipette_pickup_skill.plan_carry_and_deliver -- a
             continuation, no re-pickup/reorientation needed since the
             pipette never left the hand). The test-tube hand holds the tube
             steady throughout.

Neither hand ever needs a 3rd "merge the two tracks" mechanism: each hand's
own track pads itself with a single zero-motion "wait" Keyframe (same
pose/grip, just a longer duration_s) for every phase it isn't the active
one, so both tracks can be played back with the same generic
timeline-flattening helpers (sim/record_dual_arm_pickup.py's
_sample_track/_sample_at) a renderer already uses for the simpler 2-hands-
acting-at-once case.
"""
from dataclasses import replace

import numpy as np

import sim.chem_scene_builder as csb
import sim.pipette_pickup_skill as pipette_skill
import sim.test_tube_pickup_skill as tube_skill


def plan_pipette_bottle_then_tube(
    pipette_rest_xy: np.ndarray,
    rack_pos_xy: np.ndarray,
    bottle_open_xy: np.ndarray,
    bottle_penetration: float = -0.01,
    tube_dip_penetration: float = -0.004,
) -> tuple[list[pipette_skill.Keyframe], list[tube_skill.Keyframe]]:
    """Build (pipette_kfs, tube_kfs) for the full 3-phase routine above.
    Generic over scene layout, like the two skills it composes -- callers
    pick any pipette resting spot / rack position / open-bottle position.

    bottle_penetration / tube_dip_penetration are negative world-Z offsets
    from each container's rim (more negative = deeper); the defaults land
    ~1cm into the bottle's mouth and ~4mm into the tube's much smaller
    opening, see chem_scene_builder.object_top_world_z.
    """
    z = csb.TABLE_HEIGHT
    bottle_top_z = csb.object_top_world_z("reagent_bottle_open", z)
    bottle_target_tip = np.array([bottle_open_xy[0], bottle_open_xy[1], bottle_top_z + bottle_penetration])

    # --- Phase A: pipette hand picks up + dips into the open bottle. ---
    phase_a = pipette_skill.plan_pickup_and_deliver(pipette_rest_xy, bottle_target_tip)
    duration_a = sum(k.duration_s for k in phase_a)

    # --- Phase B: test-tube hand picks up + lifts the tube. The pipette
    # hand holds its Phase A end pose (hovering above the bottle) for
    # duration_b via a single zero-motion "wait" keyframe appended to its
    # own track (same trick used below for the tube hand's Phase A wait).
    tube_raw = tube_skill.plan_pickup_and_hold(rack_pos_xy)  # [hover, descend, grasp, lift, hold]
    duration_b = sum(k.duration_s for k in tube_raw[1:4])  # descend + grasp + lift -> reaches "lifted"
    tube_lifted_pos = tube_raw[3].tube_world_pos  # same xy/z plan_pickup_and_hold computed for "lift straight up"

    pipette_wait_b = replace(phase_a[-1], duration_s=duration_b)

    # --- Phase C: pipette hand carries from the bottle to above the NOW-
    # held test tube and dips in. The tube hand holds its lifted pose
    # throughout (tube_raw's own final "hold" keyframe already does this,
    # and _sample_track extends a track's last keyframe indefinitely, so no
    # extra wait keyframe is needed on the tube side here).
    half_extents_tube, bottom_z_tube = csb.object_footprint("test_tube")
    tube_mouth_z = tube_lifted_pos[2] + bottom_z_tube + 2 * half_extents_tube[2]
    tube_target_tip = np.array([tube_lifted_pos[0], tube_lifted_pos[1], tube_mouth_z + tube_dip_penetration])
    phase_c = pipette_skill.plan_carry_and_deliver(tube_target_tip)

    pipette_kfs = phase_a + [pipette_wait_b] + phase_c

    # Test-tube hand: parked (hovering, open) through all of Phase A via one
    # zero-motion wait keyframe, then its own real pickup-and-hold sequence.
    tube_wait_a = replace(tube_raw[0], duration_s=duration_a)
    tube_kfs = [tube_raw[0], tube_wait_a] + tube_raw[1:]

    return pipette_kfs, tube_kfs
