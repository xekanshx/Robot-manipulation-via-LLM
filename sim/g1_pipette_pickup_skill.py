"""G1-specific pipette pickup: sidesteps the REST(lying flat)->HELD(nozzle-
down) reorientation leg sim/pipette_pickup_skill.plan_pickup_and_deliver
needs for the Shadow Hand.

Confirmed directly (IK sweeps in earlier sessions) that this ~90-degree
wrist reorientation, solved at the edge of the arm's reach, leaves a
10-27cm residual no amount of stance/object retuning closed -- it's a real
rotation-reachability limit of G1's joint-limited wrist (+-1.6-2.0rad per
axis vs. the Shadow Hand's unconstrained, freely-placeable forearm), not a
bug. On screen this was the arm visibly jerking the pipette up near its own
head mid-carry instead of smoothly lifting it overhead.

The fix: rest the pipette NOSE-DOWN (nozzle touching the table, long axis
vertical) at the rest spot instead of lying on its side -- a physically
plausible alternative (real multichannel pipettes often sit tip-down in a
stand) that needs ZERO reorientation, since the rest and held orientations
are then identical. Only translation is solved for during pickup, which
this scene's G1 stance/object cluster already tracks to sub-mm everywhere
(see sim/g1_scene_builder.py / sim/record_g1_pipette_bottle_then_tube.py).
"""
import numpy as np
import mujoco

import sim.chem_scene_builder as csb
import sim.pipette_pickup_skill as pipette_skill
from sim.pipette_pickup_skill import Keyframe, _pos_for_tip


def pipette_vertical_rest_pose(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(pos, mat) for the pipette resting nose-down at world (x, y), nozzle
    touching the table -- the G1-specific analog of chem_scene_builder.
    pipette_rest_world_pose (which lays it on its side instead)."""
    mat = csb.PIPETTE_HELD_ROTATION
    pos = _pos_for_tip(np.array([xy[0], xy[1], csb.TABLE_HEIGHT]), mat)
    return pos, mat


def add_resting_pipette_vertical(spec: mujoco.MjSpec, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Standalone nose-down pipette body on the table -- the G1 analog of
    chem_scene_builder.add_resting_pipette, used for the PRE_GRASP phase's
    bare (not-yet-attached) hand to have a real object to approach."""
    pos, mat = pipette_vertical_rest_pose(xy)
    quat = csb._mat_to_quat(mat)
    scale = csb.object_scale("pippette")
    spec.add_mesh(name="pippette", file=str(csb.OBJECTS_DIR / "pippette" / "pippette.obj"), scale=scale.tolist())
    material = csb._add_texture_material(spec, "pippette")
    body = spec.worldbody.add_body(name="pippette", pos=pos.tolist(), quat=quat.tolist())
    body.add_geom(name="pippette_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="pippette", material=material)
    return pos, mat


def plan_pickup_and_deliver_vertical(
    rest_xy: np.ndarray,
    target_tip_world: np.ndarray,
    hover_clearance: float = 0.02,
    pickup_hover_height: float = 0.08,
) -> list[Keyframe]:
    """G1 analog of pipette_pickup_skill.plan_pickup_and_deliver -- same
    Keyframe shape/ordering (drops into pipette_bottle_tube_skill.py-style
    composition unchanged), but with NO reorientation or "lifted" waypoint:
    rest_mat == held_mat throughout (see module docstring), so carrying
    starts directly from the grip-closed pose.
    """
    held_mat = csb.PIPETTE_HELD_ROTATION
    pos_rest, _ = pipette_vertical_rest_pose(rest_xy)
    pos_rest_hover = pos_rest + np.array([0.0, 0.0, pickup_hover_height])
    hover_tip = target_tip_world + np.array([0.0, 0.0, hover_clearance])
    pos_hover = _pos_for_tip(hover_tip, held_mat)
    pos_penetrate = _pos_for_tip(target_tip_world, held_mat)

    return [
        Keyframe(0.5, held_mat, pos_rest_hover, 0.0, 0.0, attached=False),  # bare hand arrives, hovering, open
        Keyframe(0.5, held_mat, pos_rest, 0.0, 0.0, attached=False),        # descend to the pipette
        Keyframe(0.7, held_mat, pos_rest, 1.0, 1.0, attached=True),        # grip closes (hand-off to attached pipette)
        Keyframe(1.2, held_mat, pos_hover, 1.0, 1.0, attached=True),       # carry to above the target
        Keyframe(0.8, held_mat, pos_penetrate, 1.0, 1.0, attached=True),  # dip the tip in
        Keyframe(0.5, held_mat, pos_penetrate, 1.0, 1.0, attached=True),  # hold
        Keyframe(0.8, held_mat, pos_hover, 1.0, 1.0, attached=True),      # lift back above
    ]


def plan_pipette_bottle_then_tube_vertical(
    pipette_rest_xy: np.ndarray,
    rack_pos_xy: np.ndarray,
    bottle_open_xy: np.ndarray,
    bottle_penetration: float = -0.01,
    tube_dip_penetration: float = -0.004,
    tube_lift_height: float = 0.04,
):
    """G1 analog of sim/pipette_bottle_tube_skill.plan_pipette_bottle_then_tube
    -- identical 3-phase composition (see that module's docstring), just
    built on plan_pickup_and_deliver_vertical for phase A instead of the
    Shadow-specific plan_pickup_and_deliver, and sim/test_tube_pickup_skill
    for phase B (the tube is already upright with no reorientation leg of
    its own, so no vertical-rest analog is needed there -- only its
    tube_lift_height default (0.12) needed shrinking: the right arm's own
    dip-into-the-held-tube target rises 1:1 with how high the tube is lifted,
    and (confirmed via direct IK sweep) that target stops converging once it
    crosses roughly z=1.0m -- a real ceiling on this arm's reach with the
    wrist held nozzle-down, not a joint-range fluke. 0.04 keeps the dip
    target at ~1.0m, right at the edge of (but inside) the reachable band.
    """
    from dataclasses import replace
    import sim.test_tube_pickup_skill as tube_skill

    z = csb.TABLE_HEIGHT
    bottle_top_z = csb.object_top_world_z("reagent_bottle_open", z)
    bottle_target_tip = np.array([bottle_open_xy[0], bottle_open_xy[1], bottle_top_z + bottle_penetration])

    phase_a = plan_pickup_and_deliver_vertical(pipette_rest_xy, bottle_target_tip)
    duration_a = sum(k.duration_s for k in phase_a)

    tube_raw = tube_skill.plan_pickup_and_hold(rack_pos_xy, lift_height=tube_lift_height)
    duration_b = sum(k.duration_s for k in tube_raw[1:4])
    tube_lifted_pos = tube_raw[3].tube_world_pos

    pipette_wait_b = replace(phase_a[-1], duration_s=duration_b)

    half_extents_tube, bottom_z_tube = csb.object_footprint("test_tube")
    tube_mouth_z = tube_lifted_pos[2] + bottom_z_tube + 2 * half_extents_tube[2]
    tube_target_tip = np.array([tube_lifted_pos[0], tube_lifted_pos[1], tube_mouth_z + tube_dip_penetration])
    phase_c = pipette_skill.plan_carry_and_deliver(tube_target_tip)

    pipette_kfs = phase_a + [pipette_wait_b] + phase_c

    tube_wait_a = replace(tube_raw[0], duration_s=duration_a)
    tube_kfs = [tube_raw[0], tube_wait_a] + tube_raw[1:]

    return pipette_kfs, tube_kfs
