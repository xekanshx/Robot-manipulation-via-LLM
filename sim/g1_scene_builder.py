"""G1 chem-lab scene: the same lab bench + objects as sim/chem_scene_builder.py
(table, purple tube rack, test tube, reagent bottles, pipette tip box --
unmodified, reused directly since none of that is robot-specific), with a
fixed-pelvis Unitree G1 humanoid's arms (assets vendored in
assets/unitree_g1, see G1_XML_PATH) carrying the vendored Shadow Hand (assets/shadow_hand, see
scene_builder.py) at each wrist in place of G1's own stock 3-finger
Dex3-style hand.

Mounting choice, mirroring scene_builder.py's own "fixed base" choice for the
Shadow Hand (see that module's docstring): the pelvis's floating_base_joint
is deleted from the spec before compiling (confirmed via spec.delete -- the
"stand" keyframe is also deleted first, since it's sized for the floating
model's qpos and would otherwise fail to compile against the fixed one),
and the pelvis body is repositioned by hand to a stance close enough to the
bench for the arm to actually reach it: G1's arm+hand reach from the
shoulder is ~0.50m (measured via FK: shoulder->elbow 0.193m, elbow->wrist
0.184m, wrist->grasp-anchor 0.124m), so a standing-height stance (pelvis
z=0.793, the model's own default) puts the shoulder ~0.3m too high above a
0.75m-tall lab bench to reach down onto it at all -- confirmed directly: IK
targeting the rack cavity from that stance got stuck with ~0.19-0.24m
residual error over repeated solves, a hard reach-limit plateau, not a
solver failure (same qpos came back from independent solve attempts).
Lowering the pelvis to z=0.65 (a "crouched" stance -- cosmetic only, the legs
aren't posed to match since they're otherwise unused here, same spirit as
the Shadow Hand scene having no body/legs at all) brings the same target's
IK residual to ~6e-6m.

Hand swap (Dex3 -> Shadow Hand): _strip_dex3_hand deletes G1's own stock
hand (3 finger bodies + the palm geoms living directly on *_wrist_yaw_link --
there's no separate palm body for Dex3, see git history for the Dex3-era
FK measurements this module used to carry) from the vendored G1 spec before
it's attached, and _attach_shadow_hand grafts the vendored Shadow Hand
(assets/shadow_hand/right_hand_scaled.xml / left_hand_scaled.xml -- the left
hand is a from-scratch vendoring: mujoco_menagerie's shadow_hand only ships a
right hand upstream in this project, so left_hand_scaled.xml was derived by
uniformly rescaling menagerie's own left_hand.xml by this project's existing
right-hand scale factor, 0.0008455870473948953/0.001 -- confirmed by
comparing every body/geom pos and mesh scale against right_hand_scaled.xml's
own numbers, which line up exactly) onto each wrist as a rigid attachment
(its own WRJ1/WRJ2 wrist joints are deleted -- see _attach_shadow_hand --
so, like the Dex3 hand it replaces, it has 0 extra DOF beyond G1's own 7
arm joints).

Mount geometry (revised -- the first version of this mount picked its
orientation by minimizing g1_demo.py's IK reach error, which is not a valid
criterion: reach error is satisfied by anatomically wrong mounts, and in
fact was -- that version's forearm pointed backward and the hand sat
sideways off the wrist). This version derives the mount from anatomy only,
with no reach-error tuning at all:

- No forearm. The Shadow Hand's own forearm body is kept structurally (as
  the attach point MjSpec needs a single root), but EVERY geom on it is
  deleted and its mass/inertia zeroed (_attach_shadow_hand) rather than
  edited out of assets/shadow_hand/*.xml directly -- those files are
  shared with scene_builder.py/chem_scene_builder.py's own Shadow Hand
  scenes, which still want the forearm (their own "fixed base" mount is
  the forearm itself). So the G1 mount grafts "only the palm and fingers"
  (this module's own in-memory copy of the spec), those other scenes are
  untouched.
- Mounted at G1's own Dex3 attachment point. DEX3_ATTACH_LOCAL_RIGHT/LEFT
  ((0.0415, -+0.003, 0.0), wrist-local) is read directly off
  g1_with_hands.xml's own right/left_hand_palm_link geom pos -- the exact
  point the stock Dex3 palm used to sit at -- and rh_wrist/lh_wrist's own
  origin (not the forearm's, and not a "grasp site" target -- see below)
  is placed exactly there.
- Orientation from two measured vectors, not IK. FK on the standalone
  hand (forearm pinned at identity, see _hand_rest_transforms) shows
  rh_mfdistal sits at wrist-local (0.0093, 0, 0.172) at rest -- i.e. the
  wrist->middle-fingertip axis is (overwhelmingly) local +Z, not +X --
  and flexing rh_MFJ3 (the main finger-curl joint) moves rh_mfdistal
  within the wrist's local Y-Z plane with its local-X component exactly
  unchanged (0.0093 before and after), confirming local +X is this hand's
  own palm-normal/curl-rotation-axis. Dex3's own equivalents (established
  by this module's git history, from direct FK on g1_with_hands.xml) are
  wrist local +X (forward) and local +Z (palm normal/curl axis) --
  confirmed also from the raw URDF: right/left_hand_middle_0_joint's own
  axis is "0 0 1" for BOTH sides (so Dex3's curl axis is +Z, unmirrored,
  for both wrists). R_WRIST_PALM is the unique (det=+1) rotation sending
  Shadow local Z -> wrist +X and Shadow local X -> wrist +Z (local Y
  filled in via cross product) -- see print_mount_diagnostics() for the
  numeric proof this module's test run prints.
- Thumb-side check (requirement 4) does NOT come out clean on the left
  hand -- see print_mount_diagnostics()'s own output and the PR/commit
  message for the full explanation: the vendored Shadow Hand's own left/
  right chirality is built as an X-mirror of the right hand (confirmed:
  ffknuckle/thbase flip sign in X between the two vendored XMLs, Y and Z
  don't), while Dex3's own chirality (built into g1_with_hands.xml) is a
  Y-mirror (thumb flips sign in Y between sides, X/Z don't). Those are two
  different mirror planes for the same "which side is this" distinction,
  and R_WRIST_PALM (forced, with no remaining freedom, by the forward-axis
  and palm-normal constraints above, which are themselves side-independent)
  maps Shadow's X-mirror onto Dex3's own +Z/+X axes, not its Y axis -- so
  the left Shadow Hand's thumb does not end up mirrored in wrist-local Y
  the way Dex3's left thumb was. This is a real, flagged conflict between
  requirements 2+3 (forced, side-independent rotation) and requirement 4
  (per-side thumb match) given the actual vendored meshes -- not a bug to
  silently patch around.

WRIST_GRASP_ANCHOR_LOCAL/_LEFT are no longer the old, reused Dex3-era
numbers -- now that the hand is mounted anatomically rather than
back-solved from a target grasp point, they're instead MEASURED (via FK on
the fully-assembled, no-forearm hand) as wherever grasp_site actually lands
once rh_wrist/lh_wrist sits at DEX3_ATTACH_LOCAL with R_WRIST_PALM's
orientation. R_WRIST_PIPETTE/R_WRIST_TUBE are R_WRIST_PALM composed with
chem_scene_builder's own already-measured R_PALM_PIPETTE/R_PALM_TUBE (how
each object sits relative to the Shadow Hand's own palm).
"""
from pathlib import Path

import numpy as np
import mujoco

import sim.chem_scene_builder as csb
from sim.scene_builder import HAND_XML_PATH as SHADOW_HAND_RIGHT_XML_PATH
from sim.arm_ik import ArmIK

# Vendored directly (this project has no humanoid-arm-sim sibling to
# reference) -- same assets/unitree_g1 tree as upstream, copied as-is.
G1_XML_PATH = (
    Path(__file__).resolve().parents[1] / "assets" / "unitree_g1" / "g1_with_hands.xml"
)

# Not vendored upstream (mujoco_menagerie's shadow_hand only ships a right
# hand in this project's assets/shadow_hand -- see module docstring) --
# derived from menagerie's own left_hand.xml by the module docstring's
# scale-factor transform and committed here as a sibling of
# right_hand_scaled.xml (same meshes/ dir, same naming convention).
SHADOW_HAND_LEFT_XML_PATH = (
    Path(__file__).resolve().parents[1] / "assets" / "shadow_hand" / "left_hand_scaled.xml"
)


def _hand_letter(side: str) -> str:
    return "rh" if side == "right" else "lh"


ARM_JOINTS_RIGHT = [
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
HOME_QPOS_RIGHT = np.array([0.2, -0.2, 0.0, 1.28, 0.0, 0.0, 0.0])
WRIST_BODY_RIGHT = "right_wrist_yaw_link"

ARM_JOINTS_LEFT = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
]
HOME_QPOS_LEFT = np.array([0.2, 0.2, 0.0, 1.28, 0.0, 0.0, 0.0])
WRIST_BODY_LEFT = "left_wrist_yaw_link"

# See module docstring -- a crouched-enough stance for the arm's ~0.5m reach
# to actually cover the bench area. Re-tuned TWICE for the dual-arm bottle-
# then-tube routine (sim/record_g1_pipette_bottle_then_tube.py): the first
# cut ((-0.10, 0.0, 0.65), then (-0.20, 0.10, 0.65)) converged beautifully on
# every IK target, but both are INSIDE the table's own footprint (TABLE_TOP_
# SIZE's half-extents put the tabletop at world x in [-0.55, 0.55]) -- IK
# convergence alone never caught this, since nothing in that math checks for
# body/table interpenetration, and it rendered exactly as badly as it
# sounds: the robot's torso poking up through the tabletop with its legs
# dangling underneath, not a robot standing at the table reaching over it.
# (-0.65, 0.0, 0.65) stands clear of the table's x=-0.55 edge (0.10m
# clearance beyond the pelvis point itself, enough for the torso's own
# width) and converges to <20mm on the bottle-dip target and <7mm on the
# rack-dip / left-arm tube-pickup targets, once the bench objects
# themselves are also pulled in close to that same edge (see sim/record_g1_
# pipette_bottle_then_tube.py's RACK_POS_XY/BOTTLE_OPEN_XY/PIPETTE_REST_XY --
# they used to be spread across the table's full width, which is itself
# why no stance outside the table could ever reach all of them).
DUAL_ARM_PELVIS_POS = np.array([-0.65, 0.0, 0.65])

# Single-arm pipette-pickup stance (g1_demo.py) -- kept separate from
# DUAL_ARM_PELVIS_POS above since that routine never needs to reach the
# bottle.
PELVIS_POS = np.array([-0.47, 0.18, 0.65])

# Read directly off g1_with_hands.xml's own right/left_hand_palm_link geom
# pos (the stock Dex3 palm's attachment point on *_wrist_yaw_link, see
# module docstring) -- NOT measured off the Dex3 hand's fingertips the way
# the old (removed) WRIST_GRASP_ANCHOR_LOCAL was; this is the attachment
# FRAME itself (requirement 2), independent of any grasp target.
DEX3_ATTACH_LOCAL_RIGHT = np.array([0.0415, -0.003, 0.0])
DEX3_ATTACH_LOCAL_LEFT = np.array([0.0415, 0.003, 0.0])

# The Shadow Hand's own forward axis (wrist->middle-fingertip) and palm-
# normal (the finger-curl rotation axis), BOTH measured via FK on the
# standalone hand (forearm pinned at identity -- print_mount_diagnostics()
# prints the actual numbers): rh_mfdistal sits at wrist-local
# (0.0093, 0, 0.172) at rest (overwhelmingly +Z, not +X), and flexing
# rh_MFJ3 leaves that 0.0093 X-component exactly unchanged while sweeping
# Y/Z -- i.e. local +X is the curl axis. Confirmed identical (same sign,
# not mirrored) on the left hand's own model too.
SHADOW_FORWARD_LOCAL = np.array([0.0, 0.0, 1.0])
SHADOW_PALM_NORMAL_LOCAL = np.array([1.0, 0.0, 0.0])

# Dex3's own forward axis (local +X) and palm-normal/curl-axis (local +Z),
# established by this module's original FK measurements of
# g1_with_hands.xml (see module docstring) and confirmed unmirrored between
# sides directly from the raw URDF: right_hand_middle_0_joint and
# left_hand_middle_0_joint both have axis="0 0 1".
DEX3_FORWARD_LOCAL = np.array([1.0, 0.0, 0.0])
DEX3_PALM_NORMAL_LOCAL = np.array([0.0, 0.0, 1.0])


def _rotation_from_x_z(x_image: np.ndarray, z_image: np.ndarray) -> np.ndarray:
    """Rotation matrix (det=+1) sending local X -> x_image and local Z ->
    z_image (both unit vectors in the destination frame), with local Y
    filled in via y = z_image cross x_image (the right-handed identity
    z cross x = y) rather than hand-derived and risking a reflection."""
    y_image = np.cross(z_image, x_image)
    return np.column_stack([x_image, y_image, z_image])


# R_wristlink_(rh_wrist/lh_wrist): the unique (det=+1) rotation sending the
# Shadow Hand's own measured forward axis (local Z) to Dex3's forward axis
# (wrist +X) and the Shadow Hand's own measured palm-normal (local X) to
# Dex3's palm-normal (wrist +Z) -- i.e. built from anatomy alone, no IK
# tuning (see module docstring for why an earlier, reach-error-picked
# version of this was wrong, and for the resulting left-hand thumb-side
# caveat this choice has no freedom left to avoid). SAME matrix for both
# hands: both constraints are side-independent (Dex3's own forward/palm-
# normal targets don't flip between wrists, and neither do the Shadow
# Hand's own source axes -- only its THUMB position flips, in X, between
# the two vendored hand files).
R_WRIST_PALM = _rotation_from_x_z(DEX3_PALM_NORMAL_LOCAL, DEX3_FORWARD_LOCAL)

# Object-long-axis -> wrist-local mapping, now composed from R_WRIST_PALM
# with chem_scene_builder's own already-measured palm<->object rotations
# (R_PALM_PIPETTE/R_PALM_TUBE -- see that module's docstrings for how each
# object sits relative to the Shadow Hand's palm) rather than re-derived
# from scratch against the old Dex3 hand's geometry.
R_WRIST_PIPETTE = R_WRIST_PALM @ csb.R_PALM_PIPETTE
R_WRIST_TUBE = R_WRIST_PALM @ csb.R_PALM_TUBE


def _xpos_xmat_to_T(pos: np.ndarray, mat: np.ndarray) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = np.asarray(mat).reshape(3, 3)
    t[:3, 3] = pos
    return t


def _hand_rest_transforms(hand_xml_path: Path, forearm_name: str, wrist_name: str) -> tuple[np.ndarray, np.ndarray]:
    """(T_forearm_wrist, T_forearm_graspsite) at rest (qpos=0, including the
    WRJ1/WRJ2 wrist joints this project ultimately deletes -- see
    _attach_shadow_hand -- since removing a joint fixes its body at the
    joint-angle-0 offset, this is the same transform either way), read via
    FK on a throwaway standalone compile with the forearm pinned at
    identity -- same method scene_builder._rest_pose_transforms uses for
    the right hand, generalized here for either hand's own xml/body-name
    scheme. T_forearm_wrist is what _attach_shadow_hand mounts (requirement
    2: mount AT the wrist's own origin, not a grasp-site target);
    T_forearm_graspsite is only used to MEASURE where grasp_site ends up
    once mounted (WRIST_GRASP_ANCHOR_LOCAL/_LEFT below), not to target it."""
    spec = mujoco.MjSpec.from_file(str(hand_xml_path))
    forearm = spec.body(forearm_name)
    forearm.pos = [0.0, 0.0, 0.0]
    forearm.quat = [1.0, 0.0, 0.0, 0.0]
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    wrist_id = model.body(wrist_name).id
    site_id = model.site("grasp_site").id
    t_wrist = _xpos_xmat_to_T(data.xpos[wrist_id], data.xmat[wrist_id])
    t_site = _xpos_xmat_to_T(data.site_xpos[site_id], data.site_xmat[site_id])
    return t_wrist, t_site


def _measured_grasp_anchor(side: str) -> np.ndarray:
    """Where grasp_site actually lands, in *_wrist_yaw_link's own local
    frame, once rh_wrist/lh_wrist is mounted at DEX3_ATTACH_LOCAL(_LEFT)
    with R_WRIST_PALM's orientation -- replaces the old (Dex3-era,
    fingertip-measured) WRIST_GRASP_ANCHOR_LOCAL numbers, which no longer
    apply now that the hand's mount is derived from anatomy rather than
    back-solved from a target grasp point. Not a module-level constant
    directly (needs mujoco compiled + the hand xml read), so called once
    at import time below to produce WRIST_GRASP_ANCHOR_LOCAL/_LEFT."""
    hand_xml = SHADOW_HAND_RIGHT_XML_PATH if side == "right" else SHADOW_HAND_LEFT_XML_PATH
    attach_local = DEX3_ATTACH_LOCAL_RIGHT if side == "right" else DEX3_ATTACH_LOCAL_LEFT
    letter = _hand_letter(side)
    t_wrist, t_site = _hand_rest_transforms(hand_xml, f"{letter}_forearm", f"{letter}_wrist")
    # grasp_site relative to rh_wrist/lh_wrist, in the wrist body's OWN
    # local frame (not forearm's) -- the only part of t_site/t_wrist that
    # matters once the forearm itself is discarded (see
    # _attach_shadow_hand): site_rel_wrist = T_wrist^-1 @ T_site.
    r_wrist = t_wrist[:3, :3]
    site_rel_wrist_pos = r_wrist.T @ (t_site[:3, 3] - t_wrist[:3, 3])
    return attach_local + R_WRIST_PALM @ site_rel_wrist_pos


WRIST_GRASP_ANCHOR_LOCAL = _measured_grasp_anchor("right")
WRIST_GRASP_ANCHOR_LOCAL_LEFT = _measured_grasp_anchor("left")


def _mat_to_quat(mat: np.ndarray) -> np.ndarray:
    return csb._mat_to_quat(mat)


def make_arm_ik(model: mujoco.MjModel, prefix: str = "g1_", side: str = "right") -> ArmIK:
    """ArmIK bound to this scene's (prefixed, see spec.attach) arm (side
    "right" or "left"), tracking WRIST_GRASP_ANCHOR_LOCAL(_LEFT) rather than
    the wrist body's own origin -- same role scene_builder's rest-pose-
    transform FK plays for the Shadow Hand, just solved numerically per-
    frame instead of once in closed form, since G1's wrist pose is a
    consequence of 7 upstream arm joints rather than a freely placeable
    root body."""
    if side == "right":
        joints, wrist_body, home, anchor = ARM_JOINTS_RIGHT, WRIST_BODY_RIGHT, HOME_QPOS_RIGHT, WRIST_GRASP_ANCHOR_LOCAL
    elif side == "left":
        joints, wrist_body, home, anchor = ARM_JOINTS_LEFT, WRIST_BODY_LEFT, HOME_QPOS_LEFT, WRIST_GRASP_ANCHOR_LOCAL_LEFT
    else:
        raise ValueError(f"side must be 'right' or 'left', got {side!r}")
    return ArmIK(
        model,
        [f"{prefix}{j}" for j in joints],
        f"{prefix}{wrist_body}",
        local_point=tuple(anchor),
        home_qpos=home,
    )


# Multi-start retry seeds (offsets from ik.home_qpos), tried only when the
# normal warm-started solve below lands with a large residual -- see
# solve_arm's docstring. Fixed/hand-picked rather than random: reproducible
# across runs, and a spread of elbow-up/elbow-down/twisted-wrist postures is
# exactly what a damped-least-squares solver's local-minimum problem needs
# (confirmed directly: random restarts around HOME_QPOS_RIGHT found a <40mm
# solution for a target this module's fixed single-seed solve missed by
# 414mm after the Shadow Hand mount was corrected to its anatomically-
# correct orientation -- see module docstring's "reach-error tuning is
# invalid" note -- so this retries the SOLVER, not the geometry).
_RETRY_SEED_OFFSETS = [
    np.array([0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.0]),
    np.array([0.5, -0.4, 0.8, -0.6, -1.0, 0.4, 0.0]),
    np.array([-0.4, 0.5, -0.8, 1.0, 1.0, -0.4, 0.5]),
    np.array([0.8, 0.2, -0.6, -1.0, 0.6, 1.0, -0.4]),
    np.array([-0.8, -0.2, 0.6, 1.2, -0.6, -1.0, 0.4]),
    np.array([1.2, 0.6, -1.5, -0.8, -0.5, 1.2, 0.6]),
    np.array([-1.0, 0.8, 1.5, 0.4, 1.2, -0.8, -0.6]),
    np.array([0.3, -0.9, -1.2, 1.5, 0.8, 0.3, -1.0]),
    np.array([-0.3, 0.9, 1.2, -1.5, -0.8, -0.3, 1.0]),
    np.array([1.5, -0.6, 0.4, 0.8, -1.2, -0.6, 0.8]),
]

# Any solve whose position residual is at least this far off gets retried
# from the alternate seeds above -- well above normal converged-solve noise
# (sub-mm) but well below "plausible second-best local minimum" (tens of mm,
# per the retry-seed docstring above), so a genuine convergence failure is
# what triggers this, not solver jitter.
_RETRY_THRESHOLD_M = 0.03


def solve_arm(ik: ArmIK, data: mujoco.MjData, target_pos: np.ndarray, target_quat: np.ndarray) -> np.ndarray:
    """ArmIK.solve, but position-only first, then with the full 6D target --
    confirmed directly (repeatedly, across many target points) to be the
    difference between converging to <1mm and landing in a bad local
    minimum 100-600mm away for the SAME target solved in one shot: this
    damped-least-squares solver's nullspace bias pulls toward HOME_QPOS_
    RIGHT, which is a generic standing-arm posture nowhere near what's
    needed to point the wrist straight down, so a single 6D solve from that
    seed often settles into the wrong elbow/shoulder configuration before
    the orientation term has had a chance to steer it; solving position
    alone first (better-conditioned, 3 error dims instead of 6, no
    orientation term to get stuck fighting the nullspace bias over) reaches
    the right neighborhood, and the second (full) solve then only has to
    correct orientation locally from there.

    If that still leaves a large residual (_RETRY_THRESHOLD_M), retries from
    _RETRY_SEED_OFFSETS -- a solver fix, not a geometry one (see that list's
    docstring): confirmed this target class is actually reachable to <40mm,
    just not from every seed, so the fix belongs in how many seeds get
    tried, not in re-tuning R_WRIST_PALM/R_WRIST_PIPETTE to make the target
    easier.

    Among retry candidates, picking whichever has the lowest absolute
    position error (regardless of which seed produced it) caused a visible
    glitch when played back frame-by-frame: a frame whose warm-started
    solve (continuous with the previous frame's pose, carried in `data`
    going in) missed the threshold by only a little still got discarded in
    favor of a fixed-seed solution that converged a few mm tighter but in a
    totally unrelated elbow/shoulder configuration, snapping the arm into
    and back out of a contorted pose for one or two frames even though each
    frame's own reach-error number looked fine in isolation. Fixed by
    preferring continuity with the incoming (pre-retry) qpos among
    candidates that both clear the threshold, and only falling back to
    minimal error when nothing clears it -- still a solver-selection change,
    not a geometry one."""
    warm_qpos = ik.current_qpos(data).copy()

    ik.solve(data, target_pos, max_iters=200, damping=1e-5, nullspace_gain=0.02)
    ik.solve(data, target_pos, target_quat=target_quat, max_iters=200, damping=1e-5, nullspace_gain=0.02)

    point, _ = ik.ee_pose(data)
    best_err = float(np.linalg.norm(point - target_pos))
    best_qpos = ik.current_qpos(data)
    best_ok = best_err <= _RETRY_THRESHOLD_M
    best_dist = float(np.linalg.norm(best_qpos - warm_qpos))

    if best_err > _RETRY_THRESHOLD_M:
        for offset in _RETRY_SEED_OFFSETS:
            data.qpos[ik.qpos_adr] = ik.home_qpos + offset
            ik.solve(data, target_pos, max_iters=200, damping=1e-5, nullspace_gain=0.02)
            ik.solve(data, target_pos, target_quat=target_quat, max_iters=200, damping=1e-5, nullspace_gain=0.02)
            point, _ = ik.ee_pose(data)
            err = float(np.linalg.norm(point - target_pos))
            qpos = ik.current_qpos(data)
            ok = err <= _RETRY_THRESHOLD_M
            dist = float(np.linalg.norm(qpos - warm_qpos))

            if ok and not best_ok:
                best_err, best_qpos, best_ok, best_dist = err, qpos, True, dist
            elif ok and best_ok:
                if dist < best_dist:
                    best_err, best_qpos, best_dist = err, qpos, dist
            elif not ok and not best_ok:
                if err < best_err:
                    best_err, best_qpos = err, qpos
        data.qpos[ik.qpos_adr] = best_qpos
        mujoco.mj_kinematics(ik.model, data)
        mujoco.mj_comPos(ik.model, data)

    return best_qpos


def solve_wrist_for_object_pose(
    object_world_mat: np.ndarray, object_world_pos: np.ndarray,
    r_wrist_object: np.ndarray, anchor_local: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The G1 analog of chem_scene_builder.forearm_pose_for_pipette_pose /
    forearm_pose_for_tube_pose: given any desired world pose for a held
    object's body origin, return (wrist_world_mat, anchor_world_pos) -- the
    target orientation/position an ArmIK.solve() call should drive
    WRIST_GRASP_ANCHOR_LOCAL to, via the fixed wrist<->object offset
    (r_wrist_object, anchor_local) every attachment of that object uses.
    Unlike the Shadow Hand version, this doesn't finish the job itself (G1's
    wrist pose isn't freely assignable -- it's 7 joints away from the
    shoulder) -- callers pass the result straight to ArmIK.solve.
    """
    wrist_mat = object_world_mat @ r_wrist_object.T
    anchor_world_pos = object_world_pos + object_world_mat @ anchor_local
    return wrist_mat, anchor_world_pos


def _hand_attach_prefix(prefix: str, side: str) -> str:
    """The spec.attach prefix used for one side's Shadow Hand -- distinct
    per side (not just per G1-instance prefix) because right_hand_scaled.xml
    and left_hand_scaled.xml share plain, non-side-specific mesh/material
    names (e.g. "wrist", "palm", "black") -- confirmed directly: attaching
    both hands under the same prefix compiled with a duplicate-mesh-name
    error. "{side}_sh_" disambiguates those while leaving the hand's own
    rh_/lh_-prefixed body/joint names (already unique between sides)
    readable rather than doubled up."""
    return f"{prefix}{side}_sh_"


def _finger_joint_groups(prefix: str, side: str) -> dict[str, tuple[str, str, str, str]]:
    attach_prefix = _hand_attach_prefix(prefix, side)
    letter = _hand_letter(side)
    return {
        d: tuple(f"{attach_prefix}{letter}_{d.upper()}J{n}" for n in (4, 3, 2, 1))
        for d in ("ff", "mf", "rf", "lf")
    }


def set_g1_grip(data: mujoco.MjData, model: mujoco.MjModel, frac: float, prefix: str = "g1_", side: str = "right") -> None:
    """Set one Shadow Hand's finger joints to a single open(0)->closed(1)
    interpolation -- csb.set_grip_curl's own wrap/pinch math (_WRAP_CURL/
    _PINCH_CURL, the 0.08 "slightly curled" open pose) at wrap_frac=
    pinch_frac=frac, reimplemented here rather than called directly because
    csb.set_grip_curl's own joint-name builder hardcodes the "rh_" letter
    regardless of side (it was written for chem_scene_builder's own,
    always-right-handed, scene) -- this version threads side through
    _finger_joint_groups/_hand_letter instead, matching the attach prefix
    _attach_shadow_hand actually used."""
    attach_prefix = _hand_attach_prefix(prefix, side)
    letter = _hand_letter(side)
    open_wrap, open_pinch = 0.08, 0.08
    wrap = frac * csb._WRAP_CURL + (1 - frac) * open_wrap
    pinch = frac * csb._PINCH_CURL + (1 - frac) * open_pinch
    for j4, j3, j2, j1 in _finger_joint_groups(prefix, side).values():
        data.qpos[model.joint(j4).qposadr[0]] = 0.0
        data.qpos[model.joint(j3).qposadr[0]] = wrap * 1.5708
        data.qpos[model.joint(j2).qposadr[0]] = wrap * 1.5708
        data.qpos[model.joint(j1).qposadr[0]] = wrap * 1.5708
    data.qpos[model.joint(f"{attach_prefix}{letter}_LFJ5").qposadr[0]] = 0.0
    data.qpos[model.joint(f"{attach_prefix}{letter}_THJ5").qposadr[0]] = frac * 1.0
    data.qpos[model.joint(f"{attach_prefix}{letter}_THJ4").qposadr[0]] = frac * 0.6
    data.qpos[model.joint(f"{attach_prefix}{letter}_THJ3").qposadr[0]] = 0.0
    data.qpos[model.joint(f"{attach_prefix}{letter}_THJ2").qposadr[0]] = pinch * 0.698132
    data.qpos[model.joint(f"{attach_prefix}{letter}_THJ1").qposadr[0]] = pinch * 1.5708


def _strip_dex3_hand(g1_spec: mujoco.MjSpec, wrist_body_name: str, hand_mesh_prefix: str) -> None:
    """Delete G1's own stock Dex3-style hand from one wrist (3 finger
    bodies, direct children of *_wrist_yaw_link -- confirmed via MjSpec
    introspection: wrist.bodies lists exactly thumb_0/middle_0/index_0,
    nothing else -- plus the 2 palm geoms that live directly ON the wrist
    body itself rather than a separate palm body, identified by meshname
    ("right_hand_palm_link"/"left_hand_palm_link") since they (like every
    geom in g1_with_hands.xml) have no explicit name of their own)."""
    wrist = g1_spec.body(wrist_body_name)
    for geom in list(wrist.geoms):
        if geom.meshname == f"{hand_mesh_prefix}_palm_link":
            g1_spec.delete(geom)
    for body in list(wrist.bodies):
        g1_spec.delete(body)


def _strip_shadow_forearm(hand_spec: mujoco.MjSpec, forearm_name: str) -> None:
    """"Graft only the palm and fingers" (requirement 1's alternative to
    editing assets/shadow_hand/*.xml directly, which scene_builder.py/
    chem_scene_builder.py's own Shadow Hand scenes still need the forearm
    in -- see module docstring): delete every geom on the forearm body
    (the 2 visual meshes, the collision mesh, and the box collision -- the
    barrel-shaped geometry the fixed version of this mount showed hanging
    off each wrist) and zero its mass/inertia, leaving it as a massless,
    invisible structural stub -- MjSpec still needs a single root body to
    attach, but nothing about it renders or collides any more."""
    forearm = hand_spec.body(forearm_name)
    for geom in list(forearm.geoms):
        hand_spec.delete(geom)
    forearm.mass = 0.0
    forearm.inertia = [0.0, 0.0, 0.0]


def _attach_shadow_hand(spec: mujoco.MjSpec, prefix: str, side: str) -> None:
    """Graft the vendored Shadow Hand (forearm stripped to a massless,
    geometry-less stub -- _strip_shadow_forearm, requirement 1) onto one of
    G1's (already Dex3-stripped, see _strip_dex3_hand) wrists, rigidly:
    WRJ1/WRJ2 (the hand's own 2 wrist joints) are deleted from the hand's
    spec before attaching, so -- like the Dex3 hand it replaces -- it ends
    up with 0 extra DOF beyond G1's own 7 arm joints. rh_wrist/lh_wrist's
    own origin (not the forearm's, and not a grasp-site target) is placed
    exactly at DEX3_ATTACH_LOCAL(_RIGHT/_LEFT) -- the stock Dex3 hand's own
    attachment point -- oriented per R_WRIST_PALM (requirements 2+3; see
    module docstring for both numbers' derivation). An explicit contact
    exclude is added between the attached hand's own root (the forearm
    stub, still the parent of rh_wrist/lh_palm/every finger) and the G1
    wrist link it's welded to, since they now occupy the same point in
    space by construction (requirement 6)."""
    if side == "right":
        hand_xml, attach_local = SHADOW_HAND_RIGHT_XML_PATH, DEX3_ATTACH_LOCAL_RIGHT
    elif side == "left":
        hand_xml, attach_local = SHADOW_HAND_LEFT_XML_PATH, DEX3_ATTACH_LOCAL_LEFT
    else:
        raise ValueError(f"side must be 'right' or 'left', got {side!r}")
    letter = _hand_letter(side)
    wrist_body_name = WRIST_BODY_RIGHT if side == "right" else WRIST_BODY_LEFT
    forearm_name = f"{letter}_forearm"
    wrist_name = f"{letter}_wrist"

    t_forearm_wrist, _ = _hand_rest_transforms(hand_xml, forearm_name, wrist_name)
    r_forearm_wrist_rest = t_forearm_wrist[:3, :3]
    r_wristlink_forearm = R_WRIST_PALM @ r_forearm_wrist_rest.T
    forearm_pos_wristlocal = attach_local - r_wristlink_forearm @ t_forearm_wrist[:3, 3]

    hand_spec = mujoco.MjSpec.from_file(str(hand_xml))
    _strip_shadow_forearm(hand_spec, forearm_name)
    hand_spec.delete(hand_spec.actuator(f"{letter}_A_WRJ2"))
    hand_spec.delete(hand_spec.actuator(f"{letter}_A_WRJ1"))
    hand_spec.delete(hand_spec.joint(f"{letter}_WRJ2"))
    hand_spec.delete(hand_spec.joint(f"{letter}_WRJ1"))
    # grasp_site is only needed for the rest-pose FK (_measured_grasp_anchor,
    # computed from the UNMODIFIED hand xml at import time) -- its name has
    # no rh_/lh_ side prefix of its own, so left in place here it would
    # collide (both hands attached under the same G1 instance) at compile
    # time.
    hand_spec.delete(hand_spec.site("grasp_site"))

    spec.option.impratio = 10
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC

    attach_prefix = _hand_attach_prefix(prefix, side)
    wrist_body_full_name = f"{prefix}{wrist_body_name}"
    wrist_body = spec.body(wrist_body_full_name)
    frame = wrist_body.add_frame()
    spec.attach(hand_spec, prefix=attach_prefix, frame=frame)

    forearm = spec.body(f"{attach_prefix}{forearm_name}")
    forearm.pos = forearm_pos_wristlocal.tolist()
    forearm.quat = _mat_to_quat(r_wristlink_forearm).tolist()

    spec.add_exclude(bodyname1=wrist_body_full_name, bodyname2=f"{attach_prefix}{forearm_name}")


def _attach_fixed_g1(spec: mujoco.MjSpec, prefix: str = "g1_", pelvis_pos: np.ndarray = PELVIS_POS) -> None:
    """Attach g1_with_hands.xml with its floating base removed and
    repositioned to pelvis_pos -- see module docstring for why -- after
    stripping each wrist's stock Dex3 hand (_strip_dex3_hand) so the
    Shadow Hand grafted on afterward (_attach_shadow_hand) is the only hand
    left on each arm. Sets spec.option the same way
    chem_scene_builder.attach_hand_with_pipette does for the Shadow Hand
    (impratio/cone tuned for finger-ish contacts), since this scene
    composes with the same table/object code.
    """
    spec.option.impratio = 10
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC

    g1_spec = mujoco.MjSpec.from_file(str(G1_XML_PATH))
    pelvis = g1_spec.body("pelvis")
    g1_spec.delete(pelvis.first_joint())
    for key in list(g1_spec.keys):
        g1_spec.delete(key)

    _strip_dex3_hand(g1_spec, WRIST_BODY_RIGHT, "right_hand")
    _strip_dex3_hand(g1_spec, WRIST_BODY_LEFT, "left_hand")

    frame = spec.worldbody.add_frame()
    spec.attach(g1_spec, prefix=prefix, frame=frame)
    spec.body(f"{prefix}pelvis").pos = np.asarray(pelvis_pos).tolist()

    _attach_shadow_hand(spec, prefix, "right")
    _attach_shadow_hand(spec, prefix, "left")


def _bench(spec: mujoco.MjSpec, rack_pos_xy: np.ndarray) -> None:
    spec.option.timestep = 0.002
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    spec.worldbody.add_light(name="overhead", pos=[0.0, 0.0, 2.0], dir=[0.0, 0.0, -1.0], diffuse=[0.8, 0.8, 0.8])
    csb.add_table(spec)
    z = csb.TABLE_HEIGHT
    csb.add_object(spec, "purple_tube_rack", rack_pos_xy, z)
    tube_xy, tube_floor_z = csb.tube_rack_cavity_world_pose(rack_pos_xy)
    csb.add_object(spec, "test_tube", tube_xy, tube_floor_z, freejoint=True)
    csb.add_object(spec, "reagent_bottle", np.array([0.22, 0.12]), z)
    csb.add_object(spec, "yellow_tipbox", np.array([0.12, -0.08]), z)


def build_bare_model(rack_pos_xy: np.ndarray, pipette_rest_xy: np.ndarray, prefix: str = "g1_") -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Bench + fixed G1 (bare right hand) + a separate resting pipette body
    -- the PRE_GRASP half of the pickup skill (see pipette_pickup_skill.py's
    Keyframe.attached), mirroring record_pipette_pickup.build_bare_model."""
    spec = mujoco.MjSpec()
    _bench(spec, rack_pos_xy)
    csb.add_resting_pipette(spec, pipette_rest_xy)
    _attach_fixed_g1(spec, prefix=prefix)
    model = spec.compile()
    return model, mujoco.MjData(model)


def build_attached_model(rack_pos_xy: np.ndarray, prefix: str = "g1_") -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Bench + fixed G1 with the pipette rigidly fixed under the right
    wrist, at the constant grasp offset derived from WRIST_GRASP_ANCHOR_LOCAL/
    R_WRIST_PIPETTE/chem_scene_builder.PIPETTE_GRASP_ANCHOR_Z -- the POST_
    GRASP half, mirroring record_pipette_pickup.build_attached_model /
    chem_scene_builder.attach_hand_with_pipette. The pipette's position
    relative to the wrist is fixed for the whole attached phase (same
    reasoning as the Shadow Hand version: a real contact grasp isn't
    being simulated here, just a rigid attachment) -- only the arm's 7
    joints move, carrying the whole assembly with them.
    """
    spec = mujoco.MjSpec()
    _bench(spec, rack_pos_xy)
    _attach_fixed_g1(spec, prefix=prefix)

    scale = csb.object_scale("pippette")
    mesh_path = csb.OBJECTS_DIR / "pippette" / "pippette.obj"
    spec.add_mesh(name="pippette", file=str(mesh_path), scale=scale.tolist())
    material = csb._add_texture_material(spec, "pippette")

    pipette_pos_wrist = WRIST_GRASP_ANCHOR_LOCAL - csb.PIPETTE_GRASP_ANCHOR_Z * R_WRIST_PIPETTE[:, 2]
    pipette_quat_wrist = _mat_to_quat(R_WRIST_PIPETTE)

    wrist = spec.body(f"{prefix}{WRIST_BODY_RIGHT}")
    pipette_body = wrist.add_body(name="pippette", pos=pipette_pos_wrist.tolist(), quat=pipette_quat_wrist.tolist())
    pipette_body.add_geom(name="pippette_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="pippette", material=material)

    model = spec.compile()
    return model, mujoco.MjData(model)


def print_mount_diagnostics() -> None:
    """Prints the numeric proof behind R_WRIST_PALM/the mount point
    (requirement 3), a left/right thumb-direction check (requirement 4,
    including the known mismatch -- see module docstring), and a hand-vs-
    forearm/Dex3 scale comparison (requirement 5). Run as
    `python -m sim.g1_scene_builder`."""
    print("=== forward axis / palm normal (requirement 3) ===")
    print(f"Shadow Hand's own measured forward axis (local): {SHADOW_FORWARD_LOCAL}")
    print(f"Shadow Hand's own measured palm-normal axis (local): {SHADOW_PALM_NORMAL_LOCAL}")
    print(f"Dex3's forward axis (wrist-local): {DEX3_FORWARD_LOCAL}")
    print(f"Dex3's palm-normal axis (wrist-local): {DEX3_PALM_NORMAL_LOCAL}")
    print("R_WRIST_PALM (Shadow-local -> wrist-local):")
    print(R_WRIST_PALM)
    print(f"  R_WRIST_PALM @ forward  = {R_WRIST_PALM @ SHADOW_FORWARD_LOCAL}  (want {DEX3_FORWARD_LOCAL})")
    print(f"  R_WRIST_PALM @ normal   = {R_WRIST_PALM @ SHADOW_PALM_NORMAL_LOCAL}  (want {DEX3_PALM_NORMAL_LOCAL})")

    print()
    print("=== mount point (requirement 2) ===")
    print(f"DEX3_ATTACH_LOCAL_RIGHT: {DEX3_ATTACH_LOCAL_RIGHT}")
    print(f"DEX3_ATTACH_LOCAL_LEFT:  {DEX3_ATTACH_LOCAL_LEFT}")
    print(f"WRIST_GRASP_ANCHOR_LOCAL (measured grasp_site, right): {WRIST_GRASP_ANCHOR_LOCAL}")
    print(f"WRIST_GRASP_ANCHOR_LOCAL_LEFT (measured grasp_site, left): {WRIST_GRASP_ANCHOR_LOCAL_LEFT}")

    print()
    print("=== thumb direction check (requirement 4) ===")
    # Dex3's own thumb offset (wrist-local, from g1_with_hands.xml's own
    # right/left_hand_thumb_0_link pos -- see module docstring's git
    # history): Y is the discriminating axis, sign flips between sides.
    dex3_thumb_y = {"right": 0.0621, "left": -0.0621}
    for side in ("right", "left"):
        hand_xml = SHADOW_HAND_RIGHT_XML_PATH if side == "right" else SHADOW_HAND_LEFT_XML_PATH
        letter = _hand_letter(side)
        spec = mujoco.MjSpec.from_file(str(hand_xml))
        forearm = spec.body(f"{letter}_forearm")
        forearm.pos = [0.0, 0.0, 0.0]
        forearm.quat = [1.0, 0.0, 0.0, 0.0]
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        wrist_id = model.body(f"{letter}_wrist").id
        thbase_id = model.body(f"{letter}_thbase").id
        wrist_pos, wrist_mat = data.xpos[wrist_id], data.xmat[wrist_id].reshape(3, 3)
        thumb_shadow_local = wrist_mat.T @ (data.xpos[thbase_id] - wrist_pos)
        thumb_wrist_local = R_WRIST_PALM @ thumb_shadow_local
        matches = np.sign(thumb_wrist_local[1]) == np.sign(dex3_thumb_y[side])
        print(f"  {side}: Shadow thumb (own local) = {thumb_shadow_local}")
        print(f"  {side}: mapped to wrist-local = {thumb_wrist_local}  "
              f"(Dex3 {side} thumb Y sign: {'+' if dex3_thumb_y[side] > 0 else '-'}) "
              f"-- {'MATCH' if matches else 'MISMATCH (see module docstring)'}")

    print()
    print("=== scale check (requirement 5) ===")
    for side in ("right", "left"):
        hand_xml = SHADOW_HAND_RIGHT_XML_PATH if side == "right" else SHADOW_HAND_LEFT_XML_PATH
        letter = _hand_letter(side)
        spec = mujoco.MjSpec.from_file(str(hand_xml))
        forearm = spec.body(f"{letter}_forearm")
        forearm.pos = [0.0, 0.0, 0.0]
        forearm.quat = [1.0, 0.0, 0.0, 0.0]
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        wrist_id = model.body(f"{letter}_wrist").id
        mfdistal_id = model.body(f"{letter}_mfdistal").id
        shadow_len = float(np.linalg.norm(data.xpos[mfdistal_id] - data.xpos[wrist_id]))
        print(f"  {side}: Shadow Hand wrist->middle-fingertip length = {shadow_len * 1000:.1f} mm")
    # Dex3's own wrist->fingertip reach: right_hand_middle_1_link's own pos
    # (0.0458, 0, 0) relative to right_hand_middle_0_link (0.1192, -0.0046,
    # -0.0285), itself relative to right_wrist_yaw_link -- i.e. the knuckle-
    # to-fingertip-body offset is 0.0458m past a 0.1192m-forward knuckle,
    # ~0.165m total (matches this module's original git-history docstring's
    # own "(0.165, -0.0046, +-0.0285)" fingertip-position measurement).
    print("  Dex3: wrist->middle-fingertip length = 165.0 mm (this module's own original FK measurement)")
    # G1's forearm length: elbow->wrist_yaw_link chain (right_elbow_joint's
    # own body -> right_wrist_roll_link -> right_wrist_pitch_link ->
    # right_wrist_yaw_link), this module's own original git-history FK
    # measurement (module docstring: "elbow->wrist 0.184m").
    print("  G1 forearm length (elbow->wrist, this module's own FK measurement): 184.0 mm")


if __name__ == "__main__":
    print_mount_diagnostics()
