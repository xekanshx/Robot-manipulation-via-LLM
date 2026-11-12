"""Chemistry lab bench scene: a lab table with a handful of vendored chem-lab
objects on top (purple tube rack + a test tube seated in one of its cavities,
a reagent bottle, and a yellow pipette tip box), plus the vendored Shadow
Hand (see scene_builder.py) holding the multichannel pipette by its barrel
with the nozzle pointed straight down, for prototyping lab-bench
manipulation skills.

The 5 object meshes were supplied as GLB (assets/chem_lab_objects_source,
*not* vendored here -- see convert step below) and converted to OBJ+MTL+PNG
(mujoco's mesh compiler has no built-in glTF/GLB decoder in this build --
confirmed directly, `Error: no decoder found for mesh file ...glb` -- so each
was re-exported via trimesh to assets/chem_lab/objects/<name>/<name>.obj,
same convention shadow_hand/objects/{knife,board} already use).

Each source GLB is normalized to a roughly unit bounding box with an
asset-specific (not globally consistent) local frame -- confirmed by
projecting each mesh's vertices onto its XY/XZ/YZ planes: pipette, test_tube,
and purple_tube_rack already have local +Z as their "up"/long axis (the
pipette's nozzle taper and the test tube's rounded closed end both sit at
-Z; the rack's cavities open toward +Z), but reagent_bottle and
yellow_tipbox were generated with local +Y as "up" instead (confirmed by a
circular projection -- the bottle's/tipbox's footprint -- appearing in their
XZ planes rather than XY). ROT_Y_TO_Z below corrects those two, same
construction as scene_builder.BOARD_WORLD_ROTATION (local Y -> world Z,
local Z -> world -Y, local X unchanged -- a valid det=+1 rotation).

No table mesh was supplied, so the table is procedural geoms (top slab + 4
legs), not an asset.
"""
from pathlib import Path

import numpy as np
import mujoco

from sim.scene_builder import HAND_XML_PATH, _rest_pose_transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OBJECTS_DIR = PROJECT_ROOT / "assets" / "chem_lab" / "objects"

# Table dimensions (meters) -- a standard-height lab bench.
TABLE_TOP_SIZE = np.array([0.55, 0.40, 0.015])  # half-extents: x, y, z
TABLE_HEIGHT = 0.75  # world Z of the top slab's upper surface
TABLE_LEG_HALF = np.array([0.015, 0.015, (TABLE_HEIGHT - 2 * TABLE_TOP_SIZE[2]) / 2])
TABLE_COLOR = np.array([0.82, 0.82, 0.80, 1.0])
LEG_COLOR = np.array([0.35, 0.35, 0.37, 1.0])

# local Y -> world Z, local Z -> world -Y, local X unchanged -- see module
# docstring; used for the two objects whose GLB export put "up" on local Y.
ROT_Y_TO_Z = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0],
    [0.0, 1.0, 0.0],
])


def _rotation_from_axes(local_z_world: np.ndarray, local_y_world: np.ndarray) -> np.ndarray:
    """Right-handed rotation matrix sending an object's local Z/Y axes to
    the given (orthogonal, unit) world directions, with local X filled in
    as their cross product (x = y cross z, so columns [x, y, z] are
    guaranteed det=+1 rather than hand-derived and risk a reflection)."""
    local_x_world = np.cross(local_y_world, local_z_world)
    return np.column_stack([local_x_world, local_y_world, local_z_world])


# test_tube.obj's actual long axis is local Y, not Z (the module docstring's
# original assumption, carried over uncritically from the other 4 objects --
# wrong here, confirmed directly: rendering the raw mesh from each axis
# shows the round snap-cap lid face-on when viewed along Y, and the full
# cylindrical body side-on when viewed along X or Z; the old identity
# rotation left the tube lying on its side, same class of bug as the rack's
# cavity-axis mistake above). This maps local Y (tube axis) to world +Z so
# the round lid ends up facing down -- local_y_world=-Z (the seemingly
# "obvious" choice) was tried first and rendered with the lid facing UP
# instead, confirmed directly via a close-up render; the sign that actually
# puts the lid down is +Z, not -Z. local Z -> world X arbitrarily (the tube
# is close to axisymmetric, so this choice doesn't matter visually).
TEST_TUBE_ROTATION = _rotation_from_axes(
    local_z_world=np.array([1.0, 0.0, 0.0]),
    local_y_world=np.array([0.0, 0.0, 1.0]),
)

# Each entry: (rotation matrix or None for identity, world-space mesh bounds
# at scale=1 -- computed from the raw GLB vertex bounds (trimesh) composed
# with that rotation, *not* read back from mujoco's compiled geom_aabb,
# because mujoco reorients mesh geoms internally to their own principal
# inertia axes at compile time (confirmed directly: geom_xmat for a
# 90-degree-rotated body came back as neither identity nor the intended
# rotation) -- so the raw source-mesh bounds are the only reliable frame to
# reason about orientation/placement in).
_RAW_BOUNDS = {
    "pippette": (None, np.array([-0.16659059, -0.10303109, -0.4992696]), np.array([0.16818027, 0.10387031, 0.4999966])),
    # Despite the module docstring's original assumption, the rack's cavities
    # actually open along local Y, not Z (confirmed by rendering the raw
    # mesh alone from orthogonal views: the hole grid faces the Y axis,
    # while the Z faces are flat/closed) -- ROT_Y_TO_Z here (not an
    # add_object extra_quat, which only tips the object post-placement and
    # would leave the resting-height math using the wrong axis) makes
    # _world_bounds/object_footprint treat this as the object's real
    # orientation, same as reagent_bottle/yellow_tipbox below.
    "purple_tube_rack": (ROT_Y_TO_Z, np.array([-0.50040489, -0.07836446, -0.16009496]), np.array([0.4999513, 0.08326713, 0.16177145])),
    "reagent_bottle": (ROT_Y_TO_Z, np.array([-0.33822337, -0.49941087, -0.33306703]), np.array([0.34174356, 0.49159655, 0.33194095])),
    # Same source bottle as "reagent_bottle" with its lid removed (supplied
    # separately, assets/chem_lab_objects_source/reaagent_bottle_open.glb) --
    # confirmed by its raw bounds (this comment) matching reagent_bottle's to
    # within a few mm on every axis, so it uses the identical ROT_Y_TO_Z
    # (local Y "up") fix, not re-derived independently.
    "reagent_bottle_open": (ROT_Y_TO_Z, np.array([-0.34567201, -0.49961591, -0.33250687]), np.array([0.34716812, 0.50000614, 0.33119214])),
    "test_tube": (TEST_TUBE_ROTATION, np.array([-0.31107521, -0.47366118, -0.49936432]), np.array([0.30908179, 0.47976235, 0.49978524])),
    "yellow_tipbox": (ROT_Y_TO_Z, np.array([-0.49845341, -0.21400249, -0.47919413]), np.array([0.49904138, 0.21407829, 0.4790839])),
}

# Target real-world size (meters) along each object's dominant/up axis after
# rotation, chosen to match typical chem-lab hardware and the reference
# photo's proportions, not derived from the (unitless, generator-normalized)
# source mesh -- scale is then back-solved from that target and the raw
# bounds above. Keyed by the same axis the comment names (the mesh's own
# proportions along the other two axes come along for free under uniform
# scale, rather than being independently targeted).
TARGET_SIZE_M = {
    "pippette": 0.22,          # length (local/world Z)
    "purple_tube_rack": 0.26,  # length (world X) -- 2x the original 0.13
    "reagent_bottle": 0.09,    # height (world Z, post-rotation)
    # Same target height as "reagent_bottle", not independently chosen --
    # the open-lid bottle is the same bottle, so object_scale's back-solved
    # uniform factor (height target / this mesh's own raw extent) lands the
    # two within fractions of a mm of each other despite their slightly
    # different raw extents (see _RAW_BOUNDS), rather than merely looking
    # similar.
    "reagent_bottle_open": 0.09,  # height (world Z, post-rotation)
    # test_tube is handled separately below (TEST_TUBE_RADIUS_M /
    # TEST_TUBE_HEIGHT_M) -- it needs an anisotropic scale (radius fixed,
    # height independent), which this uniform-factor system doesn't support.
    "yellow_tipbox": 0.085,    # footprint width (world X)
}
_TARGET_AXIS = {
    "pippette": 2, "purple_tube_rack": 0, "reagent_bottle": 2, "reagent_bottle_open": 2,
    "yellow_tipbox": 0,
}

# test_tube's radius (local X/Z, perpendicular to its real long axis, local
# Y -- see TEST_TUBE_ROTATION) sized to clear the rack's ~9.4x10.4mm cavity
# opening with margin, independent of its height (local Y) -- a uniform
# (diameter-only) scale would force height to shrink/grow along with
# radius, which is exactly what "keep the radius, make it taller" rules
# out. Height taller than the ~13mm cavity depth is intentional: a real
# tube protrudes above the rack, it doesn't sit flush.
TEST_TUBE_RADIUS_M = 0.0037    # world radius (X/Z)
TEST_TUBE_HEIGHT_M = 0.022     # world height (Y, the tube's long axis)


def _mat_to_quat(mat: np.ndarray) -> np.ndarray:
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, mat.reshape(-1))
    return quat


def _world_bounds_for_rotation(name: str, rot: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Like _world_bounds, but for an arbitrary rotation rather than the one
    registered in _RAW_BOUNDS -- used for poses (e.g. the pipette lying on
    its side) that aren't any object's "canonical" placement rotation."""
    _, mn, mx = _RAW_BOUNDS[name]
    if rot is None:
        return mn, mx
    corners = np.array([[x, y, z] for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for z in (mn[2], mx[2])])
    world = corners @ rot.T
    return world.min(axis=0), world.max(axis=0)


def _world_bounds(name: str) -> tuple[np.ndarray, np.ndarray]:
    rot, _, _ = _RAW_BOUNDS[name]
    return _world_bounds_for_rotation(name, rot)


def object_scale(name: str) -> np.ndarray:
    """Per-axis mesh scale vector in the mesh's own LOCAL (raw, unrotated)
    frame -- what spec.add_mesh's scale parameter actually needs. Uniform
    for every object except test_tube, back-solved from TARGET_SIZE_M along
    _TARGET_AXIS (uniform, so local vs. world axis order doesn't matter --
    see object_footprint); test_tube instead gets an independent radius
    (local X/Z) and height (local Y, its real long axis -- TEST_TUBE_ROTATION)
    scale factor, computed straight from the raw local extents, since a
    uniform factor can't satisfy "keep the radius, change the height"."""
    if name == "test_tube":
        _, mn, mx = _RAW_BOUNDS[name]
        extent = mx - mn
        diameter = 2 * TEST_TUBE_RADIUS_M
        return np.array([diameter / extent[0], TEST_TUBE_HEIGHT_M / extent[1], diameter / extent[2]])
    wmn, wmx = _world_bounds(name)
    axis = _TARGET_AXIS[name]
    uniform = TARGET_SIZE_M[name] / (wmx[axis] - wmn[axis])
    return np.array([uniform, uniform, uniform])


def object_footprint(name: str) -> tuple[np.ndarray, np.ndarray]:
    """(world-space half-extents, bottom-face z offset from body origin) at
    this object's resolved real-world scale -- used to rest it flat on a
    surface and to keep placements from overlapping.

    object_scale is in the mesh's LOCAL frame, but wmn/wmx (from
    _world_bounds) are already rotated into WORLD axis order -- multiplying
    them directly only works when scale is uniform (every previous object)
    or rot is None. Now that test_tube is anisotropic, the local-frame
    scale has to be carried through the same rotation first: every rotation
    in this module is a permutation-with-sign-flips ("monomial") matrix --
    see ROT_Y_TO_Z / TEST_TUBE_ROTATION's own construction -- so
    abs(rot) @ scale permutes the LOCAL scale factors into WORLD axis order
    (the sign doesn't matter for a magnitude). For a uniform scale this is
    a no-op (every component is already equal), so existing objects are
    unaffected.
    """
    rot, _, _ = _RAW_BOUNDS[name]
    scale = object_scale(name)
    world_scale = np.abs(rot) @ scale if rot is not None else scale
    wmn, wmx = _world_bounds(name)
    return (wmx - wmn) * world_scale / 2.0, wmn[2] * world_scale[2]


def object_top_world_z(name: str, z_surface: float = TABLE_HEIGHT) -> float:
    """World Z of the TOP face of an object resting on z_surface (bottom at
    z_surface, per add_object's own placement convention) -- e.g. a bottle's
    rim or a rack's top surface, the natural reference point for "dip
    something a little into this object's opening". half_extents[2] is a
    HALF-height, so the full height above z_surface is 2x it."""
    half_extents, _ = object_footprint(name)
    return z_surface + 2 * half_extents[2]


def _add_texture_material(spec: mujoco.MjSpec, name: str) -> str:
    """Wire up the GLB's own baked texture (material_0.png, from the
    trimesh conversion -- see module docstring) as a mujoco material, since
    mujoco's OBJ/MTL mesh import does not auto-apply the MTL's map_Kd itself
    (confirmed: without this, every object rendered flat mid-gray instead
    of its real color/texture)."""
    png_path = OBJECTS_DIR / name / "material_0.png"
    spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(png_path))
    spec.add_material(name=name, textures=["", name])
    return name


def add_object(spec: mujoco.MjSpec, name: str, pos_xy: np.ndarray, z_surface: float,
               extra_quat: np.ndarray | None = None, rgba: list[float] | None = None,
               freejoint: bool = False) -> str:
    """Add one chem-lab object resting on a surface at world Z = z_surface,
    centered at pos_xy, scaled to TARGET_SIZE_M. extra_quat (e.g. to lay the
    pipette on its side) is applied on top of the GLB-orientation fix, as an
    *additional* world rotation -- so z_surface-resting math (which assumes
    the object's own "up" is world +Z before extra_quat) only holds when
    extra_quat tips the object post-placement; callers that use it instead
    pass an already-correct pos.z directly.
    """
    rot, _, _ = _RAW_BOUNDS[name]
    base_quat = _mat_to_quat(rot) if rot is not None else np.array([1.0, 0.0, 0.0, 0.0])
    if extra_quat is not None:
        quat = np.zeros(4)
        mujoco.mju_mulQuat(quat, extra_quat, base_quat)
    else:
        quat = base_quat

    scale = object_scale(name)
    mesh_path = OBJECTS_DIR / name / f"{name}.obj"
    spec.add_mesh(name=name, file=str(mesh_path), scale=scale.tolist())
    material = _add_texture_material(spec, name)

    _, bottom_z = object_footprint(name)
    pos = np.array([pos_xy[0], pos_xy[1], z_surface - bottom_z])

    body = spec.worldbody.add_body(name=name, pos=pos.tolist(), quat=quat.tolist())
    if freejoint:
        body.add_freejoint()
    geom_kwargs = dict(name=f"{name}_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, material=material)
    if rgba is not None:
        geom_kwargs["rgba"] = rgba
    body.add_geom(**geom_kwargs)
    return body.name


# purple_tube_rack.obj's cavity grid, measured by raycasting the raw mesh
# from above (local +Y, the opening direction) across a dense (x, z) grid
# and clustering points whose ray traveled abnormally far (i.e. into a
# recessed cavity floor, not stopped by the top surface) into connected
# components -- found 77 cavities; a central one and the mesh's own cavity
# depth (hit-distance delta between a hole and the surrounding top surface)
# are hardcoded here (not recomputed at runtime -- this module doesn't
# depend on trimesh) rather than guessed, so the test tube actually nests
# in a real cavity instead of just being placed "near" the rack.
TUBE_RACK_CAVITY_LOCAL_XZ = (0.01134, 0.00077)  # raw local (x, z), pre-scale
TUBE_RACK_CAVITY_DEPTH_RAW = 0.05                # raw local depth along local Y, pre-scale


def tube_rack_cavity_world_pose(rack_pos_xy: np.ndarray) -> tuple[np.ndarray, float]:
    """(world_xy, floor_z) for the chosen central cavity of a purple_tube_rack
    placed at rack_pos_xy -- same ROT_Y_TO_Z/object_scale this rack always
    uses, so this tracks the rack's actual position/scale rather than a
    one-off hardcoded world point."""
    rack_scale = object_scale("purple_tube_rack")[0]
    local_x, local_z = TUBE_RACK_CAVITY_LOCAL_XZ
    world_xy = np.array([
        rack_pos_xy[0] + rack_scale * local_x,
        rack_pos_xy[1] - rack_scale * local_z,
    ])
    half_extents, bottom_z = object_footprint("purple_tube_rack")
    rack_body_z = TABLE_HEIGHT - bottom_z
    top_z = rack_body_z + bottom_z + 2 * half_extents[2]
    floor_z = top_z - TUBE_RACK_CAVITY_DEPTH_RAW * rack_scale
    return world_xy, floor_z


def add_table(spec: mujoco.MjSpec) -> str:
    """Static lab table: a top slab on 4 legs, centered at the world origin
    (its top surface -- what objects rest on -- is world Z = TABLE_HEIGHT)."""
    body = spec.worldbody.add_body(name="table", pos=[0.0, 0.0, 0.0])
    body.add_geom(
        name="table_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, TABLE_HEIGHT - TABLE_TOP_SIZE[2]],
        size=TABLE_TOP_SIZE.tolist(),
        rgba=TABLE_COLOR.tolist(),
    )
    leg_z = TABLE_LEG_HALF[2]
    leg_xy = TABLE_TOP_SIZE[:2] - TABLE_LEG_HALF[0]
    for sx in (-1, 1):
        for sy in (-1, 1):
            body.add_geom(
                name=f"table_leg_{sx}_{sy}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[sx * leg_xy[0], sy * leg_xy[1], leg_z],
                size=TABLE_LEG_HALF.tolist(),
                rgba=LEG_COLOR.tolist(),
            )
    return body.name


# grasp_site's position in rh_palm's own local frame, measured via FK on the
# standalone hand at its rest pose (palm_xmat.T @ (site_xpos - palm_xpos)) --
# not reused from scene_builder's forearm-relative version, since here the
# pipette is attached directly under rh_palm (see add_shadow_hand_holding_
# pipette's docstring for why), so what's needed is palm-local, not
# forearm-local.
GRASP_SITE_PALM_LOCAL = np.array([0.0, -0.02959555, 0.07610283])

# Maps the pipette's own local Z (its long axis; the nozzle/sharp tip sits
# at local -Z, see module docstring) onto palm-local -X. rh_palm's local X
# is the 4 fingers' own knuckle-spread axis (scene_builder.py's
# _PALM_WORLD_ROTATION comment has the measurement this is based on), so
# this lays the pipette's shaft along that spread axis for a cylindrical
# wrap -- the same "object's long axis along local X" logic the knife grasp
# uses, just carried over to a different object. Valid rotation (det=+1,
# confirmed): columns are images of the pipette's local X/Y/Z axes.
R_PALM_PIPETTE = np.array([
    [0.0, 0.0, -1.0],
    [0.0, -1.0, 0.0],
    [-1.0, 0.0, 0.0],
])

# How far along the pipette's own local Z, from its body origin (roughly
# its geometric center), the grasp anchor sits -- chosen to land in the
# barrel/grip zone below the plunger button and above the nozzle taper, not
# derived from any measured geometry (unlike the knife's
# KNIFE_GRASP_ANCHOR_LOCAL, there's no real2sim data for this object).
# NOTE: per add_shadow_hand_holding_pipette's corrected docstring, the
# nozzle sits at local +Z, not -Z -- so a *more negative* value here moves
# the grip away from the nozzle, up toward the wider part of the barrel
# (previously 0.02, just past center toward the nozzle side).
PIPETTE_GRASP_ANCHOR_Z = -0.05

# The pipette's natural resting pose on the table: lying on its side (a
# cylinder-ish object doesn't balance on its nozzle), long axis (local Z)
# horizontal along world X, with local Y (see _RAW_BOUNDS -- the flatter of
# the two cross-section extents, 0.103 vs 0.167) facing down so it rests on
# its flatter side rather than rolling. Used by the pickup skill below so
# the hand has a real object pose to approach, instead of the pipette
# simply appearing already attached to the hand.
PIPETTE_REST_ROTATION = _rotation_from_axes(
    local_z_world=np.array([1.0, 0.0, 0.0]),
    local_y_world=np.array([0.0, 0.0, -1.0]),
)


def pipette_rest_world_pose(xy: np.ndarray, z_surface: float = TABLE_HEIGHT) -> tuple[np.ndarray, np.ndarray]:
    """(pos, quat) for the pipette lying on its side at world (x, y),
    resting on z_surface -- the pickup skill's starting pose."""
    wmn, _ = _world_bounds_for_rotation("pippette", PIPETTE_REST_ROTATION)
    scale = object_scale("pippette")
    bottom_z = wmn[2] * scale[2]
    pos = np.array([xy[0], xy[1], z_surface - bottom_z])
    return pos, _mat_to_quat(PIPETTE_REST_ROTATION)


def add_resting_pipette(spec: mujoco.MjSpec, xy: np.ndarray, freejoint: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """A standalone pipette body (not attached to the hand) lying on the
    table -- the pre-grasp phase of the pickup skill renders this alongside
    a bare (pipette-less) hand, then switches to the hand's own fixed-child
    pipette once the grip closes, aligned to land exactly here (see
    sim/pipette_pickup_skill.py)."""
    pos, quat = pipette_rest_world_pose(xy)
    scale = object_scale("pippette")
    spec.add_mesh(name="pippette", file=str(OBJECTS_DIR / "pippette" / "pippette.obj"), scale=scale.tolist())
    material = _add_texture_material(spec, "pippette")
    body = spec.worldbody.add_body(name="pippette", pos=pos.tolist(), quat=quat.tolist())
    if freejoint:
        body.add_freejoint()
    body.add_geom(name="pippette_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="pippette", material=material)
    return pos, quat


def add_bare_shadow_hand(spec: mujoco.MjSpec, forearm_pos: np.ndarray, forearm_quat: np.ndarray,
                          prefix: str = "") -> None:
    """Attach the vendored Shadow Hand with no pipette, at an explicit
    forearm pose -- the pre-grasp phase's "empty hand reaching for the
    pipette" (add_shadow_hand_holding_pipette always attaches the pipette
    as a fixed child, so it can't represent "about to grasp but hasn't
    yet").

    prefix is passed straight through to spec.attach, so a second hand can
    coexist in the same spec under e.g. prefix="h2_" (confirmed directly:
    mujoco prefixes every body/joint/site name from the attached subtree,
    so "rh_forearm" becomes "h2_rh_forearm" etc, with no collisions against
    a first, unprefixed, hand) -- the dual-arm scene (one hand per object)
    needs this; every single-hand caller keeps the default empty prefix."""
    spec.option.impratio = 10
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    hand_spec = mujoco.MjSpec.from_file(str(HAND_XML_PATH))
    frame = spec.worldbody.add_frame()
    spec.attach(hand_spec, prefix=prefix, frame=frame)
    forearm = spec.body(f"{prefix}rh_forearm")
    forearm.pos = forearm_pos.tolist()
    forearm.quat = forearm_quat.tolist()


# PIPETTE_POS_PALM's rotation, hoisted out of add_shadow_hand_holding_pipette
# (below) as a reusable constant: rh_palm's world rotation in the final
# "holding the pipette, nozzle down" pose. See that function for the
# reasoning behind the specific axis mapping.
HELD_PALM_WORLD_ROTATION = np.array([
    [0.0, -1.0, 0.0],
    [0.0, 0.0, -1.0],
    [1.0, 0.0, 0.0],
])
# The pipette's own world rotation once held (nozzle down) -- composes the
# palm's world rotation with the fixed palm<->pipette relative rotation.
PIPETTE_HELD_ROTATION = HELD_PALM_WORLD_ROTATION @ R_PALM_PIPETTE


def forearm_pose_for_pipette_pose(pipette_world_mat: np.ndarray, pipette_world_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The general pickup/placement primitive ("a skill so any position
    works"): given ANY desired world pose for the pipette -- its rotation
    and the world position of its own body origin -- solve rh_forearm's
    pos/(rotation matrix) so the hand holds it exactly there, using the
    fixed palm<->pipette offset (R_PALM_PIPETTE, PIPETTE_GRASP_ANCHOR_Z)
    every attached pipette uses. Generalizes what
    add_shadow_hand_holding_pipette hardcodes for one fixed orientation
    (HELD_PALM_WORLD_ROTATION) and one grasp_site_world into a function
    usable for the resting pose, the held pose, or anything in between --
    e.g. sim/pipette_pickup_skill.py's whole pickup-and-deliver trajectory.
    """
    world_palm_mat = pipette_world_mat @ R_PALM_PIPETTE.T
    anchor_local = np.array([0.0, 0.0, PIPETTE_GRASP_ANCHOR_Z])
    anchor_world_pos = pipette_world_pos + pipette_world_mat @ anchor_local

    _, t_forearm_site_rest = _rest_pose_transforms()
    r_forearm_palm_rest = t_forearm_site_rest[:3, :3]
    forearm_rotation = world_palm_mat @ r_forearm_palm_rest.T
    forearm_pos = anchor_world_pos - forearm_rotation @ t_forearm_site_rest[:3, 3]
    return forearm_pos, forearm_rotation


# Finger curl amount for holding the pipette: a visible wrap, not a closed
# fist (unlike skills.hold_knife's contact-driven sweep, these joints are
# set directly below rather than closed via simulated contact -- see
# add_shadow_hand_holding_pipette's docstring for why).
_WRAP_CURL = 0.92
_PINCH_CURL = 0.8


def _finger_joints(prefix: str = "") -> dict[str, tuple[str, str, str, str]]:
    """Per-finger (J4, J3, J2, J1) joint-name tuples, prefixed for whichever
    hand instance (see add_bare_shadow_hand's prefix docstring) this is
    being applied to."""
    return {
        "ff": (f"{prefix}rh_FFJ4", f"{prefix}rh_FFJ3", f"{prefix}rh_FFJ2", f"{prefix}rh_FFJ1"),
        "mf": (f"{prefix}rh_MFJ4", f"{prefix}rh_MFJ3", f"{prefix}rh_MFJ2", f"{prefix}rh_MFJ1"),
        "rf": (f"{prefix}rh_RFJ4", f"{prefix}rh_RFJ3", f"{prefix}rh_RFJ2", f"{prefix}rh_RFJ1"),
        "lf": (f"{prefix}rh_LFJ4", f"{prefix}rh_LFJ3", f"{prefix}rh_LFJ2", f"{prefix}rh_LFJ1"),
    }


def attach_hand_with_pipette(spec: mujoco.MjSpec, forearm_pos: np.ndarray, forearm_quat: np.ndarray,
                              prefix: str = "") -> None:
    """Attach the vendored Shadow Hand with the pipette rigidly fixed under
    rh_palm (see add_shadow_hand_holding_pipette's docstring for why it's a
    fixed child, not physics-grasped), at an EXPLICIT forearm pose -- the
    shared implementation behind add_shadow_hand_holding_pipette (which
    only ever solves for one fixed held-orientation) and
    forearm_pose_for_pipette_pose callers (which solve for any orientation,
    e.g. the pickup skill's resting/transitional poses).

    prefix: see add_bare_shadow_hand -- lets this hand coexist with a second
    (e.g. test-tube-holding) hand in the same spec."""
    spec.option.impratio = 10
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC

    hand_spec = mujoco.MjSpec.from_file(str(HAND_XML_PATH))
    frame = spec.worldbody.add_frame()
    spec.attach(hand_spec, prefix=prefix, frame=frame)

    forearm = spec.body(f"{prefix}rh_forearm")
    forearm.pos = forearm_pos.tolist()
    forearm.quat = forearm_quat.tolist()

    scale = object_scale("pippette")
    spec.add_mesh(name="pippette", file=str(OBJECTS_DIR / "pippette" / "pippette.obj"), scale=scale.tolist())
    material = _add_texture_material(spec, "pippette")
    pipette_pos_palm = GRASP_SITE_PALM_LOCAL - PIPETTE_GRASP_ANCHOR_Z * R_PALM_PIPETTE[:, 2]
    pipette_quat_palm = _mat_to_quat(R_PALM_PIPETTE)

    palm = spec.body(f"{prefix}rh_palm")
    pipette_body = palm.add_body(name="pippette", pos=pipette_pos_palm.tolist(), quat=pipette_quat_palm.tolist())
    pipette_body.add_geom(name="pippette_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="pippette", material=material)


# Maps the test tube's own local Y (its long axis -- see TEST_TUBE_ROTATION's
# docstring) onto palm-local -X, same "long axis along the knuckle-spread
# axis" cylindrical-wrap logic as R_PALM_PIPETTE (which did the same for the
# pipette's local Z, its own long axis) -- just built from a different pair
# of object-local axes since the test tube's long axis is Y, not Z. Local Z
# maps to palm -Y (the tube is axisymmetric about its long axis so either
# sign grips fine) specifically so the solved forearm trails toward world -Y
# (south, confirmed via forearm_pose_for_tube_pose) -- checked against the
# dual-arm scene this exists for (sim/record_dual_arm_pickup.py): the
# pipette hand's forearm trails south of the rack only during its own
# PRE_GRASP phase (while its palm is still ~26cm away at REST_XY, plenty of
# clearance), but swings to trailing NORTH (+Y, confirmed numerically: ~0.38)
# for the rest of its trajectory once it's carrying the pipette toward the
# rack -- which is also when the test-tube hand's own forearm is at its
# closest, palm-wise, to the rack. A +Y (north) choice here was tried first
# and rendered with the two forearms almost exactly overlapping during that
# carry phase (confirmed directly); -Y keeps them on opposite sides
# throughout. Local X is then derived via _rotation_from_axes's cross
# product to keep this a valid (det=+1) rotation rather than a reflection.
R_PALM_TUBE = _rotation_from_axes(
    local_z_world=np.array([0.0, -1.0, 0.0]),
    local_y_world=np.array([-1.0, 0.0, 0.0]),
)

# How far along the test tube's own local Y, from its body origin, the grasp
# anchor sits. The tube protrudes ~9mm above the rack's top surface once
# seated (object_footprint/TUBE_RACK_CAVITY_DEPTH_RAW math: ~13mm cavity
# depth vs. TEST_TUBE_HEIGHT_M=22mm total height, body origin close to the
# tube's vertical center -- see test_tube_in_rack_world_pose), so the grasp
# has to land inside that exposed sliver, clear of both the rack's top
# surface (fingers would hit the rack trying to wrap any lower) and the
# tube's very tip (less than half the tube's own half-height). 0.007 sits
# comfortably inside that ~2-11mm-above-origin window.
TUBE_GRASP_ANCHOR_Y = 0.007

# Separate (tighter) curl than the pipette's -- the tube's grip surface
# (7.4mm diameter) is roughly half the pipette barrel's, so closing to the
# same _WRAP_CURL/_PINCH_CURL leaves visible gaps between fingertip and
# tube; not derived from any measured geometry, just a visibly-closer wrap
# chosen for this much smaller object.
TUBE_WRAP_CURL = 0.97
TUBE_PINCH_CURL = 0.9

# A thin test tube is held with a pinch, not the pipette's full 4-finger
# wrap -- just thumb + index (see set_grip_curl's digits param): the rest of
# the hand stays out of the way instead of also curling in around an object
# that doesn't need (or have room for) a full-hand grip.
TUBE_PINCH_DIGITS = ("ff",)


def test_tube_in_rack_world_pose(rack_pos_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(pos, quat) for the test tube seated in its rack cavity, as a real
    body-origin pose to approach and grip -- same placement
    tube_rack_cavity_world_pose/add_object already produce for the static
    scene, exposed here directly rather than only as an add_object side
    effect, the same way pipette_rest_world_pose exposes the pipette's
    resting pose for its own pickup skill."""
    tube_xy, tube_floor_z = tube_rack_cavity_world_pose(rack_pos_xy)
    _, bottom_z = object_footprint("test_tube")
    pos = np.array([tube_xy[0], tube_xy[1], tube_floor_z - bottom_z])
    return pos, _mat_to_quat(TEST_TUBE_ROTATION)


def forearm_pose_for_tube_pose(tube_world_mat: np.ndarray, tube_world_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The test-tube analog of forearm_pose_for_pipette_pose: given any
    desired world pose for the test tube's body origin, solve rh_forearm's
    pos/rotation so the hand holds it exactly there via the fixed
    palm<->tube offset (R_PALM_TUBE, TUBE_GRASP_ANCHOR_Y). Since "hold it
    upright" means the tube's world rotation never changes from
    TEST_TUBE_ROTATION (unlike the pipette, which reorients from lying on
    its side to nozzle-down), callers of this generally pass a constant mat
    and only vary tube_world_pos."""
    world_palm_mat = tube_world_mat @ R_PALM_TUBE.T
    anchor_local = np.array([0.0, TUBE_GRASP_ANCHOR_Y, 0.0])
    anchor_world_pos = tube_world_pos + tube_world_mat @ anchor_local

    _, t_forearm_site_rest = _rest_pose_transforms()
    r_forearm_palm_rest = t_forearm_site_rest[:3, :3]
    forearm_rotation = world_palm_mat @ r_forearm_palm_rest.T
    forearm_pos = anchor_world_pos - forearm_rotation @ t_forearm_site_rest[:3, 3]
    return forearm_pos, forearm_rotation


def attach_hand_with_tube(spec: mujoco.MjSpec, forearm_pos: np.ndarray, forearm_quat: np.ndarray,
                           prefix: str = "") -> None:
    """Attach the vendored Shadow Hand with the test tube rigidly fixed
    under rh_palm, at an EXPLICIT forearm pose -- the test-tube analog of
    attach_hand_with_pipette (same fixed-child, no-contact-physics
    reasoning: see add_shadow_hand_holding_pipette's docstring)."""
    spec.option.impratio = 10
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC

    hand_spec = mujoco.MjSpec.from_file(str(HAND_XML_PATH))
    frame = spec.worldbody.add_frame()
    spec.attach(hand_spec, prefix=prefix, frame=frame)

    forearm = spec.body(f"{prefix}rh_forearm")
    forearm.pos = forearm_pos.tolist()
    forearm.quat = forearm_quat.tolist()

    scale = object_scale("test_tube")
    spec.add_mesh(name="test_tube", file=str(OBJECTS_DIR / "test_tube" / "test_tube.obj"), scale=scale.tolist())
    material = _add_texture_material(spec, "test_tube")
    tube_pos_palm = GRASP_SITE_PALM_LOCAL - TUBE_GRASP_ANCHOR_Y * R_PALM_TUBE[:, 1]
    tube_quat_palm = _mat_to_quat(R_PALM_TUBE)

    palm = spec.body(f"{prefix}rh_palm")
    tube_body = palm.add_body(name="test_tube", pos=tube_pos_palm.tolist(), quat=tube_quat_palm.tolist())
    tube_body.add_geom(name="test_tube_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="test_tube", material=material)


def add_shadow_hand_holding_pipette(spec: mujoco.MjSpec, grasp_site_world: np.ndarray) -> None:
    """Attach the vendored Shadow Hand (assets/shadow_hand -- see
    scene_builder.py, the knife-chopping scene this was lifted from) holding
    the pipette by its barrel, nozzle pointed straight down.

    Unlike scene_builder.place_hand_for_knife_grasp + skills.hold_knife
    (forearm placed near a free-standing knife, then fingers closed via a
    contact-driven physics sweep), this attaches the pipette as a fixed
    child of rh_palm with no joint at all, and sets every finger joint's
    qpos directly to a pre-chosen curled pose -- no stepping, no contact
    detection. Two things ruled out the contact-driven approach: (1) a
    free-floating pipette (freejoint) placed at the intended grasp point
    just fell under gravity during hold_knife()'s open-hand settle period,
    since nothing supports it before the fingers close (the knife, by
    contrast, rests on the board the whole time); and (2) standing the
    pipette upright on the table to give it support instead made it
    immediately topple -- a tall freejoint body balanced on a single-point
    tip is not a stable starting condition. Confirmed directly via two
    rendered attempts before switching to this fixed-child approach, which
    sidesteps both problems since nothing is ever unsupported.

    grasp_site_world positions the grip point (not the forearm/wrist) --
    the forearm pose is solved backwards from it via the same
    rest-pose-transform FK scene_builder.place_hand_for_knife_grasp uses.
    Always uses the fixed HELD_PALM_WORLD_ROTATION (nozzle straight down);
    for any other orientation (e.g. the pickup skill's resting/
    transitional poses), solve forearm_pos/quat yourself (see
    forearm_pose_for_pipette_pose) and call attach_hand_with_pipette.
    """
    rot_palm_world = HELD_PALM_WORLD_ROTATION
    _, t_forearm_site_rest = _rest_pose_transforms()
    r_forearm_palm_rest = t_forearm_site_rest[:3, :3]
    forearm_rotation = rot_palm_world @ r_forearm_palm_rest.T
    forearm_pos = grasp_site_world - forearm_rotation @ t_forearm_site_rest[:3, 3]
    attach_hand_with_pipette(spec, forearm_pos, _mat_to_quat(forearm_rotation))


_ALL_DIGITS = ("ff", "mf", "rf", "lf")


def set_grip_curl(data: mujoco.MjData, model: mujoco.MjModel, wrap_frac: float, pinch_frac: float,
                   prefix: str = "", wrap_curl: float = _WRAP_CURL, pinch_curl: float = _PINCH_CURL,
                   digits: tuple[str, ...] = _ALL_DIGITS) -> None:
    """Set one hand instance's finger joints (direct qpos, no stepping -- see
    add_shadow_hand_holding_pipette's docstring) to a wrap/pinch curl scaled
    by wrap_frac/pinch_frac in [0, 1] (0 = open hand, 1 = wrap_curl/
    pinch_curl -- the fully-decided grip), so closing the hand can be
    animated. Hoisted out of record_pipette_pickup.py's old
    set_grasp_pose_scaled (identical math) and generalized with a
    wrap_curl/pinch_curl override and a prefix (see add_bare_shadow_hand) so
    the same function drives any hand instance's grip, pipette or test-tube
    alike -- at wrap_frac=pinch_frac=1.0 with the default curls and digits
    this reproduces the old set_pipette_grasp_pose exactly.

    digits restricts which of the 4 non-thumb fingers (see _finger_joints'
    keys) actually curl to wrap_frac -- every other finger is held at the
    open pose instead, regardless of wrap_frac. The thumb is never included
    in digits (it always follows pinch_frac): this is what turns the default
    4-finger-wrap grip into a true two-digit pinch for
    digits=("ff",) -- thumb + index only, the rest held out of the way --
    which is how the test-tube hand grips (a small cylinder doesn't want/
    need a full-hand wrap the way the pipette's barrel does). Call once per
    hand, then mj_forward."""
    open_wrap, open_pinch = 0.08, 0.08
    wrap = wrap_frac * wrap_curl + (1 - wrap_frac) * open_wrap
    pinch = pinch_frac * pinch_curl + (1 - pinch_frac) * open_pinch
    for name, (j4, j3, j2, j1) in _finger_joints(prefix).items():
        curl = wrap if name in digits else open_wrap
        data.qpos[model.joint(j4).qposadr[0]] = 0.0
        data.qpos[model.joint(j3).qposadr[0]] = curl * 1.5708
        data.qpos[model.joint(j2).qposadr[0]] = curl * 1.5708
        data.qpos[model.joint(j1).qposadr[0]] = curl * 1.5708
    data.qpos[model.joint(f"{prefix}rh_LFJ5").qposadr[0]] = 0.0
    data.qpos[model.joint(f"{prefix}rh_THJ5").qposadr[0]] = pinch_frac * 1.0
    data.qpos[model.joint(f"{prefix}rh_THJ4").qposadr[0]] = pinch_frac * 0.6
    data.qpos[model.joint(f"{prefix}rh_THJ3").qposadr[0]] = 0.0
    data.qpos[model.joint(f"{prefix}rh_THJ2").qposadr[0]] = pinch * 0.698132
    data.qpos[model.joint(f"{prefix}rh_THJ1").qposadr[0]] = pinch * 1.5708


def set_pipette_grasp_pose(data: mujoco.MjData, model: mujoco.MjModel, prefix: str = "") -> None:
    """The final decided pipette grip (no animation) -- a thin wrapper over
    set_grip_curl at full wrap/pinch fraction."""
    set_grip_curl(data, model, 1.0, 1.0, prefix=prefix)


def build_scene() -> tuple[mujoco.MjModel, mujoco.MjData, mujoco.MjSpec]:
    """Lab table + the 4 bench objects laid out to roughly match the
    reference photo (tube rack with a test tube near its left end, a
    reagent bottle and the tip box toward the back/right -- all static, no
    freejoint, except the test tube) plus the Shadow Hand holding the
    pipette above the bench, nozzle down.
    """
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.002
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960

    spec.worldbody.add_light(name="overhead", pos=[0.0, 0.0, 2.0], dir=[0.0, 0.0, -1.0], diffuse=[0.8, 0.8, 0.8])
    add_table(spec)

    z = TABLE_HEIGHT
    rack_pos_xy = np.array([-0.12, 0.08])
    add_object(spec, "purple_tube_rack", rack_pos_xy, z)

    # Nested inside one of the rack's own cavities (see
    # tube_rack_cavity_world_pose / TARGET_SIZE_M["test_tube"]'s comment --
    # sized small enough to actually fit, unlike the original placement
    # alongside the rack).
    tube_xy, tube_floor_z = tube_rack_cavity_world_pose(rack_pos_xy)
    add_object(spec, "test_tube", tube_xy, tube_floor_z, freejoint=True)

    add_object(spec, "reagent_bottle", np.array([0.22, 0.12]), z)
    # Same bottle, lid off -- placed alongside the capped one (spacing
    # exceeds both bottles' ~0.031m footprint half-extent, so they don't
    # overlap) at matching real-world size (see TARGET_SIZE_M's comment).
    add_object(spec, "reagent_bottle_open", np.array([0.22, 0.20]), z)
    add_object(spec, "yellow_tipbox", np.array([0.12, -0.08]), z)

    # Shadow Hand holding the pipette by its barrel, nozzle pointed straight
    # down, with its tip brought in close to one of the (now 2x-scaled)
    # rack's cavities -- back-solved via FK (build a probe scene, read the
    # pipette body's actual world xpos/xmat, and compute the world delta from
    # its current nozzle tip to the target cavity point; that delta is added
    # to grasp_site_world directly since the whole hand+pipette assembly
    # translates rigidly with it, same rotation throughout) to land 2cm above
    # a cavity near the rack's +X end, +Y row, then nudged down an
    # additional 2.8cm (world Z) so the nozzle penetrates ~8mm below the
    # rack's top surface, into the cavity, rather than just hovering above
    # it. NOTE: the mesh's local -Z
    # extreme (add_shadow_hand_holding_pipette's docstring, and the pipette
    # tip math in scene_builder-style code) is NOT the nozzle in the actual
    # compiled geometry -- confirmed directly via FK against the original
    # (unmoved) hand placement: local -Z maps to the world point *farther*
    # from the table (the plunger/button end), while local +Z (mesh's "mx"
    # bound) maps to the point closer to the table -- i.e. the nozzle is at
    # local +Z here, the opposite of what that docstring assumes.
    # Re-solved after moving PIPETTE_GRASP_ANCHOR_Z up the barrel (0.02 ->
    # -0.05): grasp_site_world shifts +7cm in world Z (the hand now reaches
    # down the pipette's shaft from higher up) so the nozzle tip still lands
    # at the same penetrating-the-cavity point as before the grip change.
    grasp_site_world = np.array([-0.0745, 0.09673109, 0.94408928])
    add_shadow_hand_holding_pipette(spec, grasp_site_world)

    model = spec.compile()
    data = mujoco.MjData(model)
    set_pipette_grasp_pose(data, model)
    mujoco.mj_forward(model, data)
    return model, data, spec


def print_scene_summary(model: mujoco.MjModel) -> None:
    print("=== Bodies ===")
    for i in range(model.nbody):
        print(f"  [{i}] {model.body(i).name}")


if __name__ == "__main__":
    model, data, spec = build_scene()
    print_scene_summary(model)
