"""chem-lab scene: the lab bench from ../motion/hand_policy, laid out exactly
as its latest G1 routine (sim/record_g1_pipette_bottle_then_tube.py), with
every object a movable rigid body.

Object meshes, sizes and orientations come unchanged from
sim/chem_scene_builder.py (shared with hand_policy): `object_scale`,
`object_footprint`, the per-object rotations in `_RAW_BOUNDS`, and the rack
cavity the test tube sits in (`tube_rack_cavity_world_pose`).

What differs from hand_policy, and why (see CLAUDE.md decisions, 2026-11-13):
- Every object has a freejoint (hand_policy welded all but the test tube).
- Collision is separated from visuals. MuJoCo collides a mesh as its convex
  hull, which fills the rack's cavities and the open bottle's mouth, so:
  * purple_tube_rack: generated box proxies (tools/gen_rack_collision.py).
  * reagent_bottle_open: a floor disc + a ring of boxes (body + neck), so the
    mouth is genuinely open.
  * everything else is closed/convex enough that its hull is fine.
  Visual meshes are contype/conaffinity 0 in group 0; proxies are group 3
  (hidden in MuJoCo's viewer and in the web export).
- The G1 layout's nose-down pipette topples as a free body, so it stands in
  a small sleeve (`pipette_stand`) sized from the pipette's own hull.
- Objects get realistic masses instead of MuJoCo's 1000 kg/m^3 default.

Mesh bodies here are NOT rotated (orientation is on the mesh geom), so
collision proxies can be written in plain world-aligned offsets. The body
origin is the same point csb.add_object uses.
"""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

import sim.chem_scene_builder as csb
import sim.g1_pipette_pickup_skill as g1pick

COLLISION_DIR = csb.PROJECT_ROOT / "assets" / "chem_lab" / "collision"

# --- Layout: hand_policy's G1 bottle-then-tube scene, verbatim. -------------
RACK_POS_XY = np.array([-0.45, 0.15])
PIPETTE_REST_XY = np.array([-0.25, -0.26])
BOTTLE_OPEN_XY = np.array([-0.35, -0.15])
BOTTLE_CAPPED_XY = np.array([-0.52, 0.35])
TIPBOX_XY = np.array([-0.50, -0.32])

# Test tube: a standard 10x75 mm culture tube (user decision 2026-11-13),
# replacing hand_policy's 22 x 7.4 mm (csb.TEST_TUBE_HEIGHT_M/RADIUS_M), which
# left only 8.8 mm above the rack, less than one Shadow Hand finger. 9.5 mm
# diameter clears the rack's ~10.4 x 14 mm central cavity. Defined here, not by
# editing chem_scene_builder, so hand_policy's own skills keep their numbers.
TUBE_DIAMETER_M = 0.0095
TUBE_HEIGHT_M = 0.075
# Snug collision sleeve in the tube's cavity (see add_snug_cavity).
SNUG_CLEARANCE = 0.0005
SNUG_WALL = 0.002
SNUG_SEGMENTS = 12

# Approximate real masses (kg).
MASS = {
    "purple_tube_rack": 0.15,
    "test_tube": 0.008,
    "reagent_bottle_open": 0.12,
    "reagent_bottle": 0.15,
    "yellow_tipbox": 0.10,
    "pippette": 0.15,
    "pipette_stand": 0.50,
}

PROXY_GROUP = 3
PROXY_RGBA = [0.9, 0.3, 0.3, 0.4]
FRICTION = [1.0, 0.005, 0.0001]

# Open reagent bottle, measured by raycasting the scaled mesh (heights are
# above the surface it rests on, radii from its center).
BOTTLE_FLOOR_TOP = 0.006
BOTTLE_INNER_R = 0.016
BOTTLE_BODY_R, BOTTLE_BODY_TOP = 0.031, 0.055
BOTTLE_NECK_R, BOTTLE_NECK_TOP = 0.025, 0.090
BOTTLE_RING_SEGMENTS = 16

# Pipette stand: a block with a tapered hole the nose-down pipette's tip sits
# in (tip on the table), like a real pipette holder. Built from 10 mm layers;
# each layer's hole is the pipette hull's measured extent at that layer's top
# height (mm above the tip: +x, -x, +y, -y) plus STAND_CLEARANCE. A straight
# hole let the tip swing and the pipette lean ~17 deg. Thick walls give a
# wide, heavy base: the pipette's center of mass is ~150 mm up.
STAND_LAYERS_MM = [  # (layer top above tip, +x, -x, +y, -y)
    (10, 3.2, 2.6, 2.3, 4.8),
    (20, 5.0, 4.0, 3.7, 8.5),
    (30, 6.5, 5.5, 5.0, 12.3),
    (40, 8.1, 6.9, 6.3, 16.0),
]
STAND_CLEARANCE = 0.001
STAND_WALL = 0.025
STAND_RGBA = [0.25, 0.27, 0.30, 1.0]


def _visual_geom_kwargs(name: str, material: str, quat: np.ndarray, collide: bool) -> dict:
    kw = dict(name=f"{name}_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name,
              material=material, quat=quat.tolist(), mass=MASS[name])
    if collide:
        kw["friction"] = FRICTION
    else:
        kw.update(contype=0, conaffinity=0)
    return kw


def _add_box(body: mujoco.MjsBody, name: str, pos, size, quat=(1, 0, 0, 0), visible: bool = False, rgba=None) -> None:
    body.add_geom(
        name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(pos), size=list(size), quat=list(quat),
        mass=0.0, friction=FRICTION, group=0 if visible else PROXY_GROUP,
        rgba=rgba or (STAND_RGBA if visible else PROXY_RGBA),
    )


def object_scale(name: str) -> np.ndarray:
    """csb.object_scale, except the test tube uses this scene's 10x75 mm size."""
    if name != "test_tube":
        return csb.object_scale(name)
    _, mn, mx = csb._RAW_BOUNDS["test_tube"]
    ext = mx - mn  # raw local extents; the tube's long axis is local Y
    return np.array([TUBE_DIAMETER_M / ext[0], TUBE_HEIGHT_M / ext[1], TUBE_DIAMETER_M / ext[2]])


def object_footprint(name: str) -> tuple[np.ndarray, np.ndarray]:
    """csb.object_footprint with this scene's tube size (same math)."""
    if name != "test_tube":
        return csb.object_footprint(name)
    rot, _, _ = csb._RAW_BOUNDS[name]
    world_scale = np.abs(rot) @ object_scale(name)
    wmn, wmx = csb._world_bounds(name)
    return (wmx - wmn) * world_scale / 2.0, wmn[2] * world_scale[2]


def add_mesh_object(spec: mujoco.MjSpec, name: str, pos: np.ndarray, quat: np.ndarray,
                    mesh_collides: bool) -> mujoco.MjsBody:
    """Free body at `pos` (unrotated) with the textured mesh at orientation `quat`."""
    spec.add_mesh(name=name, file=str(csb.OBJECTS_DIR / name / f"{name}.obj"),
                  scale=object_scale(name).tolist())
    material = csb._add_texture_material(spec, name)
    body = spec.worldbody.add_body(name=name, pos=pos.tolist())
    body.add_freejoint(name=f"{name}_free")
    body.add_geom(**_visual_geom_kwargs(name, material, quat, mesh_collides))
    return body


def _resting_pose(name: str, xy: np.ndarray, z_surface: float) -> tuple[np.ndarray, np.ndarray]:
    """Same placement rule as csb.add_object: bottom face on z_surface."""
    rot, _, _ = csb._RAW_BOUNDS[name]
    quat = csb._mat_to_quat(rot) if rot is not None else np.array([1.0, 0, 0, 0])
    _, bottom_z = object_footprint(name)
    return np.array([xy[0], xy[1], z_surface - bottom_z]), quat


def add_rack(spec: mujoco.MjSpec, xy: np.ndarray) -> mujoco.MjsBody:
    pos, quat = _resting_pose("purple_tube_rack", xy, csb.TABLE_HEIGHT)
    body = add_mesh_object(spec, "purple_tube_rack", pos, quat, mesh_collides=False)
    boxes = json.loads((COLLISION_DIR / "purple_tube_rack_boxes.json").read_text())["boxes"]
    for i, b in enumerate(boxes):
        _add_box(body, f"purple_tube_rack_col{i}", b["pos"], b["size"])
    return body


def add_test_tube(spec: mujoco.MjSpec, pos: np.ndarray, quat: np.ndarray) -> mujoco.MjsBody:
    """Test tube with a cylinder collision proxy at its declared size
    (TUBE_DIAMETER_M x TUBE_HEIGHT_M). The generated mesh is not a round tube:
    stretched to tube proportions it is oval and narrower near the bottom
    (~8.9 x 7.3 mm inside the cavity), so it rattled in any round sleeve and
    gave fingers an uneven surface. Visual mesh unchanged. The body is
    unrotated with the tube axis along world z (TEST_TUBE_ROTATION maps the
    mesh's long axis to +z), so the cylinder is axis-aligned in body frame."""
    body = add_mesh_object(spec, "test_tube", pos, quat, mesh_collides=False)
    _, bottom_z = object_footprint("test_tube")
    body.add_geom(name="test_tube_col", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                  pos=[0, 0, bottom_z + TUBE_HEIGHT_M / 2], size=[TUBE_DIAMETER_M / 2, TUBE_HEIGHT_M / 2, 0],
                  mass=0.0, friction=FRICTION, group=PROXY_GROUP, rgba=PROXY_RGBA)
    return body


def add_snug_cavity(rack_body: mujoco.MjsBody, rack_xy: np.ndarray, cavity_world_xy: np.ndarray,
                    name: str) -> None:
    """Collision sleeve inside one rack cavity, sized to the test tube plus
    SNUG_CLEARANCE (user decision 2026-11-13). The mesh's cavities are ~14 x 10 mm
    and 13 mm deep, so the 9.5 mm tube leaned 15 deg and tipped at the first
    finger touch. The visual cavity is unchanged, so collision is tighter than
    what is drawn. Spans the cavity floor to the rack top."""
    meta = json.loads((COLLISION_DIR / "purple_tube_rack_boxes.json").read_text())
    _, bottom_z = csb.object_footprint("purple_tube_rack")
    z0 = meta["cavity_floor_z_world"] + bottom_z  # rack body frame
    z1 = meta["top_z_world"] + bottom_z
    c = np.asarray(cavity_world_xy) - np.asarray(rack_xy)
    r = TUBE_DIAMETER_M / 2 + SNUG_CLEARANCE  # inradius of the ring
    w, hz, zc = SNUG_WALL, (z1 - z0) / 2, (z0 + z1) / 2
    # A ring, not a square: a square sleeve has ~2.7 mm of play along its
    # diagonals and the tube still leaned 11 deg into a corner.
    n = SNUG_SEGMENTS
    half_len = (r + w) * np.tan(np.pi / n)
    for k in range(n):
        a = 2 * np.pi * k / n
        _add_box(rack_body, f"purple_tube_rack_{name}_{k}",
                 [c[0] + (r + w / 2) * np.cos(a), c[1] + (r + w / 2) * np.sin(a), zc],
                 [w / 2, half_len, hz], quat=[np.cos(a / 2), 0, 0, np.sin(a / 2)])


def add_open_bottle(spec: mujoco.MjSpec, xy: np.ndarray) -> None:
    name = "reagent_bottle_open"
    pos, quat = _resting_pose(name, xy, csb.TABLE_HEIGHT)
    body = add_mesh_object(spec, name, pos, quat, mesh_collides=False)
    _, bottom_z = csb.object_footprint(name)  # body frame z of the resting surface

    body.add_geom(name=f"{name}_col_floor", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                  pos=[0, 0, bottom_z + BOTTLE_FLOOR_TOP / 2], size=[BOTTLE_BODY_R, BOTTLE_FLOOR_TOP / 2, 0],
                  mass=0.0, friction=FRICTION, group=PROXY_GROUP, rgba=PROXY_RGBA)
    rings = [("body", BOTTLE_BODY_R, BOTTLE_FLOOR_TOP, BOTTLE_BODY_TOP),
             ("neck", BOTTLE_NECK_R, BOTTLE_BODY_TOP, BOTTLE_NECK_TOP)]
    n = BOTTLE_RING_SEGMENTS
    for ring, r_out, z0, z1 in rings:
        r_mid = (r_out + BOTTLE_INNER_R) / 2
        half_t = (r_out - BOTTLE_INNER_R) / 2
        half_len = r_out * np.tan(np.pi / n)
        for k in range(n):
            a = 2 * np.pi * k / n
            _add_box(body, f"{name}_col_{ring}{k}",
                     pos=[r_mid * np.cos(a), r_mid * np.sin(a), bottom_z + (z0 + z1) / 2],
                     size=[half_t, half_len, (z1 - z0) / 2],
                     quat=[np.cos(a / 2), 0, 0, np.sin(a / 2)])


def add_pipette_in_stand(spec: mujoco.MjSpec, xy: np.ndarray) -> None:
    """Nose-down pipette exactly where the G1 layout puts it, plus its stand."""
    pos, mat = g1pick.pipette_vertical_rest_pose(xy)
    add_mesh_object(spec, "pippette", pos, csb._mat_to_quat(mat), mesh_collides=True)

    # Stand body origin = the pipette tip on the table; all layers share one outer box.
    tip = _pipette_tip_world(pos, mat)
    stand = spec.worldbody.add_body(name="pipette_stand", pos=[tip[0], tip[1], csb.TABLE_HEIGHT])
    stand.add_freejoint(name="pipette_stand_free")
    c = STAND_CLEARANCE
    _, top_px, top_nx, top_py, top_ny = STAND_LAYERS_MM[-1]
    ox0, ox1 = -(top_nx / 1000 + c + STAND_WALL), top_px / 1000 + c + STAND_WALL
    oy0, oy1 = -(top_ny / 1000 + c + STAND_WALL), top_py / 1000 + c + STAND_WALL
    z0 = 0.0
    for k, (top_mm, px, nx, py, ny) in enumerate(STAND_LAYERS_MM):
        z1 = top_mm / 1000
        ix0, ix1, iy0, iy1 = -(nx / 1000 + c), px / 1000 + c, -(ny / 1000 + c), py / 1000 + c
        # Four boxes filling the gap between this layer's hole and the common outer box.
        rects = {
            "px": (ix1, ox1, oy0, oy1), "nx": (ox0, ix0, oy0, oy1),
            "py": (ix0, ix1, iy1, oy1), "ny": (ix0, ix1, oy0, iy0),
        }
        for side, (x0, x1, y0, y1) in rects.items():
            _add_box(stand, f"pipette_stand_L{k}_{side}",
                     pos=[(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2],
                     size=[(x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2], visible=True)
        z0 = z1
    stand.add_geom(name="pipette_stand_mass", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.001, 0, 0],
                   mass=MASS["pipette_stand"], contype=0, conaffinity=0, group=PROXY_GROUP)


def _pipette_tip_world(pos: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """World point of the pipette's lowest mesh vertex for a body at (pos, mat)."""
    _, mn, mx = csb._RAW_BOUNDS["pippette"]
    scale = csb.object_scale("pippette")
    probe = mujoco.MjSpec()
    probe.add_mesh(name="p", file=str(csb.OBJECTS_DIR / "pippette" / "pippette.obj"), scale=scale.tolist())
    probe.worldbody.add_body(pos=pos.tolist(), quat=csb._mat_to_quat(mat).tolist()).add_geom(
        type=mujoco.mjtGeom.mjGEOM_MESH, meshname="p")
    m = probe.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    v = m.mesh_vert[: m.mesh_vertnum[0]]
    world = d.geom_xpos[0] + v @ d.geom_xmat[0].reshape(3, 3).T
    return world[world[:, 2].argmin()]


def add_chem_lab(spec: mujoco.MjSpec) -> None:
    """Table + every bench object, G1 layout."""
    spec.option.impratio = 10
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    csb.add_table(spec)
    z = csb.TABLE_HEIGHT

    rack = add_rack(spec, RACK_POS_XY)
    tube_xy, tube_floor_z = csb.tube_rack_cavity_world_pose(RACK_POS_XY)
    # Only the occupied cavity is snug for now; add_snug_cavity can fit others when needed.
    add_snug_cavity(rack, RACK_POS_XY, tube_xy, "tube_cavity")
    # Seat the tube on the measured cavity floor (csb's floor estimate is ~3 mm high).
    tube_floor_z = csb.TABLE_HEIGHT + json.loads(
        (COLLISION_DIR / "purple_tube_rack_boxes.json").read_text())["cavity_floor_z_world"]
    pos, quat = _resting_pose("test_tube", tube_xy, tube_floor_z)
    add_test_tube(spec, pos, quat)

    add_open_bottle(spec, BOTTLE_OPEN_XY)
    pos, quat = _resting_pose("reagent_bottle", BOTTLE_CAPPED_XY, z)
    add_mesh_object(spec, "reagent_bottle", pos, quat, mesh_collides=True)
    add_tipbox(spec, TIPBOX_XY)

    add_pipette_in_stand(spec, PIPETTE_REST_XY)


def add_tipbox(spec: mujoco.MjSpec, xy: np.ndarray) -> None:
    """Box proxy from the tip box's own bounds. Its mesh hull rests on the table
    through very few contact points and creeps ~10 mm while settling."""
    pos, quat = _resting_pose("yellow_tipbox", xy, csb.TABLE_HEIGHT)
    body = add_mesh_object(spec, "yellow_tipbox", pos, quat, mesh_collides=False)
    half, bottom_z = csb.object_footprint("yellow_tipbox")
    _add_box(body, "yellow_tipbox_col", [0, 0, bottom_z + half[2]], half)


OBJECT_BODIES = ("purple_tube_rack", "test_tube", "reagent_bottle_open", "reagent_bottle",
                 "yellow_tipbox", "pippette", "pipette_stand")
