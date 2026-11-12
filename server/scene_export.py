"""Python port of the Dooms-Inference browser engine's scene export
(wt-annotation-frontend's lib/dooms/engine/sceneExport.ts, which doubles as
the wire format for the *server*-rendered path -- its own header comment
calls it "the same shape as GET /api/scene (scene_export.py)"). Same JSON
shape, same geom-type mapping, same base64 mesh encoding, same (nbody, 7)
xyz+wxyz pose layout -- so the frontend's three.js geometry/pose code
(server/web/js/scene.js) is a near-verbatim port of that project's
SimViewer.tsx, not a new renderer.

Reused here instead of re-derived because our scenes are built by actual
MjSpec surgery + numerical IK (sim/scene_builder.py, sim/g1_scene_builder.py)
that only runs in Python -- there is no in-browser WASM physics step on this
side, unlike the mujoco.js/mujoco.wasm build Dooms Inference vendors for its
*client*-side simulation. We still step physics server-side (sim/skills.py
and friends, unmodified) and ship the resulting geometry + pose trajectory
to the browser in this shape; see server/scenes.py.
"""
from __future__ import annotations

import base64
from typing import Any

import mujoco
import numpy as np

# mjtGeom enum values (mujoco.mjtGeom.mjGEOM_*), matching sceneExport.ts's TYPE_NAMES.
_TYPE_NAMES: dict[int, str] = {
    mujoco.mjtGeom.mjGEOM_PLANE: "plane",
    mujoco.mjtGeom.mjGEOM_SPHERE: "sphere",
    mujoco.mjtGeom.mjGEOM_CAPSULE: "capsule",
    mujoco.mjtGeom.mjGEOM_ELLIPSOID: "ellipsoid",
    mujoco.mjtGeom.mjGEOM_CYLINDER: "cylinder",
    mujoco.mjtGeom.mjGEOM_BOX: "box",
    mujoco.mjtGeom.mjGEOM_MESH: "mesh",
}
_VISIBLE_MAX_GROUP = 2  # groups 0-2 are visible in MuJoCo by default


def _b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def _round(x: np.ndarray, k: int) -> list[float]:
    return [round(float(v), k) for v in x]


def export_mesh(model: mujoco.MjModel, mesh_id: int) -> dict[str, Any]:
    """Vendored mesh -> {v: b64 float32 verts, f: b64 uint16/32 face indices, f32: bool}.

    Mirrors sceneExport.ts's exportMesh: MuJoCo splits vertices per
    normal/uv, so duplicate positions are merged first (by exact float
    match, same as the TS side's string-keyed dedup) to let the browser
    smooth-shade instead of rendering a faceted mesh.
    """
    v0 = model.mesh_vertadr[mesh_id]
    vn = model.mesh_vertnum[mesh_id]
    f0 = model.mesh_faceadr[mesh_id]
    fn = model.mesh_facenum[mesh_id]
    verts = model.mesh_vert[v0 : v0 + vn]  # (vn, 3) float32

    index: dict[tuple[int, int, int], int] = {}
    remap = np.empty(vn, dtype=np.int32)
    uniq: list[np.ndarray] = []
    for i in range(vn):
        key = tuple(np.round(verts[i] * 1e6).astype(np.int64))
        uid = index.get(key)
        if uid is None:
            uid = len(uniq)
            index[key] = uid
            uniq.append(verts[i])
        remap[i] = uid

    faces = model.mesh_face[f0 : f0 + fn].reshape(-1)  # local vertex indices, 3*fn
    faces = remap[faces]
    f32 = len(uniq) >= 65535
    idx_dtype = np.uint32 if f32 else np.uint16
    idx = faces.astype(idx_dtype)
    verts_out = np.asarray(uniq, dtype=np.float32) if uniq else np.zeros((0, 3), dtype=np.float32)
    return {"v": _b64(verts_out), "f": _b64(idx), "f32": f32}


def export_poses(model: mujoco.MjModel, data: mujoco.MjData) -> list[float]:
    """Flat (nbody * 7,) list: x y z qw qx qy qz in world frame, per body."""
    out = np.empty((model.nbody, 7), dtype=np.float32)
    out[:, 0:3] = data.xpos
    out[:, 3:7] = data.xquat
    return out.reshape(-1).tolist()


def export_scene(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, Any]:
    """Renderable snapshot of a compiled model + its current data: same
    shape as sceneExport.ts's exportScene() (nbody, geoms, meshes, poses)."""
    geoms: list[dict[str, Any]] = []
    meshes: dict[str, Any] = {}
    for g in range(model.ngeom):
        if model.geom_group[g] > _VISIBLE_MAX_GROUP:
            continue
        gtype = _TYPE_NAMES.get(int(model.geom_type[g]))
        if gtype is None:
            continue
        mat = int(model.geom_matid[g])
        gr = model.geom_rgba[g]
        color = model.mat_rgba[mat] if mat >= 0 else gr
        if mat >= 0 and gr[3] < 1:
            color = gr
        item: dict[str, Any] = {
            "body": int(model.geom_bodyid[g]),
            "type": gtype,
            "size": _round(model.geom_size[g], 5),
            "pos": _round(model.geom_pos[g], 5),
            "quat": _round(model.geom_quat[g], 6),
            "rgba": _round(color, 3),
        }
        if gtype == "mesh":
            mesh_id = int(model.geom_dataid[g])
            item["mesh"] = mesh_id
            if str(mesh_id) not in meshes:
                meshes[str(mesh_id)] = export_mesh(model, mesh_id)
        geoms.append(item)

    poses_flat = export_poses(model, data)
    poses = [poses_flat[b * 7 : b * 7 + 7] for b in range(model.nbody)]
    return {"nbody": model.nbody, "geoms": geoms, "meshes": meshes, "poses": poses}
