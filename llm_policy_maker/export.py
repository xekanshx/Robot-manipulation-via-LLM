"""Scene export for the web viewer: server/scene_export.py's format, plus
texture support (that exporter drops UVs, so textured chem-lab objects would
render plain white).

For every visible mesh geom whose material has an RGB texture, the geom item
gets `"tmesh": <mesh id>` and `"tex": "<texture name>"`, and `tmeshes[<id>]`
carries an indexed mesh with UVs: {v: b64 float32 xyz, uv: b64 float32 uv,
f: b64 uint32 indices}. Texture images are served by the app at
/api/textures/<name> from the files recorded in `texture_files(spec)`.
"""
from __future__ import annotations

import base64
from pathlib import Path

import mujoco
import numpy as np

from server.scene_export import _VISIBLE_MAX_GROUP, export_scene

_RGB = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def _textured_mesh(model: mujoco.MjModel, mesh_id: int) -> dict | None:
    tadr = model.mesh_texcoordadr[mesh_id]
    if tadr < 0:
        return None
    v0, f0, fn = model.mesh_vertadr[mesh_id], model.mesh_faceadr[mesh_id], model.mesh_facenum[mesh_id]
    faces = model.mesh_face[f0 : f0 + fn].reshape(-1)
    tfaces = model.mesh_facetexcoord[f0 : f0 + fn].reshape(-1)
    # One output vertex per unique (position, uv) pair.
    pairs = np.stack([faces, tfaces], axis=1)
    uniq, index = np.unique(pairs, axis=0, return_inverse=True)
    pos = model.mesh_vert[v0 + uniq[:, 0]].astype(np.float32)
    uv = model.mesh_texcoord[tadr + uniq[:, 1]].astype(np.float32)
    return {"v": _b64(pos), "uv": _b64(uv), "f": _b64(index.reshape(-1).astype(np.uint32))}


def export(model: mujoco.MjModel, data: mujoco.MjData) -> dict:
    out = export_scene(model, data)
    tmeshes: dict[str, dict] = {}
    # export_scene emits geoms in model order, skipping hidden groups / unknown types.
    visible = [g for g in range(model.ngeom)
               if model.geom_group[g] <= _VISIBLE_MAX_GROUP and "type" in _geom_type(model, g)]
    for g, item in zip(visible, out["geoms"]):
        mat = int(model.geom_matid[g])
        if item["type"] != "mesh" or mat < 0:
            continue
        tex = int(model.mat_texid[mat, _RGB])
        if tex < 0:
            continue
        mesh_id = item["mesh"]
        key = str(mesh_id)
        if key not in tmeshes:
            tm = _textured_mesh(model, mesh_id)
            if tm is None:
                continue
            tmeshes[key] = tm
        item["tmesh"] = mesh_id
        item["tex"] = model.texture(tex).name
        item["rgba"] = [1.0, 1.0, 1.0, item["rgba"][3]]
    # Textured meshes don't need their untextured copy.
    used_plain = {str(i["mesh"]) for i in out["geoms"] if i["type"] == "mesh" and "tmesh" not in i}
    out["meshes"] = {k: v for k, v in out["meshes"].items() if k in used_plain}
    out["tmeshes"] = tmeshes
    return out


def _geom_type(model: mujoco.MjModel, g: int) -> dict:
    from server.scene_export import _TYPE_NAMES
    return {"type": _TYPE_NAMES[int(model.geom_type[g])]} if int(model.geom_type[g]) in _TYPE_NAMES else {}


def texture_files(spec: mujoco.MjSpec) -> dict[str, Path]:
    """Texture name -> source image file, for textures loaded from files."""
    files = {}
    for t in spec.textures:
        if t.file:
            p = Path(t.file)
            if not p.is_absolute() and spec.modelfiledir:
                p = Path(spec.modelfiledir) / p
            files[t.name] = p
    return files
