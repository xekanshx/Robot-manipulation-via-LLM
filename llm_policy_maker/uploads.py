"""Disk-backed uploaded GLB objects for the clean upload bench."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import threading
import math
from pathlib import Path
import re
import shutil
import os
import stat
from typing import Callable

import mujoco
import numpy as np
from pydantic import BaseModel, Field

from llm_policy_maker.collision_proxy import (
    _safe_name, add_generated_body, load_and_validate,
    load_cached_decomposition, run_pipeline,
)

UPLOADS_DIR = Path(__file__).resolve().parents[1] / "uploads"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
TABLE_TOP_Z = 0.75
TABLE_CLEARANCE_M = 0.0005
PLACEMENT_XY = (-0.17, 0.12)
_ID = re.compile(r"[0-9a-f]{64}\Z")
CATEGORIES = ("load", "decomposition", "geometry", "cavity", "physics", "interaction")


class Placement(BaseModel):
    roll_deg: float = Field(0, ge=-180, le=180)
    pitch_deg: float = Field(0, ge=-180, le=180)
    yaw_deg: float = Field(0, ge=-180, le=180)
    x_mm: float = Field(PLACEMENT_XY[0] * 1000, ge=-550, le=550)
    y_mm: float = Field(PLACEMENT_XY[1] * 1000, ge=-400, le=400)
    size_mm: float = Field(..., ge=5, le=400)
    mass_g: float | None = Field(None, gt=0, le=100000)


def default_placement(meta: dict) -> dict:
    # Legacy uploads may be outside the editing bounds; reading or loading
    # one must still preserve its original size and pose.
    return {"roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 0.0,
            "x_mm": PLACEMENT_XY[0] * 1000, "y_mm": PLACEMENT_XY[1] * 1000,
            "size_mm": meta["longest_mm"], "mass_g": None}


def read_placement(object_id: str) -> dict:
    meta = read_object(object_id)
    path = object_dir(object_id) / "placement.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"placement": default_placement(meta), "settled": None,
            "status": "default", "settle_report": None}


def save_placement(object_id: str, placement: Placement, settled: dict, report: dict) -> None:
    path = object_dir(object_id) / "placement.json"
    payload = {"placement": placement.model_dump(), "settled": settled,
               "status": "settled", "settle_report": report}
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def placement_quat(placement: Placement) -> np.ndarray:
    """Intrinsic XYZ (roll, pitch, yaw) as a MuJoCo wxyz quaternion."""
    r, p, y = np.radians([placement.roll_deg, placement.pitch_deg, placement.yaw_deg]) / 2
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([cr * cp * cy + sr * sp * sy,
                     sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy,
                     cr * cp * sy - sr * sp * cy])


def placement_mass(meta: dict, placement: Placement) -> float:
    scale = placement.size_mm / meta["longest_mm"]
    return (placement.mass_g if placement.mass_g is not None else meta["mass_g"] * scale**3) / 1000


def drop_body_pose(decomp, placement: Placement, scale: float) -> tuple[list[float], list[float]]:
    quat = placement_quat(placement)
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, quat)
    vertices = np.concatenate([piece.vertices for piece in decomp.pieces]) * scale
    rotated = vertices @ rotation.reshape(3, 3).T
    lo, hi = rotated.min(axis=0), rotated.max(axis=0)
    center_xy = (lo[:2] + hi[:2]) / 2
    pos = [placement.x_mm / 1000 - center_xy[0],
           placement.y_mm / 1000 - center_xy[1],
           TABLE_TOP_Z + 0.005 - lo[2]]
    return [float(v) for v in pos], quat.tolist()


def object_dir(object_id: str) -> Path:
    if not _ID.fullmatch(object_id):
        raise ValueError("invalid object id")
    return UPLOADS_DIR / object_id


def read_object(object_id: str) -> dict:
    path = object_dir(object_id) / "meta.json"
    if not path.is_file():
        raise FileNotFoundError(f"unknown object '{object_id}'")
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta.get("qa", {}).get("notes", [])[:] = [
        note for note in meta.get("qa", {}).get("notes", [])
        if note != "GLB materials and textures are lost in the generated OBJ visual round-trip."]
    return meta


def delete_object(object_id: str) -> list[dict]:
    """Remove the library object and all its bench copies."""
    from llm_policy_maker import bench

    read_object(object_id)  # validates _ID and checks existence before changing the bench
    instances = bench.remove_object_instances(object_id)

    def writable_then_retry(func, path, _exc):
        # Windows refuses to delete read-only files.
        os.chmod(path, stat.S_IWRITE)
        func(path)

    shutil.rmtree(object_dir(object_id), onexc=writable_then_retry)
    return instances


def list_objects() -> list[dict]:
    if not UPLOADS_DIR.is_dir():
        return []
    objects = []
    for path in UPLOADS_DIR.iterdir():
        if path.is_dir() and _ID.fullmatch(path.name) and (path / "meta.json").is_file():
            try:
                objects.append(read_object(path.name))
            except (ValueError, OSError, json.JSONDecodeError):
                continue
    return sorted(objects, key=lambda obj: obj["created_at"], reverse=True)


# Placeable objects (the ones the user can pick) have unique names,
# case-insensitive: a taken name gets " 2", " 3", ... Failed uploads keep
# whatever name they were given. The lock covers naming + writing meta.json.
_NAME_LOCK = threading.Lock()


def _numbered(name: str, taken: set[str]) -> str:
    if name.casefold() not in taken:
        return name
    n = 2
    while f"{name} {n}".casefold() in taken:
        n += 1
    return f"{name} {n}"


def _write_meta_unique(meta_path: Path, meta: dict) -> None:
    with _NAME_LOCK:
        if meta["placeable"]:
            taken = {o["name"].casefold() for o in list_objects()
                     if o["placeable"] and o["id"] != meta["id"]}
            meta["name"] = _numbered(meta["name"], taken)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def dedupe_names() -> list[tuple[str, str, str]]:
    """Rename placeable objects that share a name: the oldest keeps it, later
    ones become "name 2", "name 3". Returns (id, old, new) per rename."""
    renamed = []
    with _NAME_LOCK:
        taken: set[str] = set()
        for meta in sorted((o for o in list_objects() if o["placeable"]), key=lambda o: o["created_at"]):
            new = _numbered(meta["name"], taken)
            taken.add(new.casefold())
            if new != meta["name"]:
                renamed.append((meta["id"], meta["name"], new))
                meta["name"] = new
                (object_dir(meta["id"]) / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return renamed


def save_upload(content: bytes, name: str, longest_mm: float, mass_g: float,
                progress: Callable[[str], None] | None = None) -> dict:
    if not content.startswith(b"glTF") or len(content) < 12:
        raise ValueError("file must be a GLB (glTF magic number missing)")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("GLB exceeds the 50 MB limit")
    if not name.strip():
        raise ValueError("name is required")
    if "/" in name or "\\" in name or ".." in name:
        raise ValueError("name must not contain a path")
    if any(not math.isfinite(v) or v <= 0 for v in (longest_mm, mass_g)):
        raise ValueError("longest_mm and mass_g must be finite positive numbers")

    # The object key uses the derived meters-per-unit scale and mass in kg.
    # A mesh that cannot load has no computable scale; retain a failure report
    # under a key based on its declared target dimension instead.
    import struct
    raw = None
    load_error = None
    try:
        raw = load_and_validate(content, 1.0)
    except ValueError as exc:
        load_error = exc
    mass_kg = mass_g / 1000.0
    assumed_scale = (longest_mm / 1000.0 / float(max(raw.mesh.extents))
                     if raw is not None else None)
    if raw is not None and (not math.isfinite(assumed_scale) or assumed_scale <= 0):
        raise ValueError("computed assumed_scale must be finite and positive")
    key_scale = assumed_scale if assumed_scale is not None else longest_mm / 1000.0
    object_id = hashlib.sha256(content + struct.pack("!dd", key_scale, mass_kg)).hexdigest()
    folder = object_dir(object_id)
    meta_path = folder / "meta.json"
    if meta_path.is_file():
        return {**read_object(object_id), "cache_hit": True}
    folder.mkdir(parents=True, exist_ok=True)
    glb = folder / "object.glb"
    glb.write_bytes(content)
    if load_error is not None:
        summary = {category: {"success": False, "detail": str(load_error) if category == "load"
                    else "not run because loading failed", "metrics": {},
                    "status": "fail" if category == "load" else "unknown"}
                   for category in CATEGORIES}
        meta = {"id": object_id, "name": name.strip(),
                "safe_name": _safe_name(name, hashlib.sha256(content).hexdigest()),
                "assumed_scale": None, "mass_kg": mass_g / 1000.0,
                "longest_mm": longest_mm, "mass_g": mass_g, "piece_count": 0,
                "qa": {"status": "fail", "categories": summary,
                       "notes": ["GLB loading failed; the object was not placed."]},
                "placeable": False, "created_at": datetime.now(timezone.utc).isoformat()}
        _write_meta_unique(meta_path, meta)
        return {**meta, "cache_hit": False}
    report = run_pipeline(glb, mass_kg, folder / "generated", assumed_scale=assumed_scale,
                          cache_dir=folder / "cache", name=name, progress=progress)
    summary = {category: asdict(getattr(report, category)) for category in CATEGORIES}
    meta = {
        "id": object_id,
        "name": name.strip(),
        "safe_name": _safe_name(name, hashlib.sha256(content).hexdigest()),
        "assumed_scale": assumed_scale,
        "mass_kg": mass_kg,
        "longest_mm": longest_mm,
        "mass_g": mass_g,
        "piece_count": report.piece_count,
        "qa": {"status": report.status, "categories": summary,
               "notes": ["glTF Y-up rotated to MuJoCo Z-up before scale; bbox bottom placed 0.5 mm above the table."]},
        "placeable": report.load.status == "pass" and report.decomposition.status == "pass",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_meta_unique(meta_path, meta)
    return {**meta, "cache_hit": False}


def add_object_instance(spec: mujoco.MjSpec, object_id: str, body_name: str,
                        placement: Placement | None, settled: dict | None = None) -> mujoco.MjsBody:
    """Add one copy of a saved object as body `body_name`.

    With a placement, meshes are scaled to its size and the body sits at
    `settled` (a saved {pos, quat}) or, if None, at the placement's drop pose.
    Without one, the object keeps its upload size, upright at PLACEMENT_XY.
    """
    meta = read_object(object_id)
    if not meta["placeable"]:
        raise ValueError("object failed loading or decomposition and cannot be placed")
    folder = object_dir(object_id)
    glb = folder / "object.glb"
    loaded = load_and_validate(glb, meta["assumed_scale"])
    decomp = load_cached_decomposition(glb, meta["assumed_scale"], folder / "cache")
    if decomp is None:
        raise ValueError("cached collision pieces are missing")
    mass = placement_mass(meta, placement) if placement else meta["mass_kg"]
    body = add_generated_body(spec, body_name, loaded, decomp, mass, folder / "generated")
    if placement:
        scale = placement.size_mm / meta["longest_mm"]
        for mesh in spec.meshes:
            if mesh.name.startswith(body.name + "_"):
                mesh.scale = [scale] * 3
        pose = ((settled["pos"], settled["quat"]) if settled is not None
                else drop_body_pose(decomp, placement, scale))
        body.pos, body.quat = pose
        return body
    bottom = loaded.mesh.bounds[0]
    center = (loaded.mesh.bounds[0] + loaded.mesh.bounds[1]) / 2
    body.pos = [PLACEMENT_XY[0] - float(center[0]), PLACEMENT_XY[1] - float(center[1]),
                TABLE_TOP_Z + TABLE_CLEARANCE_M - float(bottom[2])]
    return body


def add_saved_object(spec: mujoco.MjSpec, object_id: str,
                     placement_override: Placement | None = None) -> None:
    """Single-object path (agent, skills, legacy /api/load?object=)."""
    folder = object_dir(object_id)
    saved = (read_placement(object_id) if placement_override is None
             and (folder / "placement.json").is_file() else None)
    placement = placement_override or (Placement.model_validate(saved["placement"]) if saved else None)
    settled = saved["settled"] if saved and placement_override is None else None
    add_object_instance(spec, object_id, f"uploaded_{object_id[:12]}", placement, settled)
