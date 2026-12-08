"""Disk-backed uploaded GLB objects for the clean upload bench."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re

import mujoco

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


def object_dir(object_id: str) -> Path:
    if not _ID.fullmatch(object_id):
        raise ValueError("invalid object id")
    return UPLOADS_DIR / object_id


def read_object(object_id: str) -> dict:
    path = object_dir(object_id) / "meta.json"
    if not path.is_file():
        raise FileNotFoundError(f"unknown object '{object_id}'")
    return json.loads(path.read_text(encoding="utf-8"))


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


def save_upload(content: bytes, name: str, longest_mm: float, mass_g: float) -> dict:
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
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return {**meta, "cache_hit": False}
    report = run_pipeline(glb, mass_kg, folder / "generated", assumed_scale=assumed_scale,
                          cache_dir=folder / "cache", name=name)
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
               "notes": ["glTF Y-up rotated to MuJoCo Z-up before scale; bbox bottom placed 0.5 mm above the table.",
                         "GLB materials and textures are lost in the generated OBJ visual round-trip."]},
        "placeable": report.load.status == "pass" and report.decomposition.status == "pass",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {**meta, "cache_hit": False}


def add_saved_object(spec: mujoco.MjSpec, object_id: str) -> None:
    meta = read_object(object_id)
    if not meta["placeable"]:
        raise ValueError("object failed loading or decomposition and cannot be placed")
    folder = object_dir(object_id)
    glb = folder / "object.glb"
    loaded = load_and_validate(glb, meta["assumed_scale"])
    decomp = load_cached_decomposition(glb, meta["assumed_scale"], folder / "cache")
    if decomp is None:
        raise ValueError("cached collision pieces are missing")
    body = add_generated_body(spec, f"uploaded_{object_id[:12]}", loaded, decomp,
                              meta["mass_kg"], folder / "generated")
    bottom = loaded.mesh.bounds[0]
    center = (loaded.mesh.bounds[0] + loaded.mesh.bounds[1]) / 2
    body.pos = [PLACEMENT_XY[0] - float(center[0]), PLACEMENT_XY[1] - float(center[1]),
                TABLE_TOP_Z + TABLE_CLEARANCE_M - float(bottom[2])]
