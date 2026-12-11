"""The saved upload-bench layout: which uploaded objects sit on the table.

The layout is one JSON file, `uploads/bench.json`, shared by every robot.
Each entry is an *instance*: a copy of a saved object with its own id,
placement (what the user last set) and settled pose (None until a Drop
settles it). The same object may appear any number of times.
"""
from __future__ import annotations

import json
import math
import re
import threading
import uuid

import mujoco

from llm_policy_maker import uploads
from llm_policy_maker.uploads import (PLACEMENT_XY, Placement, add_object_instance,
                                      default_placement, read_object)

_LOCK = threading.Lock()
_IID = re.compile(r"[0-9a-f]{8}\Z")
# Table top half-extents (sim/chem_scene_builder.TABLE_TOP_SIZE), in mm.
_TABLE_HALF_MM = (550.0, 400.0)
_GAP_MM = 15.0


def _path():
    return uploads.UPLOADS_DIR / "bench.json"


def _snapshot_path():
    return uploads.UPLOADS_DIR / "bench_snapshot.json"


def has_snapshot() -> bool:
    return _snapshot_path().is_file()


def restore_snapshot() -> list[dict]:
    """Restore the oldest pre-chat layout and consume its snapshot."""
    with _LOCK:
        snapshot = _snapshot_path()
        content = snapshot.read_bytes()  # FileNotFoundError if there is no snapshot
        instances = json.loads(content)["instances"]
        path = _path()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_bytes(content)
        temporary.replace(path)
        snapshot.unlink()
        return instances


def body_name(iid: str) -> str:
    return f"bench_{iid}"


def read_bench() -> list[dict]:
    path = _path()
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8"))["instances"]


def _write(instances: list[dict]) -> None:
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({"instances": instances}, indent=2), encoding="utf-8")
    temporary.replace(path)


def revision() -> str:
    path = _path()
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def placeable_instances() -> list[dict]:
    """Instances whose object still exists and can be placed."""
    out = []
    for inst in read_bench():
        try:
            if read_object(inst["object_id"])["placeable"]:
                out.append(inst)
        except (ValueError, FileNotFoundError):
            continue
    return out


def _check_iid(iid: str) -> None:
    if not _IID.fullmatch(iid):
        raise ValueError("invalid instance id")


def _free_xy(size_mm: float, others: list[dict]) -> tuple[float, float]:
    """Nearest point to the default spot whose footprint (a circle of the
    object's longest dimension) clears every other instance's footprint."""
    x0, y0 = PLACEMENT_XY[0] * 1000, PLACEMENT_XY[1] * 1000
    r = size_mm / 2
    hx, hy = _TABLE_HALF_MM[0] - r, _TABLE_HALF_MM[1] - r
    candidates = [(x0 + dx, y0 + dy)
                  for dx in range(-1100, 1101, 20) for dy in range(-800, 801, 20)
                  if abs(x0 + dx) <= hx and abs(y0 + dy) <= hy]
    candidates.sort(key=lambda p: math.hypot(p[0] - x0, p[1] - y0))
    for x, y in candidates:
        if all(math.hypot(x - o["placement"]["x_mm"], y - o["placement"]["y_mm"])
               >= r + o["placement"]["size_mm"] / 2 + _GAP_MM for o in others):
            return x, y
    return x0, y0  # table full: stack at the default spot; Drop will sort it out


def add_instance(object_id: str) -> dict:
    meta = read_object(object_id)
    if not meta["placeable"]:
        raise ValueError("object load or decomposition failed; it cannot be placed")
    with _LOCK:
        instances = read_bench()
        placement = default_placement(meta)
        placement["size_mm"] = min(max(placement["size_mm"], 5.0), 400.0)
        placement["x_mm"], placement["y_mm"] = _free_xy(placement["size_mm"], instances)
        inst = {"iid": uuid.uuid4().hex[:8], "object_id": object_id,
                "placement": Placement.model_validate(placement).model_dump(), "settled": None}
        instances.append(inst)
        _write(instances)
    return inst


def remove_instance(iid: str) -> None:
    _check_iid(iid)
    with _LOCK:
        instances = read_bench()
        kept = [i for i in instances if i["iid"] != iid]
        if len(kept) == len(instances):
            raise FileNotFoundError(f"unknown instance '{iid}'")
        _write(kept)


def remove_object_instances(object_id: str) -> list[dict]:
    """Remove every table copy of one library object and return the layout."""
    with _LOCK:
        instances = read_bench()
        kept = [inst for inst in instances if inst["object_id"] != object_id]
        if len(kept) != len(instances):
            _write(kept)
        return kept


def get_instance(iid: str) -> dict:
    _check_iid(iid)
    for inst in read_bench():
        if inst["iid"] == iid:
            return inst
    raise FileNotFoundError(f"unknown instance '{iid}'")


def reset_instance(iid: str) -> dict:
    """Upright at its current XY, upload size and auto mass; unsettled."""
    _check_iid(iid)
    with _LOCK:
        instances = read_bench()
        for inst in instances:
            if inst["iid"] == iid:
                meta = read_object(inst["object_id"])
                placement = default_placement(meta)
                placement["size_mm"] = min(max(placement["size_mm"], 5.0), 400.0)
                placement["x_mm"] = inst["placement"]["x_mm"]
                placement["y_mm"] = inst["placement"]["y_mm"]
                inst["placement"] = Placement.model_validate(placement).model_dump()
                inst["settled"] = None
                _write(instances)
                return inst
    raise FileNotFoundError(f"unknown instance '{iid}'")


def save_settle(target_iid: str, placement: Placement, poses: dict[str, dict]) -> None:
    """After a settled Drop: the target keeps the placement it was dropped
    with; every instance that took part gets its settled pose."""
    with _LOCK:
        instances = read_bench()
        for inst in instances:
            if inst["iid"] == target_iid:
                inst["placement"] = placement.model_dump()
            if inst["iid"] in poses:
                inst["settled"] = poses[inst["iid"]]
        _write(instances)


def save_chained_settle(base: list[dict], target_iid: str, placement: Placement,
                        poses: dict[str, dict]) -> None:
    """Save a Drop from a run's final table, retaining the original layout once."""
    with _LOCK:
        snapshot = _snapshot_path()
        if not snapshot.is_file():
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_bytes(_path().read_bytes())
        by_iid = {inst["iid"]: inst for inst in base}
        instances = read_bench()
        for inst in instances:
            source = by_iid.get(inst["iid"])
            if source is None:
                continue
            inst["settled"] = poses[inst["iid"]]
            if inst["iid"] == target_iid:
                inst["placement"] = placement.model_dump()
        _write(instances)


def add_bench_to_spec(spec: mujoco.MjSpec, instances: list[dict],
                      override: tuple[str, Placement] | None = None) -> None:
    """Add every instance. `override` = (iid, placement) puts that instance
    at the placement's drop pose instead of its saved pose."""
    for inst in instances:
        if override is not None and inst["iid"] == override[0]:
            add_object_instance(spec, inst["object_id"], body_name(inst["iid"]), override[1], None)
        else:
            add_object_instance(spec, inst["object_id"], body_name(inst["iid"]),
                                Placement.model_validate(inst["placement"]), inst["settled"])


def display_names(instances: list[dict]) -> dict[str, str]:
    """iid -> name shown to the user and the agent. An object on the table
    once keeps its library name; copies become "cup #1", "cup #2" in
    layout order."""
    counts: dict[str, int] = {}
    for inst in instances:
        counts[inst["object_id"]] = counts.get(inst["object_id"], 0) + 1
    seen: dict[str, int] = {}
    names = {}
    for inst in instances:
        name = read_object(inst["object_id"])["name"]
        if counts[inst["object_id"]] > 1:
            seen[inst["object_id"]] = seen.get(inst["object_id"], 0) + 1
            name = f"{name} #{seen[inst['object_id']]}"
        names[inst["iid"]] = name
    return names
