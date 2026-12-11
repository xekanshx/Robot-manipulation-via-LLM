"""Grasp memory: every grasp attempt, so skills learn from their mistakes.

`pick_any` (learned_skills/pick_any.py) generates candidate grasps from the
object's camera points and records each attempt here: the candidate's
shape-independent features and the outcome. Before the next attempt, on this
or any object, candidates are re-ranked by how attempts with similar features
went (k-nearest-neighbour vote, same object weighted above other objects).
Failures therefore push later attempts away from what failed (e.g. grasping a
hammer across its head, or a long object far from its centre of mass), and
successes carry over to similar shapes on objects never seen before.

Features (all roughly 0..1):
  width    local grasp width / gripper opening
  offset   distance from the object's centre / half its length
  angle    angle between the closing direction and the object's long axis / 90°
  overlap  pad contact height / pad height
  height   pad centre height above the table / object height
  taper    how much the walls lean at the grasp height (width change per slice / 1 cm)

Rows carry the robot ("robot"; rows without it are the Panda's, 2026-12-10): a
grasp that works for the Panda's parallel gripper says little about the SO-101's
jaw or a Shadow hand, so `prior` only votes with the same robot's rows.

Writes are skipped when the SDK is replaying earlier drive steps or running a
verification (`sdk.memory_writes` False), so an attempt is stored once.

Replays must make the same choices as the original run, but the original run
wrote new rows. So each call reads a frozen snapshot: `snapshot(fingerprint)`
returns the rows that existed when the call with that fingerprint (a hash of
the sim state at the call) first ran, and `record` tags rows with it.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import threading
import time

PATH = Path(__file__).resolve().parents[1] / "learned_skills" / "grasp_memory.jsonl"
FEATURES = ("width", "offset", "angle", "overlap", "height", "taper")
SAME_OBJECT_WEIGHT = 1.0
OTHER_OBJECT_WEIGHT = 0.35
SIGMA = 0.18           # feature-space kernel width
OUTCOMES = ("success", "missed", "slipped", "dropped", "refused")
PRIOR_STRENGTH = 1.0     # pseudo-attempts at the base rate (shrinks thin evidence toward 0)
_LOCK = threading.Lock()
_CACHE: dict = {"mtime": None, "rows": []}


def object_key(name: str) -> str:
    """Copies of one object share a key: "agent_box #2" -> "agent_box"."""
    return re.sub(r"\s*#\d+\s*$", "", name).strip().lower()


def load() -> list[dict]:
    try:
        mtime = PATH.stat().st_mtime
    except OSError:
        return []
    if _CACHE["mtime"] != mtime:
        rows = []
        for line in PATH.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
        _CACHE.update(mtime=mtime, rows=rows)
    return _CACHE["rows"]


def snapshot(fingerprint: str) -> tuple[list[dict], int]:
    """(rows, n): the memory as it was when the call with this fingerprint first ran.
    A first run sees every row; its replays see the same rows, not the ones it added."""
    rows = load()
    mine = [r for r in rows if r.get("episode") == fingerprint]
    n = mine[-1]["n_before"] if mine else len(rows)
    return rows[:n], n


def record(key: str, features: dict, outcome: str, reason: str = "", *, writes: bool = True,
           extra: dict | None = None) -> None:
    if not writes:
        return
    if outcome not in OUTCOMES:
        raise ValueError(f"outcome must be one of {OUTCOMES}")
    row = {"t": round(time.time(), 1), "object": key, "outcome": outcome, "reason": reason,
           "features": {k: round(float(features.get(k, 0.0)), 4) for k in FEATURES}}
    if extra:
        row.update(extra)
    with _LOCK:
        PATH.parent.mkdir(parents=True, exist_ok=True)
        with PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")


def prior(key: str, features: dict, rows: list[dict] | None = None, robot: str = "franka_panda") -> float:
    """About -1..1: how this robot's attempts with similar features went, relative to its overall
    success rate (0 = no evidence or average). "refused" rows (the collision pre-check said no)
    carry no physics evidence."""
    rows = load() if rows is None else rows
    rows = [r for r in rows if r["outcome"] != "refused" and r.get("robot", "franka_panda") == robot]
    if not rows:
        return 0.0
    base = sum(r["outcome"] == "success" for r in rows) / len(rows)
    good = bad = 0.0
    for r in rows:
        d2 = sum((features.get(k, 0.0) - r["features"].get(k, 0.0)) ** 2 for k in FEATURES)
        w = math.exp(-d2 / (2 * SIGMA ** 2)) * (SAME_OBJECT_WEIGHT if r["object"] == key else OTHER_OBJECT_WEIGHT)
        if r["outcome"] == "success":
            good += w
        else:
            bad += w
    rate = (good + PRIOR_STRENGTH * base) / (good + bad + PRIOR_STRENGTH)
    return (rate - base) / max(base, 1 - base, 0.25)


def summary(max_objects: int = 12) -> str:
    """Short text for the agent prompt: what worked and what failed, per object."""
    stats: dict[str, dict[str, int]] = {}
    reasons: dict[str, dict[str, int]] = {}
    for r in load():
        if r["outcome"] == "refused":
            continue
        s = stats.setdefault(r["object"], {})
        s[r["outcome"]] = s.get(r["outcome"], 0) + 1
        if r["outcome"] != "success" and r.get("reason"):
            rr = reasons.setdefault(r["object"], {})
            rr[r["reason"]] = rr.get(r["reason"], 0) + 1
    lines = []
    for obj, s in sorted(stats.items(), key=lambda kv: -sum(kv[1].values()))[:max_objects]:
        total = sum(s.values())
        common = max(reasons.get(obj, {"": 0}).items(), key=lambda kv: kv[1])[0]
        lines.append(f"- {obj}: {s.get('success', 0)}/{total} grasps held"
                     + (f"; most common failure: {common}" if common else ""))
    return "\n".join(lines)


FEATURE_WORDS = {"width": "grasp width", "offset": "distance from the object's centre",
                 "angle": "angle to the long axis", "overlap": "pad contact height",
                 "height": "grasp height on the object", "taper": "wall lean at the grasp"}


def lessons(min_rows: int = 3) -> str:
    """General lessons: features where failed grasps differ clearly from held ones."""
    rows = [r for r in load() if r["outcome"] != "refused"]
    good = [r["features"] for r in rows if r["outcome"] == "success"]
    bad = [r["features"] for r in rows if r["outcome"] != "success"]
    if len(good) < min_rows or len(bad) < min_rows:
        return ""
    out = []
    for k in FEATURES:
        g = sum(f.get(k, 0.0) for f in good) / len(good)
        b = sum(f.get(k, 0.0) for f in bad) / len(bad)
        if abs(b - g) >= 0.15:
            out.append(f"failed grasps had {'higher' if b > g else 'lower'} {FEATURE_WORDS[k]} "
                       f"({b:.2f} vs {g:.2f} for held grasps)")
    return "; ".join(out)


def prompt_section() -> str:
    """Grasp memory for the agent prompt ("" when empty)."""
    s, l = summary(), lessons()
    if not s:
        return ""
    return ("\n\nGrasp memory (every past grasp attempt; pick_any already uses it to rank grasps):\n" + s
            + (f"\nLessons: {l}." if l else ""))

