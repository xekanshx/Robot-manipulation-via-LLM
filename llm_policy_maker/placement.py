"""One-shot gravity settle for an uploaded object."""
from __future__ import annotations

import math

import mujoco
import numpy as np

from llm_policy_maker.robots import build
from llm_policy_maker.uploads import Placement, TABLE_TOP_Z
from server.scene_export import export_poses

FELL_BELOW_M = 0.03  # table-top thickness (sim/chem_scene_builder TABLE_TOP_SIZE z = 0.015 half)


def _frame(model, data):
    flat = export_poses(model, data)
    return [[round(v, 6) for v in flat[b * 7:b * 7 + 7]] for b in range(model.nbody)]


def settle(object_id: str, robot: str, placement: Placement) -> dict:
    """Single-object settle (legacy per-object placement)."""
    model, data, _ = build(robot, "upload_bench", object_id, placement_override=placement)
    out = _settle(model, data, [f"uploaded_{object_id[:12]}"])
    out["settled"] = out.pop("poses")[f"uploaded_{object_id[:12]}"]
    return out


def settle_bench(robot: str, iid: str, placement: Placement,
                 instances: list[dict] | None = None) -> dict:
    """Drop bench instance `iid` from `placement` with every other instance
    also free under gravity, so objects can knock into and rest on each other.
    Returns poses keyed by instance id."""
    from llm_policy_maker import bench

    if instances is None:
        instances = bench.placeable_instances()
    if not any(inst["iid"] == iid for inst in instances):
        raise FileNotFoundError(f"unknown instance '{iid}'")
    model, data, _ = build(robot, "upload_bench", bench=instances, bench_override=(iid, placement))
    names = {bench.body_name(inst["iid"]): inst["iid"] for inst in instances}
    out = _settle(model, data, list(names))
    from llm_policy_maker.sanity import instance_warnings
    out["warnings"] = instance_warnings(model, data, robot, bench.body_name(iid))
    out["poses"] = {names[n]: pose for n, pose in out["poses"].items()}
    for key in ("fell_off_table", "still_moving"):
        out["settle_report"][key] = [names[n] for n in out["settle_report"].get(key, [])]
    return out


def _settle(model, data, names: list[str]) -> dict:
    """Step until every named free body is quiet, holding the robot at home.
    A run lasts 2-5 s of sim time; it stops early if a body falls off the table."""
    bodies = {name: model.body(name).id for name in names}
    joints = {name: model.joint(f"{name}_free") for name in names}
    qadr = {n: int(j.qposadr[0]) for n, j in joints.items()}
    vadr = {n: int(j.dofadr[0]) for n, j in joints.items()}
    # Keep the robot's home pose fixed, including robots whose actuator gains
    # alone cannot hold their joints during a five-second settle.
    home_qpos = data.qpos.copy()
    held_q = np.ones(model.nq, dtype=bool)
    held_v = np.ones(model.nv, dtype=bool)
    for n in names:
        held_q[qadr[n]:qadr[n] + 7] = False
        held_v[vadr[n]:vadr[n] + 6] = False
    object_geoms = {g for g in range(model.ngeom) if model.geom_bodyid[g] in bodies.values()}
    visual_geoms = {n: model.geom(f"{n}_visual_geom").id for n in names}

    def robot_contacts(penetrating_only=False):
        found = set()
        for contact in data.contact:
            a, b = int(contact.geom1), int(contact.geom2)
            other = b if a in object_geoms else a if b in object_geoms else None
            if other is None or other in object_geoms or (penetrating_only and contact.dist >= -1e-6):
                continue
            other_name = model.geom(other).name or f"{model.body(model.geom_bodyid[other]).name}/geom_{other}"
            if other_name not in {"floor", "table_top"} and not other_name.startswith("table_leg_"):
                found.add(other_name)
        return sorted(found)

    def poses():
        return {n: {"pos": data.qpos[qadr[n]:qadr[n] + 3].tolist(),
                    "quat": data.qpos[qadr[n] + 3:qadr[n] + 7].tolist()} for n in names}

    overlap = robot_contacts(penetrating_only=True)
    initial = _frame(model, data)
    if overlap:
        report = {"sim_seconds": 0.0, "linear_speed_m_s": 0.0,
                  "angular_speed_deg_s": 0.0, "robot_touched": True,
                  "contacting_geoms": overlap, "fell_off_table": []}
        return {"status": "robot_overlap", "settle_report": report,
                "frames": [initial], "fps": 20, "poses": poses()}

    touched = False
    frames = [initial]
    every = max(1, round(1 / 20 / model.opt.timestep))
    min_steps = math.ceil(2 / model.opt.timestep)
    max_steps = math.ceil(5 / model.opt.timestep)
    quiet_steps = 0
    status = "not_settled"
    fell: list[str] = []
    linear_speed = angular_speed = 0.0
    # Contact jitter can keep instantaneous speeds above the thresholds on a
    # body that isn't going anywhere (seen 2026-12-11: a 40 cm, 4-hull cylinder
    # peaked at 1.7 deg/s while moving 0.002 mm per 0.5 s). So "quiet" also
    # passes when no body's pose changed by more than 0.5 mm / 0.5 deg over
    # 0.5 s: the same 1 mm/s and 1 deg/s limits, averaged instead of peak.
    # 2026-12-11 (2): a lying fork (3 hulls) rocks in place forever, ~0.65 deg
    # peak-to-peak about its long axis with 5<->6 contacts flipping, drifting
    # 0.05 mm in 10 s. A 0.5 s / 0.5 deg window never passed it, and since
    # every body counts, it blocked Drop for the whole table. The window is
    # now 1 s with a 1 mm / 1 deg envelope: the same average speed limit, but
    # bounded rocking under 1 deg counts as resting.
    window_steps = round(1 / model.opt.timestep)
    anchor, anchor_step = poses(), 0

    def moved_since_anchor(now):
        out = []
        for n in names:
            a, b = anchor[n], now[n]
            dot = min(1.0, abs(float(np.dot(a["quat"], b["quat"]))))
            if (np.linalg.norm(np.subtract(b["pos"], a["pos"])) > .001
                    or math.degrees(2 * math.acos(dot)) > 1):
                out.append(n)
        return out

    moving: list[str] = []

    for step in range(1, max_steps + 1):
        data.qpos[held_q] = home_qpos[held_q]
        data.qvel[held_v] = 0
        mujoco.mj_step(model, data)
        touched |= bool(robot_contacts())
        linear_speed = max(float(np.linalg.norm(data.qvel[vadr[n]:vadr[n] + 3])) for n in names)
        angular_speed = max(float(np.linalg.norm(data.qvel[vadr[n] + 3:vadr[n] + 6])) for n in names) * 180 / math.pi
        quiet_steps = quiet_steps + 1 if linear_speed <= .001 and angular_speed <= 1 else 0
        if step % every == 0:
            frames.append(_frame(model, data))
        # Below the 3 cm table slab, not just the top plane: a thin object
        # (spoon) slapping down flat dips its centre ~0.5 mm under the
        # surface for a step (2026-12-11), which is not falling off.
        fell = [n for n in names if data.geom_xpos[visual_geoms[n], 2] < TABLE_TOP_Z - FELL_BELOW_M]
        if fell:
            status = "fell_off_table"
            break
        if step >= min_steps and quiet_steps >= round(.25 / model.opt.timestep):
            status = "settled"
            break
        now = poses()
        moved = moved_since_anchor(now)
        if moved:
            anchor, anchor_step, moving = now, step, moved
        elif step >= min_steps and step - anchor_step >= window_steps:
            status = "settled"
            break
    if step % every:
        frames.append(_frame(model, data))
    report = {"sim_seconds": round(float(data.time), 3),
              "linear_speed_m_s": linear_speed, "angular_speed_deg_s": angular_speed,
              "robot_touched": touched, "contacting_geoms": [], "fell_off_table": fell,
              # Bodies that left the 1 mm / 1 deg envelope last (why it isn't settled).
              "still_moving": moving if status == "not_settled" else []}
    return {"status": status, "settle_report": report,
            "frames": frames, "fps": round(1 / (every * model.opt.timestep)),
            "poses": poses()}
