"""One-shot gravity settle for an uploaded object."""
from __future__ import annotations

import math

import mujoco
import numpy as np

from llm_policy_maker.robots import build
from llm_policy_maker.uploads import Placement, TABLE_TOP_Z
from server.scene_export import export_poses


def _frame(model, data):
    flat = export_poses(model, data)
    return [[round(v, 6) for v in flat[b * 7:b * 7 + 7]] for b in range(model.nbody)]


def settle(object_id: str, robot: str, placement: Placement) -> dict:
    model, data, _ = build(robot, "upload_bench", object_id, placement_override=placement)
    name = f"uploaded_{object_id[:12]}"
    body = model.body(name).id
    joint = model.joint(f"{name}_free")
    qadr, vadr = int(joint.qposadr[0]), int(joint.dofadr[0])
    # Keep the robot's home pose fixed, including robots whose actuator gains
    # alone cannot hold their joints during a five-second settle.
    home_qpos = data.qpos.copy()
    robot_dofs = np.r_[0:vadr, vadr + 6:model.nv]
    object_geoms = {g for g in range(model.ngeom) if model.geom_bodyid[g] == body}
    visual_geom = model.geom(f"{name}_visual_geom").id

    def robot_contacts(penetrating_only=False):
        names = set()
        for contact in data.contact:
            a, b = int(contact.geom1), int(contact.geom2)
            other = b if a in object_geoms else a if b in object_geoms else None
            if other is None or (penetrating_only and contact.dist >= -1e-6):
                continue
            other_name = model.geom(other).name or f"{model.body(model.geom_bodyid[other]).name}/geom_{other}"
            if other_name not in {"floor", "table_top"} and not other_name.startswith("table_leg_"):
                names.add(other_name)
        return sorted(names)

    overlap = robot_contacts(penetrating_only=True)
    initial = _frame(model, data)
    if overlap:
        report = {"sim_seconds": 0.0, "linear_speed_m_s": 0.0,
                  "angular_speed_deg_s": 0.0, "robot_touched": True,
                  "contacting_geoms": overlap}
        return {"status": "robot_overlap", "settle_report": report,
                "frames": [initial], "fps": 20, "settled": None}

    touched = False
    frames = [initial]
    every = max(1, round(1 / 20 / model.opt.timestep))
    min_steps = math.ceil(2 / model.opt.timestep)
    max_steps = math.ceil(5 / model.opt.timestep)
    quiet_steps = 0
    status = "not_settled"
    linear_speed = angular_speed = 0.0
    for step in range(1, max_steps + 1):
        data.qpos[:qadr] = home_qpos[:qadr]
        data.qpos[qadr + 7:] = home_qpos[qadr + 7:]
        data.qvel[robot_dofs] = 0
        mujoco.mj_step(model, data)
        touched |= bool(robot_contacts())
        linear_speed = float(np.linalg.norm(data.qvel[vadr:vadr + 3]))
        angular_speed = float(np.linalg.norm(data.qvel[vadr + 3:vadr + 6]) * 180 / math.pi)
        quiet_steps = quiet_steps + 1 if linear_speed <= .001 and angular_speed <= 1 else 0
        if step % every == 0:
            frames.append(_frame(model, data))
        if data.geom_xpos[visual_geom, 2] < TABLE_TOP_Z:
            status = "fell_off_table"
            break
        if step >= min_steps and quiet_steps >= round(.25 / model.opt.timestep):
            status = "settled"
            break
    if step % every:
        frames.append(_frame(model, data))
    report = {"sim_seconds": round(float(data.time), 3),
              "linear_speed_m_s": linear_speed, "angular_speed_deg_s": angular_speed,
              "robot_touched": touched, "contacting_geoms": []}
    pose = {"pos": data.qpos[qadr:qadr + 3].tolist(),
            "quat": data.qpos[qadr + 3:qadr + 7].tolist()}
    return {"status": status, "settle_report": report,
            "frames": frames, "fps": round(1 / (every * model.opt.timestep)),
            "settled": pose}
