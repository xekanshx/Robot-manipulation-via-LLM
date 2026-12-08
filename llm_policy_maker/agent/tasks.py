"""Privileged task labels, isolated from the camera-facing SDK."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import mujoco
from pydantic import BaseModel, Field

LIFT_HEIGHT_M = .08
LIFT_HOLD_S = 1.0
PLACE_XY_TOLERANCE_M = .02
PLACE_TILT_DEG = 10.0
PLACE_SETTLE_S = .5
PLACE_TARGET_XY = (-.28, 0.0)
TABLE_Z = .75


@dataclass
class CheckResult:
    success: bool
    reason: str
    metrics: dict


class Task(BaseModel):
    id: str
    instruction: str
    variant: str = "default"
    params: dict = Field(default_factory=dict)

    def check(self, env):
        body = env.object_body
        pos = env.data.xpos[body]
        rise = float(pos[2]-env.initial_object_pos[2])
        if self.id == "lift":
            history = getattr(env, "contact_history", [])
            longest = current = 0
            for height, contact in history:
                current = current+1 if height >= LIFT_HEIGHT_M and contact else 0
                longest = max(longest, current)
            duration = longest / 20
            ok = duration >= LIFT_HOLD_S
            return CheckResult(ok, "lift held in gripper" if ok else "insufficient contact lift duration",
                               {"rise_m": rise, "contact_lift_s": duration})
        if self.id == "place_at":
            target = np.array(self.params.get("target_xy", PLACE_TARGET_XY))
            error_xy = float(np.linalg.norm(pos[:2]-target))
            q0 = env.initial_object_quat
            q = env.data.xquat[body]
            rot0, rot = np.empty(9), np.empty(9)
            mujoco.mju_quat2Mat(rot0, q0)
            mujoco.mju_quat2Mat(rot, q)
            tilt = float(np.degrees(np.arccos(np.clip(np.dot(rot0.reshape(3,3)[:,2], rot.reshape(3,3)[:,2]), -1, 1))))
            history = getattr(env, "place_history", [])
            settled = len(history) >= round(PLACE_SETTLE_S*20) and all(history[-round(PLACE_SETTLE_S*20):])
            resting = abs(pos[2]-env.initial_object_pos[2]) < .01
            ok = bool(error_xy <= PLACE_XY_TOLERANCE_M and tilt <= PLACE_TILT_DEG and settled and resting)
            return CheckResult(ok, "placed and settled" if ok else "place condition not met",
                               {"xy_error_m": error_xy, "tilt_deg": tilt, "settled_s": PLACE_SETTLE_S if settled else 0,
                                "resting": bool(resting)})
        raise ValueError(f"unknown task {self.id}")


def contact_with_gripper(env):
    for c in env.data.contact:
        bodies = [env.model.body(env.model.geom_bodyid[g]).name for g in (c.geom1, c.geom2)]
        if f"uploaded_{env.object_id[:12]}" in bodies and any(b.startswith("panda_") and "finger" in b for b in bodies):
            return True
    return False


def record_task_state(env):
    contact = contact_with_gripper(env)
    rise = float(env.data.xpos[env.object_body, 2]-env.initial_object_pos[2])
    env.contact_history.append((rise, contact))
    env.place_history.append(not contact and abs(rise) < .01)


def make_task(task_id, variant="default"):
    variants = {
        "lift": {"default": "Pick up the object and hold it securely above the table.",
                 "vague": "Get the object off the table.",
                 "specific": "Find the uploaded object with the cameras, grip it, lift it at least 8 cm and hold for one second."},
        "place_at": {"default": "Move the object onto the green target on the table and release it.",
                     "vague": "Put the object over there at the marker.",
                     "specific": "Pick up the object, move it to the green target, release it upright and let it settle."},
    }
    return Task(id=task_id, instruction=variants[task_id][variant], variant=variant,
                params={"target_xy": PLACE_TARGET_XY} if task_id == "place_at" else {})
