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
REST_SPEED_M_S = .01  # place_on: "still" means slower than this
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
        if self.id == "free":
            return CheckResult(False, "free-form command: no automatic checker", {})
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
        if self.id == "place_on":
            return _check_place_on(env, self.params["receiver_iid"])
        raise ValueError(f"unknown task {self.id}")


def _tilt_deg(q0, q) -> float:
    rot0, rot = np.empty(9), np.empty(9)
    mujoco.mju_quat2Mat(rot0, q0)
    mujoco.mju_quat2Mat(rot, q)
    return float(np.degrees(np.arccos(np.clip(np.dot(rot0.reshape(3, 3)[:, 2], rot.reshape(3, 3)[:, 2]), -1, 1))))


def _is_robot(env, name: str) -> bool:
    """The robot's own bodies (agent/bindings.py); an env without a binding is the Panda."""
    b = getattr(env, "binding", None)
    return b.is_robot(name) if b is not None else name.startswith("panda_")


def _is_finger(env, name: str) -> bool:
    """Bodies that hold an object: Panda fingers, SO-101 jaws, Shadow hand digits/palm."""
    b = getattr(env, "binding", None)
    return b.is_finger(name) if b is not None else (name.startswith("panda_") and "finger" in name)


def _touching(env, body) -> set[str]:
    m, d = env.model, env.data
    out = set()
    for c in d.contact[:d.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if body in (b1, b2):
            out.add(m.body(b2 if b1 == body else b1).name)
    return out


def _check_place_on(env, receiver_iid):
    """The target rests on (or inside) the receiver: touches it, touches
    neither the table nor the gripper, has been still for PLACE_SETTLE_S, and
    the receiver is still upright."""
    from llm_policy_maker.bench import body_name

    body = env.object_body
    receiver = env.model.body(body_name(receiver_iid)).id
    touching = _touching(env, body)
    on_receiver = env.model.body(receiver).name in touching
    on_table = bool(touching & {"table", "floor", "world"})
    gripper = any(_is_robot(env, b) for b in touching)
    q0 = env.initial_quats[receiver]
    receiver_tilt = _tilt_deg(q0, env.data.xquat[receiver])
    history = getattr(env, "rest_history", [])
    n = round(PLACE_SETTLE_S * 20)
    still = len(history) >= n and all(history[-n:])
    rise = float(env.data.xpos[body][2] - env.initial_object_pos[2])
    ok = bool(on_receiver and not on_table and not gripper and still and receiver_tilt <= PLACE_TILT_DEG)
    if ok:
        reason = "resting on the receiver"
    elif not on_receiver:
        reason = "not touching the receiver"
    elif on_table:
        reason = "touching the table too"
    elif gripper:
        reason = "still in the gripper"
    elif receiver_tilt > PLACE_TILT_DEG:
        reason = "receiver knocked over"
    else:
        reason = "not at rest"
    return CheckResult(ok, reason, {"rise_m": rise, "receiver_tilt_deg": receiver_tilt,
                                    "still_s": PLACE_SETTLE_S if still else 0,
                                    "touching": sorted(touching)})


def contact_with_gripper(env):
    for c in env.data.contact:
        bodies = [env.model.body(env.model.geom_bodyid[g]).name for g in (c.geom1, c.geom2)]
        if env.model.body(env.object_body).name in bodies and any(_is_finger(env, b) for b in bodies):
            return True
    return False


def record_task_state(env):
    if env.object_body is None:
        return
    contact = contact_with_gripper(env)
    rise = float(env.data.xpos[env.object_body, 2]-env.initial_object_pos[2])
    env.contact_history.append((rise, contact))
    env.place_history.append(not contact and abs(rise) < .01)
    # place_on: released and still (linear speed under REST_SPEED_M_S)
    if getattr(env, "rest_history", None) is None:
        env.rest_history = []
    vel = np.zeros(6)
    mujoco.mj_objectVelocity(env.model, env.data, mujoco.mjtObj.mjOBJ_BODY, env.object_body, vel, 0)
    env.rest_history.append(bool(not contact and np.linalg.norm(vel[3:]) < REST_SPEED_M_S))


def make_task(task_id, variant="default", instruction=None, receiver_iid=None):
    """`instruction` overrides the canned wording (inference commands).
    Task "free" runs a free-form command with no privileged checker.
    Task "place_on" checks the target ends up resting on/in bench object
    `receiver_iid`."""
    if task_id == "free":
        if not instruction:
            raise ValueError("task 'free' needs an instruction")
        return Task(id="free", instruction=instruction, variant="command")
    if task_id == "place_on":
        if not receiver_iid:
            raise ValueError("task 'place_on' needs receiver_iid")
        return Task(id="place_on", variant="command" if instruction else variant,
                    instruction=instruction or "Put the object on top of, or inside, the other object.",
                    params={"receiver_iid": receiver_iid})
    variants = {
        "lift": {"default": "Pick up the object and hold it securely above the table.",
                 "vague": "Get the object off the table.",
                 "specific": "Find the uploaded object with the cameras, grip it, lift it at least 8 cm and hold for one second."},
        "place_at": {"default": "Move the object onto the green target on the table and release it.",
                     "vague": "Put the object over there at the marker.",
                     "specific": "Pick up the object, move it to the green target, release it upright and let it settle."},
    }
    return Task(id=task_id, instruction=instruction or variants[task_id][variant],
                variant="command" if instruction else variant,
                params={"target_xy": PLACE_TARGET_XY} if task_id == "place_at" else {})
