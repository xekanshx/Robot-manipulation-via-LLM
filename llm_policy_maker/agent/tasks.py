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
# Plan goals (task "plan": a planner's list of saved-skill calls, see llm_policy_maker/planner.py).
HELD_RISE_M = .05           # "held": in the fingers and this far above where it rested
BESIDE_MAX_GAP_M = .12      # "beside": footprints at most this far apart (the planner aims for 3-9 cm)
BESIDE_CONE_DEG = 45.0      # "beside": centre-to-centre direction within this of the stated side
# Sides are the robot's (user decision 2026-12-11). Every mount on the bench faces +x, so the
# robot's left is +y, its right -y, "in front of" is nearer the robot (-x), "behind" farther (+x).
# Value: unit xy direction from the reference object to the placed one.
RELATION_DIRS = {"left_of": (0.0, 1.0), "right_of": (0.0, -1.0), "in_front_of": (-1.0, 0.0), "behind": (1.0, 0.0)}
RELATIONS = (*RELATION_DIRS, "next_to")
RELATION_WORDS = {"left_of": "left of", "right_of": "right of", "in_front_of": "in front of",
                  "behind": "behind", "next_to": "next to"}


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
        if self.id == "plan":
            return check_goals(env, self.params["goals"])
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


def _hull(points):
    """Convex hull of xy points, counter-clockwise (monotone chain)."""
    pts = sorted(set(map(tuple, np.round(points, 5))))
    if len(pts) < 3:
        return np.array(pts, float)

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                     - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out[:-1]
    return np.array(half(pts) + half(reversed(pts)), float)


def footprint(env, body) -> np.ndarray:
    """Outline of a body seen from above: its convex hull in world xy, as points every ~5 mm
    along the edges (mesh vertices; boxes, spheres and cylinders are sampled)."""
    m, d = env.model, env.data
    G = mujoco.mjtGeom
    clouds = []
    for g in range(m.body_geomadr[body], m.body_geomadr[body] + m.body_geomnum[body]):
        kind, size = m.geom_type[g], m.geom_size[g]
        if kind == G.mjGEOM_MESH:
            mesh = m.geom_dataid[g]
            local = m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
        elif kind == G.mjGEOM_BOX:
            u = (-1.0, 1.0)
            local = np.array([[x, y, z] for x in u for y in u for z in u]) * size
        else:  # sphere, cylinder, capsule, ellipsoid: rings of radius size[0]
            half = float(size[1]) if kind in (G.mjGEOM_CYLINDER, G.mjGEOM_CAPSULE) else 0.0
            ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
            local = np.array([[size[0] * np.cos(a), size[0] * np.sin(a), z] for z in (-half, half) for a in ang])
        clouds.append(local @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    if not clouds:
        return d.xpos[body][None, :2].copy()
    hull = _hull(np.concatenate(clouds)[:, :2])
    if len(hull) < 2:
        return hull
    out = []
    for a, b in zip(hull, np.roll(hull, -1, axis=0)):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / 0.005)))
        out.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    return np.concatenate(out)


def _centre(points) -> np.ndarray:
    return (points.min(axis=0) + points.max(axis=0)) / 2


def _gap(a, b) -> float:
    """Smallest distance between two footprint outlines (0 when they overlap or touch)."""
    return float(np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2).min()))


def check_goal(env, goal: dict) -> tuple[bool, str, dict]:
    """One end-state condition on the true sim state: (met, reason, metrics).

    {"type": "held", "iid"}                      in the fingers, HELD_RISE_M above where it rested
    {"type": "at", "iid", "xy"}                  resting on the table, footprint centre within
                                                 PLACE_XY_TOLERANCE_M of xy
    {"type": "on", "iid", "ref"}                 resting on/in ref (the place_on rule)
    {"type": "beside", "iid", "ref", "relation"} resting on the table within BESIDE_MAX_GAP_M of
                                                 ref, on the stated side (RELATION_DIRS; "next_to"
                                                 is any side)
    Placed objects must also be upright (PLACE_TILT_DEG from where they started), still and
    out of the gripper."""
    from llm_policy_maker.bench import body_name

    m, d = env.model, env.data
    body = m.body(body_name(goal["iid"])).id
    touching = _touching(env, body)
    held = any(_is_finger(env, b) for b in touching)
    kind = goal["type"]
    if kind == "held":
        rise = float(d.xpos[body][2] - env.initial_positions[body][2])
        metrics = {"rise_m": rise, "in_gripper": held}
        if not held:
            return False, "not in the gripper", metrics
        if rise < HELD_RISE_M:
            return False, f"lifted only {rise * 100:.1f} cm", metrics
        return True, f"held {rise * 100:.0f} cm up", metrics

    vel = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, body, vel, 0)
    speed = float(np.linalg.norm(vel[3:]))
    metrics = {"speed_m_s": speed, "touching": sorted(touching)}
    if any(_is_robot(env, b) for b in touching):
        return False, "still touching the robot", metrics
    if speed >= REST_SPEED_M_S:
        return False, "still moving", metrics

    if kind == "on":
        ref = m.body(body_name(goal["ref"])).id
        tilt = _tilt_deg(env.initial_quats[ref], d.xquat[ref])
        metrics["receiver_tilt_deg"] = tilt
        if m.body(ref).name not in touching:
            return False, "not touching the receiver", metrics
        if touching & {"table", "floor", "world"}:
            return False, "touching the table too", metrics
        if tilt > PLACE_TILT_DEG:
            return False, "receiver knocked over", metrics
        return True, "resting on the receiver", metrics

    tilt = _tilt_deg(env.initial_quats[body], d.xquat[body])
    metrics["tilt_deg"] = tilt
    if "table" not in touching:
        return False, "not resting on the table", metrics
    if tilt > PLACE_TILT_DEG:
        return False, f"tipped over ({tilt:.0f} deg)", metrics
    mine = footprint(env, body)
    if kind == "at":
        error = float(np.linalg.norm(_centre(mine) - np.asarray(goal["xy"], float)))
        metrics["xy_error_m"] = error
        if error > PLACE_XY_TOLERANCE_M:
            return False, f"{error * 100:.1f} cm from the spot", metrics
        return True, f"{error * 1000:.0f} mm from the spot", metrics
    if kind == "beside":
        ref = m.body(body_name(goal["ref"])).id
        theirs = footprint(env, ref)
        gap = _gap(mine, theirs)
        offset = _centre(mine) - _centre(theirs)
        metrics.update(gap_m=gap, offset_xy_m=[float(v) for v in offset])
        if gap > BESIDE_MAX_GAP_M:
            return False, f"{gap * 100:.0f} cm apart (limit {BESIDE_MAX_GAP_M * 100:.0f})", metrics
        want = RELATION_DIRS.get(goal["relation"])
        if want is not None:
            norm = float(np.linalg.norm(offset))
            angle = float(np.degrees(np.arccos(np.clip(offset @ np.asarray(want) / max(norm, 1e-9), -1, 1))))
            metrics["off_side_deg"] = angle
            if angle > BESIDE_CONE_DEG:
                return False, f"on the wrong side ({angle:.0f} deg off)", metrics
        return True, f"{gap * 100:.0f} cm apart", metrics
    raise ValueError(f"unknown goal type {kind!r}")


def describe_goal(goal: dict, names: dict) -> str:
    """"cube #1 left of mug" for messages; names = {iid: display name}."""
    who = names.get(goal["iid"], goal["iid"])
    kind = goal["type"]
    if kind == "held":
        return f"{who} held"
    if kind == "at":
        return f"{who} at ({goal['xy'][0]:.2f}, {goal['xy'][1]:.2f})"
    other = names.get(goal["ref"], goal["ref"])
    return f"{who} on {other}" if kind == "on" else f"{who} {RELATION_WORDS[goal['relation']]} {other}"


def check_goals(env, goals: list[dict]) -> CheckResult:
    """Task "plan": every goal must hold in the final state."""
    from llm_policy_maker.bench import body_name

    object_names = getattr(env, "object_names", {})
    names = {g[k]: object_names.get(body_name(g[k]), g[k]) for g in goals for k in ("iid", "ref") if g.get(k)}
    rows, failed = [], []
    for goal in goals:
        ok, reason, metrics = check_goal(env, goal)
        text = describe_goal(goal, names)
        rows.append({"goal": text, "ok": ok, "reason": reason,
                     **{k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}})
        if not ok:
            failed.append(f"{text}: {reason}")
    if not goals:
        return CheckResult(False, "the plan has no goals", {"goals": []})
    reason = "; ".join(failed) if failed else ("goal met" if len(goals) == 1 else f"all {len(goals)} goals met")
    return CheckResult(not failed, reason, {"goals": rows})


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


def make_task(task_id, variant="default", instruction=None, receiver_iid=None, goals=None):
    """`instruction` overrides the canned wording (inference commands).
    Task "free" runs a free-form command with no privileged checker.
    Task "place_on" checks the target ends up resting on/in bench object
    `receiver_iid`. Task "plan" checks a list of end-state `goals`
    (check_goal) left by a planner's steps."""
    if task_id == "free":
        if not instruction:
            raise ValueError("task 'free' needs an instruction")
        return Task(id="free", instruction=instruction, variant="command")
    if task_id == "plan":
        if not instruction:
            raise ValueError("task 'plan' needs an instruction")
        return Task(id="plan", instruction=instruction, variant="command", params={"goals": list(goals or [])})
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
