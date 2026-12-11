"""Learned skills: code an agent wrote once, verified, then replayed for free.

AMP1 (arXiv 2611.09892) keeps a Python library the agent grows through
practice. Here a skill is saved only after it passes the privileged checker
on randomized placements of its target, so a later inference command can
call it instead of reasoning from scratch (one cheap step, not ~35 calls).

Skills are per robot: the same name (e.g. pick_any) can exist once per robot,
each verified on that robot. Layout (repo root, tracked in git):
    learned_skills/<name>.py, index.json           the Franka Panda's skills
    learned_skills/<robot>/<name>.py, index.json   every other robot's (2026-12-11)
    index.json = {name: {doc, call, task, verification, robot, ...}}
The Panda's store stayed at the root so nothing had to move while other sessions
and the app server were using it.

Every drive session loads its robot's learned skills into the interpreter, next
to agent_memory/library.py.
"""
from __future__ import annotations

import ast
import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import re

ROOT = Path(__file__).resolve().parents[1] / "learned_skills"
_NAME = re.compile(r"[a-z_][a-z0-9_]{1,40}\Z")
# A skill is saved only if at least this share of verification trials pass.
MIN_PASS_RATE = 0.8
# Random placement range around where the target sits now.
SHIFT_M = 0.08
YAW_DEG = 90.0
# Clearance kept between the target's footprint and every other object's.
GAP_M = 0.01


def check_source(name: str, source: str) -> None:
    if not _NAME.fullmatch(name):
        raise ValueError("skill name must be snake_case, 2-41 chars")
    tree = ast.parse(source)
    if (len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef)
            or tree.body[0].name != name):
        raise ValueError("source must contain exactly one function, named like the skill")


DEFAULT_ROBOT = "franka_panda"


class SkillRejected(Exception):
    """A learned skill was called on an object outside its accepted measurements."""


# Measurements a skill can limit (keys of AgentSDK.measure()) and how to print them.
MEASURES = {"width_m": "footprint width", "length_m": "length", "height_m": "height", "mass_g": "mass"}


def _fmt(key: str, value: float) -> str:
    return f"{value:.0f} g" if key == "mass_g" else f"{value * 1000:.0f} mm"


def _violations(measured: dict, limits: dict, why: dict) -> list[str]:
    out = []
    for bound in ("min", "max"):
        for key, limit in (limits.get(bound) or {}).items():
            if key not in MEASURES:
                raise ValueError(f"unknown measurement {key!r} in skill limits")
            value = measured.get(key)
            if value is None:
                out.append(f"its {MEASURES[key]} is unknown (enter it at upload)")
            elif (value < limit) if bound == "min" else (value > limit):
                word = "under the minimum" if bound == "min" else "over the maximum"
                reason = why.get(f"{bound}_{key}") or why.get(key)
                out.append(f"{MEASURES[key]} {_fmt(key, value)} is {word} {_fmt(key, limit)}"
                           + (f" ({reason})" if reason else ""))
    return out


def describe_accepts(accepts: dict) -> str:
    """One line for prompts and the UI, e.g. "mass <= 250 g, and footprint width <= 60 mm or height >= 30 mm"."""
    def part(limits):
        return [f"{MEASURES[k]} {'>=' if b == 'min' else '<='} {_fmt(k, v)}"
                for b in ("min", "max") for k, v in (limits.get(b) or {}).items()]
    parts = part(accepts)
    if accepts.get("any_of"):
        parts.append(" or ".join(" and ".join(part(a)) for a in accepts["any_of"]))
    return ", and ".join(parts)


def check_accepts(measured: dict, accepts: dict | None) -> list[str]:
    """Why an object is outside a skill's accepted measurements; [] if it fits.

    accepts = {"min": {measure: value}, "max": {measure: value},
               "any_of": [{"min": {...}, "max": {...}}, ...],   # at least one must hold
               "why": {measure: reason, "min_<measure>": reason, "any_of": reason}}
    Measures are AgentSDK.measure() keys, in meters (grams for mass_g). A limit on an
    unknown measurement (mass not entered) rejects: the skill can't be shown to fit."""
    if not accepts:
        return []
    why = accepts.get("why") or {}
    problems = _violations(measured, accepts, why)
    alts = accepts.get("any_of") or []
    if alts:
        failed = [_violations(measured, alt, {}) for alt in alts]
        if all(failed):
            problems.append(" and ".join("; ".join(f) for f in failed)
                            + (f" ({why['any_of']})" if why.get("any_of") else ""))
    return problems


def store(robot: str = DEFAULT_ROBOT) -> Path:
    """The folder holding one robot's skill files and index.json."""
    if not _NAME.fullmatch(robot):
        raise ValueError(f"bad robot id {robot!r}")
    return ROOT if robot == DEFAULT_ROBOT else ROOT / robot


def robots() -> list[str]:
    """Robots that have a skill store."""
    out = [DEFAULT_ROBOT] if (ROOT / "index.json").is_file() else []
    if ROOT.is_dir():
        out += sorted(d.name for d in ROOT.iterdir() if d.is_dir() and (d / "index.json").is_file()
                      and _NAME.fullmatch(d.name))
    return out


def read_index(robot: str = DEFAULT_ROBOT) -> dict:
    """{name: meta} of one robot's skills."""
    path = store(robot) / "index.json"
    index = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    for meta in index.values():
        meta.setdefault("robot", robot)
    return index


def list_skills(robot: str | None = None) -> list[dict]:
    """One robot's skills; robot=None lists every robot's."""
    out = []
    for r in ([robot] if robot else robots()):
        out += [{"name": n, **meta} for n, meta in sorted(read_index(r).items())]
    return out


def skill_source(name: str, robot: str = DEFAULT_ROBOT) -> str:
    return (store(robot) / f"{name}.py").read_text(encoding="utf-8")


def library_source(robot: str = DEFAULT_ROBOT) -> str:
    """One robot's learned skills, ready to exec into the agent's namespace."""
    parts = []
    for name, meta in sorted(read_index(robot).items()):
        path = store(robot) / f"{name}.py"
        if path.is_file():
            parts.append(f"# learned skill: {meta.get('doc', '')}\n{path.read_text(encoding='utf-8').rstrip()}\n")
            if meta.get("accepts"):  # refuse objects outside its measured limits before moving
                parts.append(f"{name} = skill_gate({name}, {name!r}, {robot!r}, {meta['accepts']!r})\n")
    return "\n".join(parts)


def save(name: str, source: str, doc: str, call: str, task: str, verification: dict,
         learned_from: str | None = None, robot: str = DEFAULT_ROBOT, accepts: dict | None = None) -> dict:
    check_source(name, source)
    if verification["pass_rate"] < MIN_PASS_RATE:
        raise ValueError(f"verification pass rate {verification['pass_rate']:.0%} is below "
                         f"{MIN_PASS_RATE:.0%}; not saving")
    folder = store(robot)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.py").write_text(source.rstrip() + "\n", encoding="utf-8")
    index = read_index(robot)
    index[name] = {"doc": doc, "call": call, "task": task, "verification": verification,
                   "learned_from": learned_from,
                   "saved_at": datetime.now(timezone.utc).isoformat(), "robot": robot}
    if accepts:
        check_accepts({k: 0.0 for k in MEASURES}, accepts)  # unknown measurement names raise
        index[name]["accepts"] = accepts
    (folder / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    return index[name]


def _yaw_quat(quat, yaw_rad):
    """World-frame yaw applied to a (w, x, y, z) quaternion."""
    cw, sw = math.cos(yaw_rad / 2), math.sin(yaw_rad / 2)
    w, x, y, z = quat
    return [cw * w - sw * z, cw * x - sw * y, cw * y + sw * x, cw * z + sw * w]


def _xy(inst: dict) -> list[float]:
    return (inst["settled"]["pos"][:2] if inst.get("settled") else
            [inst["placement"]["x_mm"] / 1000, inst["placement"]["y_mm"] / 1000])


def _move_one(out: list[dict], iid: str, rng: random.Random, tries: int,
              reach: tuple[tuple[float, float], float] | None) -> dict:
    """Shift and yaw one instance of `out` in place; returns its offset."""
    inst = next(i for i in out if i["iid"] == iid)
    if not inst.get("settled"):
        raise ValueError(f"{iid} has no settled pose; press Drop on it in the browser first")
    base = inst["settled"]
    r = inst["placement"]["size_mm"] / 2000
    others = [(_xy(o), o["placement"]["size_mm"] / 2000) for o in out if o["iid"] != iid]
    for _ in range(tries):
        dx, dy = rng.uniform(-SHIFT_M, SHIFT_M), rng.uniform(-SHIFT_M, SHIFT_M)
        x, y = base["pos"][0] + dx, base["pos"][1] + dy
        if reach is not None and math.hypot(x - reach[0][0], y - reach[0][1]) > reach[1]:
            continue
        if all(math.hypot(x - ox, y - oy) >= r + orad + GAP_M for (ox, oy), orad in others):
            yaw = math.radians(rng.uniform(-YAW_DEG, YAW_DEG))
            inst["settled"] = {"pos": [x, y, base["pos"][2]], "quat": _yaw_quat(base["quat"], yaw)}
            return {"dx_m": round(dx, 4), "dy_m": round(dy, 4), "yaw_deg": round(math.degrees(yaw), 1)}
    raise RuntimeError(f"no free placement found around {iid}")


def randomized_bench(bench: list[dict], target_iid: str, rng: random.Random,
                     tries: int = 200, also: tuple[str, ...] = (),
                     reach: tuple[tuple[float, float], float] | None = None) -> tuple[list[dict], dict]:
    """A copy of the bench with the target moved and turned at random. The
    target keeps its settled (resting) pose, shifted in x/y and yawed, so it
    starts at rest; placements overlapping another object are rejected.
    `also`: more iids moved the same way, after the target (place_on moves
    the receiver too; their offsets come back under "also"). `reach`:
    ((base_x, base_y), radius) - placements farther from the robot are
    rejected."""
    out = copy.deepcopy(bench)
    offset = _move_one(out, target_iid, rng, tries, reach)
    if also:
        offset["also"] = {iid: _move_one(out, iid, rng, tries, reach) for iid in also}
    return out, offset


def settled_copy(bench: list[dict], robot: str = DEFAULT_ROBOT) -> list[dict]:
    """A copy of the bench where instances never dropped in the browser get
    the pose the sim settles them to (the same settle every episode runs)."""
    if all(i.get("settled") for i in bench):
        return copy.deepcopy(bench)
    from llm_policy_maker.agent.sim_env import AgentEnv
    from llm_policy_maker.bench import body_name

    out = copy.deepcopy(bench)
    env = AgentEnv(bench=out, robot_id=robot)
    try:
        m, d = env.model, env.data
        for inst in out:
            if not inst.get("settled"):
                a = m.jnt_qposadr[m.body_jntadr[m.body(body_name(inst["iid"])).id]]
                inst["settled"] = {"pos": [float(v) for v in d.qpos[a:a + 3]],
                                   "quat": [float(v) for v in d.qpos[a + 3:a + 7]]}
    finally:
        env.close()
    return out


def _reach(robot_id: str = "franka_panda", scene_id: str = "upload_bench", margin_m: float = 0.04):
    from llm_policy_maker import profiles
    from llm_policy_maker.scenes import SCENES

    radius = profiles.get(robot_id).topdown_reach_xy_m
    if radius is None:
        return None
    mount = SCENES[scene_id].mounts[robot_id]
    return (mount.pos[0], mount.pos[1]), radius - margin_m


def verify(source: str, call: str, bench: list[dict], target_iid: str, *, task_id: str = "lift",
           trials: int = 10, seed: int = 0, max_sim_seconds: float = 30.0,
           include_original: bool = True, receiver_iid: str | None = None,
           robot: str = DEFAULT_ROBOT) -> dict:
    """Run `call` (e.g. "pick_up('cube')") with the candidate skill defined,
    on the original table and on randomized placements of the target; the
    privileged checker labels each run. No LLM is involved.
    place_on (target onto/into `receiver_iid`) moves the receiver too and
    keeps both inside the robot's top-down reach."""
    from llm_policy_maker.agent.interpreter import Interpreter
    from llm_policy_maker.agent.sdk import AgentSDK
    from llm_policy_maker.agent.sim_env import AgentEnv
    from llm_policy_maker.agent.tasks import make_task, record_task_state

    if task_id == "free":
        raise ValueError("a skill needs a checkable task (lift, place_at or place_on)")
    task = make_task(task_id, receiver_iid=receiver_iid)
    rng = random.Random(seed)
    library = library_source(robot) + "\n" + source
    runs = []
    movers = (target_iid,) + ((receiver_iid,) if task_id == "place_on" else ())
    if not all(next(i for i in bench if i["iid"] == m).get("settled") for m in movers):
        bench = settled_copy(bench, robot)
    also, reach = (movers[1:], _reach(robot)) if task_id == "place_on" else ((), None)
    layouts = ([(bench, {"dx_m": 0, "dy_m": 0, "yaw_deg": 0})] if include_original else [])
    while len(layouts) < trials:
        layouts.append(randomized_bench(bench, target_iid, rng, also=also, reach=reach))
    for layout, offset in layouts:
        env = AgentEnv(bench=layout, target_iid=target_iid, max_sim_seconds=max_sim_seconds,
                       recorder_hook=lambda e, s, a: record_task_state(e),
                       target_xy=task.params.get("target_xy"), robot_id=robot)
        try:
            env.contact_history, env.place_history, env.rest_history = [], [], []
            sdk = AgentSDK(env, memory_writes=False, capture_images=False)
            result = Interpreter(sdk, library_source=library).run(call)
            check = task.check(env)
            runs.append({**offset, "success": check.success, "reason": check.reason,
                         "metrics": {k: round(v, 4) if isinstance(v, float) else v
                                     for k, v in check.metrics.items()},
                         "error": (result["error"] or "").strip().splitlines()[-1:] or None,
                         "sim_s": round(float(env.data.time - env.start_time), 2)})
        finally:
            env.close()
    passed = sum(r["success"] for r in runs)
    return {"task": task_id, "trials": len(runs), "passed": passed,
            "pass_rate": passed / len(runs), "seed": seed, "runs": runs}
