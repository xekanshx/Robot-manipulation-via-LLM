"""Evaluate a grasp skill across many objects (no LLM).

Each object is put alone on the upload bench at a reachable spot, dropped and
settled, then the skill call runs on randomized placements (±8 cm, ±90° yaw)
with the privileged lift checker. With --train the grasp memory records every
attempt (learning from mistakes); without it the memory is only read.

    python -m tools.grasp_eval --skill learned_skills/pick_any.py --call "pick_any({name!r})" \
        --objects hammer agent_box mug sphere --trials 4 [--train] [--seed 0]
    python -m tools.grasp_eval --robot so101 --skill learned_skills/so101/pick_any.py ...

--robot picks the robot (default franka_panda); each robot has its own start spot
in front of it and keeps the random placements inside its reach (ROBOT_SPOTS).

Skill limits: the skill's accepted measurements ("accepts" in the robot's
learned_skills index.json, or --accepts FILE for a draft) are enforced exactly as
in a real run. An object the skill rejects is reported as REJECTED with the
reason and left out of the pass rate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_XY = (-0.25, 0.0)
# robot -> (object start xy, reach: ((centre xy), radius) for random placements, or None)
ROBOT_SPOTS = {
    "franka_panda": (DEFAULT_XY, None),
    "so101": ((-0.27, -0.05), ((-0.461, -0.05), 0.33)),
    "shadow_hand_x2": ((-0.30, 0.0), None),
    "unitree_g1": ((-0.38, 0.0), None),
}


def find_object(name_or_id: str) -> dict:
    from llm_policy_maker.uploads import list_objects
    objs = [o for o in list_objects() if o.get("placeable", True)]
    for o in objs:
        if o["id"] == name_or_id or o["id"].startswith(name_or_id):
            return o
    matches = [o for o in objs if o.get("name") == name_or_id]
    if not matches:
        raise LookupError(f"no uploaded object named {name_or_id!r}")
    return matches[-1]  # the most recent upload of that name


def settled_bench(obj: dict, xy=DEFAULT_XY, yaw_deg: float = 0.0, roll_deg: float = 0.0,
                  pitch_deg: float = 0.0, mass_g: float | None = None, robot: str = "franka_panda") -> list[dict]:
    """One instance of `obj`, dropped at xy and settled (robot held at home)."""
    from llm_policy_maker.placement import _settle
    from llm_policy_maker.robots import build
    from llm_policy_maker import bench

    placement = {"roll_deg": roll_deg, "pitch_deg": pitch_deg, "yaw_deg": yaw_deg,
                 "x_mm": xy[0] * 1000, "y_mm": xy[1] * 1000,
                 "size_mm": float(obj.get("longest_mm") or 60.0), "mass_g": mass_g}
    inst = {"iid": "e0a1b2c3", "object_id": obj["id"], "placement": placement, "settled": None}
    model, data, _ = build(robot, "upload_bench", bench=[inst])
    out = _settle(model, data, [bench.body_name(inst["iid"])])
    inst["settled"] = out["poses"][bench.body_name(inst["iid"])]
    return [inst]


def skill_library(source: str, robot: str, accepts: dict | None) -> str:
    """The robot's saved skills, then the skill under test, gated by `accepts` if given."""
    import ast
    from llm_policy_maker.learned_skills import library_source
    name = ast.parse(source).body[0].name
    gate = f"\n{name} = skill_gate({name}, {name!r}, {robot!r}, {accepts!r})\n" if accepts else ""
    return library_source(robot) + "\n" + source + gate


def run_trials(source: str, call: str, layout0: list[dict], *, trials: int, seed: int, train: bool,
               max_sim_seconds: float = 60.0, robot: str = "franka_panda", reach=None,
               accepts: dict | None = None) -> list[dict]:
    from llm_policy_maker.agent.interpreter import Interpreter
    from llm_policy_maker.agent.sdk import AgentSDK
    from llm_policy_maker.agent.sim_env import AgentEnv
    from llm_policy_maker.agent.tasks import make_task, record_task_state
    from llm_policy_maker.learned_skills import randomized_bench

    task = make_task("lift")
    rng = random.Random(seed)
    iid = layout0[0]["iid"]
    library = skill_library(source, robot, accepts)
    layouts = [(layout0, {"dx_m": 0, "dy_m": 0, "yaw_deg": 0})]
    while len(layouts) < trials:
        layouts.append(randomized_bench(layout0, iid, rng, reach=reach))
    runs = []
    for layout, offset in layouts:
        env = AgentEnv(bench=layout, target_iid=iid, max_sim_seconds=max_sim_seconds,
                       recorder_hook=lambda e, s, a: record_task_state(e), robot_id=robot)
        try:
            env.contact_history, env.place_history = [], []
            sdk = AgentSDK(env, memory_writes=train, capture_images=False)
            result = Interpreter(sdk, library_source=library).run(call)
            check = task.check(env)
            out = (result["stdout"] or "").strip().splitlines()
            runs.append({**offset, "success": check.success, "reason": check.reason,
                         "error": ((result["error"] or "").strip().splitlines()[-1:] or [None])[0],
                         "log": [l for l in out if l.startswith("try ")],
                         "sim_s": round(float(env.data.time - env.start_time), 1)})
        finally:
            env.close()
        if (runs[-1]["error"] or "").startswith("SkillRejected"):
            return runs  # the object is outside the skill's limits; other placements won't change that
    return runs


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skill", required=True, help="file with the skill function")
    ap.add_argument("--call", required=True, help='call template, e.g. "pick_any({name!r}, verbose=True)"')
    ap.add_argument("--objects", nargs="+", required=True)
    ap.add_argument("--trials", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train", action="store_true", help="record attempts in the grasp memory")
    ap.add_argument("--out", help="write the JSON results here")
    ap.add_argument("--robot", default="franka_panda", choices=sorted(ROBOT_SPOTS))
    ap.add_argument("--accepts", help="JSON file with the skill's limits (default: its index.json entry)")
    args = ap.parse_args(argv)
    import ast
    from llm_policy_maker.learned_skills import read_index
    source = Path(args.skill).read_text(encoding="utf-8")
    skill = ast.parse(source).body[0].name
    # Limits: --accepts, else the saved skill's index entry, else a draft's <skill>.accepts.json beside it.
    sidecar = Path(args.skill).with_suffix(".accepts.json")
    accepts = (json.loads(Path(args.accepts).read_text(encoding="utf-8")) if args.accepts
               else read_index(args.robot).get(skill, {}).get("accepts")
               or (json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else None))
    results = {}
    for name in args.objects:
        obj = find_object(name)
        t0 = time.perf_counter()
        try:
            xy, reach = ROBOT_SPOTS[args.robot]
            layout = settled_bench(obj, xy=xy, robot=args.robot)
            runs = run_trials(source, args.call.format(name=obj["name"]), layout,
                              trials=args.trials, seed=args.seed, train=args.train,
                              robot=args.robot, reach=reach, accepts=accepts)
        except Exception as exc:  # noqa: BLE001 - report and continue with the next object
            results[name] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"{name:14} ERROR {exc}", flush=True)
            continue
        if (runs[0]["error"] or "").startswith("SkillRejected"):
            results[name] = {"rejected": runs[0]["error"]}
            print(f"{name:14} REJECTED  {runs[0]['error']}", flush=True)
            continue
        passed = sum(r["success"] for r in runs)
        results[name] = {"passed": passed, "trials": len(runs), "runs": runs}
        tries = [len(r["log"]) for r in runs]
        print(f"{name:14} {passed}/{len(runs)}  tries {tries}  {time.perf_counter() - t0:5.1f}s", flush=True)
        for r in runs:
            if not r["success"]:
                print(f"    fail: {r['reason']} | {r['error']}", flush=True)
    done = [r for r in results.values() if "passed" in r]
    passed, total = sum(r["passed"] for r in done), sum(r["trials"] for r in done)
    rejected = [n for n, r in results.items() if "rejected" in r]
    print(f"accepted objects: {passed}/{total} passed" + (f" ({passed / total:.0%})" if total else "")
          + f"; rejected by the skill's limits: {', '.join(rejected) or 'none'}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
