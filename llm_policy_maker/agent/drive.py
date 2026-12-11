"""Offline, one-step-at-a-time shell driver for the camera-driven robot agent (Panda by default)."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from .interpreter import Interpreter
from .prompts import system_prompt
from .recorder import EpisodeRecorder
from .sdk import AgentSDK
from .sim_env import AgentEnv
from .tasks import make_task, record_task_state


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def _read(session):
    return json.loads((Path(session) / "session.json").read_text(encoding="utf-8"))


def _hash_state(env):
    digest = hashlib.sha256()
    for array in (env.data.qpos, env.data.qvel):
        digest.update(np.asarray(array, dtype="<f8").tobytes())
    return digest.hexdigest()


def _save_images(images, directory):
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for number, item in enumerate(images, 1):
        path = (directory / f"image_{number:03d}.png").resolve()
        path.write_bytes(base64.b64decode(item["source"]["data"], validate=True))
        paths.append(str(path))
    return paths


def _build(session, data, *, recorder=None):
    settings = data["settings"]

    def hook(env, state, action):
        record_task_state(env)
        if recorder is not None:
            recorder.hook(env, state, action)

    task = make_task(data["task"], data["variant"], data.get("instruction"), data.get("receiver_iid"),
                     goals=data.get("goals"))
    env = AgentEnv(data.get("object_id"), bench=data.get("bench"), target_iid=data.get("target_iid"),
                   robot_id=data.get("robot", "franka_panda"),
                   resolution=tuple(settings["resolution"]),
                   video_resolution=tuple(settings["video_resolution"]),
                   max_sim_seconds=settings["max_sim_seconds"], recorder_hook=hook,
                   target_xy=task.params.get("target_xy"))
    env.contact_history, env.place_history = [], []
    sdk = AgentSDK(env, memory_dir=settings["memory_dir"], memory_writes=False,
                   capture_images=False)
    interpreter = Interpreter(sdk, library_source=data["library_source"])
    return task, env, sdk, interpreter


def _replay(session, data, *, recorder=None):
    task, env, sdk, interpreter = _build(session, data, recorder=recorder)
    try:
        for number, step in enumerate(data["steps"], 1):
            result = interpreter.run(step["code"])
            actual = _hash_state(env)
            if actual != step["state_hash"]:
                raise RuntimeError(f"replay diverged at step {number}: state hash mismatch")
            if result["error"] != step["error"]:
                raise RuntimeError(f"replay diverged at step {number}: error mismatch")
        return task, env, sdk, interpreter
    except BaseException:
        env.close()
        raise


def start_session(object_id, session, *, task_id="lift", variant="default",
                  max_sim_seconds=30, resolution=(640, 480), video_resolution=(256, 256),
                  memory_dir="agent_memory", bench=None, target_iid=None, instruction=None,
                  receiver_iid=None, robot="franka_panda", goals=None):
    """object_id=None with `bench` (upload-bench instances) runs on the saved
    table; `instruction` replaces the canned task wording (task "free" has no
    checker; "lift"/"place_at"/"place_on" need `target_iid` on the bench,
    "place_on" also `receiver_iid`; "plan" takes the planner's end-state
    `goals`, see tasks.check_goal)."""
    session = Path(session)
    if (session / "session.json").exists():
        raise FileExistsError(f"session already exists: {session}")
    if bench is not None and task_id not in ("free", "plan") and not target_iid:
        raise ValueError(f"task '{task_id}' on the bench needs target_iid")
    task = make_task(task_id, variant, instruction, receiver_iid, goals=goals)
    memory = Path(memory_dir)
    notes = (memory / "notes.md").read_text(encoding="utf-8") if (memory / "notes.md").exists() else ""
    library = (memory / "library.py").read_text(encoding="utf-8") if (memory / "library.py").exists() else ""
    from llm_policy_maker.learned_skills import library_source
    library = library + "\n" + library_source(robot)  # this robot's verified learned skills
    data = {"object_id": object_id, "task": task_id, "variant": task.variant,
            "bench": bench, "target_iid": target_iid, "instruction": instruction,
            "receiver_iid": receiver_iid, "robot": robot, "goals": goals,
            "settings": {"max_sim_seconds": max_sim_seconds, "resolution": list(resolution),
                         "video_resolution": list(video_resolution), "memory_dir": str(memory.resolve())},
            "system_prompt": system_prompt(task, max_sim_seconds, notes, robot),
            "library_source": library, "steps": [], "initial_images": [], "finished": False}
    _, env, sdk, _ = _build(session, data)
    try:
        sdk.capture_images = True
        observation = sdk.observe()
        data["initial_images"] = _save_images(sdk.images, session / "initial")
        _write_json(session / "session.json", data)
        return {"system_prompt": data["system_prompt"], "instruction": task.instruction,
                "observation": observation, "images": data["initial_images"],
                "scene_settle": env.settle_report}
    finally:
        env.close()


def step_session(session, code):
    session = Path(session)
    data = _read(session)
    if data["finished"]:
        raise RuntimeError("session is already finished")
    started = time.perf_counter()
    _, env, sdk, interpreter = _replay(session, data)
    try:
        sdk.memory_writes = True
        sdk.capture_images = True
        result = interpreter.run(code)
        number = len(data["steps"]) + 1
        paths = _save_images(result["images"], session / "steps" / f"{number:03d}")
        output = {"stdout": result["stdout"], "error": result["error"],
                  "sim_time_used_s": float(env.data.time - env.start_time),
                  "sim_time_remaining_s": env.remaining, "images": paths,
                  "wall_seconds": time.perf_counter() - started}
        step = {"code": code, "state_hash": _hash_state(env), "error": result["error"],
                "result": output}
        _write_json(session / "steps" / f"{number:03d}" / "result.json", output)
        data["steps"].append(step)
        _write_json(session / "session.json", data)
        return output
    finally:
        env.close()


class LiveSession:
    """step_session without the replay: one env stays open for the whole run
    (the server's API agent), and every step is recorded in session.json the
    same way, so `finish`/`_replay` reproduce it hash-checked."""

    def __init__(self, session):
        self.session = Path(session)
        self.data = _read(self.session)
        if self.data["finished"] or self.data["steps"]:
            raise RuntimeError("a live session must start from a fresh session")
        self.task, self.env, self.sdk, self.interpreter = _build(self.session, self.data)
        self.sdk.memory_writes = True
        self.sdk.capture_images = True

    def step(self, code):
        """Returns the step output (as step_session) and the base64 image blocks."""
        started = time.perf_counter()
        result = self.interpreter.run(code)
        number = len(self.data["steps"]) + 1
        paths = _save_images(result["images"], self.session / "steps" / f"{number:03d}")
        output = {"stdout": result["stdout"], "error": result["error"],
                  "sim_time_used_s": float(self.env.data.time - self.env.start_time),
                  "sim_time_remaining_s": self.env.remaining, "images": paths,
                  "wall_seconds": time.perf_counter() - started}
        self.data["steps"].append({"code": code, "state_hash": _hash_state(self.env), "error": result["error"],
                                   "result": output})
        _write_json(self.session / "steps" / f"{number:03d}" / "result.json", output)
        _write_json(self.session / "session.json", self.data)
        return output, result["images"]

    def close(self):
        self.env.close()


def status_session(session):
    data = _read(session)
    _, env, sdk, _ = _replay(session, data)
    try:
        images = data["steps"][-1]["result"]["images"] if data["steps"] else data["initial_images"]
        return {"step_count": len(data["steps"]), "sim_time_remaining_s": env.remaining,
                "done": sdk.done_decision, "images": images, "finished": data["finished"]}
    finally:
        env.close()


def finish_session(session, *, dataset="datasets/driver", policy_label="coding-agent"):
    session = Path(session)
    data = _read(session)
    if data["finished"]:
        raise RuntimeError("session is already finished")
    recorder = EpisodeRecorder(dataset, tuple(data["settings"]["video_resolution"]))
    task, env, sdk, _ = _replay(session, data, recorder=recorder)
    try:
        if not recorder.states:
            env.tick()
        check = task.check(env)
        metadata = {"success": check.success, "checker_reason": check.reason,
                    "metrics": check.metrics, "policy": "driver", "policy_label": policy_label,
                    "model": None, "effort": None, "turns": len(data["steps"]), "cost": 0,
                    "object_id": data["object_id"], "instruction_variant": data["variant"],
                    "agent_done": sdk.done_decision}
        transcript = [{"step": n, "code": step["code"],
                       "stdout": step["result"]["stdout"], "error": step["error"]}
                      for n, step in enumerate(data["steps"], 1)]
        path = recorder.finish(task, metadata, transcript)
        data["finished"] = True
        data["dataset_episode"] = str(path.resolve())
        _write_json(session / "session.json", data)
        return {"success": check.success, "reason": check.reason, "metrics": check.metrics,
                "dataset_episode": str(path.resolve())}
    finally:
        env.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start")
    start.add_argument("object_id")
    start.add_argument("--task", choices=("lift", "place_at"), required=True)
    start.add_argument("--variant", choices=("default", "vague", "specific"), default="default")
    start.add_argument("--session", required=True)
    step = commands.add_parser("step")
    step.add_argument("--session", required=True)
    step.add_argument("--code-file")
    status = commands.add_parser("status")
    status.add_argument("--session", required=True)
    finish = commands.add_parser("finish")
    finish.add_argument("--session", required=True)
    finish.add_argument("--dataset", default="datasets/driver")
    finish.add_argument("--policy-label", default="coding-agent")
    args = parser.parse_args(argv)
    if args.command == "start":
        result = start_session(args.object_id, args.session, task_id=args.task, variant=args.variant)
    elif args.command == "step":
        code = Path(args.code_file).read_text(encoding="utf-8") if args.code_file else sys.stdin.read()
        result = step_session(args.session, code)
    elif args.command == "status":
        result = status_session(args.session)
    else:
        result = finish_session(args.session, dataset=args.dataset, policy_label=args.policy_label)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
