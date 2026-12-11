"""Inference commands: the browser's command box -> a coding agent -> the sim.

For building and testing, the "LLM" is a Claude Code session, not the paid
API (user decision 2026-12-10). The browser queues a command; the session
runs `wait` in the background, which returns when a command arrives; the
session then drives the Panda with `agent.drive step` and posts progress
with `say`; `finish` replays the episode into pose frames the browser plays.

State is one folder per command under `inference/` (git-ignored):
command.json (status, messages, bench snapshot) and, once finished,
frames.json. Statuses: queued -> running -> done | failed.

    python -m llm_policy_maker.inference wait                # blocks until a command, claims it
    python -m llm_policy_maker.inference start <cid> [--task free|lift|place_at] [--target <iid>]
    python -m llm_policy_maker.agent.drive step --session inference/<cid>/session --code-file f.py
    python -m llm_policy_maker.inference say <cid> "text"
    python -m llm_policy_maker.inference finish <cid> --success|--fail "summary"

An infer command is tried as a plan of saved skills first (planner.py): one
decision, then the skills run with no further reasoning. Only when no saved
skill covers the command does the session drive it step by step as above.
    python -m llm_policy_maker.inference scene <cid>                 # planner instructions, measured table, camera images
    python -m llm_policy_maker.inference plan <cid> --file plan.json # validate, run, check and close the command
`plan` stops at the first failing step and closes the command with the
reason; a plan it rejects before running (exit code 2) leaves the command open.

Learn commands (mode "learn", from the Learn new skill panel) add two steps
before finish: the session writes the routine as one function and
    python -m llm_policy_maker.inference verify-skill <cid> --file skill.py --call "pick_up('cube')" --target <iid>
reruns it with no LLM on randomized placements (privileged checker labels
each run; --task place_on --receiver <iid> checks the target ends up resting
on/in the receiver, and moves both objects), then
    python -m llm_policy_maker.inference save-skill <cid> --name pick_up --doc "..."
stores the verified function in learned_skills/ (only if it passed).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[1] / "inference"
# The agent SDK drives any robot with a binding (agent/bindings.py), on the upload bench.
ROBOT = "franka_panda"  # the default
SCENE = "upload_bench"
FPS = 20  # AgentEnv control rate; one frame per control tick
MODES = ("infer", "learn", "offline")  # offline: saved skills only, run by the server (offline.py)
# Who runs an infer/learn command: a Claude Code session watching the queue,
# or the server itself through the API connected in the sidebar (api_agent.py).
AGENTS = ("claude_code", "api")
_CID = re.compile(r"[0-9a-f]{12}\Z")
_LOCK = threading.Lock()
# `wait` touches this file every poll; the browser uses it to say whether a
# session is listening.
_HEARTBEAT = "watcher.json"
WATCHER_STALE_S = 5.0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dir(cid: str) -> Path:
    if not _CID.fullmatch(cid):
        raise ValueError("invalid command id")
    return ROOT / cid


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    # On Windows the replace fails while the server has the file open for a
    # read (it polls every second); retry briefly.
    for attempt in range(20):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05)


def read_command(cid: str) -> dict:
    path = _dir(cid) / "command.json"
    if not path.is_file():
        raise FileNotFoundError(f"unknown command '{cid}'")
    return json.loads(path.read_text(encoding="utf-8"))


def _update(cid: str, change) -> dict:
    with _LOCK:
        cmd = read_command(cid)
        change(cmd)
        _write_json(_dir(cid) / "command.json", cmd)
        return cmd


def _continued_bench(continue_from: str | None, revision: str) -> tuple[list[dict] | None, str]:
    """The table a chained command starts on: where `continue_from` left the
    objects. None (with the reason) when there is nothing to continue from or
    the saved layout was edited since, so the command starts fresh."""
    if not continue_from:
        return None, ""
    try:
        prev = read_command(continue_from)
    except (ValueError, FileNotFoundError):
        return None, "The previous command was not found, so this starts from the saved table."
    if prev["status"] not in ("done", "failed"):
        return None, "The previous command has not finished, so this starts from the saved table."
    if prev.get("bench_revision") != revision:
        return None, "The table was edited since the previous command, so this starts from the saved table."
    return prev.get("final_bench") or prev["bench"], ""


def create_command(text: str, robot: str, scene: str, mode: str = "infer",
                   continue_from: str | None = None, agent: str = "claude_code",
                   llm: dict | None = None) -> dict:
    """`continue_from` = the previous command in the same chat: this one then
    starts where that run left the objects instead of from the saved layout.
    agent "api": the server runs it (status starts "running", so the Claude
    Code watcher never claims it); `llm` = {provider, model} for the record."""
    from llm_policy_maker import bench

    text = text.strip()
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if agent not in AGENTS:
        raise ValueError(f"agent must be one of {AGENTS}")
    if mode == "offline":
        agent = None
    if not text:
        raise ValueError("command is empty")
    from llm_policy_maker.agent.bindings import BINDINGS
    if robot not in BINDINGS or scene != SCENE:
        raise ValueError("inference runs on the Upload bench scene, with a robot the agent SDK supports "
                         f"({', '.join(sorted(BINDINGS))})")
    revision = bench.revision()
    chained, note = _continued_bench(continue_from, revision)
    instances = bench.placeable_instances()
    if chained is not None:
        live = {i["iid"] for i in instances}  # drop objects deleted from the library since
        instances = [i for i in chained if i["iid"] in live]
    names = bench.display_names(instances)
    cid = uuid.uuid4().hex[:12]
    messages = [{"role": "system", "text": note, "t": _now()}] if note else []
    cmd = {"id": cid, "mode": mode, "text": text, "robot": robot, "scene": scene,
           "agent": agent, "llm": llm if agent == "api" else None,
           "status": "running" if mode == "offline" or agent == "api" else "queued",
           "created_at": _now(), "bench": instances, "bench_revision": revision,
           "continued_from": continue_from if chained is not None else None,
           "objects": [{"iid": i["iid"], "name": names[i["iid"]]} for i in instances],
           "messages": messages, "result": None}
    with _LOCK:
        _write_json(_dir(cid) / "command.json", cmd)
    return cmd


def watcher_alive() -> bool:
    path = ROOT / _HEARTBEAT
    try:
        return time.time() - json.loads(path.read_text(encoding="utf-8"))["t"] < WATCHER_STALE_S
    except (OSError, ValueError, KeyError):
        return False


def _queued() -> list[dict]:
    if not ROOT.is_dir():
        return []
    cmds = []
    for path in ROOT.iterdir():
        if _CID.fullmatch(path.name) and (path / "command.json").is_file():
            try:
                cmd = read_command(path.name)
            except (OSError, ValueError):
                continue
            if cmd["status"] == "queued":
                cmds.append(cmd)
    return sorted(cmds, key=lambda c: c["created_at"])


def claim_next() -> dict | None:
    for cmd in _queued():
        def claim(c):
            if c["status"] != "queued":
                raise RuntimeError("already claimed")
            c["status"] = "running"
            c["messages"].append({"role": "system", "text": "Claude Code picked this up.", "t": _now()})
        try:
            return _update(cmd["id"], claim)
        except RuntimeError:
            continue
    return None


def wait(timeout_s: float | None = None, poll_s: float = 1.0) -> dict | None:
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    while True:
        try:
            _write_json(ROOT / _HEARTBEAT, {"t": time.time()})
        except OSError:
            pass  # a missed heartbeat is harmless; the next poll writes it
        cmd = claim_next()
        if cmd is not None:
            return cmd
        if deadline is not None and time.monotonic() > deadline:
            return None
        time.sleep(poll_s)


def say(cid: str, text: str, role: str = "assistant") -> dict:
    return _update(cid, lambda c: c["messages"].append({"role": role, "text": text, "t": _now()}))


def set_progress(cid: str, **progress) -> dict:
    """API runs: turn count and running cost, shown in the browser's status line."""
    return _update(cid, lambda c: c.setdefault("progress", {}).update(progress))


def attach(cid: str, **fields) -> dict:
    """Keep extra fields on the command (e.g. the planner's measured table)."""
    return _update(cid, lambda c: c.update(fields))


def session_dir(cid: str) -> Path:
    return _dir(cid) / "session"


def start(cid: str, task_id: str = "free", target_iid: str | None = None,
          receiver_iid: str | None = None, goals: list[dict] | None = None,
          max_sim_seconds: float = 30.0) -> dict:
    """Open the drive session for this command on its bench snapshot.
    place_on also needs the receiver (the object the target goes on/in);
    task "plan" takes the planner's end-state goals and a longer sim budget
    (one skill's worth per step)."""
    from llm_policy_maker.agent.drive import start_session

    cmd = read_command(cid)
    if cmd["status"] != "running":
        raise RuntimeError(f"command is {cmd['status']}, not running")
    iids = {i["iid"] for i in cmd["bench"]}
    for iid in (target_iid, receiver_iid):
        if iid and iid not in iids:
            raise ValueError(f"no object {iid} on this command's table")
    out = start_session(None, session_dir(cid), task_id=task_id, bench=cmd["bench"],
                        target_iid=target_iid, instruction=cmd["text"], receiver_iid=receiver_iid,
                        robot=cmd.get("robot", ROBOT), goals=goals, max_sim_seconds=max_sim_seconds)
    _update(cid, lambda c: c.update(task=task_id, target_iid=target_iid, receiver_iid=receiver_iid))
    return out


def _capture(model, data) -> list[list[float]]:
    from server.scene_export import export_poses

    flat = export_poses(model, data)
    return [[round(v, 4) for v in flat[b * 7: b * 7 + 7]] for b in range(model.nbody)]


class _FrameGrabber:
    """Stands in for the episode recorder during replay: one pose frame per tick."""

    def __init__(self):
        self.frames: list = []

    def hook(self, env, state, action):
        self.frames.append(_capture(env.model, env.data))


def _final_bench(instances: list[dict], model, data) -> list[dict]:
    """The command's table with each object's settled pose replaced by where
    the run left it, so the next command in the chat starts from there."""
    from llm_policy_maker.bench import body_name

    out = []
    for inst in instances:
        inst = dict(inst)
        body = model.body(body_name(inst["iid"]))
        if body.jntnum[0] == 1 and model.jnt_type[body.jntadr[0]] == 0:  # free joint
            a = model.jnt_qposadr[body.jntadr[0]]
            inst["settled"] = {"pos": [round(float(v), 6) for v in data.qpos[a:a + 3]],
                               "quat": [round(float(v), 6) for v in data.qpos[a + 3:a + 7]]}
        out.append(inst)
    return out


def finish(cid: str, success: bool, summary) -> dict:
    """Replay the session into browser pose frames and close the command.
    Lift/place_at tasks also report the privileged checker's verdict.
    `summary` may be a callable(checker_dict_or_None) -> (success, summary)."""
    from llm_policy_maker.agent.drive import _read, _replay

    session = session_dir(cid)
    frames: list = []
    check = None
    final_bench = None
    if (session / "session.json").is_file():
        data = _read(session)
        grabber = _FrameGrabber()
        task, env, sdk, _ = _replay(session, data, recorder=grabber)
        try:
            frames = grabber.frames
            if task.id != "free":
                c = task.check(env)
                check = {"success": c.success, "reason": c.reason, "metrics": c.metrics}
            bodies = [env.model.body(b).name for b in range(env.model.nbody)]
            final_bench = _final_bench(read_command(cid)["bench"], env.model, env.data)
        finally:
            env.close()
        _write_json(_dir(cid) / "frames.json", {"fps": FPS, "bodies": bodies, "frames": frames})

    if callable(summary):
        success, summary = summary(check)

    def close(c):
        if final_bench is not None:
            c["final_bench"] = final_bench
        c["status"] = "done" if success else "failed"
        c["result"] = {"success": bool(success), "summary": summary, "checker": check,
                       "frames": len(frames), "finished_at": _now()}
        c["messages"].append({"role": "assistant", "text": summary, "t": _now()})
    return _update(cid, close)


def verify_skill(cid: str, source: str, call: str, target_iid: str, trials: int = 10,
                 task_id: str = "lift", seed: int = 0, receiver_iid: str | None = None) -> dict:
    """Rerun a candidate skill on this command's table and on randomized
    placements of the target (and receiver, for place_on); the result is
    kept on the command for save."""
    from llm_policy_maker import learned_skills

    cmd = read_command(cid)
    iids = {i["iid"] for i in cmd["bench"]}
    for iid in (target_iid, receiver_iid):
        if iid and iid not in iids:
            raise ValueError(f"no object {iid} on this command's table")
    result = learned_skills.verify(source, call, cmd["bench"], target_iid, task_id=task_id,
                                   trials=trials, seed=seed, receiver_iid=receiver_iid,
                                   robot=cmd.get("robot", ROBOT))
    candidate = {"source": source, "call": call, "target_iid": target_iid, "verification": result}
    _update(cid, lambda c: c.update(skill_candidate=candidate))
    fails = [r for r in result["runs"] if not r["success"]]
    text = f"Tested the skill on {result['trials']} placements: {result['passed']} passed."
    if fails:
        worst = fails[0]
        text += (f" A failing case: shifted {worst['dx_m']*100:+.0f}/{worst['dy_m']*100:+.0f} cm, "
                 f"turned {worst['yaw_deg']:+.0f}°, {worst['reason']}.")
    say(cid, text)
    return result


def save_skill(cid: str, name: str, doc: str) -> dict:
    from llm_policy_maker import learned_skills

    cmd = read_command(cid)
    cand = cmd.get("skill_candidate")
    if not cand:
        raise RuntimeError("run verify-skill first")
    learned_skills.check_source(name, cand["source"])
    meta = learned_skills.save(name, cand["source"], doc, cand["call"],
                               cand["verification"]["task"], cand["verification"], learned_from=cmd["text"],
                               robot=cmd["robot"])
    v = meta["verification"]
    _update(cid, lambda c: c.update(saved_skill=name))
    say(cid, f"Skill saved: {cand['call']} ({v['passed']}/{v['trials']} verified). "
             f"Inference can now call it in one step.")
    return meta


def read_frames(cid: str) -> dict:
    path = _dir(cid) / "frames.json"
    if not path.is_file():
        raise FileNotFoundError("no frames for this command")
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("wait", help="block until a command is queued, claim it, print it")
    w.add_argument("--timeout", type=float, default=None)
    s = sub.add_parser("start")
    s.add_argument("cid")
    s.add_argument("--task", choices=("free", "lift", "place_at", "place_on"), default="free")
    s.add_argument("--target", default=None, help="bench iid the checker watches")
    s.add_argument("--receiver", default=None, help="place_on: bench iid the target goes on/in")
    m = sub.add_parser("say")
    m.add_argument("cid")
    m.add_argument("text")
    f = sub.add_parser("finish")
    f.add_argument("cid")
    group = f.add_mutually_exclusive_group(required=True)
    group.add_argument("--success", dest="success", action="store_true")
    group.add_argument("--fail", dest="success", action="store_false")
    f.add_argument("summary")
    v = sub.add_parser("verify-skill")
    v.add_argument("cid")
    v.add_argument("--file", required=True, help="file holding exactly one function")
    v.add_argument("--call", required=True, help='e.g. "pick_up(\'cube\')"')
    v.add_argument("--target", required=True, help="bench iid the checker watches")
    v.add_argument("--task", choices=("lift", "place_at", "place_on"), default="lift")
    v.add_argument("--receiver", default=None, help="place_on: bench iid the target goes on/in")
    v.add_argument("--trials", type=int, default=10)
    v.add_argument("--seed", type=int, default=0)
    sv = sub.add_parser("save-skill")
    sv.add_argument("cid")
    sv.add_argument("--name", required=True)
    sv.add_argument("--doc", required=True)
    sh = sub.add_parser("show")
    sh.add_argument("cid")
    sc = sub.add_parser("scene", help="what a session needs to write a plan of saved skills")
    sc.add_argument("cid")
    pl = sub.add_parser("plan", help="run a plan of saved skills and close the command")
    pl.add_argument("cid")
    pl.add_argument("--file", required=True, help='JSON: {"steps": [...], "unsupported": ""}')
    args = parser.parse_args(argv)

    if args.cmd == "wait":
        cmd = wait(args.timeout)
        if cmd is None:
            print(json.dumps({"command": None}))
            return
        out = {k: cmd.get(k, "infer") if k == "mode" else cmd[k]
               for k in ("id", "mode", "text", "robot", "scene", "objects")}
        out["session"] = str(session_dir(cmd["id"]))
        print(json.dumps(out, indent=2))
    elif args.cmd == "start":
        out = start(args.cid, args.task, args.target, args.receiver)
        print(json.dumps(out, indent=2))
    elif args.cmd == "say":
        say(args.cid, args.text)
    elif args.cmd == "finish":
        cmd = finish(args.cid, args.success, args.summary)
        print(json.dumps(cmd["result"], indent=2))
    elif args.cmd == "verify-skill":
        source = Path(args.file).read_text(encoding="utf-8")
        out = verify_skill(args.cid, source, args.call, args.target, args.trials, args.task, args.seed,
                           args.receiver)
        print(json.dumps(out, indent=2))
    elif args.cmd == "save-skill":
        print(json.dumps(save_skill(args.cid, args.name, args.doc), indent=2))
    elif args.cmd in ("scene", "plan"):
        from llm_policy_maker import planner
        try:
            if args.cmd == "scene":
                print(json.dumps(planner.brief(args.cid), indent=2))
            else:
                cmd = planner.submit(args.cid, json.loads(Path(args.file).read_text(encoding="utf-8")))
                print(json.dumps(cmd["result"], indent=2))
        except (planner.PlanError, json.JSONDecodeError) as exc:
            print(json.dumps({"error": str(exc)}))
            return 2
    else:
        print(json.dumps(read_command(args.cid), indent=2))


if __name__ == "__main__":
    sys.exit(main())
