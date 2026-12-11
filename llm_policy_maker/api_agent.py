"""API agent: the server runs an Inference or Learn command through the LLM
connected in the sidebar ("Connect via API"), instead of a Claude Code session.

Same plumbing as the Claude Code path: `inference.start` opens a drive session
on the command's table (task "free": no privileged checker for inference), each
`run_python` call is one recorded drive step (kept on one live env, see
drive.LiveSession), and `inference.finish` replays the steps into the frames
the browser plays. Learn commands get two more tools, `verify_skill` and
`save_skill`, which call `inference.verify_skill` / `inference.save_skill`, so
a skill is saved only after it passes the no-LLM verifier (>= 80%).

An Inference command is tried as a plan first (planner.py): one model call
picks saved skills, which then run with no further calls; the run stops and
reports at the first failing step. The step-by-step loop below is used only
when the plan says no saved skill covers the command (or the robot has no
saved skills, or the model returned no plan). Learn commands skip planning.

The run stops at the agent's done(), when the model ends its turn, at the
per-command cost cap, after MAX_TURNS model turns or MAX_WALL_S seconds, or
when the 30 s simulation budget is spent.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
import time

from llm_policy_maker.agent.providers import ProviderError, ToolSpec, adapter_for

MAX_TURNS = 30
MAX_WALL_S = 900.0
RESULT_CHARS = 12000  # tool output sent back per call

RUN_PYTHON = ToolSpec(
    "run_python", "Execute Python against the live local robot SDK (persistent interpreter). "
    "Camera images from show()/observe() come back with the result.",
    {"code": {"type": "string"}})
VERIFY_SKILL = ToolSpec(
    "verify_skill", "Rerun a candidate skill with no LLM on the original table and on randomized placements; "
    "a privileged checker labels each run. `source` holds exactly one top-level function using only SDK calls, "
    "named like the skill; `call` invokes it, e.g. \"pick_up('cube')\"; `target` is the object id the checker "
    "watches; `task` is lift, place_at or place_on; `receiver` is the object id the target goes on/in "
    "(place_on only, otherwise an empty string).",
    {"source": {"type": "string"}, "call": {"type": "string"}, "target": {"type": "string"},
     "task": {"type": "string", "enum": ["lift", "place_at", "place_on"]}, "receiver": {"type": "string"}})
SAVE_SKILL = ToolSpec(
    "save_skill", "Save the last verified skill (refused below 80% pass). `name` is the function's snake_case "
    "name; `doc` is one or two sentences saying what it does and its arguments.",
    {"name": {"type": "string"}, "doc": {"type": "string"}})

LEARN_INSTRUCTIONS = (
    "\n\nLEARN MODE. The user wants a reusable skill, not just one success. First solve the task on this "
    "table with run_python. Then write the routine as ONE top-level Python function (only SDK calls and "
    "numpy; no hard-coded object positions: find the object from the cameras/objects() each time; the "
    "object name is an argument) and call verify_skill with it. If fewer than 80% of runs pass, read the "
    "failing cases, improve the function and verify again. When it passes, call save_skill, then call "
    "done(True, ...) in run_python. If a saved skill already does this, say so and do not save a duplicate.")


def _b64(path: str) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def _clip(text: str) -> str:
    return text if len(text) <= RESULT_CHARS else text[:RESULT_CHARS] + f"\n[truncated at {RESULT_CHARS} chars]"


def run(cid: str, client=None) -> dict:
    """Run one API command end to end; always closes it. `client` replaces
    the SDK client (tests)."""
    from llm_policy_maker import inference
    try:
        return _run(cid, client)
    except Exception as exc:  # noqa: BLE001 - never leave a command stuck "running"
        return inference.finish(cid, False, f"The API run crashed: {type(exc).__name__}: {exc}")


def _run(cid: str, client) -> dict:
    from llm_policy_maker import inference, llm_connect
    from llm_policy_maker.agent.drive import LiveSession

    conn = llm_connect.current()
    if conn is None:
        return inference.finish(cid, False, "The API was disconnected before this command started. "
                                            "Connect via API in the sidebar and send it again.")
    cmd = inference.read_command(cid)
    learn = cmd["mode"] == "learn"
    label = f"{llm_connect.PROVIDER_LABELS[conn.provider]} · {conn.model}"
    inference.say(cid, f"{label} picked this up (stops at ${conn.max_cost_usd:.2f}).", role="system")

    adapter = adapter_for(conn, client)
    cost, turns = 0.0, 0
    if not learn:
        cost, turns, closed = _plan_first(cid, cmd, conn, adapter, label)
        if closed is not None:
            return closed
    opened = inference.start(cid, task_id="free")
    system = opened["system_prompt"] + (LEARN_INSTRUCTIONS if learn else "")
    tools = [RUN_PYTHON] + ([VERIFY_SKILL, SAVE_SKILL] if learn else [])
    objects = "\n".join(f"- {o['name']} (id {o['iid']})" for o in cmd["objects"]) or "- none"
    first = (f"Command from the user: {cmd['text']}\n\nObjects on the table (name, id):\n{objects}\n\n"
             f"Initial observation:\n{json.dumps(opened['observation'], default=str)}")
    history = [{"role": "user", "text": first, "images": [_b64(p) for p in opened["images"]]}]

    live = LiveSession(inference.session_dir(cid))
    reason = "turn limit reached"
    started = time.monotonic()
    try:
        with adapter.session():
            while True:
                if turns >= MAX_TURNS:
                    reason = f"stopped after {MAX_TURNS} model turns"
                    break
                if time.monotonic() - started > MAX_WALL_S:
                    reason = f"stopped after {MAX_WALL_S / 60:.0f} minutes"
                    break
                if cost >= conn.max_cost_usd:
                    reason = f"stopped at the ${conn.max_cost_usd:.2f} cost cap"
                    break
                if live.env.remaining <= 0:
                    reason = "the simulation time budget is used up"
                    break
                try:
                    turn = adapter.turn(system, history, tools)
                except ProviderError as exc:
                    reason = f"API call failed: {exc}"
                    break
                turns += 1
                cost += conn.prices.cost(turn.usage)
                inference.set_progress(cid, turns=turns, cost_usd=round(cost, 4))
                history.append({"role": "assistant", "native": turn.native, "tool_calls": turn.tool_calls})
                if turn.text:
                    inference.say(cid, turn.text)
                if turn.stop == "refusal":
                    reason = "the model declined" + (f" ({turn.detail})" if turn.detail else "")
                    break
                if turn.stop == "max_tokens":
                    reason = "the model's reply hit the output limit"
                    break
                if not turn.tool_calls:
                    reason = "the model ended its turn" + (" after done()" if live.sdk.done_decision else
                                                           " without calling done()")
                    break
                results = [_call_tool(cid, live, call, learn) for call in turn.tool_calls]
                history.append({"role": "tool", "results": results})
                if live.sdk.done_decision is not None:
                    reason = "the agent called done()"
                    break
    finally:
        done = live.sdk.done_decision
        live.close()

    inference.set_progress(cid, turns=turns, cost_usd=round(cost, 4))
    tail = f"{turns} turns, ${cost:.2f} ({label})."
    saved = inference.read_command(cid).get("saved_skill")
    if done is not None:
        ok = done["success"] and (saved is not None or not learn)
        note = done["note"] or ("done" if done["success"] else "failed")
        extra = "" if not learn or saved else " No skill was saved."
        return inference.finish(cid, ok, f"{'Done' if ok else 'Not done'}: {note}.{extra} {tail} Playing the run now.")
    return inference.finish(cid, bool(saved), f"Run ended: {reason}. "
                                              + (f"Saved skill {saved}. " if saved else "") + tail)


def _plan_first(cid: str, cmd: dict, conn, adapter, label: str):
    """Try the command as a plan of saved skills: one model call, then the
    server runs the skills. Returns (cost, model turns, closed command or None);
    None means the step-by-step agent should take the command."""
    from llm_policy_maker import inference, learned_skills, planner

    robot = cmd.get("robot", "franka_panda")
    index = learned_skills.read_index(robot)
    if not planner.available_actions(set(index)):
        return 0.0, 0, None
    try:
        scene = planner.look(cmd)
    except planner.PlanError as exc:
        inference.say(cid, f"Planning skipped ({exc}); the step-by-step agent takes over.", role="system")
        return 0.0, 0, None
    if not scene["objects"]:
        return 0.0, 0, None
    try:
        with adapter.session():
            turn, raw = planner.request_plan(adapter, cmd["text"], scene, robot, index)
    except ProviderError as exc:
        return 0.0, 0, inference.finish(cid, False, f"The planning call failed: {exc}")
    cost = conn.prices.cost(turn.usage)
    inference.set_progress(cid, turns=1, cost_usd=round(cost, 4))
    tail = f"1 planning call, ${cost:.2f} ({label})."
    if turn.text:
        inference.say(cid, turn.text)
    if turn.stop == "refusal":
        return cost, 1, inference.finish(cid, False, "The model declined to plan this"
                                         + (f" ({turn.detail})" if turn.detail else "") + f". {tail}")
    if turn.stop == "max_tokens":
        return cost, 1, inference.finish(cid, False, f"The planning reply hit the output limit. {tail}")
    if raw is None:
        inference.say(cid, "The model returned no plan; the step-by-step agent takes over.", role="system")
        return cost, 1, None
    try:
        plan = planner.parse_plan(raw, scene["objects"], set(index), robot)
    except planner.PlanError as exc:
        return cost, 1, inference.finish(cid, False, f"The plan can't be run: {exc}. Nothing was moved. {tail}")
    if plan.unsupported:
        inference.say(cid, f"No saved skill covers this ({plan.unsupported}); the step-by-step agent takes over.",
                      role="system")
        return cost, 1, None
    return cost, 1, planner.run(cid, plan, tail)


def _call_tool(cid: str, live, call, learn: bool) -> dict:
    from llm_policy_maker import inference

    def result(text, is_error=False, images=()):
        return {"id": call.id, "text": _clip(text), "is_error": is_error, "images": list(images)}

    if call.input is None:
        return result("invalid tool input: arguments were not valid JSON", True)
    if call.name == "run_python":
        code = call.input.get("code")
        if not isinstance(code, str):
            return result("invalid run_python input: expected {code: string}", True)
        output, images = live.step(code)
        text = output["stdout"] + (f"\nERROR: {output['error']}" if output["error"] else "")
        text += f"\n[sim time used {output['sim_time_used_s']:.1f} s, remaining {output['sim_time_remaining_s']:.1f} s]"
        return result(text, output["error"] is not None, [img["source"]["data"] for img in images])
    if learn and call.name == "verify_skill":
        a = call.input
        try:
            out = inference.verify_skill(cid, a["source"], a["call"], a["target"], task_id=a["task"],
                                         receiver_iid=a.get("receiver") or None)
        except Exception as exc:  # noqa: BLE001 - bad source/ids go back to the model
            return result(f"verify_skill failed: {exc}", True)
        runs = "\n".join(f"- shift {r['dx_m']*100:+.0f}/{r['dy_m']*100:+.0f} cm, yaw {r['yaw_deg']:+.0f}°: "
                         f"{'PASS' if r['success'] else 'FAIL'} {r['reason']}"
                         + (f" (error: {r['error'][0]})" if r.get("error") else "") for r in out["runs"])
        return result(f"{out['passed']}/{out['trials']} passed (need 80%).\n{runs}")
    if learn and call.name == "save_skill":
        try:
            meta = inference.save_skill(cid, call.input["name"], call.input["doc"])
        except Exception as exc:  # noqa: BLE001
            return result(f"save_skill refused: {exc}", True)
        v = meta["verification"]
        return result(f"Saved {call.input['name']} ({v['passed']}/{v['trials']} verified).")
    return result(f"unknown tool {call.name}", True)
