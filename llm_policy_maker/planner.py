"""Planner: one model call turns a command into a short list of saved-skill
calls, which the server then runs with no further model calls.

Sits between Offline (a fixed phrase matcher, one skill per command) and the
full agent (the model writes robot code step by step, 20-35 calls). Used by
both agent modes of the Inference panel (user decision 2026-12-11):

  API          api_agent.py asks the connected model for a plan first
               (request_plan: one call with a single strict `submit_plan` tool).
  Claude Code  the watching session reads `inference scene <cid>` and submits
               a plan file with `inference plan <cid> --file plan.json`.

A plan is {"steps": [...], "unsupported": ""}. Each step is one action:

  pick_up(object)                       grasp, lift and hold; last step only
  place_at(object, xy)                  set it down centred on table (x, y)
  place_on(object, ref)                 on top of / into ref
  place_beside(object, ref, relation)   on the table beside ref; relation is
                                        left_of | right_of | in_front_of | behind | next_to
                                        (the robot's sides, tasks.RELATION_DIRS)

Actions map to the robot's saved learned skills (pick_any or pick_up,
place_at, place_on); an action whose skill isn't saved for the robot isn't
offered. place_beside has no skill of its own: before the step the table is
measured from the cameras again, `beside_spots` lists free spots on that side,
and the first one the open gripper can come down on without hitting anything
(PROBE_CODE: the SDK's own check_collision at four gripper turns; `pick_spot`)
goes to place_at. A place_at spot from the plan is probed the same way.

Every step leaves an end-state goal (tasks.check_goal); the run stops at the
first step that errors or misses its goal and reports it (user decision
2026-12-11: stop and report, no re-plan, no hand-over). A plan that sets
"unsupported" (no saved skill covers the command) hands the command to the
full agent instead.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math

from llm_policy_maker.agent.providers import ToolSpec
from llm_policy_maker.agent.tasks import RELATION_DIRS, RELATION_WORDS, RELATIONS

ACTIONS = ("pick_up", "place_at", "place_on", "place_beside")
MAX_STEPS = 8
STEP_SIM_S = 30.0      # sim budget per step: what one skill gets when run alone
BESIDE_GAP_M = 0.03    # place_beside aims for this gap between the two footprints
CLEAR_M = 0.015        # a placed object keeps this far from every other object
EDGE_MARGIN_M = 0.03   # ... and this far inside the table edge
BESIDE_EXTRA_M = (0.0, 0.02, 0.04, 0.06)  # place_beside tries the gap, then this much farther out

SUBMIT_PLAN = ToolSpec(
    "submit_plan",
    "Return the plan for the user's command. Call this exactly once.",
    {"steps": {"type": "array", "description": "The actions, in the order they run. Empty when `unsupported` is set.",
               "items": {"type": "object", "additionalProperties": False,
                         "required": ["action", "object", "ref", "relation", "xy"],
                         "properties": {
                             "action": {"type": "string", "enum": list(ACTIONS)},
                             "object": {"type": "string", "description": "Name of the object to move, as listed."},
                             "ref": {"type": "string", "description": "place_on / place_beside: the other object's "
                                                                      "name. Otherwise an empty string."},
                             "relation": {"type": "string", "enum": ["", *RELATIONS],
                                          "description": "place_beside only. Otherwise an empty string."},
                             "xy": {"type": "array", "items": {"type": "number"},
                                    "description": "place_at only: [x, y] in meters. Otherwise an empty list."}}}},
     "unsupported": {"type": "string", "description": "Empty when the steps carry out the whole command. Otherwise one "
                                                      "sentence saying why these actions can't."}})

# Runs inside the agent interpreter (camera measurements only, like a skill).
PERCEIVE_CODE = '''
import json as _json
_rows = []
for _o in objects():
    if not _o.get("movable"):
        continue
    try:
        _m = measure(_o["name"])
    except Exception:
        _e = [float(_v) for _v in _o["extents"]]
        _m = {"width_m": min(_e[:2]), "length_m": max(_e[:2]), "height_m": _e[2], "mass_g": None}
    _rows.append({"name": _o["name"], "xy": [round(float(_v), 4) for _v in _o["centroid"][:2]],
                  "width_m": _m["width_m"], "length_m": _m["length_m"], "height_m": _m["height_m"],
                  "mass_g": _m["mass_g"]})
print("SCENE " + _json.dumps(_rows))
'''

# Later steps start from home: the arm is then out of the cameras' way for the measurement, and
# the next approach doesn't sweep over what was just placed.
HOME_CODE = "try:\n    home()\nexcept MotionRefused:\n    pass\n"

# Which of the candidate spots can the open gripper come down on? A place skill sets the object
# down with the gripper turned however its grasp turned it, which isn't known beforehand, so four
# turns are tried per spot (a tall neighbour is hit by the hand or wrist at some of them). Prints
# one row per spot, stopping at the first spot clear at every reachable turn. Runs as a recorded
# step, so a replay repeats the same IK calls. {spots}: [[x, y], ...]; {height}: object height (m).
PROBE_CODE = '''
import json as _json, math as _math
_q = observe()["tcp"]["quat"]
_z = {table_z} + max({height} - 0.025, profile()["tcp_to_fingertip_m"] + 0.004)
_probe = []
for _x, _y in {spots}:
    _clear, _reached, _why = 0, 0, None
    for _yaw in (0.0, _math.pi / 4, -_math.pi / 4, _math.pi / 2):
        _path = [{{"t": 4.0, "pos": [_x, _y, _z + 0.12], "quat": _q, "yaw": _yaw}},
                 {{"t": 6.0, "pos": [_x, _y, _z], "quat": _q, "yaw": _yaw}}]
        try:
            _res = check_collision(_path)
        except MotionRefused:
            continue  # this turn of the wrist can't reach the spot: says nothing about obstacles
        _reached += 1
        if _res["ok"]:
            _clear += 1
        else:
            _why = _why or _res["reason"]
    _probe.append({{"xy": [_x, _y], "clear": _clear, "reached": _reached, "why": _why}})
    if _reached and _clear == _reached:
        break
print("PROBE " + _json.dumps(_probe))
'''


class PlanError(Exception):
    """The plan (or one step of it) can't be run; the message is shown in the chat."""


@dataclass
class Step:
    action: str
    object: str                 # display name, e.g. "cube #2"
    iid: str
    ref: str | None = None
    ref_iid: str | None = None
    relation: str | None = None
    xy: tuple[float, float] | None = None

    def describe(self) -> str:
        if self.action == "pick_up":
            return f"pick up {self.object}"
        if self.action == "place_at":
            return f"put {self.object} at ({self.xy[0]:.2f}, {self.xy[1]:.2f})"
        if self.action == "place_on":
            return f"put {self.object} on {self.ref}"
        return f"put {self.object} {RELATION_WORDS[self.relation]} {self.ref}"


@dataclass
class Plan:
    steps: list[Step]
    unsupported: str = ""


# ------------------------------------------------------------------ geometry
def _table_half() -> tuple[float, float]:
    from sim.chem_scene_builder import TABLE_TOP_SIZE
    return float(TABLE_TOP_SIZE[0]), float(TABLE_TOP_SIZE[1])


def _base_xy(robot: str) -> tuple[float, float]:
    from llm_policy_maker.scenes import SCENES
    pos = SCENES["upload_bench"].mounts[robot].pos
    return float(pos[0]), float(pos[1])


def _reach(robot: str):
    """((base_x, base_y), radius) the robot reaches pointing down, or None when unmeasured."""
    from llm_policy_maker.learned_skills import _reach as reach
    return reach(robot)


def _radius(obj: dict) -> float:
    return max(float(obj.get("length_m") or 0.0), 0.02) / 2


def spot_problem(xy, obj: dict, others: list[dict], robot: str) -> str | None:
    """Why `obj` can't be set down centred on xy; None when the spot is free.
    obj / others: scene rows ({name, xy, length_m}); `others` excludes obj."""
    x, y = float(xy[0]), float(xy[1])
    r = _radius(obj)
    half_x, half_y = _table_half()
    if abs(x) + r > half_x - EDGE_MARGIN_M or abs(y) + r > half_y - EDGE_MARGIN_M:
        return "it is off the table or too close to its edge"
    reach = _reach(robot)
    if reach is not None and math.hypot(x - reach[0][0], y - reach[0][1]) > reach[1]:
        return "it is beyond the robot's reach"
    for other in others:
        if math.hypot(x - other["xy"][0], y - other["xy"][1]) < r + _radius(other) + CLEAR_M:
            return f"{other['name']} is in the way"
    return None


def beside_spots(obj: dict, ref: dict, relation: str, others: list[dict], robot: str) -> list[tuple[float, float]]:
    """Free spots for `obj` on the stated side of `ref` (the robot's sides), best first:
    BESIDE_GAP_M from it straight on that side, then up to 30 degrees off-axis, then farther out.
    Free = on the table, within reach, footprints clear of every other object.
    `others`: every other object on the table (not obj; ref may be included)."""
    others = [o for o in others if o["name"] != obj["name"]]
    if not any(o["name"] == ref["name"] for o in others):
        others = [*others, ref]
    base = _radius(obj) + _radius(ref) + BESIDE_GAP_M
    if relation in RELATION_DIRS:
        ax = math.atan2(RELATION_DIRS[relation][1], RELATION_DIRS[relation][0])
        angles = [ax + math.radians(d) for d in (0, 15, -15, 30, -30)]
    elif relation == "next_to":
        # any side: the one that needs the shortest carry first
        angles = sorted((math.radians(d) for d in range(0, 360, 45)),
                        key=lambda a: math.hypot(ref["xy"][0] + base * math.cos(a) - obj["xy"][0],
                                                 ref["xy"][1] + base * math.sin(a) - obj["xy"][1]))
    else:
        raise PlanError(f"unknown relation {relation!r}")
    spots, why = [], ""
    for extra in BESIDE_EXTRA_M:
        for a in angles:
            xy = (ref["xy"][0] + (base + extra) * math.cos(a), ref["xy"][1] + (base + extra) * math.sin(a))
            problem = spot_problem(xy, obj, others, robot)
            if problem is None:
                spots.append((round(xy[0], 4), round(xy[1], 4)))
            why = why or problem or ""
    if not spots:
        raise PlanError(f"no free spot {RELATION_WORDS[relation]} {ref['name']} for {obj['name']} ({why})")
    return spots


def beside_xy(obj: dict, ref: dict, relation: str, others: list[dict], robot: str) -> tuple[float, float]:
    """The preferred free spot (beside_spots[0])."""
    return beside_spots(obj, ref, relation, others, robot)[0]


# ------------------------------------------------------------------ the plan
def available_actions(skills: set[str]) -> dict[str, str]:
    """action -> the saved skill that carries it out, for this robot's skill set."""
    out = {}
    pick = "pick_any" if "pick_any" in skills else "pick_up" if "pick_up" in skills else None
    if pick:
        out["pick_up"] = pick
    if "place_at" in skills:
        out["place_at"] = out["place_beside"] = "place_at"
    if "place_on" in skills:
        out["place_on"] = "place_on"
    return out


def parse_plan(raw, objects: list[dict], skills: set[str], robot: str) -> Plan:
    """Validate a submitted plan against the table (`objects`: scene rows with iid) and the
    robot's saved skills. Raises PlanError with a message for the chat."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise PlanError(f"the plan isn't valid JSON ({exc})") from exc
    if not isinstance(raw, dict):
        raise PlanError("the plan must be an object with `steps`")
    unsupported = str(raw.get("unsupported") or "").strip()
    steps_in = raw.get("steps") or []
    if unsupported:
        return Plan([], unsupported)
    if not isinstance(steps_in, list) or not steps_in:
        raise PlanError("the plan has no steps")
    if len(steps_in) > MAX_STEPS:
        raise PlanError(f"the plan has {len(steps_in)} steps; at most {MAX_STEPS} run in one command")
    actions = available_actions(skills)
    by_name = {o["name"].casefold(): o for o in objects}
    by_iid = {o["iid"]: o for o in objects}

    def find(value, what, n):
        key = str(value or "").strip()
        obj = by_iid.get(key) or by_name.get(key.casefold())
        if obj is None:
            known = ", ".join(o["name"] for o in objects) or "none"
            raise PlanError(f"step {n}: {what} '{key}' isn't on the table as the cameras see it (objects: {known})")
        return obj

    steps = []
    for n, s in enumerate(steps_in, 1):
        if not isinstance(s, dict):
            raise PlanError(f"step {n} isn't an object")
        action = s.get("action")
        if action not in ACTIONS:
            raise PlanError(f"step {n}: unknown action {action!r}")
        if action not in actions:
            raise PlanError(f"step {n}: {robot} has no saved skill for {action}")
        obj = find(s.get("object"), "object", n)
        step = Step(action, obj["name"], obj["iid"])
        if action == "pick_up":
            if n != len(steps_in):
                raise PlanError(f"step {n}: pick_up must be the last step (the arm ends holding the object; "
                                "the place actions pick the object themselves)")
        elif action == "place_at":
            xy = s.get("xy")
            if (not isinstance(xy, (list, tuple)) or len(xy) != 2
                    or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in xy)):
                raise PlanError(f"step {n}: place_at needs xy = [x, y] in meters")
            problem = spot_problem(xy, obj, [], robot)  # table and reach; neighbours are checked at run time
            if problem:
                raise PlanError(f"step {n}: can't put {obj['name']} at ({xy[0]:.2f}, {xy[1]:.2f}): {problem}")
            step.xy = (float(xy[0]), float(xy[1]))
        else:
            ref = find(s.get("ref"), "reference object", n)
            if ref["iid"] == obj["iid"]:
                raise PlanError(f"step {n}: {obj['name']} can't be placed relative to itself")
            step.ref, step.ref_iid = ref["name"], ref["iid"]
            if action == "place_beside":
                if s.get("relation") not in RELATIONS:
                    raise PlanError(f"step {n}: place_beside needs a relation, one of {', '.join(RELATIONS)}")
                step.relation = s["relation"]
        steps.append(step)
    return Plan(steps)


def goal_of(step: Step) -> dict:
    """The end state a step should leave (tasks.check_goal)."""
    if step.action == "pick_up":
        return {"type": "held", "iid": step.iid}
    if step.action == "place_at":
        return {"type": "at", "iid": step.iid, "xy": list(step.xy)}
    if step.action == "place_on":
        return {"type": "on", "iid": step.iid, "ref": step.ref_iid}
    return {"type": "beside", "iid": step.iid, "ref": step.ref_iid, "relation": step.relation}


def goals_of(plan: Plan) -> list[dict]:
    """What must hold when the whole plan has run: each moved object's last goal. A goal whose
    object or reference is moved again by a later step is dropped (it was checked when its own
    step ran)."""
    goals: list[dict] = []
    for step in plan.steps:
        goals = [g for g in goals if step.iid not in (g["iid"], g.get("ref"))]
        goals.append(goal_of(step))
    return goals


# -------------------------------------------------------------- perception
def _scene_rows(stdout: str) -> list[dict]:
    line = next((l for l in reversed(stdout.splitlines()) if l.startswith("SCENE ")), None)
    if line is None:
        raise PlanError("couldn't measure the table from the cameras")
    return json.loads(line[len("SCENE "):])


def look(cmd: dict) -> dict:
    """Measure a command's table from the cameras before any session exists.
    Returns {"objects": [{iid, name, xy, width_m, length_m, height_m, mass_g}],
    "hidden": [names the cameras don't see], "images": [base64 png of the two fixed cameras]}."""
    from llm_policy_maker.agent.interpreter import Interpreter
    from llm_policy_maker.agent.sdk import AgentSDK
    from llm_policy_maker.agent.sim_env import AgentEnv

    env = AgentEnv(bench=cmd["bench"], robot_id=cmd.get("robot", "franka_panda"))
    try:
        sdk = AgentSDK(env, memory_writes=False, capture_images=True)
        out = Interpreter(sdk, library_source="").run(PERCEIVE_CODE)
        if out["error"]:
            raise PlanError("couldn't measure the table: " + out["error"].strip().splitlines()[-1])
        rows = _scene_rows(out["stdout"])
        sdk.images.clear()
        sdk.observe()
        images = [img["source"]["data"] for img in sdk.images][:2]  # cam_left, cam_right
    finally:
        env.close()
    iids = {o["name"]: o["iid"] for o in cmd["objects"]}
    objects = [{**r, "iid": iids[r["name"]]} for r in rows if r["name"] in iids]
    seen = {r["name"] for r in rows}
    return {"objects": objects, "hidden": [n for n in iids if n not in seen], "images": images}


# ------------------------------------------------------------------ prompts
def system_prompt(robot: str, index: dict) -> str:
    """index: learned_skills.read_index(robot)."""
    from llm_policy_maker import profiles
    from llm_policy_maker.learned_skills import describe_accepts

    actions = available_actions(set(index))
    prof = profiles.get(robot).as_dict()
    bx, by = _base_xy(robot)
    half_x, half_y = _table_half()
    reach = _reach(robot)
    lines = []
    if "pick_up" in actions:
        lines.append("- pick_up(object): grasp the object, lift it and hold it. Only as the last step: the arm "
                     "ends holding the object.")
    if "place_at" in actions:
        lines.append("- place_at(object, xy): pick the object up and set it down with its centre at table "
                     "coordinates xy = [x, y].")
        lines.append("- place_beside(object, ref, relation): pick the object up and set it down on the table "
                     f"beside ref. relation: {', '.join(RELATIONS)}. A free spot about "
                     f"{BESIDE_GAP_M * 100:.0f} cm from ref is chosen when the step runs, from fresh camera "
                     "measurements, so prefer this to working out coordinates yourself.")
    if "place_on" in actions:
        lines.append("- place_on(object, ref): pick the object up and put it on top of ref, or into ref's cavity "
                     "(a ball into a cup).")
    skills = []
    for name in sorted(set(actions.values())):
        meta = index[name]
        limit = f" Only for objects with {describe_accepts(meta['accepts'])}." if meta.get("accepts") else ""
        v = meta.get("verification") or {}
        doc = str(meta.get("doc", "")).rstrip(". ") + "."
        skills.append(f"- {name}: {doc}{limit} Verified {v.get('passed')}/{v.get('trials')}.")
    return (
        f"You plan for a robot ({robot}, {prof.get('end_effector')}) working at a table in a physics simulation. "
        "You do not control the robot. You choose from a few actions; each one runs a saved, verified skill "
        "with no further help from you. Return your plan by calling submit_plan once.\n\n"
        "Actions:\n" + "\n".join(lines) + "\n"
        "Every place action picks the object up itself, so never put pick_up before one.\n\n"
        "The saved skills behind these actions, with what each can handle:\n" + "\n".join(skills) + "\n\n"
        "Frame (meters, z up): the table top is centred on the origin and spans x in "
        f"[{-half_x:.2f}, {half_x:.2f}], y in [{-half_y:.2f}, {half_y:.2f}]. The robot's base is at "
        f"({bx:.2f}, {by:.2f}) and it faces +x. Sides are the robot's: left is +y, right is -y, in front of "
        "means nearer the robot (-x), behind means farther from it (+x)."
        + (f" The robot reaches about {reach[1]:.2f} m from its base." if reach else "") + "\n\n"
        f"Steps run in order, at most {MAX_STEPS}, and each starts from where the previous one left the "
        "objects. The run stops at the first step that fails. Use the object names exactly as listed. Leave "
        f"at least {CLEAR_M * 100:.0f} cm between footprints when you give coordinates (treat each object as "
        "a circle whose diameter is its length). To sort or group objects, keep one object of each group "
        "where it is and place the others beside it, or move groups to clear areas.\n\n"
        "If these actions can't carry out the whole command (it needs pushing, pouring, opening, a tool, an "
        "object that isn't listed, or an object outside a skill's limits), return no steps and say why in "
        "`unsupported`; another agent then takes over the whole command, so don't plan part of it. "
        "Otherwise leave `unsupported` empty.")


def user_text(text: str, scene: dict) -> str:
    rows = []
    for o in scene["objects"]:
        mass = "unknown mass" if o.get("mass_g") is None else f"{o['mass_g']:.0f} g"
        rows.append(f"- {o['name']}: centre ({o['xy'][0]:.3f}, {o['xy'][1]:.3f}), footprint "
                    f"{o['width_m'] * 1000:.0f} x {o['length_m'] * 1000:.0f} mm, height "
                    f"{o['height_m'] * 1000:.0f} mm, {mass}")
    hidden = (f"\nOn the table but not visible to the cameras (can't be used): {', '.join(scene['hidden'])}"
              if scene.get("hidden") else "")
    return (f"Command from the user: {text}\n\nObjects on the table, measured from the cameras "
            f"(the images are the robot's left and right cameras):\n" + ("\n".join(rows) or "- none") + hidden)


def request_plan(adapter, text: str, scene: dict, robot: str, index: dict):
    """The one planning call. Returns (turn, raw plan dict or None when the model called no tool
    or sent arguments that weren't valid JSON). ProviderError passes through."""
    history = [{"role": "user", "text": user_text(text, scene), "images": list(scene["images"])}]
    turn = adapter.turn(system_prompt(robot, index), history, [SUBMIT_PLAN])
    call = next((c for c in turn.tool_calls if c.name == SUBMIT_PLAN.name), None)
    return turn, (call.input if call is not None else None)


# ---------------------------------------------------------------- execution
def pick_spot(rows: list[dict]) -> tuple[list[float] | None, bool, str]:
    """Choose from PROBE_CODE's rows (in preference order): the first spot clear at every gripper
    turn; failing that, the one clear at the most turns (the grasp may or may not turn the gripper
    the wrong way: `tight` is then True). Returns (xy or None, tight, why the best spots failed)."""
    why = next((r["why"] for r in rows if r["why"]), None) or "out of reach"
    for r in rows:
        if r["reached"] and r["clear"] == r["reached"]:
            return r["xy"], False, ""
    best = max(rows, key=lambda r: r["clear"], default=None)
    if best is None or best["clear"] == 0:
        return None, False, why
    return best["xy"], True, why


def _step_code(step: Step, live, actions: dict[str, str], robot: str, first: bool, say=lambda text: None) -> str:
    """The skill call one step runs in the session. Before it, as recorded steps of their own:
    the arm goes home (later steps), and a place step measures the table from the cameras and
    probes its candidate spots, so the spot is chosen from where things are now."""
    from llm_policy_maker.agent.tasks import TABLE_Z

    if not first:
        live.step(HOME_CODE)
    xy = step.xy
    if step.action in ("place_at", "place_beside"):
        out, _ = live.step(PERCEIVE_CODE)
        if out["error"]:
            raise PlanError("couldn't measure the table: " + out["error"].strip().splitlines()[-1])
        rows = {r["name"]: r for r in _scene_rows(out["stdout"])}
        obj = rows.get(step.object)
        if obj is None:
            raise PlanError(f"the cameras can't see {step.object}")
        others = [r for r in rows.values() if r["name"] != step.object]
        if step.action == "place_beside":
            ref = rows.get(step.ref)
            if ref is None:
                raise PlanError(f"the cameras can't see {step.ref}")
            spots = beside_spots(obj, ref, step.relation, others, robot)
            where = f"{RELATION_WORDS[step.relation]} {step.ref}"
        else:
            problem = spot_problem(xy, obj, others, robot)
            if problem:
                raise PlanError(f"can't put {step.object} at ({xy[0]:.2f}, {xy[1]:.2f}): {problem}")
            spots, where = [tuple(xy)], f"at ({xy[0]:.2f}, {xy[1]:.2f})"
        out, _ = live.step(PROBE_CODE.format(spots=[list(s) for s in spots], height=round(obj["height_m"], 4),
                                             table_z=TABLE_Z))
        if out["error"]:
            raise PlanError("the gripper-clearance check failed: " + out["error"].strip().splitlines()[-1])
        line = next((l for l in reversed(out["stdout"].splitlines()) if l.startswith("PROBE ")), None)
        if line is None:
            raise PlanError("the gripper-clearance check gave no answer")
        xy, tight, why = pick_spot(json.loads(line[len("PROBE "):]))
        for body, name in live.env.object_names.items():  # "bench_1a2b3c4d" -> "bottle"
            why = why.replace(body, name)
        if xy is None:
            raise PlanError(f"the gripper can't set {step.object} down {where} ({why})")
        if tight:
            say(f"Tight spot for {step.object}: the gripper clears its neighbours only at some angles ({why}).")
    skill = actions[step.action]
    if step.action == "pick_up":
        call = f"{skill}({step.object!r})"
    elif step.action == "place_on":
        call = f"{skill}({step.object!r}, {step.ref!r})"
    else:
        call = f"{skill}({step.object!r}, [{xy[0]:.4f}, {xy[1]:.4f}])"
    return f"result = {call}"


def run(cid: str, plan: Plan, tail: str = "") -> dict:
    """Run a validated plan on the command's table and close the command.
    `tail` is appended to the closing message (e.g. the planning call's cost)."""
    from llm_policy_maker import inference
    try:
        return _run(cid, plan, tail)
    except Exception as exc:  # noqa: BLE001 - never leave a command stuck "running"
        return inference.finish(cid, False, f"The plan run crashed: {type(exc).__name__}: {exc}. {tail}".strip())


def _run(cid: str, plan: Plan, tail: str) -> dict:
    from llm_policy_maker import inference, learned_skills
    from llm_policy_maker.agent.drive import LiveSession
    from llm_policy_maker.agent.tasks import check_goal

    cmd = inference.read_command(cid)
    robot = cmd.get("robot", "franka_panda")
    actions = available_actions(set(learned_skills.read_index(robot)))
    n = len(plan.steps)
    inference.say(cid, "Plan: " + " ".join(f"{i}. {s.describe()}." for i, s in enumerate(plan.steps, 1)))
    inference.start(cid, task_id="plan", goals=goals_of(plan), max_sim_seconds=STEP_SIM_S * n)
    live = LiveSession(inference.session_dir(cid))
    failure = None
    try:
        for i, step in enumerate(plan.steps, 1):
            inference.set_progress(cid, step=i, steps=n)
            if n > 1:
                inference.say(cid, f"Step {i} of {n}: {step.describe()}.", role="system")
            try:
                code = _step_code(step, live, actions, robot, first=i == 1,
                                  say=lambda text: inference.say(cid, text, role="system"))
            except PlanError as exc:
                failure = (i, str(exc))
                break
            out, _ = live.step(code)
            if out["error"]:
                failure = (i, out["error"].strip().splitlines()[-1])
                break
            ok, reason, _ = check_goal(live.env, goal_of(step))
            if not ok:
                failure = (i, f"the skill ran but its check failed ({reason})")
                break
        sim_s = float(live.env.data.time - live.env.start_time)
    finally:
        live.close()

    def verdict(check):
        if failure is not None:
            i, why = failure
            before = ("No step had finished" if n > 1 else "It did not finish") if i == 1 \
                else f"{i - 1} of {n} steps had finished"
            return False, (f"Stopped at step {i} of {n} ({plan.steps[i - 1].describe()}): {why}. {before}; "
                           f"the objects stay where they are now. {tail}").strip()
        if not (check or {}).get("success"):
            return False, (f"All {n} steps ran but the final check failed: {(check or {}).get('reason')}. "
                           f"{tail}").strip()
        return True, (f"Done: {n} step{'s' if n != 1 else ''} with saved skills, {check['reason']}, "
                      f"{sim_s:.0f} s of sim, no model calls while moving. {tail} Playing the run now.").replace("  ", " ")
    return inference.finish(cid, True, verdict)


# ------------------------------------------------- Claude Code session path
def brief(cid: str) -> dict:
    """What a Claude Code session needs to write a plan for a command (`inference scene <cid>`):
    the same instructions and table the API planner gets, with the camera images saved as files.
    The measured table is kept on the command for `submit`."""
    import base64

    from llm_policy_maker import inference, learned_skills

    cmd = inference.read_command(cid)
    robot = cmd.get("robot", "franka_panda")
    index = learned_skills.read_index(robot)
    if not available_actions(set(index)):
        raise PlanError(f"{robot} has no saved skills to plan with; drive the command step by step")
    scene = look(cmd)
    folder = inference.session_dir(cid).parent / "scene"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for cam, data in zip(("cam_left", "cam_right"), scene["images"]):
        path = folder / f"{cam}.png"
        path.write_bytes(base64.b64decode(data))
        paths.append(str(path.resolve()))
    inference.attach(cid, scene_objects=scene["objects"])
    return {"instructions": system_prompt(robot, index), "command": user_text(cmd["text"], scene),
            "images": paths,
            "plan_format": {"steps": [{"action": "place_beside", "object": "<name>", "ref": "<name>",
                                       "relation": "left_of"},
                                      {"action": "place_at", "object": "<name>", "xy": [0.0, 0.0]}],
                            "unsupported": ""},
            "submit": f"python -m llm_policy_maker.inference plan {cid} --file plan.json"}


def submit(cid: str, raw) -> dict:
    """Validate a plan written by a Claude Code session and run it (`inference plan <cid>`).
    PlanError leaves the command open, so the session can fix the plan or drive it step by step."""
    from llm_policy_maker import inference, learned_skills

    cmd = inference.read_command(cid)
    if cmd["status"] != "running":
        raise PlanError(f"command is {cmd['status']}, not running")
    robot = cmd.get("robot", "franka_panda")
    objects = cmd.get("scene_objects") or look(cmd)["objects"]
    plan = parse_plan(raw, objects, set(learned_skills.read_index(robot)), robot)
    if plan.unsupported:
        raise PlanError("the plan says no saved skill covers the command; drive it step by step instead "
                        "(inference start / agent.drive step / inference finish)")
    return run(cid, plan)
