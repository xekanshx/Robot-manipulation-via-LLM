"""Offline inference: run a command with the saved learned skills, no LLM.

The browser's Inference panel has an "Offline" switch. With it on, a command
skips the coding agent entirely: a fixed rule-based parser maps the text to
one saved skill and its arguments, the server runs that skill in the sim, and
the browser plays the replay. Anything the parser or the saved skills can't
cover fails at once with a message telling the user to switch Offline off and
send the command to an agent.

What the parser understands (user decision 2026-12-10: offline = saved skills only):
  pick / pick up / lift / grab / grasp / take <object>   -> pick_any(name) (general grasp with retries),
                                                           or pick_up(name) if pick_any isn't saved
  place / put / move / set / bring <object> [at the target] -> place_at(name, PLACE_TARGET_XY)
  put / place ... <object> on / onto / on top of / in / into / inside <other>
                                                        -> place_on(name, other), once place_on is saved
  ("pick up X and place it ..." counts as a place command)
Objects are named by their display name or a class word (cube/box/block,
mug/cup, ...), optionally qualified by "#2", "2", "first"/"second", or
"nearest"/"farthest" (from the robot base). With several matches and no
qualifier, the one nearest the robot is used and the reply says so.
Other relations (next to, under, behind ...) and coordinates have no saved
skill yet, so they are refused.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re

ROBOT_BASE_XY = (-0.85, 0.0)  # Panda mount on the upload bench (scenes/__init__.py)

PLACE_VERBS = ("place", "put", "move", "set", "bring", "drop", "stack", "insert", "transfer")
PICK_VERBS = ("pick", "lift", "grab", "grasp", "take", "raise", "hold")
# Class words: each group matches any object whose name contains one of its words.
SYNONYMS = (("cube", "box", "block", "brick"), ("mug", "cup"), ("hammer",), ("bottle",), ("ball", "sphere"))
# Longer phrases first: "in front of" must not match as "in".
RELATIONS = re.compile(r"\b(on top of|in front of|next to|left of|right of|onto|into|inside|on|in|beside|near|"
                       r"under|behind|between)\b")
ON_RELATIONS = ("on top of", "on", "onto", "into", "inside", "in")  # place_on
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "one": 1, "two": 2, "three": 3}


class OfflineUnsupported(Exception):
    """The command needs something the saved skills can't do."""


@dataclass
class Plan:
    skill: str
    code: str           # the line the sim runs
    task_id: str        # checker: "lift" for pick_up, "place_at" for place_at, "place_on" for place_on
    target_iid: str
    target_name: str
    note: str           # how the object was chosen, shown in the reply
    receiver_iid: str | None = None  # place_on: the object it goes on/in


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z]+|\d+", text.lower())


def _name_words(name: str) -> set[str]:
    words = {w for w in re.findall(r"[a-z]+", name.lower()) if w != "agent"}
    for group in SYNONYMS:
        if words & set(group):
            words |= set(group)
    return words


def _number(name: str) -> int | None:
    m = re.search(r"#\s*(\d+)\s*$", name)
    return int(m.group(1)) if m else None


def _dist(obj: dict) -> float:
    return math.hypot(obj["xy"][0] - ROBOT_BASE_XY[0], obj["xy"][1] - ROBOT_BASE_XY[1])


def _pick_object(clause: str, objects: list[dict]) -> tuple[dict, str]:
    words = _words(clause)
    wset = set(words)
    matches = [o for o in objects if _name_words(o["name"]) & wset]
    if not matches:
        known = ", ".join(o["name"] for o in objects) or "none"
        raise OfflineUnsupported(f"no object on the table matches this command (objects: {known})")
    if len(matches) == 1:
        return matches[0], ""
    # qualifiers: "#2" / "cube 2" / "second"
    m = re.search(r"#\s*(\d+)", clause)
    num = int(m.group(1)) if m else None
    if num is None:
        for i, w in enumerate(words):
            if w in ORDINALS and (i + 1 >= len(words) or not words[i + 1].isdigit()):
                num = ORDINALS[w]
            elif w.isdigit() and i > 0 and _name_words(words[i - 1]) & _name_words(matches[0]["name"]):
                num = int(w)
    if num is not None:
        hit = [o for o in matches if _number(o["name"]) == num]
        if not hit:
            raise OfflineUnsupported(f"there is no object #{num} of that kind on the table")
        return hit[0], ""
    ranked = sorted(matches, key=_dist)
    if wset & {"farthest", "furthest"}:
        return ranked[-1], f"{ranked[-1]['name']} is the farthest from the robot"
    if wset & {"nearest", "closest"}:
        return ranked[0], f"{ranked[0]['name']} is the nearest to the robot"
    return ranked[0], (f"{len(matches)} objects match, so I used the one nearest the robot, "
                       f"{ranked[0]['name']}")


def plan(text: str, objects: list[dict], skills: set[str]) -> Plan:
    """objects: [{iid, name, xy}]. skills: names of saved learned skills."""
    t = " " + text.lower().strip() + " "
    words = _words(t)
    place = any(w in PLACE_VERBS for w in words)
    pick = any(w in PICK_VERBS for w in words)
    if not (place or pick):
        raise OfflineUnsupported("no saved skill matches this command (offline understands pick up and place)")

    if place:
        # Text after the place verb holds the destination; the object is named before it.
        first = min(i for i, w in enumerate(words) if w in PLACE_VERBS)
        verb = words[first]
        idx = t.find(verb)
        before, after = t[:idx], t[idx + len(verb):]
        dest = after
        if re.search(r"-?\d+(\.\d+)?\s*(m|cm|mm)?\s*,\s*-?\d", after):
            raise OfflineUnsupported("placing at coordinates has no saved skill")
        if "target" not in after:
            rel = RELATIONS.search(after)
            if rel and rel.group(1) in ON_RELATIONS and "place_on" in skills:
                return _plan_place_on(before, after, rel, objects)
            if rel:
                raise OfflineUnsupported(f"placing '{rel.group(1)}' another object has no saved skill "
                                         + ("(place_on covers on/onto/into/inside)" if "place_on" in skills
                                            else "(only place_at the target spot is saved)"))
        if "place_at" not in skills:
            raise OfflineUnsupported("the place_at skill isn't saved")
        # Object: named after the verb ("place the cube ...") unless that's just "it".
        obj_clause = RELATIONS.split(dest)[0] if dest.strip() else ""
        source = obj_clause if any(_name_words(o["name"]) & set(_words(obj_clause)) for o in objects) else before
        obj, note = _pick_object(source, objects)
        if "target" not in after:
            note = (note + "; " if note else "") + "no destination given, so it goes to the target spot"
        from llm_policy_maker.agent.tasks import PLACE_TARGET_XY
        size = lambda o: o.get("size", 0.06)
        for other in objects:
            d = math.hypot(other["xy"][0] - PLACE_TARGET_XY[0], other["xy"][1] - PLACE_TARGET_XY[1])
            if other["iid"] != obj["iid"] and d < (size(other) + size(obj)) / 2 + 0.01:
                raise OfflineUnsupported(f"the target spot is occupied by {other['name']}")
        return Plan("place_at", f"result = place_at({obj['name']!r}, {list(PLACE_TARGET_XY)!r})", "place_at",
                    obj["iid"], obj["name"], note)

    skill = "pick_any" if "pick_any" in skills else "pick_up" if "pick_up" in skills else None
    if skill is None:
        raise OfflineUnsupported("the pick_up skill isn't saved")
    obj, note = _pick_object(t, objects)
    return Plan(skill, f"result = {skill}({obj['name']!r})", "lift", obj["iid"], obj["name"], note)


def _plan_place_on(before: str, after: str, rel, objects: list[dict]) -> Plan:
    """"put the ball in the glass": object named between the verb and the
    relation (or before the verb, "pick up the ball and put it in ..."),
    receiver after the relation."""
    obj_clause = after[:rel.start()]
    source = obj_clause if any(_name_words(o["name"]) & set(_words(obj_clause)) for o in objects) else before
    obj, note = _pick_object(source, objects)
    rest = [o for o in objects if o["iid"] != obj["iid"]]
    receiver, rnote = _pick_object(after[rel.end():], rest)
    note = "; ".join(n for n in (note, rnote) if n)
    return Plan("place_on", f"result = place_on({obj['name']!r}, {receiver['name']!r})", "place_on",
                obj["iid"], obj["name"], note, receiver_iid=receiver["iid"])


def bench_objects(cmd: dict) -> list[dict]:
    """The command's table snapshot as [{iid, name, xy}]."""
    names = {o["iid"]: o["name"] for o in cmd["objects"]}
    out = []
    for inst in cmd["bench"]:
        pos = (inst.get("settled") or {}).get("pos")
        xy = (pos[0], pos[1]) if pos else (inst["placement"]["x_mm"] / 1000, inst["placement"]["y_mm"] / 1000)
        out.append({"iid": inst["iid"], "name": names[inst["iid"]], "xy": xy,
                    "size": inst["placement"]["size_mm"] / 1000})
    return out


def run(cid: str) -> dict:
    """Plan and run one offline command end to end; always closes it."""
    from llm_policy_maker import inference
    try:
        return _run(cid)
    except Exception as exc:  # noqa: BLE001 - never leave a command stuck "running"
        return inference.finish(cid, False, f"Offline run crashed: {exc}. Switch Offline off to connect to an agent.")


def _run(cid: str) -> dict:
    from llm_policy_maker import inference, learned_skills
    from llm_policy_maker.agent.drive import step_session

    cmd = inference.read_command(cid)
    try:
        p = plan(cmd["text"], bench_objects(cmd), set(learned_skills.read_index(cmd.get("robot", "franka_panda"))))
    except OfflineUnsupported as exc:
        return inference.finish(cid, False, f"Can't do this offline: {exc}. "
                                            "Switch Offline off to connect to an agent.")
    inference.say(cid, f"Offline: running saved skill {p.skill} on {p.target_name}"
                       + (f" ({p.note})." if p.note else "."))
    try:
        inference.start(cid, task_id=p.task_id, target_iid=p.target_iid, receiver_iid=p.receiver_iid)
        out = step_session(inference.session_dir(cid), p.code + "\ndone(True, 'offline skill run')")
    except Exception as exc:  # noqa: BLE001 - any failure closes the command with its reason
        return inference.finish(cid, False, f"Offline run failed to start: {exc}. "
                                            "Switch Offline off to connect to an agent.")
    if out["error"]:
        last = out["error"].strip().splitlines()[-1]
        if last.startswith("SkillRejected: "):  # outside the skill's measured limits; nothing moved
            return inference.finish(cid, False, f"Rejected: {last[len('SkillRejected: '):]} "
                                                "Switch Offline off if an agent should try another way.")
        return inference.finish(cid, False, f"The {p.skill} skill failed offline: {last}. "
                                            "Switch Offline off to connect to an agent.")
    sim_s = out["sim_time_used_s"]

    def verdict(check):
        ok = (check or {}).get("success", True)
        if ok:
            return True, (f"Done offline: {p.skill} on {p.target_name}, checker passed "
                          f"({(check or {}).get('reason', 'no checker')}), {sim_s:.0f} s of sim, no LLM used. "
                          "Playing the run now.")
        return False, (f"Offline {p.skill} on {p.target_name} ran but the checker failed: {check.get('reason')}. "
                       "Switch Offline off to connect to an agent.")
    return inference.finish(cid, True, verdict)
