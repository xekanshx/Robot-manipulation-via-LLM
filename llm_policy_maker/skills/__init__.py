"""Skill registry for the "LLM as policy maker" app's chat UI.

A `Skill` is a (scene, robot) pair plus a runnable function with the same
signature every skill module in this package exports: `run(model, data,
on_step=...) -> Result` (see `verify.py` for the pattern this reuses).
`match_skill` is a placeholder for the real "LLM composes skills" step in
CLAUDE.md's core workflow: with only one skill in the library, keyword
matching is enough to prove the chat -> physics pipeline; an LLM call to pick
(and eventually sequence) skills belongs here once there is more than one to
choose from.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import mujoco

from llm_policy_maker.skills.shadow_hand_hold_test_tube import Result, hold_test_tube


@dataclass(frozen=True)
class Skill:
    id: str
    label: str
    description: str
    scene_id: str
    robot_id: str
    keywords: tuple[str, ...]  # task text matches if any keyword is a substring
    run: Callable[[mujoco.MjModel, mujoco.MjData, Callable], Result]


def _run_hold_test_tube(model: mujoco.MjModel, data: mujoco.MjData, on_step: Callable) -> Result:
    return hold_test_tube(model, data, side="left", on_step=on_step)


SKILLS: list[Skill] = [
    Skill(
        id="hold_test_tube",
        label="Pick up the test tube",
        description="Shadow Hand (left) picks the test tube from the rack and holds it in the air.",
        scene_id="chem_lab",
        robot_id="shadow_hand_x2",
        keywords=("tube",),
        run=_run_hold_test_tube,
    ),
]

# Words suggesting a follow-on action no skill here performs yet, so the
# chat reply can say so explicitly instead of silently stopping short.
_PLACE_WORDS = ("place", "put down", "put it down", "release", "set down", "set it down", "drop", "table")


def match_skill(task: str, scene_id: str, robot_id: str) -> Skill | None:
    text = task.lower()
    for s in SKILLS:
        if s.scene_id == scene_id and s.robot_id == robot_id and any(k in text for k in s.keywords):
            return s
    return None


def skills_for(scene_id: str, robot_id: str) -> list[Skill]:
    return [s for s in SKILLS if s.scene_id == scene_id and s.robot_id == robot_id]


def wants_followup_not_in_skill(task: str) -> bool:
    """True if the task asks for something past what the matched skill does
    (currently: pick up and hold -- it never places the object back down)."""
    text = task.lower()
    return any(w in text for w in _PLACE_WORDS)
