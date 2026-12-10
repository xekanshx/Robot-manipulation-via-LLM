# Requirements — expected product behaviour

## Purpose

MuJoCo sandbox for simulating robotic tasks; the current focus is the
**chemistry lab bench**. Two things matter equally:
1. a faithful simulation of the task, and
2. data a VLA can be trained on.

## Core workflow: "LLM as policy-maker"

1. **Scene**: build the scene with named objects and assets (chem bench: `purple_tube_rack`,
   `test_tube`, `reagent_bottle`, `reagent_bottle_open`, `yellow_tipbox`,
   `pippette`).
2. **Skill**: write a robot-specific skill (e.g. G1 holding the pipette the
   way we want).
3. **Verify** that the skill does what it should, then add it to the skill library.
4. **Policy**: an LLM with access to the env writes the robot's policy by
   composing verified skills.

## Generalized object grasp learning roadmap (2026-11-21; phases 1-2 and 3a implemented)

Target: a robotics lab uploads a GLB, picks a robot, and gets back a dataset of successful
grasp/manipulate runs on that specific object. Four phases, each a prerequisite for the next;
the user has not yet picked which to start on.

1. **Generic collision-proxy generation.** Every object in chem-lab today has a hand-tuned
   collision proxy built after measuring real settle behavior (rack boxes, bottle rings, the
   tube's measured cylinder). An arbitrary uploaded mesh needs an automatic proxy (e.g. convex
   decomposition) with no human available to catch rattling/leaning the way the decisions log
   above shows happened repeatedly by hand.
2. **Upload path.** A GLB upload endpoint/UI in `llm_policy_maker/`, placing the resulting body
   (mesh + generated collision) into a scene next to a robot.
3. **LLM-proposed grasp skill.** Given the object's measured geometry (bounds, axis, principal
   dimensions) and the chosen robot, the LLM proposes grip parameters (frame, phases, closing
   order) analogous to `shadow_hand_hold_test_tube.py`'s `GripParams`, which run through a
   verify loop like `skills/verify.py` -- pass/fail plus the same kind of robustness sweep
   (`shadow_hand_hold_test_tube`'s 19/20 grid) -- iterating until a skill passes.
4. **Batch dataset generation.** Many randomized runs (object pose/scale, maybe grip params)
   once a skill passes, logged as per-step observations/actions/success labels -- the gap
   already noted under "Known state of the chem-lab sim": today's recorder is kinematic
   mp4-only with no VLA-usable data.
