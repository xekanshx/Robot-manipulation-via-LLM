# Brief: make skill learning and inference work for any uploaded object on any robot

Written 2026-12-10 for a new session. Read `CLAUDE.md`, `docs/STATUS.md`, and the sections of
`docs/ARCHITECTURE.md` named under "Where things live" first. The user owns structural decisions: ask before
changing the robot models, the skill format or the verification rules.

## The goal (user's words, paraphrased)

Upload arbitrary everyday objects (e.g. a phone, a book, a computer mouse), then for **any of the loaded
robots** learn skills on them through the "Learn new skill" panel, and run inference that works accurately and
cheaply. Inspiration is Apple's AMP1 ("On Agentic Manipulation Policies", arXiv 2611.09892): an LLM writes
policy code against an SDK; verified skills are reused so repeat tasks cost almost no LLM tokens.

## The problem

Everything works for one case only: **Franka Panda + a 6 cm, light, boxy cube**. The first object that wasn't a
cube (a hammer) exposed that the stack is not general. The individual failures are fixable one at a time, but
the user expects more of them with every new object and robot. The task is to find the general causes and fix
them systematically, not to patch the hammer.

## What exists today

- **Robots in the app:** `shadow_hand_x2`, `unitree_g1`, `so101`, `franka_panda`. The agent SDK, skills,
  learn and inference support **only the Panda** on the `upload_bench` scene (`agent/sim_env.py` builds
  `franka_panda` by name; joints, finger joints and wrist camera are Panda-specific).
- **Agent loop (AMP-style):** `llm_policy_maker/agent/` holds the SDK (`sdk.py`: `objects()`, `cloud()`,
  `segment()`, `depth()`, `rgb()`, `execute()` with IK and a collision pre-check, `gripper()`, `hold()`,
  `observe()`), the interpreter, prompts, privileged task checkers (`tasks.py`: `lift`, `place_at`), and driver
  mode (`drive.py`: start/step/finish, replayed steps).
- **Learned skills:** `learned_skills/` (`pick_up.py`, `place_at.py`, `index.json`). `learned_skills.verify`
  re-runs a candidate with no LLM on the original table plus randomized placements (±8 cm, ±90° yaw); it is
  saved only at a pass rate of 80% or more. Saved skills are injected into every agent session.
- **Inference paths:** (1) agent path, where a Claude Code session watches a command queue (`inference.py`) and
  acts as the LLM; (2) **offline** path (`offline.py`), a rule-based parser that maps text to `pick_up` or
  `place_at` with no LLM and refuses anything else.
- **Uploads:** GLB file, then a CoACD convex-hull collision proxy (`collision_proxy.py`). Mass is either the
  user's override or `density 1000 kg/m³ × mesh volume` scaled by size³; the UI override is free text.

## Evidence from the hammer (2026-12-10)

1. **Skills encode one object's shape.** `pick_up` grasps top-down across the narrowest side of the camera
   footprint and refuses anything over 7.5 cm (Panda opening 8 cm). The hammer is 8 cm across at its
   narrowest (head included), so it was refused. A hand-written handle grasp was needed: find the narrow part
   of the point cloud and grasp across it about 4 cm from the head.
2. **Grip physics are unrealistic.** The Panda finger actuator is a position servo (`gainprm 0.0157`, `biasprm
   [0, -100, -10]`, ctrl 0 = close), so squeeze force ≈ 100 N/m × remaining travel: about 1 N on a 2 cm handle,
   about 3 N on the 6 cm cube. A real Panda grips with 70 N. When the gripper closed on the hammer handle, only
   one finger touched it, at 0.5–0.7 N. The fingers then closed fully while the hammer did not move at all.
   It is not yet known how the handle ended up outside the fingers; a suspect is that the finger collision
   geometry is small pad boxes (about 6 × 4 × 7 mm) that a round handle can pass between. This was measured
   with the hammer at 0.9 kg and also at 0.6 kg.
3. **The geometry the code relies on was undocumented and wrong in my assumptions.** The SDK's TCP sits about
   7 cm above the finger pads, not 4–5 cm. A 2.3 cm-tall object therefore needs the pads within a few mm of the
   table. The collision pre-check refuses table contact, so the safe window is narrow, and the arm sags 8–10 mm
   in z and about 5 mm in xy under IK. That needed closed-loop correction (measure the TCP, re-command); this
   correction now lives inside skills rather than the SDK.
4. **Physical properties are unchecked.** The hammer had `mass_g: 9000` from a UI override (the Panda's payload
   is about 3 kg). Nothing warned the user. Auto-mass assumes 1000 kg/m³ for every object.
5. **Other cases the user has already hit:**
   - A mug in the saved table pose is unstable and falls over within about 1 s of the episode starting; there
     is no settle step before the first observation.
   - The agent cameras aim at the old single-object spot, so objects far across the table may be out of view.
   - "Stack" and "put inside the cup" have no checker, so success there is judged by eye.

## Root-cause classes to address (the real task)

- **Robot abstraction:** skills hard-code Panda numbers (opening, TCP-to-pad offset, sag). The other three
  robots (including two hands and a humanoid) have no SDK binding at all. Decide what a per-robot profile
  contains (gripper type, opening, max grip force, TCP-to-contact offset, payload, reach), so that skills read
  it rather than hard-coding values. Decide whether dexterous hands share the parallel-gripper skill
  interface or get their own.
- **Gripper and contact physics:** grip force should be force-limited and realistic per robot; finger
  collision geometry must hold thin, round and flat objects (a phone or a book lying flat is the hard case).
  Check friction, `condim`, solref/solimp, and the CoACD hull quality on thin parts.
- **Grasp selection that generalises across shapes:** today it is a single top-down, narrowest-side heuristic.
  It needs candidate grasps from the point cloud or mesh (antipodal pairs within the robot's opening, graspable
  height above the table, clearance), scored and tried in order. Flat objects (phone, book) probably need a
  different strategy (edge grasp, push to the table edge, or tilt). Decide whether these are separate learned
  skills per shape class or one grasp planner in the SDK.
- **Motion accuracy in the SDK, not in skills:** closed-loop TCP correction, and a documented TCP-to-contact
  geometry, so that skill code stays small.
- **Object property sanity:** warn on implausible mass for the size, the payload limit per robot, and per-material
  density or a user-supplied real mass.
- **Scene validity:** settle the scene before the first observation; fix camera coverage of the whole table.
- **Verification that matches the goal:** checkers exist only for `lift` and `place_at`. Add `stack_on`,
  `place_in`, and upright/orientation checks, and verify each skill against each object or shape class, not
  only the object it was learned on. Store the results as a skill × object compatibility table, so that
  offline inference can refuse untested pairs.

## Constraints (from CLAUDE.md and the user)

- Paid LLM calls (Amazon Bedrock, AWS profile `mujoco-sim`) only when the user asks. Routine tests use driver
  mode, with a Claude session as the LLM.
- UI and visual checks are the user's. Do not drive the browser.
- Keep `docs/` current: ARCHITECTURE for code, DECISIONS for decisions, STATUS for progress and questions.
- Commit only when asked.
- Changing the robot models invalidates the saved skills: re-run `learned_skills.verify` on every saved skill
  afterwards (it uses no LLM).

## Suggested first deliverable

A short design note (ask the user before building) that covers:
1. a per-robot profile schema, filled in for all four robots;
2. the grip and contact physics changes, with a measurement plan (max holdable mass and slip for a 2 cm rod,
   a 6 cm cube and a 7 mm-thick flat slab, per robot);
3. the grasp-candidate approach and how learned skills plug into it;
4. the object-property checks;
5. the verification matrix and its acceptance bar (for example ≥80% on each shape class per robot).

A good first test set: the cube, the hammer, plus generated stand-ins for a phone (≈150 × 75 × 8 mm,
≈180 g), a book (≈230 × 150 × 25 mm, ≈400 g) and a mouse (≈110 × 60 × 38 mm, ≈90 g).

## Where things live

- Robots and scenes: `llm_policy_maker/robots.py`, `llm_policy_maker/scenes/`.
- Agent: `llm_policy_maker/agent/` (sdk.py collision pre-check around line 199, sim_env.py).
- Skills: `learned_skills/`, `llm_policy_maker/learned_skills.py`.
- Inference: `llm_policy_maker/inference.py`, `offline.py`, `app.py`.
- Uploads and bench: `llm_policy_maker/uploads.py`, `collision_proxy.py`, `bench.py`, `placement.py`.
- Docs: ARCHITECTURE sections "Multi-object upload bench", "Inference panel…", "Phase 3b", "Learn new skill",
  "Offline inference".
- Hammer handle-grasp draft (unverified, slips because of the gripper physics): `.claude/plans/draft_pick_up_by_handle.py`. It handles: PCA of the footprint, 1 cm bins along the long
  axis, the head as the bins wider than 4 cm, grasping on the handle side 3.5 cm from the head, closed-loop TCP
  correction, and grasp height = handle top + 5.5 cm.
