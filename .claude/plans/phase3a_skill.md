# Phase 3a: parameterized Shadow Hand pick-lift-place skill for uploaded objects (brief for Codex)

Read CLAUDE.md first (especially "Skills", "Phase 2 upload path", the decisions log). Do NOT edit
CLAUDE.md; the reviewer does. Do not run pip (no network in your sandbox).

## Goal
A skill that runs the LEFT Shadow Hand (`shadow_hand_x2`) in the `upload_bench` scene against ANY
saved upload (`uploads/<id>`, placed via the Phase 2 `build(..., object=<id>)` path) and is fully
driven by a parameter object, so that Phase 3b's LLM can propose parameters and read back
structured feedback. This phase has NO LLM: only the skill, the parameter schema, the verifier
and the robustness sweep. Phase 3b will wrap it.

## Decided by the user
- Robot: Shadow Hand, left hand. Template: `llm_policy_maker/skills/shadow_hand_hold_test_tube.py`
  (reuse its `ShadowHand` helper, `_move_base`, safe-height pregrasp travel, thumb-first close,
  per-digit freeze-past-contact closing). Import/refactor shared pieces; do NOT change the behavior
  of `hold_test_tube` -- `.venv\Scripts\python.exe -m llm_policy_maker.skills.verify` must still PASS.
- Task = pick, lift, PLACE BACK: lift, hold, lower the object back to its starting spot, release,
  retreat.
- Real contact physics only (mj_step, no welds, no kinematic object moves).
- Toppling: no assistance. If the object tips over before/during the grasp it is a FAIL; the
  parameters (approach direction, speeds, grasp height, closing order) must avoid it.
- Collision proxies: CoACD defaults stay; MEASURE and report piece count and steps/sec per test
  object.

## Parameter schema (new module, e.g. `llm_policy_maker/skills/shadow_pick_place.py`)
- A Pydantic model `PickPlaceParams` (pydantic is installed) with bounded, documented fields --
  this schema is what the LLM will fill in, so every field needs a units+meaning description and
  min/max. Derive fields from `GripParams`/`Timing`: approach azimuth, tilt, grasp height (as a
  fraction of object height or mm below top), grasp_f/s/n offsets, backoff, which fingers grip,
  closing order (thumb first or fingers first), squeeze past contact, phase durations, lift height
  (default 0.10 m), place descent speed, release order.
- Object frame: from the loaded object's geometry (bbox, principal axis from the visual mesh, top
  height, resting pose) measured at runtime, analogous to `tube_axis_world` + `grasp_frame`.
- An `ObjectGeometry` summary (dimensions mm, principal axis, center of mass height, footprint,
  aspect ratio, piece count) the LLM can read. Expose `describe_object(object_id)`.

## Phases (at minimum)
pregrasp (safe height, rotate, travel, descend) -> approach -> close (per closing order, freeze past
contact) -> lift -> hold -> lower to start pose -> release -> retreat.

## Success check (structured Result with per-phase failure reason)
Return `success`, `detail`, `metrics`, and a `failure_phase` + `failure_reason` code (e.g.
`toppled_before_grasp`, `no_contact`, `slipped_during_lift`, `dropped_during_hold`,
`place_offset`, `tipped_on_release`, `hand_collision_with_table`). Pass requires ALL:
- object never tilts > 10 deg before contact closing completes,
- lifted >= 80 mm above start, thumb + >= 2 fingers in contact at end of hold, no drop during hold,
- after release+retreat and 0.5 s settle: object within 10 mm (xy) of its start, upright within
  5 deg of its start orientation, no hand contact with the object.
These thresholds are Claude's placeholders; keep them as named module constants.

## Robustness sweep
`sweep(object_id, params)` runs nominal + perturbations: object shifted +-1 cm in x and y,
yawed +-0.3 rad, plus param nudges (+-3 mm on grasp_f/grasp_n, +-5 deg azimuth). Report pass count,
per-case failure_reason, and total wall time. Pass bar placeholder: nominal PASS and >= 80% of
cases.

## Verification you must run and report
- `tests/test_pick_place.py` with pytest, using programmatically generated GLB uploads saved via
  `llm_policy_maker.uploads.save_upload`: at least (a) a 40x40x60 mm box ~100 g, (b) a 30 mm x 90 mm
  cylinder ~80 g, (c) a 10x75 mm cylinder ~6 g. Hand-tune `PickPlaceParams` defaults (or per-object
  params in the test) until at least the box and the 30 mm cylinder PASS nominal, and report the
  sweep result for each. If one cannot pass, report the failure_reason honestly with metrics --
  do not loosen thresholds to make it pass.
- Report steps/sec (sim time / wall time) and piece count per object.
- Regression: `python -m llm_policy_maker.skills.verify` still PASSES; `tests/test_upload.py` still passes.
- A CLI: `python -m llm_policy_maker.skills.shadow_pick_place <object_id> [--params params.json] [--sweep] [--viewer]`.

Report: files changed, schema field list with bounds, measured results per object (nominal +
sweep), any thresholds you think are wrong (argue, don't change), anything not done.
