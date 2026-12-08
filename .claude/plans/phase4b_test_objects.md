# Phase 4b: generated test-object set + Panda driver-mode lifts (brief for Codex)

Read first: CLAUDE.md sections "Phase 2 upload path", "Phase 3a" and "Phase 3b" (especially driver mode). Then
read `llm_policy_maker/uploads.py`, `llm_policy_maker/agent/` (sdk.py, drive.py, tasks.py), and
`tests/test_agent.py`.

Hard rules:
- Do NOT edit CLAUDE.md.
- Do not pip install (you have no network).
- **Make no paid API calls.** Never use `agent.run` with Bedrock.
- **Do not edit** `llm_policy_maker/agent/`, `uploads.py`, `app.py`, `web/`, or the task thresholds. Another
  Codex run is editing the upload/placement code in parallel. If a driver replay hash ever diverges because of
  that work, restart the session and say so in the report.

## Goal
Find out how far the Panda agent SDK gets on objects other than a box.
1. Generate a test set of GLBs.
2. Upload each one through the real upload pipeline.
3. Act as the policy yourself in **driver mode** to attempt the `lift` task on each.

This measures whether the SDK and the perception are sufficient; it does not measure LLM skill. Act as an honest
policy:
- Use only what the SDK returns: stdout, `objects()`, `cloud()`, `segment()`, `preview()`/refusals, and the
  camera PNGs if you can view images.
- Never read MuJoCo state, privileged poses, or the checker inside step code.

## Decided by the user (do not re-decide)
- The objects are a **generated test set**: a cylinder, a sphere, a mug (concave, with a handle), a wine-glass-like
  shape, a thin tube, and a flat plate or disc. They are chosen to cover known grasp failure modes.
- Lifts run in **driver mode**, which is free. Paid Bedrock runs happen only when the user asks later.

## Part A: `tools/gen_test_objects.py`
- Build the meshes with trimesh: watertight where possible, Y-up GLB (the upload path rotates Y-up to Z-up), and
  deterministic bytes so the upload ids are stable.
- Write the files to `assets/test_objects/<name>.glb`. Commit-sized, so keep each small.
- Write a manifest `assets/test_objects/manifest.json` with each object's name, longest_mm, mass_g, and the
  intended challenge.
- Starting sizes, all upright. The Panda's fingers open to about 80 mm, so keep each object's graspable width under
  about 70 mm.
  - cylinder 30x90 mm, 80 g;
  - sphere 50 mm, 60 g: rolls;
  - mug 70 mm body diameter, 85 mm tall, 4 mm wall, ring handle, 150 g: concave, so this tests hull count;
  - wine glass: 65 mm bowl, 5 mm stem, 60 mm foot, 150 mm tall, 120 g: tippy, thin stem;
  - thin tube 10x75 mm, 6 g: toppled in Phase 3a;
  - disc 70 mm diameter x 12 mm, 50 g: flat and low.
- Upload each with `uploads.save_upload(bytes, name, longest_mm, mass_g)` and record the id, the hull count, the
  six-category QA statuses, and the decomposition time.

## Part B: driver-mode lift per object
- For each object, run
  `python -m llm_policy_maker.agent.drive start <id> --task lift --session sessions/4b_<name>`,
  then use `step`s, then
  `finish --dataset datasets/driver_testset --policy-label codex`.
- Use at most **25 steps** per episode and at most **2 episodes** per object. The second episode may use lessons from
  the first, but only through what the SDK showed you.
- Record per episode:
  - the PASS/FAIL verdict and the checker metrics;
  - the step count;
  - the refusals hit;
  - what failed, in your words: perception, motion refusal, the grasp slipped, the object toppled, the object
    rolled away, and so on.
- If the SDK itself blocks a reasonable strategy, **do not edit the SDK**. Write the gap down with a concrete
  proposal. Example gaps: no way to choose a grasp yaw, a gripper force limit, a collision check that is too
  strict, no top-down vs side approach.

## Verification and report
- Show that `tools/gen_test_objects.py` is deterministic: run it twice and compare the file hashes.
- Confirm that `python -m pytest tests/test_upload.py tests/test_agent.py` still passes. Your files must not break
  them.
- Report to `.claude/plans/phase4b_test_objects_codex_report.md`:
  - a table with one row per object: id, hulls, QA, episodes, verdict, rise, failure mode;
  - the list of SDK gaps with proposals;
  - the dataset path and episode count;
  - anything not done.
