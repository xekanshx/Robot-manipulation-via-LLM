# Phase 3b: AMP-style in-loop agent on the Franka Panda, plus a LeRobot recorder (brief for Codex)

Read CLAUDE.md first, especially the 2026-12-08 decisions-log entry, "Phase 2 upload path",
"Phase 3a", and `llm_policy_maker/robots.py` / `scenes/`. Do NOT edit CLAUDE.md; the reviewer
does. Do not run pip (your sandbox has no network). `anthropic==2.18.0`, `pyarrow`, `imageio`
and `imageio-ffmpeg` are already installed in `.venv`. You also cannot reach the Anthropic API,
so everything must be testable with a fake LLM client (see Verification).

## Background (what we are copying)
Apple's AMP1 (arXiv 2611.09892) puts a frontier LLM *in the control loop*. It writes Python in a
persistent interpreter against a small robot SDK (sense / perceive / move), sees camera images
after each step, writes its own grasp routines (no grasp primitives), checks its own progress,
and repairs refused motions from the refusal reason. The sim is paused while the model reasons.
We use this as a **data generator**: each episode is recorded step by step in LeRobot format,
with a success label from a privileged checker.

## Decided by the user (do not re-decide)
- Robot: **Franka Panda** (`franka_panda`, Menagerie `panda.xml`, prefix `panda_`, parallel
  gripper via `actuator8`, ctrl 0..255) in the **`upload_bench`** scene with one saved upload
  (`build("franka_panda", "upload_bench", object_id)`). Shadow Hand is out of scope.
- LLM: **Anthropic API**, `anthropic` Python SDK, zero-arg `anthropic.Anthropic()` client
  (credentials via `ant auth login` or `ANTHROPIC_API_KEY`; never hardcode or log a key).
- Perception is **camera-derived**: the LLM gets RGB, depth, point clouds and segmentation
  derived from MuJoCo renders, plus camera calibration. It never gets true object poses, meshes
  or bounding boxes from model state. True state is used **only** by the success checker and the
  recorder's metadata.
- Episodes are recorded in **LeRobot dataset format** (v2.1 layout, see below).
- Real physics only: `mj_step`, position actuators, real contacts, no welds, no kinematic object
  moves. The existing Shadow Hand skills, chem-lab scene and upload path must keep working.

## Package layout (new: `llm_policy_maker/agent/`)

### `sim_env.py`: `AgentEnv`
- Builds the model. Adds three fixed cameras via MjSpec before compile, matching AMP's DROID-like
  layout: `cam_left` and `cam_right` (over-the-shoulder views of the bench, facing the object area
  from either side of the robot) and `cam_wrist` (on the Panda hand body, looking along the
  fingers). Resolution configurable; default 640x480 for the LLM, smaller (e.g. 256x256 or
  320x240) for the dataset videos. Keep camera placement in named module constants.
- Exposes calibration: intrinsics (fovy -> fx, fy, cx, cy) and extrinsics (world-from-camera
  4x4) per camera.
- Owns stepping: control at a fixed rate (e.g. 20 Hz control, sim timestep unchanged). Every
  control tick calls a recorder hook with (observation, action).
- Holds a step/time budget for the episode (remaining sim seconds), reported to the LLM.

### `sdk.py`: the functions the LLM calls (AMP1-style; injected into the interpreter namespace)
Sensing:
- `observe()`: robot state (7 joint q, TCP pose in world as pos + quat, gripper opening in m),
  sim time used/remaining. It also queues an RGB image from each camera to be returned to the
  LLM with this tool result.
- `rgb(cam)`, `depth(cam)` (meters), `cloud(cams=None, frame="world")` -> Nx3 (and Nx3 colors),
  fused from depth plus calibration.
- `calibration()`.

Perception (from renders only):
- `objects()`: uses MuJoCo segmentation rendering (geom ids -> body names) to report each visible
  non-robot body: label, pixel/point counts per camera, centroid, extents and min/max z of its
  fused point cloud, and estimated principal axes (PCA on the cloud). The table is reported too.
  The label coming from the segmentation buffer acts as a perfect segmenter. That is accepted, but
  document it in a docstring as the one deliberate privilege.
- `segment(cam)` -> label image; `show(image_or_array, caption)` to send any image (for example an
  annotated crop) back to the LLM with the current tool result.

Motion (Cartesian TCP control, refusals carry reasons):
- `preview(waypoints)`: checks reachability (IK converges within tolerance), joint limits and
  joint speed without moving. Returns `{ok, reason, per_waypoint}`.
- `check_collision(waypoints)`: runs the IK solution through a kinematic copy of the model
  (`mj_forward` on a separate `MjData`, not the live one) and reports robot contacts with the
  table, the object, or itself. Gripper-object contact at the final grasp pose is allowed only when
  flagged.
- `move_to(pos, quat=None, yaw=None, speed=0.1)`: one Cartesian move. `execute(waypoints)` takes a
  list of `{t, pos, quat|yaw, gripper}` timed TCP waypoints. `gripper(width_m or "open"/"close",
  force=None)`, `home()`, `hold(seconds)`.
- Implementation: damped least-squares IK (reuse `sim/arm_ik.py` if it fits, otherwise write a
  Panda-specific one), quintic time scaling between waypoints, and joint-position actuator targets
  stepped through real physics. If a motion is infeasible, raise `MotionRefused(reason)` *before*
  moving. Reasons include: unreachable, joint limit, speed limit, collision predicted with X,
  budget exhausted.
- `done(success: bool, note: str)`: the LLM declares the episode finished. The checker still
  decides the label.
- Memory: `remember(note)` appends to `agent_memory/notes.md`; `save_skill(name, source, doc)`
  appends a function to `agent_memory/library.py`. At episode start both are loaded: the notes go
  into the system prompt, the library is exec'd into the namespace. Directory configurable,
  git-ignored. This is AMP's practice/memory mechanism and our "verified skill library" seed.

### `interpreter.py`
A persistent namespace (numpy as `np`, the SDK functions). `run(code) -> {stdout, error,
images}` where `error` holds the traceback text or `MotionRefused` reason. Truncate stdout to a
configurable limit (e.g. 10k chars) and say so in the output. Enforce a wall-clock limit per call.

### `llm_loop.py`: manual tool-use loop on the Messages API
We host the loop because the tools run against local sim state. Use the manual loop, not
Managed Agents or the Tool Runner.
- One client tool, `run_python`, with input `{code: string}`. Set `"strict": true` and
  `"eager_input_streaming": true`, and use `input_schema` with `additionalProperties: false`
  and `required`.
- Request: `model="claude-opus-5-5"` (configurable). Omit `thinking`, or send
  `{"type": "adaptive"}` (on this model `{"type": "disabled"}` and `budget_tokens` return 400).
  Set `output_config={"effort": <configurable, default "high">}`, `max_tokens=64000`, and
  top-level `cache_control={"type": "ephemeral"}`. Keep a stable system prompt. Use
  `tool_choice` auto, because forced `any`/`tool` returns 400 on this model.
- Use streaming (`client.messages.stream(...)` as a context manager, then `.get_final_message()`).
  Because eager input streaming is on, validate each tool input yourself: it must be a dict with
  a str `code`. If validation fails, return an `is_error` tool_result.
- Refusal fallback: send it through the beta endpoint with `betas=["server-side-fallback-2026-07-01"]`
  and `fallbacks="default"`. Inspect the installed SDK source in `.venv/Lib/site-packages/anthropic`
  to confirm the exact parameter names on `client.beta.messages.stream`. If the installed SDK
  doesn't support them, leave fallbacks out behind a flag and say so in the report.
- History is **append-only**. Append `response.content` unchanged as the assistant turn; it
  includes thinking blocks, which must be passed back untouched. Never edit or drop earlier
  messages.
- Return all tool_results for one assistant turn in a **single** user message. A tool_result's
  `content` is a list of `{"type":"text"}` plus `{"type":"image","source":{"type":"base64",
  "media_type":"image/png","data":...}}` blocks.
- Check `stop_reason` before running tools: `refusal` ends the episode, recording `stop_details`.
  `max_tokens` ends with an error. `end_turn` without `done()` ends the episode.
- Budgets: max turns, max sim seconds, max wall time. Log per-turn `usage`, including
  `cache_read_input_tokens`, and the total estimated cost. Use $4 input / $20 output per MTok and
  $0.20 per MTok for cache reads on Opus 5.5, as a configurable table.
- Catch typed SDK errors most-specific-first (`RateLimitError`, `APIStatusError`,
  `APIConnectionError`). Do not write your own retry loop; the SDK retries.
- System prompt: describe the robot, cameras, coordinate frames (world z-up, table top
  z = 0.75), the SDK (generated from docstrings), the task instruction, the time budget, and the
  instruction to verify outcomes visually before calling `done`. Keep it in a separate
  `prompts.py`.
- The LLM client is injected. Provide a `FakeClient` that replays a scripted list of
  `run_python` code strings with the same response shape, for tests and offline runs.

### `tasks.py`: tasks and the privileged success checker
- `Task` (Pydantic): `id`, language `instruction` (default plus vague and specific variants, as in
  AMP's RoboLab), params, and a `check(env) -> CheckResult{success, reason, metrics}` using true
  sim state.
- `lift`: object ≥ 80 mm above its start for ≥ 1.0 s while in gripper contact.
- `place_at`: object resting on the table within 20 mm of a target xy, tilt ≤ 10° from its start
  orientation, gripper not touching it, after 0.5 s settle. Draw the target as a visual-only,
  non-colliding marker disc so the cameras can see it.
- These thresholds are Claude's placeholders; keep them as named module constants.

### `recorder.py`: LeRobot v2.1 writer (minimal, no `lerobot` dependency)
- Layout under a dataset root: `meta/info.json`, `meta/tasks.jsonl`, `meta/episodes.jsonl`,
  `meta/episodes_stats.jsonl`, `data/chunk-000/episode_{i:06d}.parquet`, and
  `videos/chunk-000/observation.images.{cam}/episode_{i:06d}.mp4` (h264 via imageio-ffmpeg).
- Parquet columns: `observation.state` (float32[8]: 7 joint q + gripper opening), `action`
  (float32[8]: commanded joint targets + gripper command), `timestamp`, `frame_index`,
  `episode_index`, `index`, `task_index`, `next.done`. The `features` dict in `info.json` must
  match, including video features (shape, codec, fps). Follow the LeRobot v2.1 spec as closely as
  you can from memory, and list in the report any field you were unsure of.
- Append-friendly: a new episode appends to an existing dataset with the same features.
- Record every episode. Store `success`, `checker reason` and `metrics`, `model`, `effort`,
  `turns`, `cost`, `object_id` and `instruction_variant` in `meta/episodes.jsonl` and an
  `agent_transcript` sidecar (`meta/agent/episode_{i:06d}.json`: the code per turn, stdout and
  errors, and usage; no API keys). Provide `filter_successful(src, dst)` to export a success-only
  copy.

### CLI
`.venv\Scripts\python.exe -m llm_policy_maker.agent.run <object_id> --task lift|place_at
[--variant default|vague|specific] [--model claude-opus-5-5] [--effort high] [--max-turns 30]
[--dataset datasets/<name>] [--fake-script path.py] [--viewer]`
Prints the per-turn summary, the checker verdict, the cost, and the dataset path. Add
`datasets/` and `agent_memory/` to `.gitignore`.

## Verification you must run and report
1. `tests/test_agent.py` (pytest), fully offline, using the `FakeClient` and programmatic GLB
   uploads via `llm_policy_maker.uploads.save_upload` (as `tests/test_pick_place.py` does):
   - A **scripted episode written only against the SDK** (as the LLM would: `objects()` /
     `cloud()` to locate the 40x40x60 mm, 100 g box, then a top-down approach, close, lift) PASSES
     `lift`. A second scripted episode PASSES `place_at`. This proves the SDK is sufficient for the
     task without privileged state. If it cannot pass, report why with metrics; do not loosen
     thresholds.
   - Refusals: an unreachable target and a predicted table collision raise `MotionRefused` with
     readable reasons and do not move the robot.
   - Interpreter: an exception in the LLM's code comes back as error text, the namespace persists
     across calls, and images from `observe()`/`show()` are attached as base64 PNG image blocks.
   - Recorder: the dataset reads back with pyarrow; frame counts match the mp4 frame counts;
     `info.json` features match the columns; a second episode appends correctly;
     `filter_successful` works.
   - Perception: `objects()` centroid on the box is within 10 mm of the true position (tested
     against true state in the test only).
2. Report measured numbers: control-loop rate, render cost per `observe()`, sim time vs wall time
   for a scripted episode, dataset size per episode, and image tokens per `observe()` (estimate
   from resolution).
3. Regressions: `tests/test_upload.py`, `tests/test_pick_place.py` and
   `python -m llm_policy_maker.skills.verify` still pass.

## Non-goals
No web UI changes, no Shadow Hand agent, no real API calls (the reviewer runs those after
credentials are set up), no RL, and no `lerobot` package dependency.

## Report
Write `.claude/plans/phase3b_amp_agent_codex_report.md`. Include: files changed, the SDK function
list with signatures, camera placement, measured results, LeRobot fields you were unsure of,
anything not done, and anything you think is wrong in this brief (argue; don't silently change
scope or thresholds).
