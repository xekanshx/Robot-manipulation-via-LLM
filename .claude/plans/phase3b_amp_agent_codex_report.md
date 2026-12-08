# Phase 3b Codex implementation report (2026-12-08)

## Files changed

- Added `llm_policy_maker/agent/{__init__,sim_env,sdk,interpreter,llm_loop,prompts,tasks,recorder,run}.py`.
- Added `tests/test_agent.py` (fully offline GLB upload, FakeClient, physics, perception, interpreter and LeRobot checks).
- Added a backward-compatible precompile `spec_hook` to `llm_policy_maker/robots.py::build` so the agent can add cameras and the place marker before compiling.
- Added `datasets/` and `agent_memory/` to `.gitignore`.
- Deliberately did not edit `CLAUDE.md`, existing skills, scenes, uploads, or the web app.

## SDK exposed to model-written Python

`observe()`; `rgb(cam)`; `depth(cam)`; `cloud(cams=None, frame="world")`; `calibration()`; `objects()`; `segment(cam)`; `show(image_or_array, caption="")`; `preview(waypoints)`; `check_collision(waypoints)`; `move_to(pos, quat=None, yaw=None, speed=0.1)`; `execute(waypoints)`; `gripper(width_m, force=None)`; `home()`; `hold(seconds)`; `done(success: bool, note: str)`; `remember(note: str)`; `save_skill(name: str, source: str, doc: str)`.

`execute` accepts increasing-time waypoint dictionaries with `t`, world `pos`, optional `quat` or `yaw`, optional `gripper`, and `allow_object_contact`. Damped least-squares IK uses `sim.arm_ik.ArmIK`; trajectories use quintic scaling, joint position actuators and `mj_step` at 20 Hz. `preview` checks IK, joint limits, speed and budget. `check_collision` uses a separate `MjData`. For a currently gripped object, its pose is translated **only in that collision-prediction copy** with the planned TCP to avoid false refusals while carrying; live dynamics never move it kinematically. Predicted gripper contact is allowed near the final grasp waypoint when flagged, and during a flagged carry.

## Cameras and perception

- `cam_left`: world (-0.68, +0.48, 1.48) m, aimed at (-0.17, +0.12, 0.78).
- `cam_right`: world (-0.68, -0.48, 1.48) m, same target.
- `cam_wrist`: `panda_hand` local (0, 0, 0.035) m, rotated to look along local +z (the finger direction).
- FOV 55 degrees; default LLM images 640x480; default dataset videos 256x256. Calibration returns intrinsics and a 4x4 world-from-camera matrix. Depth is back-projected using these matrices. `objects()` uses renderer segmentation labels, depth point clouds, robust outlier filtering, PCA axes, and includes the table. Its docstring identifies perfect geom-ID segmentation as the deliberate perception privilege. No object pose or mesh is placed in the normal SDK return values.

## LLM loop and recorder

The manual Messages loop streams `client.beta.messages.stream` with `model="claude-opus-5-5"`, high effort, 64,000 max output tokens, top-level ephemeral cache control, auto tool choice, and one strict/eager `run_python` tool. I confirmed in installed `anthropic==2.18.0` source that beta `messages.stream` accepts both `betas` and `fallbacks`; the loop sends `betas=["server-side-fallback-2026-07-01"]`, `fallbacks="default"`. The client is injected, and `FakeClient` reproduces the streamed final-message shape. Assistant content is appended unchanged to history, including thinking blocks. Tool inputs are checked, and one user message carries all tool results for a turn. Rate limit, API status and connection errors are caught in that order. The CLI does not make API calls when `--fake-script` is given.

The writer produces v2.1-style `meta/info.json`, `tasks.jsonl`, `episodes.jsonl`, `episodes_stats.jsonl`, one Parquet file per episode, three H.264 MP4s per episode, and a JSON agent transcript sidecar. It checks feature compatibility when appending. `filter_successful` renumbers successful episodes and global frame indices in a fresh destination. Success, checker reason and metrics, model, effort, turns, cost, object ID and instruction variant are recorded in episode metadata. Transcript records code, stdout, errors and usage, without API keys.

## Verification and measurements

Commands run:

| Check | Result |
| --- | --- |
| `.venv/Scripts/python.exe -m pytest tests/test_agent.py -q` | 6 passed |
| `.venv/Scripts/python.exe -m pytest tests/test_upload.py -q` | 5 passed |
| `.venv/Scripts/python.exe -m pytest tests/test_pick_place.py -q` | 7 passed |
| `.venv/Scripts/python.exe -m llm_policy_maker.skills.verify` | PASS; 98 mm tube lift, 1 degree tilt, 0.1 mm rack motion |
| `.venv/Scripts/python.exe -m compileall -q llm_policy_maker/agent tests/test_agent.py` | passed |

The fake-client scripts use only `objects()`, `cloud()`, `observe()`, `execute()`, `gripper()`, `hold()` and `done()`. They locate the 40x40x60 mm, 100 g uploaded box from rendered views. The lift passed with 147 mm rise and 2.55 s continuous raised gripper contact. Placement passed at 4.73 mm XY error, approximately 0 degree tilt and 0.5 s released settle. The placement target is (-0.28, 0.00) m. Unreachable and predicted table-collision requests raised readable `MotionRefused` errors without changing live qpos. `objects()` geometric-center error was below 10 mm. The interpreter test covered traceback text, persistent variables, memory reload, three `observe()` PNG blocks and a `show()` PNG block. Parquet readback, MP4 frame counts, feature/column correspondence, second-episode append and success filtering passed.

Control is 20 simulated ticks/s with the model's 0.002 s physics step (25 `mj_step` calls/tick). One 194-tick lift episode covered 9.70 simulated seconds in 1.41 wall seconds, or about 137 control ticks/wall second and 6.9x simulated real time, including three 256x256 videos per tick. The 294-tick place episode covered 14.70 simulated seconds in 1.49 wall seconds. A standalone three-camera 640x480 `observe()` took 0.143 s wall, with 0.010 s in MuJoCo rendering (the remainder is mostly PNG encoding). The default-resolution lift dataset occupied 279,775 bytes including metadata and videos in this simple scene. A rough image-token estimate is `3*640*480/750 ~= 1,230` tokens per `observe()`; actual Anthropic metering may differ.

## Uncertainties and limits

- I followed the known LeRobot v2.1 path and feature conventions from memory as requested, but did not validate with `lerobot`. In particular, the exact `episodes_stats.jsonl` nested stat/count schema, scalar feature `shape`/`names`, and `video_info` keys may differ from a strict LeRobot v2.1 loader. PyArrow and imageio round trips pass.
- No real Anthropic call was possible in this sandbox. The installed SDK accepted the parameter names by source inspection, but server acceptance of the model ID, effort, eager streaming and fallback beta remains unverified.
- Python runs in-process and is persistent. The ordinary SDK surface contains no true object poses, but arbitrary Python could introspect bound methods or import project modules to reach privileged MuJoCo state. Strict isolation requires moving the interpreter into a separate process with an RPC-only SDK. The current wall-clock guard uses Python tracing and cannot preempt a long blocking C call.
- The brief says true object state is used only by the checker and recorder, but its required kinematic collision predictor necessarily starts from the current MuJoCo object pose. This implementation reads it internally in `check_collision` and returns only a collision verdict/reason to model code. A strict reading of that sentence conflicts with the specified predictor.
- The brief's requested comparison of `objects()` centroid with the object's "true position" needs a geometric-center definition: this upload body's true MuJoCo origin is at the mesh bottom, about 30 mm below the box center. The test compares the rendered centroid against the true geometric center, not the body origin; otherwise the 10 mm condition is impossible for this uploaded box.
- The brief's fixed thresholds were not loosened. No web UI, Shadow Hand agent, RL, `lerobot` dependency or real API call was added. The optional native `--viewer` route synchronizes during each control tick and was not exercised in headless verification.
