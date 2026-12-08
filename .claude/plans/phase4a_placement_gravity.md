# Phase 4a: user-set orientation, size and gravity settle for uploaded objects (brief for Codex)

Read first: CLAUDE.md sections "Phase 2 upload path", "Chat task execution", and "Phase 3b". Then read the
code in `llm_policy_maker/uploads.py`, `scenes/upload_bench.py`, `app.py`, `export.py`, `web/app.js`,
`agent/sim_env.py`, and `tests/test_upload.py`.

Hard rules:
- Do NOT edit CLAUDE.md.
- Do not pip install (you have no network).
- Make no paid API calls.
- Do not edit `llm_policy_maker/agent/` except `sim_env.py`. Another Codex run is using the agent code in
  parallel; keep the behavior when no placement is saved byte-identical.
- Run under `-s workspace-write`.

## Goal
The user can do all of this:
- upload a GLB;
- select it in the 3D view;
- rotate and resize it;
- move it on the table;
- press **Drop**;
- watch it fall and settle under real MuJoCo physics.

The settled pose becomes the object's starting state for `/api/load` and for the Panda agent (`AgentEnv`).

Non-goals:
- a live, continuously stepping physics session;
- pushing the object interactively;
- re-running CoACD on resize;
- per-axis scaling;
- fixing GLB textures.

## Decisions made by the user (do not re-decide)
1. **Editing happens in the 3D view.** Clicking the uploaded object selects it and shows a rotate handle (three.js
   `TransformControls`) plus exact numeric fields: roll, pitch and yaw in degrees, x and y on the table in
   mm, size (the longest dimension in mm), and mass. The object previews live as you edit, and a **Drop** button
   runs gravity.
2. **Gravity is simulated, then played back.** On Drop the server places the object at the user's pose
   a little above the table and runs about 2 s of real `mj_step` physics. It returns the frames, and the browser
   plays them back with the existing run_task playback format. The resting pose becomes the start state.
3. **Resizing is a uniform scale, with mass scaling by volume.** It is one size value. The saved collision hulls and
   the visual mesh are rescaled with no CoACD rerun; hulls stay convex under scaling. The default mass is
   `upload_mass * (size/upload_size)^3`, and the user can override it.

## Interfaces (Claude's proposal; argue in the report if you disagree)
- **`Placement`** (Pydantic, in `uploads.py`):
  - `roll_deg`, `pitch_deg`, `yaw_deg`: bounded to ±180;
  - `x_mm`, `y_mm`: the object's bbox-center XY on the table, bounded to the table extents;
  - `size_mm`: > 0, with sane bounds such as 5 to 400;
  - `mass_g`: optional, None meaning volume-scaled.
- **Storage:** `uploads/<id>/placement.json` holds `{placement, settled: {pos, quat}, status, settle_report}`.
  If that file is missing, the current behavior stays exactly as it is: upright, `PLACEMENT_XY`, 0.5 mm clearance, upload scale.
- **Scaling:** use the MuJoCo mesh-asset `scale` on every mesh of the uploaded body, both visual and proxies, or an
  equivalent approach. Set the mass explicitly. Inertia must come out right for the new size, so check it.
  Make sure the web export (`export.py`) shows the scaled meshes.
- **Drop placement:**
  - Rotate, then scale.
  - Find the lowest point of the rotated, scaled collision hulls, and put it a small clearance above the table
    top (5 mm is a placeholder).
  - Hold the robot at its home keyframe while stepping.
  - Settle for 2 s. If the object is still moving (linear speed > 1 mm/s or angular speed > 1 deg/s), continue
    up to 5 s and report `not_settled`.
- **Drop outcomes, reported and never silently "fixed":**
  - `settled`;
  - `not_settled`;
  - `fell_off_table`: the object center ends below the table top;
  - `robot_overlap`: the initial pose penetrates the robot or pedestal. Reject this before stepping, with the
    contacting geom names.
  - Also report whether the robot was touched during the settle.
- **API:**
  - `POST /api/objects/{id}/drop` with JSON `{scene, robot, placement}`. It returns
    `{status, settle_report, frames, settled}` and saves `placement.json` only when `status == settled`.
  - `GET /api/objects/{id}/placement` returns the saved placement and pose, or a default.
  - `DELETE /api/objects/{id}/placement` resets the object to upright.
  - `/api/load` with `object=` uses the saved settled pose and scale. The load cache key must change when the
    placement changes.
- **UI** (`web/`, plain three.js from the CDN, no build step):
  - Selection happens when an uploaded object is loaded.
  - The UI has a `TransformControls` rotate mode plus a translate mode limited to XY.
  - Show the numeric fields listed above. Mass is auto-filled from volume scaling, with an override box.
  - Provide **Drop**, **Reset to upright**, and a status line showing the settle outcome.
  - Resize and rotate preview client-side. Drop plays back the frames, then leaves the object at the settled pose.
- **Agent:** `AgentEnv` must start from the saved settled pose and scale when `placement.json` exists. Use the
  existing `build(..., spec_hook)` path or the `add_saved_object` change. The task checkers already measure from
  the env's initial pose, so confirm `lift` and `place_at` still measure from the settled pose. Record the placement
  in the episode metadata if the recorder has a spot for it; if not, report.

## Verification you must run and report
New offline tests, in `tests/test_placement.py` or an extension of `tests/test_upload.py`. Use the 40x40x60 mm box
upload fixture approach already used in the tests.
1. **Scale 2×:** the bbox doubles, the mass is 8× the default, the override mass is honored, and the inertia scales
   by s^5 when the mass comes from volume.
2. **Roll 90°:** the box comes to rest on its side; its settled height above the table equals the half-width.
3. **Box on an edge:** a box placed at a 30° tilt topples and settles flat. The final tilt is within 2° of a
   face-down orientation, and the status is `settled`.
4. **A placement past the table edge** returns `fell_off_table`.
5. **A placement inside the pedestal or robot** returns `robot_overlap` before any stepping.
6. **Loads use the saved pose:** `/api/load` and `AgentEnv` both start at the saved settled pose. If you set the
   physics state to the settled pose and step 1 s, the drift is < 1 mm.
7. **Scripted lift on a changed object:** a scripted SDK-only lift (reuse the script from `tests/test_agent.py`)
   still passes on the box resized to 50 mm longest and yawed 30°.

Regressions that must still pass:
- `tests/test_upload.py`, `tests/test_agent.py`, `tests/test_pick_place.py`;
- `python -m llm_policy_maker.skills.verify`.

UI: you cannot open a browser. Say so, list exactly what Claude should click to check it, and include any JS
syntax check you can run (e.g. `node --check` if node exists).

Report to `.claude/plans/phase4a_placement_gravity_codex_report.md`. Include:
- files changed;
- the measured settle times and outcomes for tests 2 to 5;
- the inertia check;
- anything not done, and any disagreements.
