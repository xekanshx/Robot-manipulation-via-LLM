# Architecture — system design and data flow

## Layout (current)

Python packages live at the repo root (no `src/`; decided 2026-12-10, see DECISIONS.md), so
every entry point is `python -m <package>.<module>` from the root.

- `docs/`: `ARCHITECTURE.md` (this file), `REQUIREMENTS.md`, `DECISIONS.md`, `STATUS.md`,
  and `reports/` (implementation reports, e.g. `CODEX_PHASE1_REPORT.md`).
- `.claude/plans/`: per-phase Codex briefs, logs and Codex reports; `.claude/skills/`: the
  `smartwork` and `codex-orchestration` working agreements.
- `tests/`: pytest suites (`test_upload`, `test_pick_place`, `test_agent`, `test_placement`,
  `test_grip_physics`, `test_sanity`, and others).
- `sim/`: scene builders (`scene_builder.py` Shadow Hand + knife,
  `chem_scene_builder.py` chem bench, `g1_scene_builder.py` G1), skills,
  IK (`arm_ik.py`), and offline mp4 recorders (`record_*.py`).
- `assets/`: vendored Shadow Hand, Unitree G1, SO-101 (`assets/so101`, copied
  from `../motion/live_policy/assets/so101`), Franka Panda
  (`assets/franka_emika_panda`, a MuJoCo Menagerie copy taken from the motion
  frontend's `public/dooms/`), and the chem-lab object meshes.
- `llm_policy_maker/`: the **"LLM as policy maker"** app (see below).
- `assets/chem_lab/collision/`: generated collision data
  (`purple_tube_rack_boxes.json`).
- `tools/`: generators for committed data files (`gen_rack_collision.py`).
- `llm_policy_maker/collision_proxy.py`: standalone Phase 1 mesh loading,
  CoACD proxy generation, MuJoCo body construction, layered QA, cache, and CLI.
  `tools/verify_collision_proxy.py` runs the six Phase 1 verification targets.
- `llm_policy_maker/uploads.py`, `scenes/upload_bench.py`, `tests/test_upload.py`: Phase 2 GLB
  upload path (see "Phase 2 upload path" below).
- `server/`: an existing FastAPI + three.js viewer (commit 84fdcdf); its
  geometry code is ported from the motion project's Dooms viewer.
- `demo.py`, `g1_demo.py`: entry points. `check_shoulder.py`, `debug_solve.py`,
  `find_worst.py` and `sweep_rest.py` are loose debug scripts.

Origin: forked from `../motion/hand_policy`, which is identical apart from the
README and the G1 asset path; this repo vendors `assets/unitree_g1`.
`../motion/live_policy` is an earlier SO-101 LLM-planner project (skill
schema/validator, executor, sessions) and a useful reference for patterns.

## LLM as policy maker app (`llm_policy_maker/`)

```
.venv\Scripts\python.exe -m llm_policy_maker.app      # http://127.0.0.1:8100
```

- `scenes/__init__.py`: the scene registry (`SCENES`). A scene is its world content
  plus one `Mount` (base position, yaw, optional pedestal) per robot.
  `base_spec()` provides the floor, the light and the `implicitfast` integrator (to match
  Menagerie's Panda and G1).
  - `empty`: floor only. Robots sit at the origin; the G1 pelvis is at standing height 0.793 m.
  - `chem_lab`: see the section below.
- `robots.py`: the robot registry (`ROBOTS`). Each robot `attach`es its MJCF at a
  `Mount` under a name prefix, then poses itself (the MJCF's `home` keyframe, or
  `pose_g1`). `build(robot_id, scene_id)` composes the scene and robot into
  `(model, data, spec)`.
  - `shadow_hand_x2`: right + left Shadow Hands (prefixes `right_`, `left_`),
    forearms ±0.15 m to either side of the mount, fingers toward +x.
  - `unitree_g1`: fixed-pelvis G1 with Shadow Hands on both wrists (prefix `g1_`),
    built by `g1_scene_builder._attach_fixed_g1`. The arms start at hand_policy's
    `HOME_QPOS_RIGHT/LEFT`; at all-zeros the hands hang into the table. When the pelvis
    is below standing height, `pose_g1` bends hips, knees and ankles so the feet
    land on the floor. This is display only; the pelvis is fixed.
  - `so101`: `so101_new_calib.xml` (prefix `so101_`).
  - `franka_panda`: Menagerie `panda.xml` (prefix `panda_`), `home` keyframe.
- `export.py`: the `server/scene_export.py` format, plus textured meshes (`tmeshes`:
  positions, UVs and indices) and a `tex` name per geom. Images are served from
  `/api/textures/{name}`.
- `app.py`: FastAPI. `GET /api/scenes`, `GET /api/robots`,
  `GET /api/load?scene=&robot=` (returns `{label, info, scene}`, cached per pair and
  gzipped, about 6 MB for the chem lab), `GET /api/textures/{name}`, and
  `POST /api/run_task` (chat task execution, see below).
- `web/`: a fresh UI written for this app (plain three.js from a CDN, no build
  step), branded SIMFERENCE. The sidebar opens with Robot / Scene / Object dropdowns
  and an "Import new object" toggle for the GLB upload form; Object and Import are
  enabled only on the Upload bench scene, then "Learn new skill" (placeholder) and "Start Inference"
  (opens the command panel, see "Inference panel" below). Below that sit a model info panel, a 3D view
  with orbit controls, and a "Reset scene" button. The
  initial load is static (home pose, no physics stepping); a skill run steps
  real physics server-side and plays back the recorded result (see below).
- `skills/__init__.py`: the skill registry (`SKILLS`), separate from the per-skill
  modules. Each `Skill` names the one `(scene_id, robot_id)` pair it runs in, plus
  keywords for matching chat text to it. `match_skill` is a placeholder for "LLM
  composes skills" (see Core workflow): with one skill in the library, keyword
  matching is enough to prove the chat -> physics pipeline works end to end.
- To add a robot, add a `Robot(...)` entry plus a `Mount` in each scene. To add a
  scene, add a `Scene(...)` entry. No frontend change is needed for either.

## chem-lab scene (`llm_policy_maker/scenes/chem_lab.py`)

- **Source:** hand_policy's bench. The meshes, sizes and orientations are reused unchanged
  from `sim/chem_scene_builder.py` (`object_scale`, `object_footprint`,
  `_RAW_BOUNDS` rotations, `tube_rack_cavity_world_pose`). The `assets/chem_lab`
  files are byte-identical to hand_policy's.
- **Layout:** hand_policy's latest G1 routine
  (`sim/record_g1_pipette_bottle_then_tube.py`). Positions (x, y) in m: rack (-0.45, 0.15)
  with the test tube in its central cavity, open bottle (-0.35, -0.15),
  capped bottle (-0.52, 0.35), tip box (-0.50, -0.32), pipette nose-down at
  (-0.25, -0.26). The table is 1.10 × 0.80 m, top at z = 0.75, centered at the origin.
- **Physics:** every object is a freejoint body with a realistic mass. Mesh bodies are
  unrotated; the orientation is on the visual mesh geom. Visual meshes don't
  collide (contype 0). Collision comes from:
  - rack: 674 boxes generated from a raycast heightmap of the mesh
    (`tools/gen_rack_collision.py`, output `assets/chem_lab/collision/`). Every
    cavity is open, so the tube sits in its cavity.
  - open bottle: a floor disc plus 16-segment box rings (body r=31 mm, neck r=25 mm,
    hollow r=16 mm), so the mouth is genuinely open.
  - tip box: one box from its bounds (its hull crept about 10 mm while settling).
  - capped bottle, test tube, pipette: the mesh convex hull.
  - Proxies are in group 3, so they are hidden in the MuJoCo viewer and the web export.
- **Pipette stand** (`pipette_stand`): new, and not in hand_policy. A free body with a
  tapered hole made of four 10 mm layers, each fitted to the pipette hull's measured
  width plus 1 mm. The tip touches the table, exactly as in the G1 layout.
- **Measured settle** over 3 s of physics: rack, bottles, tip box and stand move ≤ 1 mm.
  The test tube drops 3 mm onto the cavity floor and leans 2°. The pipette leans 5° in its stand.
  The scene steps at about 28× real time.
- **Test tube:** 10×75 mm with cylinder collision, in a snug collision ring in its cavity (see decisions). It
  stands within 0.6° of vertical.
- **Robot mounts** (all facing +x toward the objects):
  - G1: pelvis (-0.65, 0, 0.65), hand_policy's `DUAL_ARM_PELVIS_POS`.
  - Shadow ×2: (-0.80, 0, 0.95).
  - SO-101: on the tabletop at (-0.50, -0.05, 0.75).
  - Panda: on a 0.24 × 0.24 m pedestal at (-0.85, 0, 0.75).

## Chat task execution (2026-11-13)

- **What it does:** a chat panel in the "LLM as policy maker" app. The user types a task
  in plain text (e.g. "pick up the test tube from the rack"); the server matches it to a
  `Skill` (`llm_policy_maker/skills/__init__.py`), builds a fresh model, runs the skill with
  real `mj_step` physics, and returns the result plus a recorded pose trajectory. The browser
  plays that trajectory back over the static scene (same per-body pose format the initial
  load already uses, so no new renderer code was needed) and shows the skill's own
  PASS/FAIL detail in the chat log.
- **Not live physics in the browser.** The server runs the whole skill synchronously inside
  one `POST /api/run_task` request (sub-second: mj_step is fast, ~28x real time per the chem-lab
  measurement above) and ships every ~0.05 s of simulated time (20 fps) as one JSON response;
  the browser just steps through those frames on a timer. No WebSocket, no streaming. This was
  the simpler of two options (the other being live step-by-step streaming) and is easy to swap
  later if a skill needs to run longer or needs mid-run user input.
- **Task matching is keyword-only for now** (`match_skill`): the library has exactly one
  skill, so there's nothing yet for an LLM to usefully choose between. This is the slot where
  the real "LLM composes skills" step belongs once more skills exist.
- **"Place it on the table" etc. isn't a skill yet.** `hold_test_tube` only picks up and holds;
  there's no skill to put the object down. If the task text asks for that anyway, the chat
  reply still runs the pick-up and adds a note that no skill exists for the rest, rather than
  silently stopping short or pretending to place it.
- **"Reset scene"** (new button, next to "Reset camera"): re-applies the poses from the last
  static load. No physics state lives in the browser or persists server-side between requests
  -- `/api/run_task` always starts a fresh `build()`, exactly like `/api/load` -- so reset has
  nothing to undo beyond snapping the displayed poses back.

## Skills (`llm_policy_maker/skills/`)

### `shadow_hand_hold_test_tube.py`: Shadow Hand picks the tube from the rack and holds it

- **Reference:** the user's photo (2026-11-13). The tube is upright, held on its upper part; index,
  middle and ring lie side by side across it (index on top), the thumb is opposite, the palm faces the tube,
  and the pinky is out of the way.
- **Setup:** robot `shadow_hand_x2`, **left hand**, scene `chem_lab`. Real contact physics
  (`mj_step`, no welds); the tube is lifted by finger friction only.
- **Phases:**
  1. pregrasp: rise to a safe height, rotate there, travel, then descend. The base pivots at the forearm root, about 0.3 m behind the fingers, so rotating near the bench swept the hand through the rack.
  2. approach along the palm normal.
  3. close the thumb first.
  4. close the fingers. Each digit **freezes 0.1 rad past first contact**. Full-force closing (about 20 N per fingertip, unbalanced) shoved the tube into the cavity wall and dragged the rack.
  5. lift 10 cm.
  6. straighten: rotate about the grip until the tube is vertical, since it was gripped at its in-rack lean.
  7. hold.
- **Grip geometry**, as `GripParams` in a frame built from the tube's measured axis and the
  **rack's yaw**:
  - The hand sits beside the rack's +y edge, palm facing -y, with the palm **just past the rack edge** (`grasp_n` = 54 mm). That's the only way the hand fits low enough for this grip: 62 mm of tube is exposed, while the index-to-pinky span is about 76 mm.
  - Fingertips slope down 10°, and the pinky is left open beside the rack.
  - The thumb is opposed, pressing from the wrist side.
  - The hand's (f, s, n) frame equals the world frame at base zero, so the base rotation is simply that frame.
- **Success check** (`Result`): tube lifted ≥ 80 mm, the thumb plus at least 2 fingers in contact at the end,
  and **the rack moved < 3 mm**.
- **Verify:** `.venv\Scripts\python.exe -m llm_policy_maker.skills.verify --out verify_out`
  prints PASS/FAIL and writes key-frame PNGs (`verify_out/` is git-ignored).
- **Status (2026-11-13), after the snug-cavity fix:** the nominal run PASSES (lifted 98 mm, tube 1° from
  vertical, rack moved 0.1 mm, all of TH/FF/MF/RF in contact). Robustness is **19/20**:
  - all 9 scene variations pass (rack and tube shifted up to 2 cm, rotated ±0.15 and ±0.3 rad);
  - all parameter nudges pass except `grasp_f` +3 mm.
  The valid (`grasp_f`, `grasp_n`) region is a diagonal band about 6 mm wide; the default (93, 58) mm is its
  max-margin point, so every neighbor within ±1.5 mm and ±2 mm passes. Before the fix the result was chaotic (14/20),
  because the tube leaned 15° and rattled in the cavity.

## Phase 2 upload path (2026-11-22)

- **Flow:** `POST /api/upload` (multipart: `.glb` file, name, longest dimension in mm, mass in g;
  all required, missing/non-positive -> 422, never guessed) runs the Phase 1 pipeline and saves
  to git-ignored `uploads/<hash of file+scale+mass>/`. Identical re-upload is a cache hit
  (measured 0.006 s vs 16.4 s first time). `GET /api/objects` lists saved objects;
  `GET /api/load?scene=upload_bench&robot=..&object=<id>` places one (object id is in the load
  cache key; existing scene/robot loads unchanged).
- **`upload_bench` scene:** chem-lab's table and all four robot mounts, no other objects.
  The object starts 0.5 mm above the table top, upright.
- **GLB is Y-up, MuJoCo Z-up:** `load_and_validate` rotates `.glb` files before scaling.
- **Limits:** 50 MB, GLB magic check, display names sanitized. Failed load/decomposition returns
  the QA report and places nothing; `unknown` statuses are shown as unknown.
- **Colors (2026-12-11):** `add_generated_body` carries the GLB's look into MuJoCo: base-color
  texture → PNG `<body>_tex_<hash>` + material on `<body>_visual_geom`; flat color factor → geom
  rgba; vertex/face colors → baked texture; no material → default. Multi-material GLBs are merged
  by trimesh into one visual, so they may look approximate (see DECISIONS).
- **Background jobs (2026-12-10):** the UI uses `POST /api/upload_jobs` (same fields; returns
  `{job_id}` once the bytes arrive) and polls `GET /api/upload_jobs/{id}` for
  `{stage, elapsed_s, stage_elapsed_s, done, result|error}`. Stages come from `run_pipeline(progress=)`:
  load, decomposition, geometry, cavity, physics, interaction. The jobs live in memory and are dropped
  an hour after they finish. `POST /api/upload` stays synchronous for scripts and tests.
- **Cost (measured 2026-12-10):** CoACD dominates. Mug (24k faces, not watertight, so CoACD remeshes
  it to 105k triangles): 219 s, giving 44 hulls. wine_glass: 8 s. Cylinder: 0.6 s. Geometry QA now
  measures against all hull triangles at once. The results are identical and it is 3–9× faster
  (mug 27 s -> 9 s).
- **Faster decomposition (2026-12-11):** CoACD treats any self-intersection (e.g. a mug handle shell
  overlapping the cup shell) as non-manifold and voxel-remeshes it: the 1.2k-face test mug became 93.5k
  triangles and took 132 s. `collision_proxy.prepare_for_decomposition` now runs first: meshes over 20k
  faces are decimated (`fast-simplification`), closed shells are boolean-unioned (`manifold3d`), and CoACD
  runs with `preprocess_mode="off"`. Input manifold3d rejects (open/broken meshes) keeps CoACD's own
  remesh (`"auto"`, `preprocess_resolution` 30 instead of 50). Default `mcts_iterations` 150 → 40.
  QA still measures against the original visual mesh. Measured one at a time: mug 132 s → ~20 s
  (50 hulls, surface p95 1.4 mm, volume ratio 1.36, was 1.74); wine_glass 9 s → 5 s; simple objects < 1 s.
  New params change the cache key; `load_cached_decomposition` falls back to the newest cache entry
  for the same file + scale, so existing uploads keep their stored hulls.
- **Delete (2026-12-11):** `DELETE /api/objects/{id}` → `uploads.delete_object`: removes every bench copy
  (`bench.remove_object_instances`) and the `uploads/<id>/` folder; 404 unknown, 422 malformed id.
  Learned skills, grasp memory and sessions that mention the id are kept. UI: trash button on each
  Select Object row, two-step inline confirm ("Delete?", 4 s), no browser dialog.
- **UI:** load and view only, plus a six-category QA panel. No pose editing, settle playback or skills.
- **Verified:** `.venv\Scripts\python.exe -m pytest tests/test_upload.py` -> 5 passed (re-run by
  Claude). After 2 s of stepping, all four robots show 0.14 mm drift and 0 deg tilt on the
  object. **Not yet checked in a real browser.**

## Multi-object upload bench (2026-12-10)

- **Layout:** `llm_policy_maker/bench.py` keeps `uploads/bench.json`, a list of instances
  `{iid (8 hex), object_id, placement, settled}`. The same object can appear more than once.
  Every robot shares the one layout. A new copy is placed at the free spot nearest
  `PLACEMENT_XY`, where its footprint circle (longest dimension) clears the others by 15 mm.
- **Build:** `robots.build(..., bench=instances, bench_override=(iid, Placement))`. Each instance is
  body `bench_<iid>`, added by `uploads.add_object_instance`. Its meshes are scaled to the
  placement size, and it sits at the saved settled pose, or at the placement's drop pose if it
  has never settled.
- **API:** `GET /api/bench`, `POST /api/bench/instances {object_id}`, `DELETE /api/bench/instances/{iid}`,
  `POST /api/bench/instances/{iid}/reset` (upright at its current XY, unsettled),
  `POST /api/bench/instances/{iid}/drop {robot, placement}`, and
  `GET /api/load?scene=upload_bench&robot=..&bench_layout=true`, which returns `bench: [{iid, ..., body}]`.
  Bench loads use a separate 8-entry cache keyed by the contents of the layout file.
- **Drop:** `placement.settle_bench` frees every instance and holds the robot at home. It stops
  once all objects are quiet (after ≥ 2 s: speeds ≤ 1 mm/s and 1 °/s for 0.25 s, *or* every pose stays
  within 1 mm / 1° for 1 s, which tolerates contact jitter and in-place rocking), or as soon as any
  object's centre drops 3 cm below the table top (off the table). A `not_settled` report lists
  `still_moving` (shown in the UI). A settled run saves
  every instance's pose, plus the dropped one's placement.
- **Legacy single-object path is unchanged:** `/api/load?object=`, `/api/objects/{id}/drop|placement`,
  `settle()`, `add_saved_object()`. The agent, skills and tests still use it.
- **UI:** picking an object in the Object dropdown adds a copy. A finished import adds a copy too.
  Left-click selects an object; a still left-click on empty space deselects (a drag still orbits).
  The placement panel (`#object-panel`, docked on the right edge of the window, separate from the
  robot/scene sidebar, since 2026-12-10) appears only while an object is selected; its close button
  deselects. It shows just the object's name,
  roll/pitch/yaw, X/Y, size and mass, with the Rotate/Move, Drop and Reset buttons. A still
  right-click on an object opens a "Remove" menu; a right-drag still pans.
- **Sidebar collapse:** a chevron in the SIMFERENCE header hides the whole sidebar; a chevron at
  the top-left of the view brings it back. The state is kept in `localStorage` (`lpm.panelCollapsed`).
  Since 2026-12-11 the toggle animates (pure CSS, 220ms ease-in-out): the panel stays 300px wide and
  mounted (no text reflow) and slides out via `margin-left`, while the flex `#viewport` grows on the
  same frames. `resize()` skips unchanged sizes and renders right after `renderer.setSize()` so no
  cleared frame is painted; the renderer, canvas and camera/controls are never recreated. Collapsed
  panel is `inert` + `visibility: hidden`; no animation on page load (`body.sidebar-ready` gate) or
  under `prefers-reduced-motion`; on narrow (≤720px) layouts it collapses instantly. The inference
  panel (slides out from behind the sidebar, `z-index` below it) and the right-hand object panel
  (slides off the right edge via `margin-right`, keeping the last object's fields rendered while it
  closes) use the same motion; their `hidden` attributes stay the source of truth, and CSS turns
  `[hidden]` into the closed slide state. `html, body` use `overflow-x: clip` so off-screen panels
  can never scroll the page sideways.

## Inference panel and Claude Code as the policy (2026-12-10)

- **UI:** the sidebar gains "Learn new skill" (disabled placeholder) and "Start Inference", which opens
  a second panel to the right of the sidebar with a message log and a "Type command.." box. That panel
  replaces the old in-sidebar "Task" chat. On the Upload bench a command goes to the coding agent;
  on other scenes it is still matched to a scripted skill (`/api/run_task`).
- **Queue (`llm_policy_maker/inference.py`):** one folder per command under `inference/` (git-ignored):
  `command.json` (status queued -> running -> done|failed, messages, a snapshot of the bench layout
  at send time) and `frames.json` once finished. API: `POST /api/inference/commands {text, robot, scene}`
  (Panda on upload_bench only, else 422), `GET /api/inference/commands/{id}`, `GET .../{id}/frames`,
  `GET /api/inference/watcher`. The browser polls every 1 s and shows whether a session is watching.
  No queuing (2026-12-11): an infer/learn command for Claude Code with no live watcher gets
  409 "Claude Code not connected." and nothing is stored; the chat shows that line.
- **Chained commands (2026-12-11):** within one chat the table follows the commands. `finish` stores
  `final_bench` on the command (the bench snapshot with each object's `settled` pose replaced by where the
  run left it). The browser keeps the last finished, played command id in memory and sends it as
  `continue_from`; `create_command` then snapshots that `final_bench` instead of `uploads/bench.json`. Runs
  never change the saved layout, but a **Drop in a chat** does (2026-12-11): the browser sends `continue_from`
  with the Drop, the server settles from that `final_bench` (`settle_bench(..., instances=base)`) and saves it
  with `bench.save_chained_settle`, first copying the pre-chat `bench.json` to `uploads/bench_snapshot.json`
  (oldest copy kept). `GET /api/bench` reports `has_snapshot`; Reset scene then calls `POST /api/bench/restore`
  (writes the snapshot back and deletes it). A stale `continue_from` falls back to the saved table and returns
  a `chain_note`. The chain breaks (fresh start, with a system message) when the previous
  command has not finished or `bench.json` changed since (`bench_revision` differs); the browser clears it on
  Reset scene and on any table reload. Objects left held in the air drop when the next session settles;
  the arm always starts from home. Selecting then deselecting an object restores the pose it was shown at
  when selected (`selectedOrigin` in app.js), not the loaded pose.
- **The policy is a Claude Code session, not the paid API** (user, 2026-12-10). Loop:
  `python -m llm_policy_maker.inference wait` runs in the background and exits when a command arrives
  (claims it; heartbeat file `inference/watcher.json`, live if < 5 s old) ->
  `inference start <cid> [--task free|lift|place_at] [--target <iid>]` opens an `agent.drive` session on
  the snapshot -> `agent.drive step --session inference/<cid>/session` per action ->
  `inference say <cid> "..."` for progress -> `inference finish <cid> --success|--fail "summary"` replays the
  session into one pose frame per 20 Hz tick, which the browser plays back. Then restart `wait`.
  Since 2026-12-11 the session tries a plan first: `inference scene <cid>` then
  `inference plan <cid> --file plan.json` runs saved skills and finishes the command by itself; the
  step-by-step loop above is for commands no saved skill covers (see "Planner" below).
- **Agent on the bench:** `AgentEnv(bench=..., target_iid=...)` builds the saved table (bodies `bench_<iid>`);
  `objects()` adds `name` ("cup #2") and `movable` for table objects; collision checks treat every bench
  object as an object, and any object in finger contact as carried. Task `free` takes the command text as
  its instruction and has no privileged checker; `lift`/`place_at` need a target iid. Frames use the same
  body indices as the browser's bench load (same robot, scene, instance order; cameras add no bodies).
- **Unique names:** placeable library objects have unique names, case-insensitive; a taken name becomes
  "mug 2", "mug 3" (`uploads._write_meta_unique`; `dedupe_names()` runs at app start and renumbers older
  duplicates, oldest keeps the name). Failed uploads are not counted. Copies on the table show as
  "cup #1", "cup #2" (`bench.display_names`). The Object dropdown has a search box (Enter picks the first match). Each Object option shows a
  thumbnail of its GLB (served by `GET /api/objects/{id}/model.glb`), drawn in the browser by one offscreen
  three.js renderer, lazily as options scroll into view, cached per page (2026-12-11).

## Phase 3a: generic pick-lift-place skill (2026-11-22)

- **Module:** `llm_policy_maker/skills/shadow_pick_place.py` (left Shadow Hand, `upload_bench`,
  any saved upload). Brief: `.claude/plans/phase3a_skill.md`; Codex report next to it.
  CLI: `.venv\Scripts\python.exe -m llm_policy_maker.skills.shadow_pick_place <object_id> [--params p.json] [--sweep] [--viewer]`.
- **`PickPlaceParams`** (Pydantic, bounded, every field described) is the schema Phase 3b's LLM
  fills: approach azimuth/tilt, grasp height fraction, grasp_f/s/n, backoff, gripping fingers,
  closing/release order, squeeze, per-joint pre/close/release targets, phase durations, lift
  height, descent speed, `place_xy_gain`, retreat lift. `describe_object(id)` gives the LLM the
  geometry summary.
- **Phases:** pregrasp -> approach -> close (freeze past contact) -> lift -> hold -> lower ->
  release -> retreat. Real contacts only. During lowering the hand's XY target is corrected by the
  object's observed XY error (`place_xy_gain`, via actuators only; uses privileged sim state).
- **Result** adds `failure_phase` + `failure_reason` (`toppled_before_grasp`, `no_contact`,
  `dropped_during_hold`, `place_offset`, `tipped_on_release`, ...). Pass thresholds (Claude's
  placeholders, module constants): tilt <= 10 deg before grasp, lift >= 80 mm, thumb + 2 fingers
  at end of hold, after release object within 10 mm XY and 5 deg of start orientation, no hand contact.
- **Sweep:** 13 cases (±1 cm x/y, ±0.3 rad yaw, ±3 mm grasp_f/n, ±5 deg azimuth); bar nominal + >= 80%.
- **Measured** (Codex, tests re-run by Claude: 12 passed; tube verifier still PASS):
  40x40x60 mm box 100 g: 1 hull, PASS, 11/13 sweep, 17.7x real time. 30x90 mm cylinder 80 g: 1 hull,
  PASS, 11/13, 17.2x. 10x75 mm cylinder 6 g: FAIL `toppled_before_grasp` (0/13) -- a free-standing
  light thin tube is knocked over during closing; left for the LLM loop to attempt, thresholds not loosened.
- **Hull count:** all three test objects decomposed to 1 hull; the cap question stays open until a
  concave upload is measured.

## Phase 3b: AMP-style in-loop agent on the Panda (2026-12-08)

- **Module:** `llm_policy_maker/agent/` (brief `.claude/plans/phase3b_amp_agent.md`, Codex report next to it).
  The LLM writes Python in a persistent interpreter (`interpreter.py`) against `sdk.py`:
  `observe profile rgb depth cloud calibration objects segment show preview check_collision move_to execute
  gripper home hold done remember save_skill` (`profile`, the pad-centre TCP and the force-limited
  `gripper` date from 2026-12-10, see "Robot profiles, Panda grip physics" below). Manual Messages-API loop (`llm_loop.py`): one strict
  `run_python` tool, `claude-opus-5-5`, effort `high`, streaming, append-only history, server-side refusal
  fallback (`fallbacks="default"`), cost logged per turn. `FakeClient` replays scripted code offline.
- **Cameras** (`sim_env.py`): `cam_left`/`cam_right` over-the-shoulder at (-0.68, ±0.48, 1.48), `cam_wrist`
  on `panda_hand`; 55° FOV; 640x480 to the LLM, 256x256 to the dataset. Control 20 Hz via `mj_step`.
  `build()` gained an optional `spec_hook` (pre-compile) for the cameras and target marker.
- **Tasks** (`tasks.py`): `lift` (>= 80 mm for >= 1 s in contact) and `place_at` (<= 20 mm xy, <= 10° tilt,
  released, 0.5 s settle), with default/vague/specific instructions; checker uses true state.
- **Recorder** (`recorder.py`): LeRobot v2.1-style layout under `datasets/` (git-ignored), parquet + 3 mp4s
  per episode, `meta/agent/` transcripts, `filter_successful()`. Not validated against the `lerobot` loader.
- **CLI:** `.venv\Scripts\python.exe -m llm_policy_maker.agent.run <object_id> --task lift|place_at [--fake-script f.py]`.
- **Verified (re-run by Claude):** `tests/test_agent.py` 6 passed; upload 5 + pick_place 7 passed; tube verifier PASS.
  A scripted policy using only the SDK lifts the 40x40x60 box 147 mm and places it 4.7 mm from target.
  Episode sim runs ~7x real time including 3-camera video; `observe()` ~0.14 s, ~1.2k image tokens/camera (estimate).
- **LLM access is Amazon Bedrock** (2026-12-08, user): `AnthropicBedrockMantle`, AWS profile `mujoco-sim`
  (keys live only in `~/.aws/credentials`; a local pre-commit hook blocks key patterns), us-east-1,
  `anthropic.claude-opus-5-5`, client-side refusal fallback to `anthropic.claude-opus-4-8`. Needs `boto3`/`botocore`.
  **Paid calls only when the user asks.** Routine tests use driver mode:
  `python -m llm_policy_maker.agent.drive start|step|status|finish --session sessions/<name>` (Claude Code or
  Codex plays the policy; each step rebuilds and deterministically replays prior steps, hash-checked).
- **First live episode (2026-12-08):** `lift` on a 40x40x60 mm 100 g box (upload `3c452e5b...`): **PASS**,
  rise 136 mm, held 2.1 s, 23 turns, 1 MotionRefused recovered, est. $0.40 at first-party prices (Bedrock
  billing may differ), cache reads working. Episodes 2-3 not yet run. **Done (2026-12-09): the user confirmed the lift visually** (`verify_out/bedrock_ep0_review.mp4`, left | right | wrist). 
- **Known gaps:** (1) the interpreter is in-process, so model code *could* introspect MuJoCo state; strict
  isolation needs a subprocess + RPC SDK. (2) `check_collision` reads the true object pose internally
  (returns only a verdict) -- a deliberate exception to "true state only for the checker". (3) segmentation
  labels act as a perfect segmenter. (4) LeRobot `episodes_stats.jsonl`/`video_info` schema unverified.

## Learn new skill (2026-12-10)

- The sidebar's "Learn new skill" and "Start Inference" open one right-hand panel in two modes
  (separate chat logs; learn mode also lists saved skills from `GET /api/skills`). Commands carry
  `mode: "infer" | "learn"` through the same queue (`llm_policy_maker/inference.py`).
- A learn command: the session solves the task with `agent.drive`, writes the routine as one function,
  then `inference verify-skill <cid> --file f.py --call "pick_up('cube')" --target <iid>` runs
  `learned_skills.verify` (fresh `AgentEnv` per trial, original table + randomized target placements,
  `lift`/`place_at` checker labels each run, no LLM) and `inference save-skill <cid> --name --doc`
  writes `learned_skills/<name>.py` + `index.json` (refused below 80% pass).
- Skills are per robot (2026-12-11): each `index.json` entry has `robot` (all saved ones are
  `franka_panda`; `save` records the command's robot). `GET /api/skills?robot=<id>` filters, and the
  learn panel lists only the selected robot's skills by name; clicking a name opens its description,
  example call and verification count. Agent sessions still load every skill (inference is Panda-only).
- `drive.start_session` execs all learned skills into the interpreter and `prompts.system_prompt`
  lists them ("call one first when it fits"), so inference can reuse a skill in one step.

## Robot profiles, Panda grip physics, settle and plausibility checks (2026-12-10)

Brief: `.claude/plans/brief_general_manipulation.md` (steps 1-3 of its plan; step 4, the grasp planner, is next).

- **`llm_policy_maker/profiles.py`:** `RobotProfile` per robot (end-effector type, hand body, `tcp_local`,
  `tcp_to_fingertip_m`, `pad_height_m`, `max_opening_m`, grip force default/max, grip speed, payload, reach,
  `topdown_reach_xy_m`). Filled for all four robots; only `franka_panda` has `sdk_supported=True`, and unmeasured
  fields are None. Skills read it through the SDK's `profile()` instead of hard-coding Panda numbers.
- **TCP = finger-pad centre:** `tcp_local = (0, 0, 0.1029)` in `panda_hand` (finger body 0.0584 + pad box
  0.0445). The fingertips reach 10.3 mm below it; the pad spans 17 mm. `sim_env.TCP_LOCAL` comes from the profile.
- **Panda physics (`robots.tune_panda`, applied in `attach_panda`, so every scene gets it):** gravity
  compensation on every Panda body (tracking error 3-11 mm before, under 1 mm after, 1.6 mm carrying the 0.9 kg
  hammer); `actuator8` is a stiff servo (20000 N/m) whose force range is the grip force (tendon force = 2x per
  finger); finger joint damping = force / speed limits closing to 0.05 m/s per finger; pad geoms carry solref
  (0.005, 2), solimp (0.95, 0.99, 0.001), solmix 1000, condim 4. `robots.set_panda_grip(model, force, speed)`
  changes force and speed on a compiled model.
- **SDK (`agent/sdk.py`):** `profile()`; `gripper(width, force=None, speed=None)` sets force/speed (they stay
  in effect until the next call) and ticks until the opening is still for two ticks (max 2 s);
  `observe()["grasped"]` = the fingers are stopped wider than commanded (proprioception only).
- **Scene settle (`AgentEnv._settle`):** before the first observation, physics runs with the robot held until
  every movable object rests (0.3-2 s, outside the time budget). `env.settle_report` lists objects that moved
  > 5 mm or tipped > 5°; `drive.start_session` returns it as `scene_settle`.
- **Plausibility (`llm_policy_maker/sanity.py`):** `instance_warnings(model, data, robot, body)` after a Drop
  (`placement.settle_bench` -> `warnings`, shown in the placement status line): density from mass over the
  CoACD proxy volume outside 10..25000 kg/m3, mass over payload, resting point beyond `topdown_reach_xy_m`.
- **Saved skills:** `pick_up` and `place_at` rewritten for the new TCP (`pick_up` reads `profile()`, keeps the
  fingertips 4 mm above the object's bottom, checks `grasped`; `place_at` lost its sag-correction loop) and
  re-verified (index.json).
- **Tests:** `tests/test_grip_physics.py` (steady 20 N squeeze, no slip, no sink-through for cube, rod, slab,
  6 g tube; profile, TCP at the pad centre, gripper semantics, settle, gravcomp accuracy), `tests/test_sanity.py`.

## Offline inference (2026-12-10)

- **Switch:** "Offline" in the Inference panel's agent switch (see Connect via API; until 2026-12-11 a
  checkbox kept in `localStorage` `lpm.offline`, still read once as the initial choice). With it on, the
  browser posts the command with `mode: "offline"`.
- **Server:** `inference.create_command` stores offline commands as `running` (so the Claude Code
  watcher never claims them) and `app.py` runs `offline.run(cid)` in a thread. No LLM is called.
- **`llm_policy_maker/offline.py`:** `plan(text, objects, skills)` is a fixed rule-based parser that
  returns one skill call (`pick_up(name)` with the lift checker, or `place_at(name, PLACE_TARGET_XY)` with
  the place_at checker) or raises `OfflineUnsupported`. `run` opens a drive session on the command's
  table snapshot, runs the call plus `done(True)` as a single step, then `inference.finish` replays it
  into frames and reports the checker. Refusals, skill errors and checker failures close the command
  as failed with "Switch Offline off to connect to an agent."
- `inference.finish(cid, success, summary)` also accepts `summary` as a callable(checker) ->
  (success, text), so a command closes once with its final verdict.

## Generalised grasping: `pick_any` and the grasp memory (2026-12-10)

- **Skill** `learned_skills/pick_any.py` (saved through `learned_skills.save`, verified 55/55 on
  11 objects × 5 randomized placements). Reads `profile()` (TCP = pad centre, fingertip and pad
  sizes, opening, grip forces), so it holds for any parallel gripper the SDK supports.
  1. Perception: the object's points from the three cameras (segment mask on depth), table height
     from the table's own points (median of the upper half; `objects()["table"].max_z` can be
     polluted by mislabelled pixels).
  2. Candidates: grid of centres on the footprint (8 mm) × closing angles (15°). For each, the slab
     the fingers sweep, sliced by height (pad-height bands from the lowest safe pad height up). A
     slice is graspable if the contiguous part containing the centre is narrower than the opening
     minus 5 mm, both finger columns are free of the object above the fingertips, and the pads
     overlap it by ≥3 mm. Per column the slice with the straightest walls (least width change to
     its neighbours) and a comfortable width wins.
  3. Ranking: geometry score (near the centre of mass, pad overlap, width) + 2 × grasp-memory prior.
     Each chosen candidate must pass `check_collision` before any sim time is spent.
  4. Attempt: approach, descend, `gripper("close", force)`, `observe()["grasped"]`, 3 cm test lift
     and check the object rose; then full lift and hold. Miss/slip/drop: record, open, back off,
     squeeze ×2 (to the 70 N max) and try the next candidate; never retry the same spot and angle.
     Stops before the episode's sim budget runs out.
- **Memory** `llm_policy_maker/grasp_memory.py`, file `learned_skills/grasp_memory.jsonl` (one row per
  attempt: object key, outcome, reason, force, features width/offset/angle/overlap/height/taper).
  `prior()` is a Gaussian-kernel vote of similar past attempts (same object ×1, others ×0.35)
  against the memory's base success rate. Writes only when `sdk.memory_writes` is on (real runs and
  `--train`), never during verification or drive replays. Replays stay deterministic: each call
  fingerprints the sim state and reads `snapshot(fingerprint)`, the rows that existed when that call
  first ran. `prompt_section()` adds per-object results and feature lessons to the agent prompt.
- **Offline:** "pick up X" maps to `pick_any` when saved (else `pick_up`).
- **Tools:** `tools/grasp_eval.py` (settle one object, run a skill on randomized placements with the
  lift checker; `--train` writes memory), `tools/gen_everyday_objects.py` (phone, book, mouse,
  bottle GLBs at real sizes/masses, `--upload`).

## Place on / into another object: `place_on` (2026-12-11)

Learned from the browser's Learn panel ("place one object on top or inside the cavity of another").

- **Checker** (`agent/tasks.py`, task `place_on`, `make_task("place_on", receiver_iid=...)`): the target
  touches the receiver, touches neither the table nor the gripper, has been slower than 1 cm/s with no
  gripper contact for the last 0.5 s (`env.rest_history`, written by `record_task_state`), and the receiver
  tilted ≤ 10° from its settled pose (`AgentEnv.initial_quats`, every movable object's orientation after
  settle).
- **Plumbing:** `inference start/verify-skill ... --task place_on --receiver <iid>`;
  `drive.start_session(receiver_iid=)` stores it in session.json so replays rebuild the same task.
- **Verification** (`learned_skills.verify(..., receiver_iid=)`): moves the receiver too
  (`randomized_bench(also=(receiver,), reach=...)`) and rejects placements beyond the robot's
  `topdown_reach_xy_m` − 4 cm. Instances never dropped in the browser get the pose the sim settles them to
  (`settled_copy`). Lift/place_at verification is unchanged.
- **Skill** `learned_skills/place_on.py`, `place_on(name, receiver)`: receiver's top = 99.5th percentile of
  its camera points, centre = middle of its top 1 cm (a rim ring or a top face); point sets are cleaned
  like `objects()` (median cluster, off the table), because table pixels at another object's foot can
  carry this object's label. Object bottom = the table when its lowest visible point is within 5 cm of it
  (the cameras never see an underside). Picks with `pick_up` (pinches 2.5 cm under the top, a ball's
  equator) and falls back to `pick_any` when `pick_up` refuses before moving (too wide, or its approach
  hits a neighbour). Carries 5 cm above the tallest object, lowers until the object's bottom is 8 mm over
  the receiver's top, opens 2 cm wider, retreats 8 cm. About 18 s of sim.
- **Offline:** "put/place/drop X on/onto/on top of/in/into/inside Y" -> `place_on(X, Y)` with the
  place_on checker, once the skill is saved (`offline._plan_place_on`). Other relations stay refused.
- **Tests:** `tests/test_place_on.py` (checker on a hand-built model, two-object randomization within
  reach, offline parsing).


## Connect via API (2026-12-11)

- **Sidebar "Connect via API"** (`index.html` `#api-block`): provider (Anthropic / OpenAI / AWS Bedrock),
  key fields (API key; or Bedrock access key ID + secret + optional session token + region, or an AWS
  profile name), model (dropdown of that provider's models, `llm_connect.MODELS`; each has a built-in
  $/MTok price in `KNOWN_PRICES`, and only listed models connect), effort (low/medium/high), cost cap per
  command (default $5). The provider list is in the HTML, so it shows even before `/api/llm` answers.
  `POST /api/llm/connect`
  checks the credentials with a free call (Anthropic/OpenAI `models.retrieve(model)`, Bedrock STS
  `GetCallerIdentity`) and keeps them in server memory only (`llm_policy_maker/llm_connect.py`);
  `GET /api/llm` returns the connection without the key (a `…abcd` hint); `POST /api/llm/disconnect`
  forgets it. A server restart forgets it too. The browser clears the key fields after connecting.
- **Agent switch** (replaces the Offline checkbox): Offline / Claude Code / API under the panel header,
  per panel (`lpm.agent.infer`, `lpm.agent.learn`; Offline hidden in Learn; API disabled until connected,
  locked while a command runs). Commands carry `agent: "claude_code" | "api"`.
- **Server (`llm_policy_maker/api_agent.py`):** API commands are stored `running` (the watcher never claims
  them) and `api_agent.run(cid)` runs in a thread: one planning call first (inference commands, see
  "Planner" below); if no saved skill covers the command, `inference.start(cid, "free")`, then a tool loop
  through `agent/providers.py` (one `turn()` shape for Anthropic first-party with server-side refusal
  fallback, Bedrock Mantle with the client-side fallback middleware, and the OpenAI Responses API (GPT-6.x calls tools only there; stateless `store=False`, output items
  incl. encrypted reasoning passed back unchanged), whose
  camera images follow the function results as one user message). `run_python` steps run on one open env
  (`drive.LiveSession`) and are recorded like `step_session`, so `inference.finish` replays them into
  frames. Learn commands add `verify_skill` / `save_skill` tools that call `inference.verify_skill` /
  `save_skill` (the 80% gate is unchanged). Stops at done(), end of turn, the cost cap, 30 turns,
  15 min, or the 30 s sim budget. `progress` (turns, cost) on the command feeds the status line.
- **Known gaps:** inference runs task "free" (no privileged checker; the agent's done() decides), as the
  Claude Code path does unless the session picks a checker. Cost is estimated from token usage and the
  built-in model prices (Bedrock bills separately). No cancel button.
- **Tests:** `tests/test_api_agent.py` (fake clients; no paid calls).

## Per-robot SDK bindings and `pick_any` for every robot (2026-12-11)

- **Bindings** `llm_policy_maker/agent/bindings.py`: one class per robot with the same interface
  (`prepare`, `use_arm`, `tcp_pose`, `solve`, `home_q`, `grip_value`/`apply_grip`/`substep`,
  `gripper`, `opening`, `grasped`, `is_robot`/`is_finger`/`is_gripper`, `state`/`action`). `AgentEnv`
  (`robot_id=`) and `AgentSDK` delegate to it, so `observe/execute/check_collision/gripper/home` and the
  verifier, Learn panel and Offline inference work on every robot. New SDK call `use_arm(side)` for the
  two-armed robots (`profile()["arms"]`); `observe()` adds `arm` and `arm_bases`.
  - `PandaBinding`: the old SDK behaviour, bit-identical (state hashes of `pick_any` runs unchanged).
  - `SO101Binding`: TCP = middle of the fixed jaw's face at pad height; DLS IK with seeds; jaw width
    ↔ angle from a measured gap table; `gripper(force=)` sets the jaw torque (default = servo stall,
    3.35 N·m ≈ 56 N at the 6 cm lever). The agent starts at `SO101_HOME` (jaw tilted 45°, 16 cm out,
    20 cm up). Jaw contacts use the Panda pad parameters (`robots.tune_so101`).
  - `HandBinding` (Shadow Hand x2 and G1): TCP = Phase 3a's grasp point (9.3 cm along the fingers,
    5.8 cm in front of the palm); `gripper("open"|"wide")` preshapes, `gripper("close", force)` closes
    thumb then fingers, each digit freezing just past first contact (squeeze = force × 0.005 rad/N);
    all four fingers grip. `grasped` = thumb and a finger on the same object.
    - `ShadowX2Binding`: closed-form IK of the 6-DOF virtual base, using the current base→palm transform
      (a load deflects the wrist) and the in-range one of the two Euler solutions; joint-limit margin 0
      (palm down needs a hinge at exactly ±π).
    - `G1Binding`: 7-DOF arm IK per side (seeded DLS). The agent starts at `G1_READY` (palm inward,
      fingers forward over the near table edge), not the scene's hanging-arms pose.
  - Robots other than the Panda have no wrist camera (the three fixed cameras only).
- `check_collision` ignores digit–digit contacts present at plan time (only the arm joints move).
- **Stores:** the Panda's skills stay at `learned_skills/` (root); other robots' in
  `learned_skills/<robot>/` with their own `index.json`. Offline "pick up X" and the Learn panel use the
  active robot's store. Grasp-memory rows carry `robot`; `prior(robot=)` reads only that robot's rows.
- **Skills (drafts, not saved to an index):** `learned_skills/so101/pick_any.py` (jaw: vertical, 35°/55°
  tilted, and a 21.8° tilt that stands the fixed jaw's face upright; corner penalty; lighter squeeze
  under 13 mm), `learned_skills/shadow_hand_x2/pick_any.py` = `learned_skills/unitree_g1/pick_any.py`
  (hand: top grasps palm-down square to the faces, pitched 0/20°, preferred under 9 cm; Phase 3a side
  grasps ≥ 5 cm above the table; the idle hand is parked; direct path for arms that cannot rise far).
- **Tools:** `tools/grasp_eval.py --robot` (per-robot start spot and reach). **Tests:** `tests/test_bindings.py`.

## Skill limits: reject objects a skill can't handle (2026-12-11)

- **Where:** a learned skill's index.json entry may carry `accepts`:
  `{"min": {...}, "max": {...}, "any_of": [{...}, ...], "why": {measure | min_<m> | max_<m> | any_of: reason}}`
  over the measurements of `AgentSDK.measure(name)`: `width_m`, `length_m` (footprint's thinnest and
  longest horizontal extent from the cameras), `height_m` (top above the table) and `mass_g` (the mass the
  user entered at upload or per placement; `sim_env.entered_mass_g`, since cameras can't weigh). Unknown
  mass rejects.
- **Enforced before motion:** `learned_skills.library_source` wraps every skill that has limits with
  `skill_gate` (`AgentSDK.skill_gate`). The wrapper measures the first argument (the object name) and raises
  `SkillRejected` ("pick_any on so101 can't handle phone: footprint width 74 mm is over the maximum 60 mm
  and height 8 mm is under the minimum 30 mm (...). Nothing was moved."). This covers Offline (reply
  starts "Rejected:"), agent sessions (the prompt lists each skill's limits, `describe_accepts`), skills that
  call other skills (`place_on` falls back from `pick_up` to `pick_any` as before) and `tools/grasp_eval.py`,
  which reports a rejected object once and leaves it out of the pass rate. The Learn panel shows the limits
  in the skill's description.
- **Why footprint, not per-height slices:** cameras see only the near half of a round object, so a slice
  of the 29 mm cylinder reads ~16 mm. Necks, stems and handles are therefore not measured separately;
  `any_of` covers "too wide, but tall enough to pinch a rim/wall/neck" (the mug at 69 mm on a 60 mm jaw).
- **Limits today:** Panda `pick_any` (index.json): mass <= 3000 g, and width <= 80 mm or height >= 30 mm
  (rejects the book). Shadow Hand x2 `pick_any` (index.json, saved): height >= 45 mm, 20 mm <= width
  <= 70 mm, mass <= 250 g. Drafts keep theirs beside the skill as `<skill>.accepts.json` until saved:
  SO-101 (mass <= 250 g, and width <= 60 mm or height >= 30 mm) and G1 (the Shadow Hand's, same hands).
  Every number has its reason in `why`.
- **Tests:** `tests/test_skill_limits.py`.

## Planner: one model call, then saved skills (2026-12-11)

- **What:** `llm_policy_maker/planner.py`. A command becomes a short plan of saved-skill calls; the server
  runs the plan with no model calls while the robot moves. It sits between Offline (one phrase, one
  skill) and the full agent (the model writes robot code step by step, 20-35 calls). No new switch: it is
  the first thing both agent modes try.
  - **API:** `api_agent._plan_first` measures the table (`planner.look`: a throwaway `AgentEnv`, camera
    measurements + the two fixed camera images) and makes one call with a single strict tool,
    `submit_plan` (`planner.request_plan`), on the connected model and effort. Then `planner.run`.
    Skipped when the robot has no saved skills or the table is empty.
  - **Claude Code:** `inference scene <cid>` prints the same instructions and table and saves the two
    images under `inference/<cid>/scene/`; the session writes `plan.json` and runs
    `inference plan <cid> --file plan.json` (`planner.submit`). A rejected plan prints `{"error": ...}`,
    exits 2 and leaves the command open.
- **Plan:** `{"steps": [...], "unsupported": ""}`, at most 8 steps (`MAX_STEPS`). Actions are a fixed list
  mapped to the robot's saved skills (`available_actions`); an action whose skill isn't saved isn't offered.

  | Action | Runs | End-state check (`tasks.check_goal`) |
  |---|---|---|
  | `pick_up(object)`, last step only | `pick_any`, else `pick_up` | `held`: gripper holds it, ≥ 5 cm above its start |
  | `place_at(object, xy)` | `place_at` | `at`: footprint centre within 2 cm of xy, upright, at rest |
  | `place_on(object, ref)` | `place_on` | `on`: the existing `place_on` checker |
  | `place_beside(object, ref, relation)` | `place_at` at a spot chosen at run time | `beside`: footprints ≤ 12 cm apart, within 45° of the stated side |

  Relations: `left_of`, `right_of`, `in_front_of`, `behind`, `next_to`, in the **robot's** frame
  (`tasks.RELATION_DIRS`: every bench mount faces +x, so left = +y, right = −y, in front of = −x toward
  the robot, behind = +x). `parse_plan` validates names, relations, reach and table edges before anything
  moves.
- **Run (`planner.run`):** task `plan` (new in `tasks.py`; `goals` stored in `session.json`), sim budget
  30 s per step. Per step, each as its own recorded `LiveSession` step so the replay stays bit-identical:
  1. `home()` (later steps), so the arm is out of the cameras' way.
  2. Place steps measure the table again from the cameras (`PERCEIVE_CODE`), so a step starts from where
     the previous one left things, not from the plan-time snapshot.
  3. `place_beside`: `beside_spots` lists free spots on that side (3 cm gap, then up to 30° off-axis, then
     up to 6 cm farther; free = on the table, in reach, footprints 1.5 cm clear of every object).
  4. Gripper-clearance probe (`PROBE_CODE`, the SDK's own `check_collision`): the open gripper coming
     down on each spot at four turns (0, ±45°, 90°). `pick_spot` takes the first spot clear at every turn;
     else the one clear at the most turns, with a "Tight spot" chat line; else the step fails. Added
     because `place_at` next to a 22 cm bottle hit it with the wrist.
  5. The skill call, then that step's `check_goal`.
- **Failure (user decision):** the run stops at the first step that errors or misses its check. The chat
  says which step, why, and how many had finished; objects stay where they are (`final_bench`), so the
  next command continues from there. No re-plan, no hand-over to the agent mid-run.
- **Hand-over before running:** a plan with `unsupported` set (or no tool call) goes to the step-by-step
  agent, with the planning call counted in its turns and cost. A plan that fails validation ends the API
  command ("The plan can't be run: ... Nothing was moved.").
- **UI:** the status line shows `step N of M` while a plan runs; the Claude Code and API switch tooltips
  say saved skills are planned first.
- **`pick_up` fix found by this work:** on a table with other objects, camera pixels at a neighbour's edge
  can carry the wrong label; the sphere's grasp centre was 54 mm off. `learned_skills/pick_up.py` now keeps
  only the point cluster around the median (as `objects()` does). Re-verified through `learned_skills.verify`
  and re-saved: sphere 1/10 → 10/10, bottle and cylinder 4 10/10 unchanged, cup refused before moving
  (7.5 cm across, gripper opens 8 cm).
- **Limits:**
  - `place_at` / `place_beside` use `pick_up` only (no `pick_any` fallback), so anything over ~7.5 cm
    across can't be placed beside things, though `place_on` and `pick_up` (via `pick_any`) handle it.
  - A "tight" spot can still fail in the air: the probe can't know how the grasp will turn the gripper.
  - The action list is fixed: a newly learned skill is not usable in plans until an action is added for it.
  - Other robots have only `pick_any`, so their plans are pick-only.
  - Offline is unchanged (one skill per phrase; it does not use the relations).
  - `place_at` and `place_on` keep verification records made before the `pick_up` fix.
- **Tests:** `tests/test_planner.py` (validation, spot geometry, the goal checker, both paths end to end
  with fake clients, the stop-and-report path).
