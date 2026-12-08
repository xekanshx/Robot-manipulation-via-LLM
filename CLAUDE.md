# CLAUDE.md — mujoco-sim

Living record of how this repo works and every structural decision made on
it. **Follow the `smartwork` skill (`.claude/skills/smartwork/SKILL.md`) on
every task:** ask instead of deciding on anything ambiguous, push back with
reasons when you disagree, and update this file in the same task. **Also follow the
`codex-orchestration` skill (`.claude/skills/codex-orchestration/SKILL.md`):** Opus plans,
orchestrates and reviews; the local `codex` CLI does all implementation and token-heavy work.

Remote: `origin` = https://github.com/xekanshx/Robot-manipulation-via-LLM (local `master` pushes to `main`).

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

## Layout (current)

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

## Known state of the chem-lab sim (2026-11-13)

- Playback is kinematic: recorders set forearm `body_pos` and finger `qpos`
  directly and call only `mj_forward`. Nothing calls `mj_step`, no actuators are driven, and
  grasped objects are re-parented as rigid children. Grasps cannot fail.
- Output is mp4 only. There are no per-step observations, actions, language or success labels
  yet, so the data is not usable for VLA training as-is.

## Current scope

- Done: the **"LLM as policy maker"** frontend, where the user picks a scene
  and a robot and it loads into MuJoCo. Do **not** use the motion project's frontend.
- In progress: the first scene, **chem-lab** (2026-11-13). The user expects to make a few
  corrections to it.
- Later, separately: skills, more objects, more scenes.
- **Target product (2026-11-21, user's stated direction):** a tool for robotics labs to
  collect training data. User uploads an arbitrary GLB object; it's placed in MuJoCo with
  a robot; an LLM proposes/parameterizes a grasp-and-manipulate skill for that specific
  object, which is then verified against real physics the same way `shadow_hand_hold_test_tube`
  is verified today; once a skill passes, many randomized runs are recorded into a dataset.
  This is a large extension of the current scope, not yet started. See "Generalized object
  grasp learning roadmap" below.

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
  step) with scene and robot pickers, a model info panel, a 3D view with orbit
  controls, a chat panel that runs a skill, and a "Reset scene" button. The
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

## Decisions log

- 2026-12-09 (user): Phase 3b lift episode visually verified, so it is marked done. **Phase 4:** an uploaded object can
  be rotated, resized and moved **in the 3D view** (TransformControls plus numeric fields), and **Drop** runs
  about 2 s of real physics server-side and plays it back. The settled pose becomes the start state for `/api/load`
  and the Panda agent. Resizing is a **uniform scale with mass scaling by volume**: no CoACD rerun, and the mass can
  be overridden. A live physics session was rejected for now. Tests use a **Codex-generated object set** (cylinder,
  sphere, mug, wine glass, thin tube, disc), lifted in free driver mode. Briefs:
  `.claude/plans/phase4a_placement_gravity.md`, `phase4b_test_objects.md`.
- 2026-12-09 (user): **UI and visual verification is done by the user**, not by Claude driving a browser. Claude
  reviews code and re-runs the tests, then hands over a click-checklist.

- 2026-12-08 (user): **adopt an AMP-style in-loop agent as a data generator** (after comparing
  with Apple's AMP1, arXiv 2611.09892: LLM writes Python against a sense/perceive/move SDK in a
  persistent interpreter, closed loop, no meshes, parallel gripper). Kept alongside, not replacing,
  the scripted Shadow Hand path. Decided: robot **Franka Panda** first; LLM via the **Anthropic API**
  (`anthropic` SDK, zero-arg client: `ant auth login` or `ANTHROPIC_API_KEY`); perception is
  **camera-derived** (MuJoCo RGB/depth/segmentation renders -> point clouds; true poses go only to
  the success checker); episodes recorded in **LeRobot format**. Brief: `.claude/plans/phase3b_amp_agent.md`.
- 2026-12-08 (user): new standing skill `codex-orchestration` (Opus orchestrates/reviews, Codex
  implements). Repo connected to GitHub `xekanshx/Robot-manipulation-via-LLM`; `collision_proxy_out/`
  and `.claude/settings.local.json` are git-ignored.

- 2026-11-21: Phase 1 collision-proxy generator follows the reviewed plan in
  `.claude/plans/` (source plan held in the user's Claude plans directory):
  caller-declared scale/mass, deterministic CoACD decomposition, non-colliding
  visual mesh carrying the mass, group-3 zero-mass proxy meshes, and separate
  geometry/cavity/physics/interaction QA. No existing chem-lab proxy was changed.
  End-to-end verification later completed with the pinned dependencies in the
  project venv. See `CODEX_PHASE1_REPORT.md` for measured results.

- 2026-11-22: Added `tools/preview_generated_cylinder.py` as an isolated Phase 1
  contact preview. It creates a 10 x 75 mm solid cylinder, generates its CoACD
  proxy, checks Phase 1 QA, then has the left Shadow Hand grasp, lift, and
  release it using real contacts. The existing rack supports the cylinder at
  the start; the script does not add an upload path or general grasp planner.
  Headless run: `.venv\\Scripts\\python.exe -m tools.preview_generated_cylinder`.
  Add `--viewer` to watch the live MuJoCo run. Local check: one proxy hull,
  all QA categories pass, thumb plus FF/MF/RF contact at lift, 99 mm rise,
  and the cylinder falls back after release. A free-standing cylinder without
  the rack toppled during approach, illustrating a grasp setup limit rather
  than a proxy QA failure.

- 2026-11-13: Adopted the `smartwork` working agreement (project skill). The user owns
  structural decisions.
- 2026-11-13: The "LLM as policy maker" frontend is the current deliverable; do not
  reuse motion-frontend.
- 2026-11-13 (user): view in the **browser** (three.js). Python builds the
  MuJoCo model and the browser only draws it. Native-viewer and
  WASM options were rejected.
- 2026-11-13 (user): **fresh UI**; reuse only this repo's Python backend
  (`server/scene_export.py`). The old `server/` web viewer is left untouched.
- 2026-11-13 (user): robots = Shadow Hand ×2, Unitree G1, SO-101, Franka
  Panda. The user asked for "SO-100" and then chose the **SO-101** variant;
  the single Shadow Hand was dropped.
- 2026-11-13 (user): scenes are **robot only** (floor + robot); no bench or objects yet.
- 2026-11-13 (user): SO-101 and Panda assets were **copied from local motion copies**
  instead of fresh downloads from Menagerie.
- 2026-11-13 (Claude, minor): package name `llm_policy_maker/`, port 8100
  (the old `server/` uses 8000), G1 pelvis at standing height 0.793 m, Shadow
  Hands side by side. Easy to change.

- 2026-11-13 (user): first scene = **chem-lab**, reproducing hand_policy's bench with
  its size and orientation changes. Layout = **the G1 layout** (latest).
- 2026-11-13 (user): app has a **scene picker plus the robot picker**, with a per-robot `Mount` per scene.
- 2026-11-13 (user): the pipette starts **resting on the table**, not held. Because the G1
  layout's nose-down pipette topples as a free body (measured: it fell off the table), the user chose a
  **pipette stand** over lying it flat or welding it.
- 2026-11-13 (user): **all objects movable** (freejoint).
- 2026-11-13 (user): rack and open-bottle collision uses **primitive proxies** (not
  convex decomposition, not deferring). Claude also gave the tip box a box proxy under the
  same rule, because of its measured creep.
- 2026-11-13 (user): keep the test tube at hand_policy's **22 mm × 7.4 mm**, although
  real tubes are 75–150 mm.
- 2026-11-13 (Claude, minor): chem-lab mounts for Shadow ×2, SO-101 and Panda, the
  G1 leg crouch pose, the G1 arm home pose, object masses, and the stand's size. All are
  placeholders that are easy to change.

- 2026-11-13 (user): the first skill is a Shadow Hand holding the test tube from the rack, with the photo grip.
- 2026-11-13 (user, after Claude's pushback): the test tube is now **10×75 mm** (`chem_lab.TUBE_*`, a
  scene-local override; hand_policy's 22 mm constant is unchanged). The 22 mm tube left only 8.8 mm
  above the rack, less than one finger's thickness. This supersedes the earlier "keep 22 mm" decision.
- 2026-11-13 (user): grasps use **real contact physics**, not welds or kinematics.
- 2026-11-13 (user): Shadow Hands move on an **actuated 6-DOF base** per hand (`robots.py`:
  slides then XYZ hinges at the forearm root, position actuators, gravity compensation on the hand).
- 2026-11-13 (user): the skill uses the **left hand** (nearest the rack).
- 2026-11-13 (Claude, minor): `base_spec()` uses radians (`compiler.degree = False`), because MjSpec defaults
  to degrees and had silently clamped the base hinges to ±3°. Also chose the skill's location
  `llm_policy_maker/skills/`, the 3 mm rack-disturbance limit, and the 10 cm lift.

- 2026-11-13 (user): **snug cavity collision**. The tube's cavity gets a 12-segment collision ring sized to the tube
  plus 0.5 mm (`chem_lab.add_snug_cavity`); the visual cavity is unchanged. Claude applied it to
  the occupied cavity only, and the helper can fit others. A square sleeve was tried first and still let the
  tube lean 11° into a corner.
- 2026-11-13 (Claude, within the approved proxy rule; flagged to the user): the test tube collides as a
  **9.5 × 75 mm cylinder** (`chem_lab.add_test_tube`). The generated tube mesh is oval and narrower at
  the bottom (about 8.9 × 7.3 mm), so it rattled in any round sleeve. The visual is about 1 mm narrower than the
  collision near the bottom. The tube is also seated on the measured cavity floor; csb's estimate was 3 mm high.

- 2026-11-13 (user): add a **chat UI** to run a task by name, with a **reset-scene button**.
- 2026-11-13 (Claude, minor; flagged, not asked first because both are easy to change): chat
  task matching is **keyword-only** (one skill exists, so there's nothing to meaningfully route
  with an LLM yet), and skill results are a **recorded pose trajectory played back** in the
  browser, not live physics streaming. If a future skill needs to run long, or the user wants
  to watch it live rather than after the fact, that's the point to revisit the second choice.

- 2026-11-21 (user, after comparing against `../motion/live_policy`): the product direction is
  **arbitrary uploaded object -> LLM-proposed grasp skill -> physics verify -> dataset**, not an
  RL/learning loop. The LLM's job is to *parameterize* a scripted skill (frame, phases, grip
  params) per object and iterate against the same kind of pass/fail + robustness check
  `shadow_hand_hold_test_tube` already uses, not to train a policy over many rollouts.
  `live_policy`'s Bedrock-planner + Pydantic-schema pattern (one LLM call -> validated step
  sequence, checked against live scene state) is the reference design for the "LLM composes/
  parameterizes skills" step once this exists; its SO-101-only hardcoding and weld-after-grasp
  shortcut are not things to copy.

- 2026-11-21 (user): starting phase 1 of the roadmap below, **generic collision-proxy
  generation**, with **coacd** (pure pip, no external binary) as the decomposition library.
  A technical review of the first draft plan caught it inventing a `max_pieces` coacd
  parameter (the real one is `max_convex_hull`), an invented `Result.ok` field (the real
  `shadow_hand_hold_test_tube.Result` field is `success`), and a `mass=0` on both the visual
  and proxy geoms (the repo convention, confirmed in every chem-lab object, puts the body's
  mass on the single visual mesh geom and `mass=0.0` only on proxies -- all-zero mass doesn't
  compile for a freejoint body). The revised plan (`collision_proxy.py`, not yet written)
  replaces the single settle check with four QA categories -- geometry, cavity/free-space,
  physics, interaction-probe -- each reporting `"pass"/"fail"/"unknown"` rather than silently
  treating an unverifiable result as a pass, and documents that units/real-world scale and
  semantic cavity detection cannot be derived from geometry alone (explicit `assumed_scale`/
  `mass_kg` inputs are required, never guessed).
- 2026-11-21: **Phase 1 implemented** (`llm_policy_maker/collision_proxy.py`,
  `tools/verify_collision_proxy.py`, `trimesh`/`coacd`/`pydantic` pinned in `requirements.txt`),
  written by the `codex` CLI per the orchestration decision above and reviewed by Claude; see
  `CODEX_PHASE1_REPORT.md` and `collision_proxy_out/verification/results.json` for full
  per-target measurements. Spot-checked against the plan: mass lives on the visual mesh geom
  only, proxies are `mass=0.0` in `PROXY_GROUP`, `Result` matches the existing
  `success/detail/metrics` shape plus the new `status` field, and CoACD runs inside a
  `ProcessPoolExecutor` with an enforced timeout (coacd itself has none). Real findings worth
  tracking, not blockers for this phase's scope:
  - CoACD's default params (`threshold=0.05`, `max_convex_hull=-1`) produced **89 hulls** for
    `reagent_bottle_open` and **40** for `purple_tube_rack` -- far more than the hand-tuned
    proxies (33 and 674 respectively, though not directly comparable). Usable for QA today,
    but likely too many contacts for real-time grasp skills later; revisit `threshold`/
    `max_convex_hull` tuning before phase 3 relies on generated proxies for live robot contact.
  - The generic 2%-of-bounding-diagonal surface-error check **false-fails the existing
    hand-tuned bottle proxy** (2.96mm vs 2.495mm limit) -- a known, deliberate gap near the
    open mouth, not a real defect. The generic check is usably strict for a sealed/solid
    object but needs either a wider tolerance or an "intentional opening" exemption before
    phase 1's QA numbers are read as a drop-in objective score for hand-tuned proxies too.
  - Geometry QA on both real assets reports `unknown` (not `pass`) because their visual OBJs
    aren't watertight, so `trimesh`'s volume check can't run -- expected and documented, not a
    bug, but it means phase 1's QA can't yet give a full PASS on either real chem-lab mesh
    without object-specific probes supplied by a caller.
- 2026-11-21 (user): **implementation work (and other token-heavy research) in this repo is
  delegated to the local `codex` CLI** (already authenticated on this machine), run in
  parallel where tasks are independent; Claude's role narrows to planning, asking clarifying
  questions, reviewing Codex's output against the plan, running verification, and keeping
  this file updated -- not writing the bulk of the code itself. Reaffirmed alongside a
  sharpened standing rule: never follow a proposal blindly, challenge anything disagreed
  with (with reasons), and never assume a missing detail -- ask directly instead.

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
- **Known gap:** the Phase 1 OBJ visual round-trip **loses GLB textures/material binding**
  (objects render untextured); the QA note says so. Not fixed.
- **Known gap:** upload blocks the HTTP request during CoACD (about 16 s for a 2-piece cylinder).
- **UI:** load and view only, plus a six-category QA panel. No pose editing, settle playback or skills.
- **Verified:** `.venv\Scripts\python.exe -m pytest tests/test_upload.py` -> 5 passed (re-run by
  Claude). After 2 s of stepping, all four robots show 0.14 mm drift and 0 deg tilt on the
  object. **Not yet checked in a real browser.**
- **Process note:** Codex's sandbox has no network (it cannot `pip install`) and it was killed
  when launched with a trailing `&` inside a backgrounded shell; run `codex exec ... < /dev/null`
  as the background command itself. Codex left permission-locked `.pytest_*` scratch dirs in the
  repo root (git-ignored; delete by hand).

- 2026-11-22 (user): Phase 2 decisions: new clean `upload_bench` scene; scale and mass are
  required form fields; uploads stored on disk keyed by content hash; UI is load-and-view only.
  Claude chose (minor, flagged): glTF Y-up -> Z-up rotation, optional `object` param on
  `/api/load` instead of per-upload scenes, request-blocking CoACD for now.
- 2026-11-22 (user): **Codex effort rule.** Default `codex exec` runs to **medium** reasoning
  effort (`-c model_reasoning_effort="medium"`) for well-specified tasks (endpoints, UI, tests,
  refactors, plumbing); use **high** for Phase 3 grasp/physics logic, physics debugging, or briefs
  with open design questions. Model stays the config default (`gpt-6-sol`) until a medium-effort
  trial is compared; consider a smaller model only after that. Claude's review + test re-run
  remains the accuracy check.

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
  `observe rgb depth cloud calibration objects segment show preview check_collision move_to execute
  gripper home hold done remember save_skill`. Manual Messages-API loop (`llm_loop.py`): one strict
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

## Open questions
- Phase 2 upload loses GLB textures (see "Phase 2 upload path"); worth fixing before users see grey objects?
- The pinky is left open and the forearm housing is bulky. Low grips need the palm beside the rack, not over it.

- Does the old `server/` viewer stay, or should it be removed now that
  `llm_policy_maker/` exists?
- The loaded scene is static (no `mj_step`). Should it become a live physics
  session, which skills will need?
- The robot mounts in chem-lab, apart from the G1's (which comes from hand_policy), are placeholders.
- With the stand, the pipette's rest pose has a 5° lean. hand_policy's G1 pickup
  assumes it stands exactly vertical. Re-check the pickup skill when skills are ported.
- Mesh-hull collision on the pipette and test tube is coarse (a cone around the
  nozzle). Real contact grasps may need proxies for these too.
- No skill places an object back down yet (`hold_test_tube` ends holding it in the air).
  The chat UI flags this instead of hiding it, but "pick up and place" tasks need a second
  skill before they can actually complete.
