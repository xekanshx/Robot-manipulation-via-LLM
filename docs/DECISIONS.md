# Decisions — technical decisions and reasoning

Dated log; the user owns structural decisions (see the `smartwork` skill). Newest entries are added at the top of the log.

## Log

- 2026-12-11 (user: "ok add a planner step", after Claude compared the project with Apple's AMP and
  proposed it; the user chose all three options below): **Planner: one model call picks saved skills, the
  server runs them.**
  - **Where it sits: inside both agent modes**, no new switch (alternatives: a fourth "Plan" switch; API
    mode only). API mode makes one planning call on the connected model; a Claude Code session writes the
    plan. The step-by-step agent runs only when no saved skill covers the command.
  - **On a failed step: stop and report** (alternatives: re-plan from the new table state; hand the rest to
    the step-by-step agent). Objects stay where they are; the chat names the step and the reason.
  - **Left/right are the robot's** (alternative: the viewer's, as seen in the browser). Left = +y,
    right = −y, in front of = nearer the robot, behind = farther.
  - Claude chose the rest, **open to the user's correction**: a fixed action list (`pick_up`, `place_at`,
    `place_on`, `place_beside`) instead of exposing every saved skill by name; at most 8 steps; 30 s of sim
    per step; `pick_up` only as the last step; `place_beside` aims for a 3 cm gap and passes at ≤ 12 cm
    apart within 45° of the stated side; `place_at` passes within 2 cm; held = ≥ 5 cm above the start; the
    arm goes home between steps and the table is re-measured from the cameras before each place; a plan
    the model marks `unsupported` (or no plan at all) goes to the step-by-step agent, an invalid plan ends
    the command; the planning call is counted in the command's turns and cost.
  - **Gripper-clearance probe** (Claude, after a real-table failure: `place_at` beside the 22 cm bottle
    hit it with the wrist): each candidate spot is checked with the SDK's `check_collision` at four gripper
    turns; a spot clear at only some turns is used with a "Tight spot" note rather than refused, because
    refusing rejected a spot where the real skill succeeded. Rejected: rehearsing each step on a copy of
    the sim first, since a real robot has no copy to rehearse on.
  - **Saved skill `pick_up` changed** (Claude; the user did not ask for this, so say if it should be
    reverted): it now drops stray camera points far from the object's median before taking the grasp
    centre. On the user's table (sphere, bottle, cylinder 4, cup) the old skill lifted the sphere 1/10
    (centre 54 mm off); the new one 10/10, bottle and cylinder 4 10/10 before and after, cup refused by
    both (too wide). Re-saved through the normal verifier; its index record now holds these numbers.
    `place_at` and `place_on` call `pick_up` and were not re-verified.
  - Implemented by Claude directly (user: no Codex this session). No paid call was made.

- 2026-12-11 (user: "disable queuing for claude code in the inference and new skill section. just return
  with claude code not connected"): **No queuing for Claude Code.** If no Claude Code session is watching,
  `POST /api/inference/commands` (infer and learn) returns 409 "Claude Code not connected." and stores
  nothing (was: queued until a session started watching). Offline and API commands are unchanged.

- 2026-12-11 (user: "add a new option in the left sidebar, connect via api", and chose the options Claude
  laid out): **Connect via API.** Providers: Anthropic, OpenAI **and** AWS Bedrock (user added OpenAI to
  the proposed Anthropic/Bedrock). Key kept in **server memory only** (alternatives: a file in the home
  folder, browser localStorage; rejected as plain text on disk / readable by page scripts). The panels
  pick who runs a command with an **explicit Offline / Claude Code / API switch** (alternative: API
  silently replacing Claude Code while connected; rejected so spending is always a visible choice).
  **$5 per-command cost cap + model picker**, default Opus 5.5 / GPT-6.2 Astra / Bedrock Opus 5.5 (alternatives:
  $2 fixed, or no cap). Claude chose the rest: free credential checks on connect, OpenAI via the Responses API (user flagged the GPT-5 models as outdated; GPT-6.2 needs Responses
  for tool calls), inference as
  task "free". Same day, user: **model is a dropdown per provider and the form has no price fields**
  (prices are built in per model; only listed models connect, so the cost cap always has a price). Implemented by Claude directly (user: no Codex this session).

- 2026-12-11 (user reported every Drop ending `not_settled`; Claude chose the fix): **Drop settle also
  accepts "no net motion".** Cause: an old 40 cm, 4-hull Cylinder 3 on the table jittered at up to
  1.7 °/s while moving 0.002 mm / 0.004° per 0.5 s, so the all-objects speed test (≤ 1 °/s for 0.25 s)
  never passed. Added: settled if no body's pose changed > 0.5 mm / 0.5° over 0.5 s (same rates, averaged).
  The speed test is kept. Not caused by the collision-shape speed-up.
- 2026-12-11 (user reported moving/rotating some objects ends `not_settled`; Claude chose the fix):
  **Drop stillness window widened to 1 mm / 1° over 1 s.** Cause: the fork (3 hulls) lying flat rocks in
  place forever, ~0.65° peak-to-peak with contacts flipping 5↔6, drifting 0.05 mm in 10 s, so the
  0.5° window never passed. Every body counts, so it blocked Drop for every object. Same average speed limit.
  Also: "fell off table" now needs the centre 3 cm (slab thickness) below the top. A spoon slapping flat
  dipped 0.5 mm under it for one step and was reported as fallen. `not_settled` now names the moving objects.
  Checked: 6 bench objects × {as-is, yaw 45, roll 90, pitch 90, +40 mm} on Panda and Shadow Hand: 60/60 settle.

- 2026-12-11 (user chose option 2, "repair and simplify the mesh before CoACD", over retuning CoACD alone
  or a coarse-proxy-first UI): **Uploads repair meshes before CoACD.** Claude chose `manifold3d` (boolean
  union of overlapping closed shells) + `fast-simplification` (decimate > 20k faces), plus
  `mcts_iterations` 40 (measured no quality loss). Open/broken meshes fall back to CoACD's remesh at
  resolution 30. Mug 132 s → ~20 s with a tighter fit. Mug cavity QA still fails (the proxy fills the cup),
  as before.
- 2026-12-11 (user: "add a feature that lets me delete an object" in the object list; Claude chose the
  details): **Deleting an object** removes its folder and all its table copies; learned skills / grasp memory
  are left alone; inline two-step confirm instead of `window.confirm`. No guard against deleting an
  object mid-upload or mid-run (the server tracks neither by object id).

- 2026-12-11 (user: "keep the original GLB colors on upload"; Claude chose the mechanism): **Uploaded
  objects keep their GLB colors.** `add_generated_body` binds them explicitly, since MuJoCo's OBJ loader
  ignores the MTL: a base-color texture becomes a PNG + MuJoCo texture/material (name carries a PNG
  content hash, because `/api/textures` is cached for an hour); a flat color factor becomes geom rgba;
  vertex/face colors are baked to a texture. Still **one visual geom per object** (placement and skills
  use `<body>_visual_geom`); the alternative, one geom per glTF material, would be exact for
  multi-material GLBs, which trimesh's `to_mesh()` may flatten to vertex colors. None of the current
  uploads are multi-material. Existing uploads pick it up without re-upload.

- 2026-12-11 (user's learn command "place one object on top or inside the cavity of another"; Claude chose
  the mechanism, open to change): **`place_on` skill and checker.**
  - **Success = resting on the receiver:** touches it, touches neither table nor gripper, still (< 1 cm/s) for
    0.5 s, receiver tilted ≤ 10°. Chosen over an xy/height target (a cavity's resting height depends on the
    shapes; contact + rest needs no per-pair numbers).
  - **Verification moves both objects** (target and receiver), within top-down reach − 4 cm; otherwise a skill
    could memorise the receiver's position. Unsettled bench objects are settled in sim instead of refused.
  - **One general skill, not per-pair:** release 8 mm above the receiver's measured top, centred on its top
    1 cm, and let it settle; works for cavities and flat tops alike.
  - **`pick_up` first, `pick_any` as fallback** inside `place_on`: `pick_any` pinches balls above the equator
    and they creep out during a carry (seen: 42 mm closing on a 50 mm sphere, dropped 6 s later). Fixing
    `pick_any` itself was left to its owner session.
  - **Offline parser** maps "put X on/onto/in/into/inside Y" to `place_on` once saved (consistent with the
    2026-12-10 rule "offline = saved skills only"); other relations stay refused.
- 2026-12-11 (user chose, from Claude's options): **Drop in a chat keeps the robot's results, with undo.**
  Bug: after a chain of place-in-cup commands, dragging one object and clicking Drop rebuilt the table from
  `uploads/bench.json`, so every object came back out of the cup. Now a Drop sent with the chat's
  `continue_from` settles from that command's `final_bench` and saves the result as the table; the pre-chat
  layout is kept once in `uploads/bench_snapshot.json`, and Reset scene restores it. This amends the entry
  below ("saved layout is never changed"). Rejected: saving with no undo; a separate chat-only Nudge tool.
- 2026-12-11 (user asked; Claude chose the mechanism): **the scene follows the commands within a chat.**
  The next command starts where the previous run left the objects, not from the saved layout. State lives
  server-side on the finished command (`final_bench`); the browser holds only the previous command id (in
  memory, so a page reload starts fresh). Chosen over writing poses back into `uploads/bench.json` (would
  overwrite the user's layout) and over the browser storing full poses (the server already has them).
- 2026-12-10 (user, from Claude's review of `.claude/plans/brief_general_manipulation.md`): **general
  manipulation, steps 1-3.** Implemented directly by Claude in this session (the user waived Codex for it).
  - **TCP = finger-pad centre** (was 4 cm below the hand, 63 mm above the pads). Chosen over keeping the old
    TCP and documenting the offset; the saved `pick_up`/`place_at` were rewritten and re-verified.
  - **Grasping will generalise through an SDK grasp planner** (scored antipodal candidates within the robot
    profile), not one learned skill per shape class. Not built yet; next step after the user's check.
  - **Panda physics** (`robots.tune_panda`, applied at attach time; the Menagerie MJCF is unchanged): gravity
    compensation on the arm; force-limited gripper (20 N per finger default, 70 N max, 0.05 m/s per finger
    via finger damping = force/speed); finger-pad contacts solref (0.005, 2), solimp (0.95, 0.99), solmix
    1000, condim 4. (Claude) Each part is there because of a measured failure: without a speed limit the
    cube slipped; with default pad stiffness the fingers sank through an upright 1 cm tube; with stiff pads
    at damping ratio 1 the squeeze chattered on flat faces (20 +- 7 N). The 20 N default (not 70 N) is from
    the hold test: 20 N already holds 3 kg on every test shape.
  - **Robot profile** (`profiles.py`) for all four robots; only the Panda is SDK-supported. SDK `profile()`,
    `gripper(width, force=None, speed=None)` waits until the fingers stop, `observe()["grasped"]`.
  - **Scene settle** before the first observation (`AgentEnv._settle`, 0.3-2 s, not counted in the budget).
  - **Plausibility warnings, not refusals** (`sanity.py`) after a Drop: density outside 10..25000 kg/m3 from
    the collision-proxy volume, mass over payload, outside the measured 0.78 m top-down reach.
  - Rejected: raising the gripper gain alone (crushes/ejects light objects), halving the timestep (fixes the
    chatter but doubles sim cost), pad contact margin (made chatter worse).
- 2026-12-10 (user): **standard repo structure.** Project knowledge moved out of CLAUDE.md, word for word, into
  `docs/` (ARCHITECTURE, REQUIREMENTS, DECISIONS, STATUS, `reports/`). CLAUDE.md keeps only working rules,
  commands and pointers. README rewritten for the current product. **No `src/` folder.** Claude recommended against
  it: moving the root packages would break every `python -m` command, import, test and doc path, with no gain for
  an app that isn't installed. Alternatives considered: a full `src/` layout with an editable install, or moving
  only the loose scripts. `CODEX_PHASE1_REPORT.md` moved to `docs/reports/`.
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
  project venv. See `docs/reports/CODEX_PHASE1_REPORT.md` for measured results.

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
  `docs/reports/CODEX_PHASE1_REPORT.md` and `collision_proxy_out/verification/results.json` for full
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

### Phase 2 decisions (moved from the Phase 2 section)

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
- 2026-12-10 (user): the upload bench holds **several objects at once**. **Copies of the same
  object are allowed**, and each copy has its own placement. **Drop settles every object on the
  table together**, so objects can knock into and rest on each other; the alternative was to
  freeze the others. The **layout is saved on the server** (`uploads/bench.json`) rather than
  in the browser or not at all, so a reload or restart shows the same table and the agent can
  use it later. Right-click on an object removes it.
- 2026-12-10 (user): UI rebranded **SIMFERENCE**. The sidebar is Robot / Scene / Object dropdowns
  plus "Import new object", following the user's sketch. The option lists show names only.
- 2026-12-10 (user): the placement panel shows only while an object is selected, with no
  description text: name, rotation, X/Y, size and mass. Clicking empty space deselects. The
  per-object QA block was removed from the sidebar. The whole sidebar is collapsible.
- 2026-12-10 (user): object names are unique: a taken name is auto-numbered ("mug 2") and copies on
  the table are numbered ("cup #1"). Rejecting duplicate names at upload was the alternative.
- 2026-12-10 (user): sidebar adds "Learn new skill" (disabled placeholder until skill generation is
  built) and "Start Inference", which opens a command panel to the right; Object/Import stay as they were.
- 2026-12-10 (user): during building/testing, inference commands are handled by a **Claude Code session
  watching a server-side queue**, not the paid API and not a server-launched `claude -p` (which would run
  unattended but use Claude Code usage per command and need unattended permissions). It only works while
  a session is watching. Skill generation comes later; simple samples first.
- 2026-12-10 (user): **goal is now learning skills and making inference as cheap as possible**, still
  following Apple's AMP1 (arXiv 2611.09892). "Learn new skill" opens the same right-hand chat panel as
  Inference; a learn run ends with the skill saved. (Claude) A skill is saved only after
  `learned_skills.verify` reruns it with no LLM on the original table plus randomized placements
  (±8 cm, ±90° yaw) and the privileged checker passes ≥80%. Saved skills live in tracked
  `learned_skills/` (not git-ignored `agent_memory/`) and are listed in every agent prompt, so an
  inference command can call one in a single step instead of ~35 calls (AMP1's mean).
- 2026-12-10 (user): **Offline mode** in the Inference panel: commands run with the saved skills only,
  without any agent, and a task the saved skills can't do returns an error telling the user to
  connect to an agent. (Claude) The text is mapped by a fixed rule-based parser (`offline.py`), not a
  model: pick/lift/grab -> `pick_up`, place/put/move -> `place_at` the target spot; objects by name or
  class word (cube/box/block, mug/cup), "#2"/"second", "nearest"/"farthest"; several matches with no
  qualifier pick the one nearest the robot and say so. Placing relative to another object, at
  coordinates, or onto an occupied target is refused. A small model call for free text was the
  alternative (left for the user to decide; it costs tokens).
- 2026-12-10 (user): the selected object's placement panel opens in its own sidebar on the right edge,
  separate from the robot/scene sidebar.
- 2026-12-10 (user): **generalise picking across objects; where one skill can't, add skills per object
  type; the system should learn from its mistakes.** (Claude) Built as a learned skill, not SDK code:
  `pick_any` plans top-down candidate grasps from the camera points (any part narrower than the
  gripper with room for both fingers, per pad-height slice, preferring straight walls), tries them
  in order with a 3 cm test lift, and on a miss/slip/drop records why and retries with a stronger
  squeeze. "Learning from mistakes" = `learned_skills/grasp_memory.jsonl` (every attempt, with
  shape-independent features) ranking future candidates by kNN vote against the base rate, plus a
  summary in the agent prompt. Alternatives: per-object skills (doesn't scale), a learned grasp
  network (needs data we don't have yet). Measured: on mouse/sphere/mug the memory cut retries
  37 -> 29 and failures 1 -> 0 on the same placements; transfer to unseen objects not shown yet
  (needs failures on similar shapes first). Flat objects wider than the gripper (book) need a
  separate push-to-edge skill: the robot-side table edge is too close to the base for a sideways
  hand; the far side edges reach only with a ~50° tilted hand.
- 2026-12-11 (user): **learned skills are per robot.** The Learn new skill panel shows only the
  selected robot's skills (today: Franka Panda only), names only, description on click. (Claude)
  Stored as a `robot` field on each `learned_skills/index.json` entry rather than per-robot folders,
  so existing paths and the agent loader stay unchanged.

- 2026-12-11 (user): **`pick_any` for every robot**, built by Claude directly this session (no Codex layer, this
  session only). User chose: generalise the SDK with per-robot bindings behind the same API (not separate
  per-robot SDKs); the same skill name per robot (store keyed by robot + name); the Shadow Hand grasp reuses
  `shadow_pick_place`'s side grasp; on two-handed robots the nearer hand picks.
  (Claude, to confirm) Store: `learned_skills/<robot>/` folders for non-Panda robots while the Panda stays at the
  root, so no migration (supersedes the earlier "robot field only" layout, which could not hold one name per
  robot). SO-101 jaw retuned and grip at stall torque; thin objects (<13 mm) capped at 20 N. Start poses
  `SO101_HOME` and `G1_READY` (the G1's hanging hands sit below the table top). All four Shadow fingers grip
  (a tucked pinky hit its own palm or the object). Hands get top grasps as well as the side grasp.
  `check_collision` ignores finger-finger contacts that already touch; joint-limit margin is per robot
  (palm-down Shadow needs exactly ±π); the Shadow base IK uses the current, load-deflected wrist. Skills are
  **not saved**: SO-101 27/55, Shadow 22/55, G1 5/15, all below the 80% rule. Alternatives left to the user.
- 2026-12-11 (user): **skills reject objects outside their measured limits.** Each skill's limits are stored
  as data in its index.json entry (`accepts`), not checked inside each skill's code. The pipeline measures the object
  from the cameras and raises `SkillRejected` before anything moves; the verifier/eval tests only accepted
  objects. Mass = the mass entered at upload (not size-only, not estimated from volume). Numbers = hardware
  limits tightened by eval results, each with a written reason. (Claude) Footprint measurements, not
  per-height slices (partial camera views halve a round slice); an `any_of` rule for "too wide but tall enough
  to pinch a rim" (SO-101 mug 5/5); unknown mass rejects; drafts keep limits in `<skill>.accepts.json` until
  saved; G1 copies the Shadow Hand's limits (same hands). Results: Shadow Hand x2 `pick_any` 22/25 (88%) on
  accepted objects, **saved**; SO-101 27/35 (77%), still a draft (not tightened further to reach 80%: its
  misses on the cylinder, glass and tube are skill weaknesses, not hardware limits); G1 unchanged 5/15; Panda
  `pick_any` got limits (rejects the book), its 11-object results unchanged.

- **2026-12-11 — Shadow Hand pinch grip as a new gripper mode (user).** From a Learn command ("learn a new grip
  for shadow hands called the pinch grip which only uses thumb and index finger to pick up small objects like
  the spoon"). The hand SDK had only whole-hand modes, so the session could not learn it live. Alternatives:
  a new `gripper('pinch')` mode (thumb + FF close, other fingers tucked, own fingertip grasp point) vs.
  per-finger joint control in the SDK vs. not now. User chose `gripper('pinch')`, and to fold the Shadow
  Hand ball grasp fix (sphere 3/5 in `pick_any`) into the same Codex job. Brief: `.claude/plans/shadow_pinch_and_ball.md`.
