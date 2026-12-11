# Status — current progress and pending work

## Roadmap progress (2026-12-10)

| Phase | What | State |
|---|---|---|
| 1 | Generic collision-proxy generation (CoACD) | Done (`docs/reports/CODEX_PHASE1_REPORT.md`) |
| 2 | GLB upload path + `upload_bench` scene | Done; GLB colors/textures kept (2026-12-11); collision build ~4-6x faster on non-convex meshes and objects deletable from the list (2026-12-11, waiting on the user's check) |
| 3a | Scripted Shadow Hand pick-lift-place skill | Done; thin 6 g tube fails `toppled_before_grasp` |
| 3b | AMP-style in-loop LLM agent on the Panda, LeRobot recorder | Done; first live lift visually verified 2026-12-09; episodes 2-3 not run |
| 4 | In-view placement/resize + gravity drop; generated test objects | Implemented (commit 6aad55c); UI click-check in progress (`.claude/plans/phase4a_ui_check*`) |
| — | Inference panel; Claude Code session as the policy via a command queue | Implemented 2026-12-10; tests pass, waiting on the user's click-check |
| — | Learn new skill panel: agent learns a routine, verifier reruns it on randomized placements (no LLM), saves to `learned_skills/` if ≥80% pass | Working 2026-12-10: user's learn runs saved `pick_up` (lift 10/10) and `place_at` (10/10, errors 0.8-1.9 cm vs 2 cm tolerance); random shifts biased away from neighbours |
| — | Offline inference: "Offline" switch in the Inference panel; rule-based parser maps text to a saved skill (`pick_up`, `place_at` at the target), server runs it, no LLM; anything else refused with "switch Offline off to connect to an agent" | Implemented 2026-12-10: pick-up end to end in ~5 s wall, checker passed; tests pass; waiting on the user's click-check |
| — | General manipulation steps 1-3: Panda force-limited gripper + gravcomp, pad-centre TCP, robot profiles, scene settle, Drop plausibility warnings | Implemented 2026-12-10; tests pass, saved skills re-verified 10/10; waiting on the user's check. Next: SDK grasp planner |
| — | Generalised grasping: learned skill `pick_any` (candidate grasps from camera points, height slices, taper check, retries with stronger squeeze) + grasp memory that ranks candidates by past outcomes; Offline "pick up X" uses it | Done 2026-12-10 (Claude Code session, separate from the general-manipulation session): 55/55 on 11 objects × 5 random placements (cube, hammer, mug, sphere, cylinder, wine glass, 6 g tube, 12 mm disc, 8 mm phone, mouse, bottle). **Overlaps the planned "SDK grasp planner" above: coordinate before building it.** Not done: book (wider than the gripper everywhere) needs a push-to-edge skill |
| — | Chained commands: in one chat, each command starts where the previous run left the objects (`continue_from` → `final_bench`); Reset scene or a table edit starts fresh | Done 2026-12-11: test passes; real offline place → pick chain on the user's table started the pick from the moved sphere; waiting on the user's click-check. 2026-12-11 bug (user): Drop mid-chat reset every object to the saved table (cup emptied). Fixed 2026-12-11 (Codex, `.claude/plans/drop_keeps_chain.md`): Drop keeps the run's state, Reset scene restores a pre-chat snapshot; 127 tests pass (re-run by Claude); waiting on the user's click-check |
| — | Learned skill `place_on(object, receiver)`: on top of or into the cavity of another object; new `place_on` checker; verifier moves both objects within reach; Offline "put X in/on Y" uses it | Done 2026-12-11 from the user's learn command: sphere into wine glass verified 9/10 (the miss: `pick_any` fallback pinched the ball above its equator and it slipped while carrying); by hand: sphere onto Cylinder 2 4/4, Cylinder 2 into the glass 3/3. Waiting on the user's check of the replay |
| — | Connect via API: sidebar form (Anthropic / OpenAI / Bedrock key, model, effort, $ cap), key in server memory only; Offline / Claude Code / API switch in the Inference and Learn panels; the server runs API commands itself | Implemented 2026-12-11; 7 new tests pass (fake clients, no paid calls); **waiting on the user's click-check and first real-key run** |
| — | `pick_any` for every robot: per-robot SDK bindings (`agent/bindings.py`: SO-101, Shadow Hand x2, Unitree G1, Panda) with the same agent API; draft skills in `learned_skills/<robot>/pick_any.py`; per-robot skill store and grasp memory | Drafts done 2026-12-11 (Claude Code session, no Codex). Same 11-object eval as the Panda: SO-101 27/55 (27/35 on objects within its 250 g / 60 mm limits), Shadow Hand x2 22/55, G1 5/15 (5 objects × 3). Skill limits added 2026-12-11 (objects outside a skill's measured size/mass limits are rejected before moving). On accepted objects: **Shadow Hand x2 22/25 (88%), saved**; SO-101 27/35 (77%), draft; G1 5/15, draft. Panda unchanged (replays bit-identical; now rejects the book) |
| — | Planner: one model call turns a command into up to 8 saved-skill steps (pick up, place at, place on/in, place left/right/in front of/behind/next to), the server runs them with no model calls while moving; stops and reports at the first failed step. In both agent modes (API: one planning call; Claude Code: `inference scene` / `inference plan`) | Implemented 2026-12-11 (Panda; fake clients, no paid call). On a copy of the user's table: "cylinder right of bottle, sphere on cup, pick up bottle" done (57 s of sim, 18.5 s wall); "cylinder next to bottle, sphere behind cup" done. Saved `pick_up` fixed on the way (sphere 1/10 → 10/10 on a crowded table). **Waiting on the user's click-check and first real planning call** |
| — | Shadow Hand pinch grip (`gripper('pinch')`: thumb + index only, own grasp point) + `pinch_pick` skill for spoon/fork/flat items; better Shadow Hand ball grasp (sphere 3/5) | 2026-12-11 (Codex, `.claude/plans/shadow_pinch_and_ball*`): **ball done**: `pick_any` rolls the top-grasp cage 0.30 rad for round objects (shape test from `measure()`: length ≤ 1.25 × width, height within 20% of width; Codex had keyed it on the name "sphere", Claude replaced that); re-verified by Claude: sphere 5/5, agent_box 5/5, mug 4/5, cylinder 4 5/5, wine_glass 5/5 = 24/25; 127 tests pass. **Pinch not done**: `gripper('pinch')` + `observe()["pinch_tcp_offset_m"]` landed, but draft `pinch_pick` lifted 0/5 on spoon, fork, phone, disc, thin_tube, mouse; not saved. SO-101 also has no flat-object grasp (fork 0 candidates). |
| — | Batch dataset generation (roadmap step 4) | Not started |

Details per phase: ARCHITECTURE.md. Requirements and the full roadmap: REQUIREMENTS.md.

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

## Open questions
- Planner (2026-12-11, see DECISIONS and ARCHITECTURE "Planner"): **waiting on the user's check.** Not yet run
  against a live model (paid; user's call), so plan quality on real commands is unmeasured.
  - To confirm: Claude's choices listed in DECISIONS (fixed action list, 8 steps, 3 cm gap, pass limits,
    "tight spot" behaviour), and the change to the saved `pick_up` skill (revert on request).
  - "Put the cup left of the bottle" stops by design: `place_at` picks with `pick_up`, which refuses the
    7.5 cm cup (gripper opens 8 cm); `place_on` and plain pick-up handle the cup via `pick_any`. A wider
    `place_at` has to be learned and verified, not patched.
  - `place_at` and `place_on` records predate the `pick_up` fix; re-verify (no LLM needed) on request.
  - Plans on other robots are pick-only (they have only `pick_any`). Offline does not use the relations.
  - Sorting/grouping works only as far as the model can express it with these four actions; there is no
    "similar objects" perception beyond names, sizes and the two camera images.
- Cup handle grip (2026-12-11, user asked for it on Shadow Hand x2 and G1; **paused for the user's choice**):
  the cup's handle hole is 16 mm at its widest vs the Shadow finger's 15.2 mm, so no finger fits; the mug's is
  27 x 22 mm. The side approach from the user's photo puts the forearm/palm 15-64 mm into the table at
  handle height (both hands, rolls +-60 deg, tilts 0-20 deg). Proposed instead: hand from above, index
  curled so its last segments go through the hole, thumb on the handle top. Hand presets can now name
  gripping and tucked fingers (`bindings.py`, `grip`/`tuck`/`closed`); no skill written yet.
  Update 2026-12-11: the user resized the cup to 150 mm. Hole now >= 19 mm over a 28 mm band (max 24 mm),
  centre 63 mm up. The photo's grip (palm upright, index through the hole, fingertips 20 deg down, other
  fingers tucked) clears table and cup for the right hand at the eval spot. Physics (privileged hole
  position, Shadow x2): hooks and lifts, but the cup swings about the finger: 337 g (entered 100 g scaled
  by volume) tips 57 deg; 150 g 33 deg; 100 g held 9 cm up at 20 deg (thumb + index + middle on the
  handle). Thumb on the handle top or outer face at max grip force did not stop the swing at 337 g
  (thumb torque too low). **Waiting on the user:** what tilt counts as a hold, and the cup's mass.
- `pick_any` per robot + skill limits (2026-12-11, see DECISIONS): **waiting on the user's check.** Shadow Hand
  x2 saved (88% on accepted objects); SO-101 (77%) and G1 (33%) stay drafts: keep tuning, or user's call.
  To confirm: the limit numbers (`why` in each index entry / `.accepts.json`), especially the guessed SO-101
  250 g payload and the Shadow 45 mm minimum height; skills learned in the Learn panel get no limits yet;
  per-robot folders, start poses `SO101_HOME`/`G1_READY`, four-finger Shadow grip, no wrist camera off-Panda.
- Connect via API (2026-12-11, see DECISIONS): **waiting on the user's check** with a real key. Not yet run
  against a live API (paid; user's call). OpenAI models (GPT-6.2 Astra/Sol, GPT-6.1 Terra, GPT-6 Luna) and prices are from
  developers.openai.com as read 2026-12-11 (`llm_connect.KNOWN_PRICES`); the Responses adapter is tested
  against the SDK's types but not a live call. Fix prices there if the bill differs.
- Upload speed-up + delete (2026-12-11, see DECISIONS): **waiting on the user's check** (import the mug, try
  deleting an object that has copies on the table). Mug cavity QA still fails, unchanged by this work.
- `place_on` (2026-12-11, see DECISIONS): **check the replay** of learn command a8367984d2ed (sphere into the
  wine glass). Known weakness: `pick_any` pinches balls 13-19 mm above the equator (closes at 42 mm on a 50 mm
  sphere); the ball then creeps out of the fingers within ~6 s, so a long carry drops it. `place_on` avoids it by
  trying `pick_up` first. Fixing `pick_any`'s height choice for round objects belongs to whoever owns step 4
  (the grasp planner); it was not touched because another session was editing it.
  - The sphere and wine glass on your table were never dropped in the browser (no settled pose); verification
    now settles them in sim instead of refusing.
  - Cylinder 2 weighs 741 g: its mass scaled with the cube of the resize (20 g at 15 mm -> 50 mm). Intended?
- General manipulation, steps 1-3 (2026-12-10, see DECISIONS and ARCHITECTURE "Robot profiles, Panda grip
  physics"): done and tested (53 tests pass); **waiting on the user's check**, then step 4 (the SDK grasp planner).
  - Saved `pick_up` (4 placements per object, new physics): cube, 6 g `thin_tube`, sphere, `cylinder 4`, `disc`
    (failed before), `wine_glass` 4/4; `mug` 6/8; hammer refused (7.8 cm across its head; needs the planner's
    handle grasp; the draft handle skill lifts it with the new gripper).
  - Re-verified saved skills: `pick_up` 10/10, `place_at` 10/10 with xy error 0.4-3.0 mm (was 7.8-12.1 mm).
  - Mug misses are grasp selection, not physics: the grasp centre is the footprint box including the handle,
    so a finger lands on the rim. Input for the planner.
  - Hold test (20 N per finger): cube, 2 cm rod, 8 mm slab and 1 cm tube all hold 3 kg (friction limit with
    mu = 1: 2 x 20 N, about 4 kg). The 20 N default is a choice; the real Franka Hand allows 70 N.
  - Old driver sessions under `sessions/` no longer replay (the physics changed, so state hashes differ).
  - The chem-lab scene's Panda gets the same physics (applied at attach time); nothing there used the Panda.
- Measured 2026-12-10 before the fix (stock Menagerie gripper): squeeze 1.5 N per finger on the 6 cm cube, 0.5 N
  on a 2 cm rod; the hammer stalled because one pad touched first and 1.2 N could not slide it; arm sag 3-11 mm.
  The fixed cameras see the whole table top; reach (0.80 m top-down from the base) is the real limit, now a
  Drop warning.
- Inference (2026-12-10): the agent cameras aim at the old single-object spot (around x=-0.17, y=0.12), but
  measured coverage is the whole table top (94% in both fixed cameras, the rest in one). The browser sees the run only at the end (no live
  frames). Only the Panda is supported. A free-form command has no automatic success check.
- CoACD speed (2026-12-10): a lighter MCTS search (60 iterations / 10 nodes) made the mug 2.5×
  faster with about the same surface error (2.31 vs 2.29 mm). Not applied; waiting on the user.
  If it is applied, existing objects' cached hulls are keyed by these params, so store the params per object.
- The bench layout ignores the old per-object `placement.json` files; they are not migrated.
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
