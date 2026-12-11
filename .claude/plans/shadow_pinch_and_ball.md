# Brief: Shadow Hand pinch grip + ball grasp (2026-12-11)

Codex effort: high (grasp physics, open tuning).

## 1. Read first / hard rules

- `CLAUDE.md`, `docs/ARCHITECTURE.md` sections "Robot bindings" (HandBinding / ShadowX2Binding,
  ~line 535), "Skill limits" (~line 567), "Learn new skill" (~line 377).
- Code: `llm_policy_maker/agent/bindings.py` (`HAND_PRESHAPES`, `HAND_GRASP_FSN`, `HandDigits`,
  `HandBinding.gripper/apply_grip/grasped/tcp_local`), `llm_policy_maker/agent/sdk.py`,
  `llm_policy_maker/learned_skills.py` (`save`, `verify`, `library_source`, accepts),
  `learned_skills/shadow_hand_x2/pick_any.py` + `index.json`, `tools/grasp_eval.py`.
- Do NOT edit CLAUDE.md or docs/ (Claude updates docs). Do NOT pip install (no network).
- Do NOT call any paid LLM / Bedrock / API agent. Tests use fakes.
- Do NOT change the Panda's behaviour: `PandaBinding` must stay bit-identical; all existing tests must pass.
- Do not loosen any existing skill's `accepts` or verification numbers.

## 2. Goal

A. **Pinch mode on the hands.** `gripper("pinch")` on Shadow Hand x2 (and G1, which shares `HandBinding`,
   if it works there with no extra tuning; otherwise refuse it on G1 with a clear MotionRefused) =
   a preshape where only the **thumb and index finger (FF)** close; MF, RF, LF are curled/tucked out of the
   way (use the existing `grip` / `tuck` / `closed` preshape keys). `gripper("close")` after
   `gripper("pinch")` closes thumb + FF tips together, freeze-on-contact as today.
   - A pinch needs its own grasp point: the point where the thumb tip and FF tip meet. Expose it so a skill can
     place it (e.g. `profile()` / `observe()` gains the pinch TCP offset, or `move_to(..., point="pinch")`
     — pick the smallest clean interface and justify it in the report).
   - `grasped` must be true for thumb + FF on the same object (already the rule; confirm).
   - Document the new mode in the SDK docstrings the agent prompt shows (`gripper` docstring).

B. **Skill `pinch_pick(name)`** for the Shadow Hand x2: picks a small or flat object with the pinch
   (fingertips approach from above, tips kept off the table), lifts and holds. Targets: **spoon, fork**
   (the user's example), plus phone, disc, thin_tube, mouse as stretch. Uploaded objects are under
   `uploads/` (names in each `meta.json`; there are two `disc`, two `sphere`, two `thin_tube` — use either).

C. **Ball grasp for the Shadow Hand.** The `sphere` (49 mm, 60 g) passes only 3/5 with
   `shadow_hand_x2/pick_any` ("missed" = closed on nothing, the ball rolls). Improve it so the sphere
   passes reliably — either inside `pick_any` (cage the ball before closing, slower approach, better
   centring) or via `pinch_pick` if a fingertip pinch holds it. Must not reduce `pick_any`'s other
   objects (agent_box, mug, cylinder 4, wine_glass) below their current results.

Non-goals: UI changes, planner action list changes, Panda skills, docs.

## 3. Decisions already made by the user (do not re-decide)

- 2026-12-11: "learn a new grip for shadow hands called the pinch grip which only uses thumb and index
  finger to pick up small objects like the spoon here." User chose: a **new `gripper('pinch')` mode**
  (not general per-finger control in the SDK).
- 2026-12-11: the same job also covers the Shadow Hand **ball grasp**.
- Skills save only at **>= 80% verification pass** (`learned_skills.MIN_PASS_RATE`); skills declare
  `accepts` limits measured from what passed/failed (see pick_any's index entry for the style).

## 4. Interfaces

- New skill file `learned_skills/shadow_hand_x2/pinch_pick.py`, function `pinch_pick(name, ...)`, saved through
  `learned_skills.save(..., robot="shadow_hand_x2", accepts=...)` so it lands in that robot's `index.json`
  with `verification`, `accepts` (with `why`), `call`, `doc`, `task: "lift"`.
- If `pick_any` changes, re-save it the same way with fresh verification numbers (all objects re-run).
- Grasp-memory rows (if `--train`) carry `robot`.

## 5. Verification (run and report exact numbers)

```
.venv\Scripts\python.exe tools\grasp_eval.py --robot shadow_hand_x2 --skill learned_skills\shadow_hand_x2\pinch_pick.py --call "pinch_pick({name!r})" --objects spoon fork phone disc thin_tube mouse --trials 5 --out .claude\plans\shadow_pinch_eval.json
.venv\Scripts\python.exe tools\grasp_eval.py --robot shadow_hand_x2 --skill learned_skills\shadow_hand_x2\pick_any.py --call "pick_any({name!r})" --objects agent_box mug sphere "cylinder 4" wine_glass --trials 5 --out .claude\plans\shadow_pick_any_eval.json
.venv\Scripts\python.exe -m pytest tests
```
- Spoon and fork must each pass >= 4/5 for pinch_pick to be saved; objects that fail go out via `accepts`
  with the measured reason.
- Sphere target: >= 4/5 (via whichever skill), with no regression on the others.
- Add tests: `gripper('pinch')` preshape (only TH+FF close, others tucked), pinch grasp-point geometry,
  Panda unaffected, G1 behaviour (works or refuses clearly).

## 6. Report

Write `.claude/plans/shadow_pinch_and_ball_codex_report.md`: files changed, the interface chosen for the
pinch grasp point and why, per-object pass counts for both evals, the saved `accepts`, anything not done,
and any disagreement with this brief (argue it; don't silently change scope or thresholds).
