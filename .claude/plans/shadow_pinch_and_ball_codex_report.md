# Shadow Hand pinch and ball report (2026-12-11)

## Result

The hand control and ball grasp changes are implemented. `pinch_pick` remains a **draft** because it did not meet the brief's verification gate: spoon and fork each passed 0/5, below the required 4/5. It was not saved into the skill index or exposed as a learned skill. No threshold or existing skill limit was loosened.

## Files changed

- `llm_policy_maker/agent/bindings.py`: added `pinch` preshape with FF as the sole gripping finger and MF/RF/LF tucked; added pinch pad midpoint offset. In pinch mode, `grasped` requires TH and FF on the same movable object. The G1 uses the same preshape and control path.
- `llm_policy_maker/agent/sdk.py`: added `observe()["pinch_tcp_offset_m"]` for hands and described `pinch` in the agent-facing `gripper` docstring.
- `learned_skills/shadow_hand_x2/pinch_pick.py`: draft camera-guided, above-object pinch approach and lift. It is not in `index.json`.
- `learned_skills/shadow_hand_x2/pick_any.py`: the sphere uses a 0.30 rad top-grasp roll instead of 0.15 rad to cage the ball before closing. Other objects retain the prior roll.
- `learned_skills/shadow_hand_x2/index.json`: re-saved `pick_any` with fresh 24/25 verification and its existing numeric `accepts` limits.
- `tests/test_bindings.py`: added pinch preshape, contact rule, pad geometry, G1, and Panda interface checks.
- `.claude/plans/shadow_pinch_eval.json` and `.claude/plans/shadow_pick_any_eval.json`: full trial results.

`CLAUDE.md`, `docs/`, and `PandaBinding` were not edited. No paid API or LLM was called, and no package was installed.

## Pinch grasp point

`observe()["pinch_tcp_offset_m"]` is the thumb/index distal-pad midpoint relative to the existing TCP, expressed in the TCP's `[f, s, n]` axes. The measured unloaded closed-pad midpoint is approximately `(0.0772, ±0.0356, 0.0510)` m from the palm in the hand grasp frame, mirrored for each hand. A skill rotates the offset by its planned TCP quaternion and subtracts it from its desired pinch position. This is smaller than adding a second IK point or a new `move_to` option and leaves existing waypoint and Panda behavior intact. A physics test checks the predicted midpoint against the two actual distal-pad centers for both hands (within 8 mm).

## Verification

Commands from the brief were run with seed 0, five trials per object, without `--train`:

| Object | `pinch_pick` | `pick_any` before | `pick_any` after |
| --- | ---: | ---: | ---: |
| spoon | 0/5 | — | — |
| fork | 0/5 | — | — |
| phone | 0/5 | — | — |
| disc | 0/5 | — | — |
| thin_tube | 0/5 | — | — |
| mouse | 0/5 | — | — |
| agent_box | — | 5/5 | 5/5 |
| mug | — | 4/5 | 4/5 |
| sphere | — | 3/5 | 5/5 |
| cylinder 4 | — | 5/5 | 5/5 |
| wine_glass | — | 5/5 | 5/5 |

`pick_any` improved from 22/25 to 24/25; the other four objects did not regress. Its saved numeric `accepts` remain `height_m >= 0.045`, `width_m >= 0.020`, `width_m <= 0.070`, `mass_g <= 250`, with the existing measured reasons (sphere's reason text updated to its 5/5 result). No `pinch_pick` `accepts` was saved: all six evaluated objects failed, so no supported measurement range can be claimed. No grasp-memory rows were written.

`.venv\Scripts\python.exe -m pytest tests` passed **125/125** after the binding changes. `tests/test_bindings.py` passed **12/12**. `git diff --check` found no whitespace errors in the tracked files touched here.

## Unfinished and failure analysis

`pinch_pick` did not lift spoon or fork. Its trial errors were thumb/index misses, predicted table or self collisions, and unreachable tilted poses on some placements. The same failure classes affected the stretch objects; the thin tube was primarily blocked by predicted fingertip/object contact on approach. I tried top-down and tilted approaches, different finger curls and thumb closure angles, grasp heights, and offsets around the utensil handle. None produced a held lift. The draft does not satisfy the brief's spoon/fork target or the 80% save gate. A further approach that keeps the tips beside the handle while preventing the first fingertip contact from sliding the utensil is needed before saving it.

There is no disagreement with the brief's scope or thresholds; the pinch skill target remains unmet and is reported rather than silently lowering the gate.
