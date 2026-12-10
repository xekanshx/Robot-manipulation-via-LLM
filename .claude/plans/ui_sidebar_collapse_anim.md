# Brief: smooth sidebar collapse animation (2026-12-11)

## Read first / hard rules
- `llm_policy_maker/web/style.css` (lines ~24-55 `#panel` + collapse rules, ~275 `#viewport`, ~288 narrow media query),
  `llm_policy_maker/web/app.js` (lines ~35-110: renderer, `resize()`, ResizeObserver, `setPanelCollapsed`, animation loop),
  `llm_policy_maker/web/index.html` (`#panel`, `#panel-collapse`, `#panel-expand`).
- Do not edit CLAUDE.md or docs/. Do not `pip install` / `npm install`. No new dependencies (no JS animation library).
- Touch only the three web files above. Preserve every existing behaviour (localStorage key `lpm.panelCollapsed`,
  focus hand-off between the two chevrons, aria attributes, infer panel and object panel layout).

## Goal (user's request, verbatim intent)
Smooth, bidirectional sidebar collapse/expand: **220ms `ease-in-out`**, native CSS transitions, motion modelled on
Animate UI's sidebar (the panel slides off to the left while the main area grows to fill the gap, in lockstep).
Keep sidebar content mounted, no text reflow during the animation, keep the sidebar and viewport resizing in sync,
preserve camera state, no canvas remount, no scene jumps or blank frames while toggling.

## Design (decided by Opus; follow it, argue in the report if you disagree)
1. **No reflow:** keep `#panel` at its fixed 300px width the whole time. Animate `margin-left` from `0` to `-300px`
   (use a CSS custom property, e.g. `--panel-w: 300px`, for both width and margin) instead of animating width.
   Panel content therefore never re-wraps. Do not use `display: none` for the collapsed state anymore.
   Make sure nothing creates a horizontal scrollbar (body/root `overflow: hidden` on the x-axis if needed).
2. **Sync:** `#viewport` is `flex: 1`, so it grows frame-by-frame as the margin animates; `#infer-panel` (sits after the
   sidebar) rides along. No JS timers driving the layout.
3. **Hidden state accessibility:** when collapsed, the panel must not be tabbable or read out: transition
   `visibility` (hidden after the 220ms on collapse, visible immediately on expand) and/or set `inert` on `#panel`.
   Keep the existing focus hand-off to `#panel-expand` / `#panel-collapse`.
4. **Expand chevron + scene label:** `#panel-expand` currently pops in via `[hidden]`. Make it fade/slide in with
   the same 220ms ease-in-out (opacity + visibility, still not focusable while the panel is open). Transition
   `#scene-label`'s `left` shift too, so nothing snaps.
5. **Canvas, no blank frames:** ResizeObserver callbacks run after rAF, so `renderer.setSize()` (which clears the
   drawing buffer) currently leaves an empty canvas until the next frame, which flickers during a 220ms resize.
   In `resize()`: skip when w/h are unchanged; after `setSize` + `camera.updateProjectionMatrix()`, render once
   synchronously (`renderer.render(scene, camera)`) so each painted frame has content. Never recreate the
   renderer or reparent the canvas. Do not touch `camera.position`, `controls.target` or `homeView`; only the
   aspect changes.
6. **No animation on first paint:** restoring a collapsed state from localStorage must not play the animation on
   page load (e.g. apply the class before transitions are enabled, then enable them after the first frame).
7. `@media (prefers-reduced-motion: reduce)`: no transition (instant toggle).
8. Narrow layout (`max-width: 720px`, column flex): the sidebar must still collapse correctly there. A simple
   approach is fine (e.g. no margin trick; collapse via the same visibility state without animating height);
   document what you chose.

## Verification
- `.venv\Scripts\python.exe -m pytest tests -q` passes (no regressions).
- `node --check llm_policy_maker/web/app.js`.
- If headless Chrome is available as in `tools/ui_check/phase4a_ui.mjs`, add `tools/ui_check/sidebar_anim.mjs` that
  loads the app, toggles collapse/expand, samples `#panel` width (must stay 300px), `#viewport` width (monotonic
  across the transition), and checks `camera`-independent evidence that the canvas element is the same node
  before/after. Skip with a note if not feasible.

## Report
Write `.claude/plans/ui_sidebar_collapse_anim_codex_report.md`: files changed, what you verified and how,
anything not done, and any disagreements with the design above.
