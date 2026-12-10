# Phase 4a UI check, done by Codex in a real browser (brief)

Read first: `.claude/plans/phase4a_placement_gravity.md` and `phase4a_placement_gravity_codex_report.md`. Then read
`llm_policy_maker/web/app.js`, `index.html`, and `llm_policy_maker/app.py`.

Hard rules:
- Do NOT edit CLAUDE.md.
- Do not pip/npm install (you have no network).
- **Do not modify app code.** This run tests the UI; it does not fix it. Report bugs with evidence.

## How to drive a browser with no installs
- Node 24 is installed and has a built-in `WebSocket`. Chrome is at
  `C:\Program Files\Google\Chrome\Application\chrome.exe`.
- Write a test script at `tools/ui_check/phase4a_ui.mjs`. It should:
  1. start your own server, for example
     `.venv\Scripts\python.exe -m uvicorn llm_policy_maker.app:app --port 8101`. Port 8100 is the user's instance;
     leave it alone.
  2. launch headless Chrome with `--remote-debugging-port` and a temp `--user-data-dir`, at a window size of about
     1600x900.
  3. connect over CDP. Use `Page.navigate`, `Runtime.evaluate`, `Input.dispatchMouseEvent`/`Input.insertText` for
     real clicks, drags and typing, and `Page.captureScreenshot`.
- Save screenshots to `verify_out/ui_check/NN_<step>.png` (git-ignored). **Look at the screenshots yourself**
  and judge them visually; do not rely only on the DOM.
- If the sandbox blocks launching Chrome or connecting to localhost, stop and report the exact error. Do not try to
  get around the sandbox.

## Checks (record PASS/FAIL, evidence, and the screenshot path for each)
Use the Upload bench scene with the Franka Panda.
1. Select the saved `cylinder`, id `895cf9bb…`. A rotate handle appears on the object.
2. **Rotate:** do a real mouse drag on a gizmo ring. The roll/pitch/yaw fields update. Typing an angle (with real key
   input, so the `input` events fire) rotates the preview.
3. **Move XY:** drag the translate handle. x and y change; z cannot change. Typed x/y values move the object.
4. **Size:** set 120 mm. The object visibly grows, and the auto mass equals `80 * (120/90)^3` g. The mass override
   is honored.
5. **Drop**, with the cylinder at roll 70°: frames play, the cylinder ends lying on the table (not floating, and not
   sunk into the table), and the status shows `settled`. After a page reload the same pose and size are shown.
6. **Drop on other objects:** a sphere at x/y off-center, the wine glass tilted 40°, and the mug at roll 90°. Each
   comes to rest plausibly on the table. Take a screenshot of each final pose from a close camera angle.
7. **Reset to upright** restores the upload size, mass and pose.
8. **Edge cases:**
   - x = 550 then Drop gives `fell_off_table`.
   - SO-101 with size 200, x = -450 and y = 0, then Drop, gives `robot_overlap` with geom names and no motion.
9. Check that the browser console has no JS errors throughout. Read them over CDP with `Runtime.consoleAPICalled`
   and `Runtime.exceptionThrown`.

## Cleanup
At the end, send `DELETE /api/objects/{id}/placement` for every object you dropped, so the user's view starts clean.
Then stop your server and Chrome.

## Report
Write `.claude/plans/phase4a_ui_check_codex_report.md` containing:
- the PASS/FAIL table with evidence and screenshot paths;
- any bugs, each with repro steps and the likely file and line;
- what you could not test, and why.

## Retry note (Claude, after run 1 was blocked by the Chrome GPU process crash)
This is an allowed launch configuration, not a sandbox bypass: launch Chrome with software rendering.
- Use these flags: `--headless=new --disable-gpu --use-angle=swiftshader --enable-unsafe-swiftshader
  --disable-gpu-sandbox --no-first-run --no-default-browser-check`, and keep a temp `--user-data-dir` inside the repo
  (`verify_out/ui_check/chrome-profile`).
- WebGL must work for three.js. Verify it with `Runtime.evaluate` on
  `!!document.createElement('canvas').getContext('webgl2')`.
- If this fails, also try Edge at `C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe` with the same flags.
- If both fail, report the errors and stop.

Overwrite the previous report.
