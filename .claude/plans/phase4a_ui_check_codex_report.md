# Phase 4a UI browser check — retry

## Result

**Blocked before page navigation.** I reused `tools/ui_check/phase4a_ui.mjs`, started an independent Uvicorn server on `127.0.0.1:8101`, and launched headless Chrome with the retry note's software-rendering flags and the repo-local `verify_out/ui_check/chrome-profile`. Chrome opened a DevTools endpoint, but its page target did not answer CDP `Page.enable` within 10 seconds. I then tried Edge with the same flags and a separate repo-local temporary profile. Edge also opened a DevTools endpoint, but its page target did not answer `Page.enable` within 10 seconds. On the first Edge attempt with the Chrome profile, CDP returned `{"code":-32000,"message":"Target crashed"}`; the separate-profile retry removed that possible profile conflict without making the target responsive.

The required `Runtime.evaluate` WebGL2 test (`!!document.createElement('canvas').getContext('webgl2')`) could not run because `Page.enable` never completed. Neither browser reached the application. I stopped after these allowed configurations, as the brief requires. `node --check tools/ui_check/phase4a_ui.mjs` passed.

## Checks

| Check | Result | Evidence | Screenshot path |
|---|---|---|---|
| 1. Select saved cylinder `895cf9bb…`; rotate handle appears | **FAIL: blocked** | CDP `Page.enable` timed out in Chrome and Edge before navigation. | None; capture unreachable. |
| 2. Drag rotate ring; type angle; fields and preview update | **FAIL: blocked** | No application page loaded. | None. |
| 3. Drag Move XY; verify x/y and locked z; type x/y | **FAIL: blocked** | No application page loaded. | None. |
| 4. Set size to 120 mm; check growth, auto mass and override | **FAIL: blocked** | No application page loaded. Expected auto mass is `80 × (120/90)^3 = 189.630 g`, but it was not measured in the UI. | None. |
| 5. Drop cylinder at 70°; inspect playback, table contact, `settled`, reload persistence | **FAIL: blocked** | No Drop request was sent. | None. |
| 6. Drop off-center sphere, 40° wine glass and 90° mug; inspect close final poses | **FAIL: blocked** | No Drop request was sent. | None. |
| 7. Reset to upright restores upload size, mass and pose | **FAIL: blocked** | No application page loaded. | None. |
| 8a. x = 550 mm gives `fell_off_table` | **FAIL: blocked** | No Drop request was sent. | None. |
| 8b. SO-101, 200 mm, x = -450 mm, y = 0 gives `robot_overlap`, geom names and no motion | **FAIL: blocked** | No Drop request was sent. | None. |
| 9. No browser JavaScript console errors | **FAIL: blocked** | CDP never enabled Runtime; `Runtime.consoleAPICalled` and `Runtime.exceptionThrown` could not be observed. | None. |

## Bugs and repro

No application bug was established. To reproduce the browser blocker in this environment, run `node tools/ui_check/phase4a_ui.mjs`. Chrome and Edge print `DevTools listening`, then the script reports `Error: CDP Page.enable timed out` for each. The failure occurs in the browser connection setup in `tools/ui_check/phase4a_ui.mjs` (the `Page.enable` call); there is no evidence implicating an application file or line. Browser stderr also reports `Failed to create IAppCapability: Access is denied. (0x80070005)`, but that message alone does not establish the cause of the CDP timeout.

## Untested scope and cleanup

All requested UI interactions, visual judgments, WebGL verification, playback, reload persistence and console checks remain untested for the browser reason above. No screenshots were created under `verify_out/ui_check/`. No object was dropped, so there was no new placement to delete; no placement DELETE request was needed. The script stopped its server and browser processes, and ports 8101 and 9223 were not listening afterward. The user's port 8100 instance was not used. No application code or `CLAUDE.md` was changed.
