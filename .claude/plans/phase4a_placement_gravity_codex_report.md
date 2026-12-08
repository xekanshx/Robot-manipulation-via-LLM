# Phase 4a implementation report

## Files changed

- `llm_policy_maker/uploads.py`: bounded `Placement`, default/saved placement storage, volume-based mass, scaled mesh assets, and drop pose computed from rotated collision hulls. The no-placement body construction still uses the original upright pose and 0.5 mm clearance.
- `llm_policy_maker/placement.py`: one-shot MuJoCo gravity settle, 20 fps pose frames, fixed robot home joints, outcome and contact reporting.
- `llm_policy_maker/robots.py`: optional transient placement for a drop build; normal builds use the saved placement.
- `llm_policy_maker/app.py`: placement GET/DELETE, Drop POST, and placement content hash in the load cache key.
- `llm_policy_maker/web/app.js`, `index.html`, `style.css`: selection, TransformControls rotate/XY translate, numeric pose/size/mass editing, live preview, Drop playback, reset, and outcome status.
- `tests/test_placement.py`: offline physics, API, export, agent-start, and SDK lift checks.

## Measured physics checks

All use the programmatic 40 × 40 × 60 mm, 100 g GLB box and MuJoCo timestep 2 ms. Times are simulated time.

| Check | Outcome | Time | Detail |
|---|---|---:|---|
| 90° roll | `settled` | 2.000 s | Body center rested 20 mm above table top, within 1 mm tolerance. |
| 30° edge tilt | `settled` | 2.000 s | Toppled flat; final face tilt < 2°. |
| Center at table edge (x = 550 mm) | `fell_off_table` | 0.388 s | Geometry center dropped below table top. |
| Initial overlap with SO-101 shoulder/upper arm | `robot_overlap` | 0.000 s | Rejected before stepping; contacting geoms reported, including `so101_shoulder/geom_13` and `so101_upper_arm/geom_21`. |

The 2× size check measured 8× mass and 32× each principal inertia component, matching uniform scaling with mass proportional to volume (s⁵ inertia). The override produced 321 g. Exported visual mesh bounds doubled. No CoACD rerun is made on resize.

The saved 50 mm, 30° yaw placement was loaded by both `/api/load` and `AgentEnv`. One second of physics from the saved pose drifted < 1 mm. The SDK-only scripted lift passed on that changed box, rising 149 mm with 2.6 s contact during lift.

## Verification

- `tests/test_placement.py`: 6 passed.
- `tests/test_upload.py tests/test_agent.py tests/test_pick_place.py`: 20 passed.
- `python -m llm_policy_maker.skills.verify`: PASS (98 mm tube lift, 1° tilt, 0.1 mm rack movement).
- `node --check llm_policy_maker/web/app.js`: passed.
- Python `compileall` on changed backend modules: passed.

I could not open a browser in this run. Claude should check the UI by clicking:

1. Select **Upload bench**, **Franka Panda**, then upload a GLB with name, longest dimension, and mass.
2. Click the uploaded mesh in the 3D view. Use **Rotate** and drag a ring; confirm roll/pitch/yaw fields change. Enter exact angles and confirm the mesh previews live.
3. Click **Move XY** and drag the XY handle; confirm x/y fields change and Z cannot be dragged. Enter x/y values directly.
4. Change **Size (mm)**; confirm uniform visual resize and the auto mass value changes by the cube of the size ratio. Enable **Override mass** and enter a value.
5. Click **Drop**; confirm gravity frames play, the status shows `settled` and time, and the object remains at the final pose. Reload the page and confirm that pose and size persist.
6. Click **Reset to upright**; confirm original upload size, mass, orientation, and table position return.
7. Move the center to x = 550 mm and click **Drop**; confirm `fell_off_table`. Select SO-101, set size 200 mm and x = -450 mm, y = 0, then click **Drop**; confirm `robot_overlap` with geom names and no playback motion.

## Limits and decisions

- The recorder has an episode metadata dictionary in `agent/run.py`, but the brief prohibited editing `llm_policy_maker/agent/` except `sim_env.py`. Placement is therefore not added to episode metadata in this change. `AgentEnv` does start from the saved pose through the existing `build()` path.
- The table-edge check uses the visual geometry center rather than the freejoint/body origin. An uploaded mesh may have its body origin at its base; using that origin incorrectly reports `fell_off_table` while the object is still supported.
- The current GLB texture loss remains as stated in the brief.
