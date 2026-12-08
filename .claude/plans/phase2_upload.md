# Phase 2: GLB upload path (brief for Codex)

Read CLAUDE.md first (conventions, layout). Do NOT edit CLAUDE.md; the reviewer does.

## Decided by the user
- New scene `upload_bench` in `llm_policy_maker/scenes/`: clean table only (same 1.10x0.80m table, top z=0.75, as chem_lab, no rack/bottles), with Mounts for all four robots mirroring chem_lab's mounts. The uploaded object is placed on the table at a default pose in front of the robot (facing +x, robots work from -x side), resting on the table, upright.
- Upload form REQUIRES: file (.glb), name, longest-dimension in mm (-> assumed_scale meters-per-unit computed from the loaded mesh's longest bbox edge) and mass in grams. Reject (HTTP 422, clear message) if any is missing/non-positive/non-finite. Never guess scale or mass.
- Storage: disk, git-ignored `uploads/` at repo root (add to .gitignore). One folder per object keyed by sha256 of (file bytes + scale + mass). Holds the GLB, `meta.json` (name, scale, mass, piece count, QA report summary, created time), and the generated body files. Re-uploading identical input must reuse the folder and skip CoACD (reuse `run_pipeline(..., cache_dir=...)` from `llm_policy_maker/collision_proxy.py`).
- UI scope: LOAD AND VIEW ONLY. Upload panel in the existing web UI (index.html/app.js/style.css), object appears in the 3D view on the upload_bench scene next to the chosen robot, plus a QA summary panel (the six categories with pass/fail/unknown + piece count). No pose editing, no settle playback, no skills.

## Reuse (do not reimplement)
- `collision_proxy.load_and_validate`, `decompose`, `run_pipeline`, `add_generated_body` (mass on the visual geom, proxies mass=0 in PROXY_GROUP -- already correct).
- Scene registry `scenes/__init__.py` (`Scene`, `Mount`, `base_spec`), `robots.build(robot_id, scene_id)`, `export.py`, `app.py` `/api/load` caching pattern.

## Design points you must resolve (state your choice in the report)
1. `Scene.populate` takes only a spec; the uploaded object is per-request. Extend `build()` / `/api/load` with an optional `object` id (e.g. `/api/load?scene=upload_bench&robot=..&object=<id>`) rather than registering uploads as scenes. Cache key must include the object id. Keep existing scene/robot behavior unchanged.
2. glTF is Y-up; MuJoCo is Z-up. Apply the standard Y-up -> Z-up rotation when loading a GLB (before scale), then drop the object so its bbox bottom sits on the table top with a small clearance. Mention this in the QA summary text.
3. Endpoints: `POST /api/upload` (multipart; returns object id + QA summary; CoACD is slow, run it off the event loop and keep the HTTP request open -- sync-in-request is acceptable for now, note it), `GET /api/objects` (list saved), `GET /api/load` extended as above. Enforce a file size limit (e.g. 50 MB) and a .glb magic-number check; reject path traversal in names (object ids are hashes, names are display-only, sanitize via `_safe_name`).
4. If QA overall is "fail" because load/decomposition failed, return the report and do NOT place the object. If QA is "unknown"/partial, still place it and show the statuses honestly (never display unknown as pass).
5. Textured GLB: `export.py` serves textures for the scene; check whether the object's visual keeps its material when exported through `add_generated_body`'s OBJ round-trip. If textures are lost, say so in the report rather than silently shipping untextured objects; do not expand scope to fix it unless trivial.

## Verification you must run and report
- `.venv\Scripts\python.exe` (Windows). Create a small test GLB programmatically with trimesh (e.g. 10x75mm cylinder and a box), upload via the FastAPI TestClient, assert: 422 on missing scale/mass, successful upload returns QA, second identical upload is a cache hit (no CoACD rerun; measure time), `/api/load` for all four robots with the object succeeds and the object's body appears in the export, MuJoCo model compiles and the object stays on the table after 2 s of mj_step (z drift < 2 mm, tilt < 2 deg).
- Existing `/api/load` for chem_lab/empty must still work (regression check).
- Put tests in `tests/test_upload.py` (create `tests/` if absent). Report exact commands and measured numbers.

Report: files changed, choices made on the 5 design points, measured results, anything not done.
