# Brief: faster collision-shape build + delete uploaded objects (2026-12-11)

## 0. Read first / hard rules
- `CLAUDE.md`, `docs/ARCHITECTURE.md` (upload pipeline section), `llm_policy_maker/collision_proxy.py`,
  `llm_policy_maker/uploads.py`, `llm_policy_maker/bench.py`, `llm_policy_maker/app.py`,
  `llm_policy_maker/web/app.js` (`refreshObjects`, `fillDropdown`, thumbnails), `web/style.css`, `web/index.html`.
- Do NOT edit `CLAUDE.md`. Do NOT `pip install` (no network). `manifold3d==4.0.0` and
  `fast-simplification==0.2.0` are already installed in `.venv` by Opus; add both pins to `requirements.txt`.
- The working tree already has uncommitted user changes in these files; build on top of them, don't revert anything.
- Do not run the app in a browser; the user does the visual check.

## Part A: faster "Building collision shape" (CoACD stage)

### Diagnosis (measured by Opus, keep it in mind)
`assets/test_objects/mug.glb` (1,216 faces, trimesh-watertight) takes ~132 s in `decompose()`. CoACD's manifold
check flags *triangle self-intersection* (the handle shell overlaps the cup shell), so its `preprocess_mode="auto"`
voxel-remeshes at resolution 50 into **93,536 triangles** and everything after runs on that. Prototype measured by Opus:
- `manifold3d`: `Manifold(Mesh(float32 verts, uint32 faces))` → status OK → `.decompose()` gives 2 shells →
  `Manifold.batch_boolean(parts, OpType.Add)` → 1,202-face clean watertight mesh in ~4 ms.
- CoACD on that clean mesh with `preprocess_mode="off"`: 29 s, 49 pieces, geometry_qa pass, p95 1.4 mm, volume ratio 1.35
  (was 1.74). Note CoACD's own check still prints "self-intersection" on the unioned mesh; ignore it, `off` is intended here.
- Plus `mcts_iterations=40` (instead of 150): mug **20 s**, 50 pieces, geom pass, vol 1.36; wine_glass 8.5 s → **4.9 s**, geom pass.

### User decision (quote): "ok i agree with option 2, implement it"
Option 2 = repair and simplify the mesh ourselves before CoACD, then skip CoACD's voxel remesh. Opus adds the
iteration cut since it measured no quality loss.

### Implementation
1. New function in `collision_proxy.py`:
   `prepare_for_decomposition(mesh, max_faces: int = 20_000) -> tuple[trimesh.Trimesh, str]`
   returns `(mesh_for_coacd, preprocess_mode)` where mode is `"off"` or `"auto"`:
   - If `len(faces) > max_faces`: decimate with `fast_simplification.simplify(verts, faces, target_reduction=1 - max_faces/len(faces))`.
     If the decimated mesh then fails the manifold3d step below, discard it and continue with the original mesh.
   - Build a `manifold3d.Manifold`. If its `status()` is not `NoError` (open/non-manifold input), return the
     (possibly undecimated) mesh with `"auto"` (CoACD keeps its voxel repair as fallback, but pass
     `preprocess_resolution=30` in that case, measured ~1.9x faster than 50 with geometry still passing).
   - Otherwise `decompose()` into shells, `batch_boolean(..., Add)` union, convert back to a trimesh
     (vert_properties[:, :3], tri_verts). Reject (fall back to `"auto"`) if the result is empty, not watertight,
     or its volume differs from the input mesh's by more than 50% (union of overlapping shells can legitimately shrink it).
   - Pure geometry: no side effects, deterministic.
2. `decompose()` calls `prepare_for_decomposition` and passes `preprocess_mode` (and `preprocess_resolution` when auto)
   into the CoACD kwargs. QA stays measured against the ORIGINAL visual mesh (`loaded`), unchanged.
3. `DecompositionParams`: change default `mcts_iterations` 150 → 40. Add `preprocess_resolution: int = 30` (used only on the
   auto fallback). Keep all other defaults. Since params feed the cache key, new uploads get new cache entries; existing
   uploads keep their stored results (don't migrate).
4. Do not loosen any QA threshold (`geometry_qa`, `cavity_qa`, `physics_qa`). The mug's cavity QA already fails before this
   change; report whether it still does, don't tune it.
5. Keep the ProcessPoolExecutor/timeout behaviour. The repair can run in the parent before submitting.
6. CLI `_main` flags still work; add `--mcts-iterations` if missing.

### Tests (`tests/`)
- Two overlapping closed boxes (trimesh.creation.box, offset) → `prepare_for_decomposition` returns mode `"off"`, one shell,
  watertight, volume ≈ union volume.
- An open mesh (box with a face removed) → mode `"auto"`, mesh unchanged.
- A >max_faces icosphere (use a small max_faces for speed) → decimated face count ≤ max_faces (+ small tolerance), mode `"off"`.
- Existing tests must still pass.

## Part B: delete an uploaded object from the "Select Object" list

Defaults chosen by Opus (user asked for "a feature that lets me delete an object" in the object scroll list):
- Each option in the Select Object dropdown (`#object-list`) gets a small trash button on its right edge.
  It must not trigger the option's pick (stopPropagation), must be keyboard-reachable, `aria-label="Delete <name>"`.
- Two-step inline confirm, NO `window.confirm`/alert: first click turns the button into a red "Delete?" pill; second
  click within 4 s deletes; clicking elsewhere / timeout reverts.
- Backend: `DELETE /api/objects/{object_id}` in `app.py` → new `uploads.delete_object(object_id)`:
  validates the id with the existing `_ID` regex (404 on unknown, 422 on malformed; never path-traverse), removes every
  bench instance of that object (`bench.py`), then `shutil.rmtree(object_dir(id))`. Windows: handle read-only files
  (onexc/onerror chmod-and-retry). Returns `{"deleted": id, "instances": bench.read_bench()}`.
  Return 409 if an upload job for that id is still running, or a task/inference run currently uses it (check whatever
  state app.py already keeps; if none exists, skip that check and say so in the report).
- Learned skills / grasp memory / sessions that mention the id are left untouched.
- Frontend after success: drop the thumbnail cache entry, `refreshObjects()`, reload the scene (`load()`) if any bench instance
  was removed, clear `state.selected` if it pointed at a removed instance, show a short status line
  ("Deleted <name>."). On error show the message in the same status line.
- Style it in `style.css` consistent with the existing dropdown (muted icon, red on hover/confirm).

### Tests
- API test (FastAPI TestClient, temp UPLOADS_DIR like `tests/test_upload.py` does): upload → add bench instance → DELETE →
  folder gone, instance gone, `/api/objects` no longer lists it; DELETE again → 404; malformed id → 422.

## Verification Codex must run and report
```
.venv\Scripts\python.exe -m pytest tests -q
```
and a timing script (write it under `.claude/plans/upload_speed_bench.py`, `if __name__ == "__main__":` guard, needed on Windows
for the process pool) that runs `load_and_validate` + `decompose` + `geometry_qa` + `cavity_qa` for
`assets/test_objects/{mug,wine_glass,thin_tube,cylinder}.glb` and `assets/everyday_objects/{bottle,mouse}.glb`, one at a
time (not in parallel), printing seconds, piece count, preprocess mode used, geometry/cavity status, p95, volume ratio.
Run it with the default (new) params.

## Report
Write `.claude/plans/upload_speed_and_delete_codex_report.md`: files changed, the timing table, test results, anything not
done, and any disagreement with this brief (argue it; don't silently change scope or thresholds).
