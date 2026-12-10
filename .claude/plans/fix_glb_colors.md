# Brief: keep GLB colors/textures on uploaded objects (2026-12-11)

## Read first / hard rules
- `CLAUDE.md`, `docs/ARCHITECTURE.md` (upload section). Do NOT edit CLAUDE.md or docs/. Do NOT `pip install` (no network).
- Reference: `sim/chem_scene_builder.py::_add_texture_material` (same GLB→trimesh→OBJ→MuJoCo texture path, already works for
  chem-lab objects), `llm_policy_maker/export.py` (web viewer already renders MuJoCo RGB textures via
  `/api/textures/<name>`, fed by `texture_files(spec)` in `app.py`).
- The working tree has uncommitted user changes. Touch only the files named below.

## Problem (diagnosed)
`collision_proxy.add_generated_body` (`llm_policy_maker/collision_proxy.py` ~L224-248) exports `loaded.mesh` to a bare OBJ
and adds the visual geom with no material/rgba, so every upload renders default grey. MuJoCo's OBJ loader ignores the MTL,
so the texture must be wired as an explicit MuJoCo texture + material. `load_and_validate` already keeps the visual:
real uploads (e.g. `uploads/c1ed865e*/object.glb`, `uploads/958eb3f7*/object.glb`) load as `TextureVisuals` with UVs and a
1024² `PBRMaterial.baseColorTexture` (PIL image, `format=None`).

## Goal
The uploaded object's visual geom shows the GLB's own colors in MuJoCo and in the web viewer. Existing uploads must pick
this up with no re-upload (the `generated/` OBJ is rebuilt on every scene load from the stored `object.glb`).

Handle these visual kinds of `loaded.mesh.visual` in `add_generated_body`:
1. `TextureVisuals` with an image (`material.baseColorTexture` for PBR, or `material.image` for SimpleMaterial):
   save the image explicitly as **PNG** (convert to RGBA/RGB; MuJoCo only reads PNG) into `out_dir`, export the OBJ
   **with UVs** (verify the `vt` lines are written and MuJoCo compiles `mesh_texcoordadr >= 0`),
   `spec.add_texture(type=mjTEXTURE_2D, file=...)`, `spec.add_material(textures=["", texname], rgba=<baseColorFactor>)`,
   and set `material=` on the visual geom.
2. `TextureVisuals` without an image but with a non-default `baseColorFactor` (PBR) or `diffuse` (Simple): set the
   visual geom `rgba` to that color (0-1 floats).
3. `ColorVisuals` with vertex or face colors (what trimesh produces e.g. for COLOR_0 or when concatenating mixed
   materials): bake to a texture (e.g. `visual.to_texture()` or an equivalent per-color pixel atlas) and use path 1.
   If all colors are identical, path 2 (rgba) is fine.
4. No material / default visuals: unchanged behavior (no material, default rgba).

Constraints:
- Keep exactly one visual geom named `f"{name}_visual_geom"` with the same mass/group/contype (placement.py and
  shadow_pick_place depend on it). Proxy geoms unchanged.
- Texture/material names must be unique per scene and must change when the image changes, because `/api/textures/<name>`
  is served with `Cache-Control: max-age=3600`: use e.g. `f"{name}_tex_{sha256(png_bytes)[:10]}"`. Multiple instances of
  the same object in one scene (bench) must compile.
- Placement scaling (`mesh.scale` set later in `uploads.add_object_instance`) must still work; UVs are scale-invariant.
- Alpha: if baseColorFactor alpha < 1, carry it into rgba; don't add other transparency logic.
- In `llm_policy_maker/uploads.py` drop the stale QA note "GLB materials and textures are lost in the generated OBJ visual
  round-trip." for new uploads. Also strip that exact note when `read_object` returns existing metas (in memory only;
  do not rewrite meta.json files on disk).

## Non-goals
Multiple visual geoms per material, normal/metallic/roughness maps, emissive, KHR extensions, UI/JS changes.

## Tests (`tests/test_upload.py`)
- Replace `test_glb_material_is_lost_in_obj_visual_round_trip` with tests that assert, after `spec.compile()`:
  (a) textured GLB (synthetic box with a small non-uniform PIL image + UVs): visual geom has `geom_matid >= 0`, its material
  has an RGB texture, the mesh has texcoords, and `export(model, data)` emits a `tmesh`/`tex` item for it and
  `texture_files(spec)` maps that name to an existing PNG;
  (b) baseColorFactor-only red box: geom rgba ≈ (1,0,0,1);
  (c) vertex-colored box: compiles with a texture (or rgba if uniform);
  (d) uncolored box: `geom_matid == -1` (unchanged);
  (e) two instances of the same textured object in one spec compile.
- Also run one real stored upload end to end if present: `add_saved_object` on `c1ed865e…` (hammer) → compile → textured.

## Verification Codex must run and report
```
.venv\Scripts\python.exe -m pytest tests -q
```
Full suite must pass (report counts; report any pre-existing failures separately with evidence they fail on unchanged code).
Also report, for every `uploads/*/object.glb`, a one-line table: name, visual kind detected, texture name or rgba, compiles yes/no.

## Report
Write `.claude/plans/fix_glb_colors_codex_report.md`: files changed, the table above, test counts, anything not done,
disagreements argued.
