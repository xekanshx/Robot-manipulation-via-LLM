# GLB color and texture fix report (2026-12-11)

## Files changed

- `llm_policy_maker/collision_proxy.py`: convert embedded images to PNG, bind MuJoCo textures and materials, retain UVs, apply flat color factors, and bake nonuniform vertex or face colors to textures. Texture names include a PNG content hash.
- `llm_policy_maker/uploads.py`: omit the obsolete texture-loss QA note for new uploads and remove that exact note from metadata returned for old uploads, without writing their `meta.json` files.
- `tests/test_upload.py`: cover textured GLB export and PNG lookup, flat PBR color, vertex and face colors, uncolored geometry, two textured instances, the existing hammer upload, and old-note filtering.
- This report.

## Stored uploads

The table covers every `uploads/*/object.glb`. “Compiles” means the saved-object placement path (`add_saved_object` followed by `spec.compile()`). Six historical uploads have `placeable=false` in their saved QA metadata, so that path rejects them before compilation; their visual meshes also compiled successfully when checked directly through `add_generated_body`. `ColorVisuals/None` means trimesh reports no explicit colors; the default visual is retained.

| ID prefix | Name | Visual kind | Texture name or rgba | Compiles |
| --- | --- | --- | --- | --- |
| 0e1f6138 | Cylinder | ColorVisuals/None | default | yes |
| 1055cd9c | wine_glass | ColorVisuals/None | default | no (saved QA) |
| 22051556 | Cylinder 3 | TextureVisuals/texture | `uploaded_220515566f62_tex_46fdebf6be` | yes |
| 2d095264 | mug 2 | TextureVisuals/texture | `uploaded_2d095264beaa_tex_406d2455c9` | yes |
| 356576cc | sphere | ColorVisuals/None | default | yes |
| 3c452e5b | agent_box | ColorVisuals/None | default | yes |
| 45b7718c | cup2 | TextureVisuals/texture | `uploaded_45b7718c25ae_tex_406d2455c9` | yes |
| 47c70c7b | phone | ColorVisuals/None | default | yes |
| 60c755a2 | Cylinder 2 | ColorVisuals/None | default | yes |
| 652b9f6b | mouse | ColorVisuals/None | default | yes |
| 6f743329 | cub | TextureVisuals/texture | `uploaded_6f7433292fdd_tex_406d2455c9` | yes |
| 8315c613 | mug | ColorVisuals/None | default | no (saved QA) |
| 895cf9bb | cylinder 4 | ColorVisuals/None | default | yes |
| 8db7b163 | test_cylinder_8db7b16354d1 | ColorVisuals/None | default | yes |
| 8eda4e43 | disc | ColorVisuals/None | default | no (saved QA) |
| 958eb3f7 | cup | TextureVisuals/texture | `uploaded_958eb3f72fd9_tex_406d2455c9` | yes |
| a993ecc3 | thin_tube | ColorVisuals/None | default | no (saved QA) |
| b8d7ee6e | disc | ColorVisuals/None | default | yes |
| bb5d3df7 | bottle | ColorVisuals/None | default | yes |
| c1ed865e | hammer | TextureVisuals/texture | `uploaded_c1ed865e94ae_tex_4b1512d89a` | yes |
| c54f408a | mug | ColorVisuals/None | default | yes |
| ca70068c | sphere | ColorVisuals/None | default | no (saved QA) |
| d1cbd834 | cylinder | ColorVisuals/None | default | no (saved QA) |
| d963de22 | book | ColorVisuals/None | default | yes |
| eb081ced | wine_glass | ColorVisuals/None | default | yes |
| eb63214b | thin_tube | ColorVisuals/None | default | yes |

## Verification

- Full suite: `.venv\Scripts\python.exe -m pytest tests -q` — **72 passed in 107.46 s**. No failures.
- `git diff --check` on the implementation and test files passed.
- Real saved hammer: `add_saved_object` compiled with an RGB texture, `uploaded_c1ed865e94ae_tex_4b1512d89a`.

## Anything not done or disagreements

No requested scope omitted. No disagreement with the brief. Browser appearance was not manually inspected; the compiled model and web export path were checked in tests.
