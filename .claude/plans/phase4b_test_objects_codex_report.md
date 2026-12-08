# Phase 4b test objects and Panda driver lifts

## Result

`tools/gen_test_objects.py` generates six Y-up GLBs and `assets/test_objects/manifest.json` from fixed trimesh geometry. Each GLB is 3–23 KB; trimesh reports every loaded mesh watertight. The mug's overlapping closed handle and cup surfaces are self-intersecting in CoACD, which triggered preprocessing and a long decomposition. `longest_mm` is the actual mesh maximum dimension, so the mug is 110 mm including its handle; its 70 mm body is within the Panda's opening.

QA columns below are **load / decomposition / geometry / cavity / physics / interaction**; P = pass, F = fail, U = unknown. Rise is the checker result, not a camera estimate. All six episodes used the free driver CLI with `--task lift`, `--policy-label codex`, and one episode per object. No Bedrock or other paid API was called.

| Object | Upload ID | Hulls | QA | Episodes / steps | Verdict; rise; contact lift | Failure mode or issue |
|---|---|---:|---|---:|---|---|
| Cylinder | `895cf9bb20320dc3423a970fc74c4967936314edb83b1034c1cc22f985c9ea63` | 1 | P/P/P/P/P/U | 1 / 3 | PASS; 145.5 mm; 2.55 s | None. Upper side grip held. |
| Sphere | `356576ccba9538dbb83329eae628c8c4a06804a1547546f0fc5ed98ca1f362cf` | 1 | P/P/P/P/F/U | 1 / 3 | PASS; 147.0 mm; 2.55 s | No lift failure. Upload physics QA failed on residual rolling (final speed 0.014 m/s, angular speed 1.06 rad/s). |
| Mug | `c54f408a608097cb0af50772271d3bad5dd33b959bde74c80d7dfc5691989acb` | 25 | P/P/P/F/P/U | 1 / 4 | PASS; 154.3 mm; 2.60 s | No lift failure. Cavity QA found 8.63% sealed free samples. Body center had to be inferred from the visible cup and handle rather than the whole-object bounding center. |
| Wine glass | `eb081ced014fdb139115b13344f93b9651dd1d79d75958691250eff22469f50b` | 25 | P/P/P/F/P/U | 1 / 3 | PASS; 155.2 mm; 2.60 s | No lift failure. Cavity QA found 1.93% sealed free samples. Bowl rim grip succeeded despite the thin stem. |
| Thin tube | `eb63214bd3dc0074676b998d43563a4c10e88703b209134a7bfdc2889b36b661` | 1 | P/P/P/P/P/U | 1 / 3 | PASS; 154.1 mm; 2.60 s | No lift failure. Preclosed to 20 mm and limited closing force to 5 N to avoid toppling. |
| Disc | `b8d7ee6e157b26d15d55ead0dd19c2efc08e55e6beba438cdd00123f8817b6e6` | 1 | P/P/P/P/F/U | 1 / 4 | PASS; 131.6 mm; 2.45 s | One preflight collision refusal at 45–55 mm above the segmented top (`panda_left_finger` versus table); 60 mm cleared and gripped. Upload physics QA failed on contact penetration of 0.699 mm and angular speed 0.237 rad/s. |

All checker reasons were `lift held in gripper`; all six final camera views showed the objects off the table. The disc was partly occluded by the hand in the left view, while its `objects()` estimate and checker confirmed the rise. No `execute()` call was refused, no grasp slipped or toppled, and no replay state hash diverged. The six episodes used 3, 3, 4, 3, 3, and 4 driver steps respectively, below the 25-step limit.

## Upload timing

These are CoACD's logged **Compute Time**, with wall time for the complete `save_upload` call in parentheses: cylinder 0.139 s (1.213 s), sphere 0.327 s (1.260 s), mug 133.083 s (144.716 s), wine glass 8.618 s (17.208 s), thin tube 0.066 s (0.941 s), disc 0.233 s (1.092 s). Each final upload was a cache miss and was placeable. Interaction QA was unknown for every object because no object-specific probes were supplied.

## Observed gaps and proposals

1. **Concave proxy quality and cost:** the mug and wine glass each produced 25 hulls and failed cavity QA despite successful rim/body grasps. The mug's intersecting handle/cup shells forced CoACD preprocessing and 133 s of computation. Add mesh self-intersection validation and a surfaced warning before decomposition, then offer a bounded hull/time budget or repair path. Preserve the cavity failure in the result rather than treating lift success as proof of a usable interior.
2. **Visible bounds under occlusion:** `objects()` reported the initial cylinder's maximum z near 0.858 m while the generated 90 mm cylinder on the 0.75 m table should top near 0.840 m. The mug's whole-object center also included its handle. Return robust height quantiles, per-camera point counts, and optionally a segmented point cloud or multiple component clusters so a policy can pick a grasp on the body with confidence.
3. **Low-profile approach clearance:** the disc's first planned approach was refused by `check_collision()` at 45–55 mm above its observed top. A 60 mm offset worked, so this was recoverable, not a hard SDK block. Expose a collision-free minimum TCP height or a suggested approach adjustment in the refusal, and add an explicit side-approach helper for objects whose edges cannot be gripped from above.

## Verification and artifacts

- Determinism: ran `python -m tools.gen_test_objects` twice and compared SHA-256 hashes of all six GLBs and the manifest; all matched. The final GLB hashes are cylinder `15CEBB52…`, sphere `B8A381A4…`, mug `4DF682A3…`, wine glass `74DA997C…`, thin tube `20CC7139…`, disc `D2B61F3C…`.
- Regression: `.venv\Scripts\python.exe -m pytest tests/test_upload.py tests/test_agent.py -q` → **13 passed**.
- Dataset: `datasets/driver_testset`, **6 episodes**, indices 0–5; session directories `sessions/4b_<name>`. Dataset metadata records `policy=driver`, `model=null`, and `cost=0` for every episode.
- Files created: `tools/gen_test_objects.py`, six GLBs, manifest, this report. No task thresholds or protected application/agent/upload files were edited by this run.
- Not done: second episodes were unnecessary because every first episode passed; no paid LLM policy evaluation was requested. An initial stdin-driven upload attempt on Windows failed when CoACD tried to spawn a subprocess, leaving six failed cache entries under earlier IDs. Regenerating with a stable GLB node name and invoking the guarded module produced the final successful IDs above. The failed entries were left untouched.
