# Phase 1 collision-proxy implementation report

Date: 2026-11-21

## Status

**Implementation and real six-target verification completed.** The repository `.venv` imports `trimesh` 5.2.1, `coacd` 1.0.14, `mujoco` 3.12.0, and `pydantic` 2.14.3. No package installation was needed during this run. CoACD returned real convex hulls for all four valid generated targets. The generated box passes every QA category; the generated annulus fails the cavity threshold; the bottle and rack remain `unknown` overall for specific, measured reasons below. The three invalid inputs fail cleanly. No git commands were used.

## Files and verification method

- `llm_policy_maker/collision_proxy.py` loads transformed meshes, validates them, runs CoACD with a process timeout, builds MuJoCo visual and proxy geoms, caches hulls, and reports geometry, cavity, physics, and interaction QA.
- `tools/verify_collision_proxy.py` generates local fixtures and runs the six targets plus the baseline and negative controls.
- `collision_proxy_out/verification/results.json` contains the complete final machine-readable measurements. Generated meshes, hull caches, and run logs are under `collision_proxy_out/verification/`.
- `requirements.txt` pins `trimesh==5.2.1`, `coacd==1.0.14`, and `pydantic==2.14.3`.

The full harness ran with `DecompositionParams(threshold=0.05, max_convex_hull=-1, resolution=2000, mcts_nodes=20, mcts_iterations=150, mcts_max_depth=3, seed=0, timeout_s=300)` and its original object masses and scales. The initial 30-second harness timeout was too short for the real assets. At the same quality settings, CoACD took about 249 seconds for the bottle and 76 seconds for the rack; it returned 89 and 40 hulls respectively. The annulus returned 9 hulls and the box 1. A subsequent complete cached rerun produced the table below. Hull cache reuse was also checked separately with two box CLI runs.

## Final results

Surface error is the 95th percentile distance from sampled visual-surface points to the nearest proxy surface. The limit is 2% of the visual bounding diagonal. Physics values are post-settle drift, tilt, and maximum contact penetration.

| Target | Pieces | Geometry QA: surface p95 / limit; volume ratio | Cavity QA | Physics QA: drift, tilt, penetration | Interaction QA | Overall |
| --- | ---: | --- | --- | --- | --- | --- |
| 1. Generated upright open bottle | 89 | unknown: 2.309 / 2.495 mm; visual volume unavailable | pass: mouth clear, radius-aware wall probe blocked | pass: <0.001 mm, 0°, 0.104 mm | pass: mouth clear, wall contact | **unknown**: visual volume ratio unavailable |
| 2. Hand-tuned bottle baseline, 33 cylinder/box pieces | 33 | fail: 2.960 / 2.495 mm; visual volume unavailable | pass: mouth clear, wall blocked | pass: 0.106 mm, 0.128°, 0.355 mm | pass: mouth clear, wall contact | **fail**: surface tolerance |
| 3. Generated synthetic concave annulus | 9 | pass: 1.277 / 2.474 mm; ratio 1.027 | fail: 1.282% of sampled free points occupied, above 1% limit | pass: <0.001 mm, <0.001°, 0.020 mm | unknown: no named probes | **fail**: cavity threshold |
| 3a. Intentionally sealed annulus control | 1 | fail: 19.722 / 2.474 mm; ratio 1.333 | fail: 58.974% of sampled free points occupied | not run | not run | **fail as expected** |
| 4. Generated upright purple tube rack | 40 | unknown: 5.012 / 5.527 mm; visual volume unavailable | unknown: source non-watertight; no per-hole probes | pass: <0.001 mm, 0°, 0.160 mm | unknown: no per-hole probes | **unknown**: volume and hole behavior unverified |
| 5. Generated convex box | 1 | pass: effectively 0 / 3.464 mm; ratio 1.000 | pass: outside clear, center occupied | pass: 0.007 mm, 0.003°, 0.324 mm | pass: outside clear, center contact | **pass** |
| 5a. Exact convex box control | 1 | pass: effectively 0 / 3.464 mm; ratio 1.000 | pass: outside clear, center occupied | pass: 0.024 mm, 0.004°, 0.412 mm | pass: outside clear, center contact | **pass** |
| 6. Empty OBJ, coincident-vertex OBJ, truncated GLB | 0 each | not run after load rejection | not run | not run | not run | **fail cleanly**: `ValueError` during load; no traceback |

The generated bottle is physically stable and both named interaction probes pass. Its surface distance is within tolerance, but the non-watertight visual OBJ does not support a trustworthy volume ratio, so geometry and overall status remain `unknown`. Its 89 hulls are substantially more than the 33-piece hand-tuned baseline. The baseline still fails the generic 2% surface tolerance despite its good settling and interaction behavior; that is a false positive relative to the existing known-good physical strategy, not evidence that its contacts fail.

The annulus genuinely exceeds the configured generic cavity threshold by a small margin (15 of 1,170 sampled free points, or 1.282%). The enclosing-cylinder negative control occupies 690 of 1,170 free points, demonstrating that the check distinguishes a strongly sealed opening. The generated rack's visual OBJ is also non-watertight; its individual tube insertion holes have not been tested with named probes. These statuses are quality and evidence limits from the real runs, not dependency failures.

## Corrections made after real runs

- Raised the default CoACD timeout from 120 to 300 seconds and the harness timeout from 30 to 300 seconds. The bottle needed about 249 seconds at the configured quality settings.
- Made named cavity probes radius-aware. The generated bottle wall probe's center is outside a thin hull, while its 3 mm sphere touches that hull in MuJoCo; point-only occupancy had incorrectly failed it. Cavity and interaction QA now agree for this probe.
- Return `unknown` when the generic cavity grid contains no sampled free space, rather than claiming a vacuous pass.
- Pass probes into the baseline summary's cavity check and add clear/blocked probes to the convex box target, giving a generated target with a fully resolved `pass` result.
- Excluded the execution timeout from the hull cache key. `300` and `300.0` previously created duplicate caches for identical decomposition settings. The first box CLI run generated one hull; the second reused it without a CoACD invocation and still passed.

`py_compile` succeeded for both Python files. `pip check` reported no broken requirements. The generated box CLI exited **0** with all categories passing. The truncated-GLB CLI exited **1** with a readable load failure and no traceback. The final full harness completed successfully and wrote `results.json`.
