# MuJoCo Sim — Robotics Task Simulation

A standalone MuJoCo sandbox for prototyping "LLM as policy" robotic skills.
Started as a fixed-base right Shadow Hand holding a knife and chopping on a
cutting board; has since grown a second robot (a fixed-pelvis Unitree G1
humanoid, see "G1" below) and a chem-lab pipette-handling scene. Spun out as
its own top-level repo (forked from the `hand_policy` sandbox in the
`motion` project) so new objects, skills, and robot models can be added here
freely, independent of any backend/frontend wiring.

## Layout

```
assets/shadow_hand/   vendored Shadow Hand MJCF + meshes, knife + board objects
assets/chem_lab/      chem-lab bench + objects (rack, tube, bottles, pipette box)
assets/unitree_g1/    vendored Unitree G1 humanoid MJCF + meshes
sim/scene_builder.py  scene construction (hand + knife + board placement)
sim/skills.py         skill primitives: ShadowHand.hold_knife(), .chop(), .release_knife()
sim/g1_scene_builder.py  G1 + Shadow Hand chem-lab scene construction
demo.py               runnable entry point (headless report or interactive viewer)
g1_demo.py            G1 pipette-pickup entry point (headless report or interactive viewer)
server/               frontend server: serves the scenes above as a live in-browser 3D viewer (see "Web viewer" below)
```

New robots/objects/skills should follow this same `sim/` + `assets/<robot>/`
pattern -- e.g. a second robot would get its own `assets/<name>/` and either
its own `sim/<name>_scene_builder.py`/`<name>_skills.py` or a subpackage,
depending on how much is actually shared.

## Setup

```
.venv\Scripts\Activate.ps1   # or activate however your shell prefers
pip install -r requirements.txt
```

## Running

```
.venv\Scripts\python.exe demo.py            # headless: builds the scene, runs hold_knife() + chop(), prints results
.venv\Scripts\python.exe demo.py --viewer   # opens mujoco's passive viewer and streams the motion into it live
```

Headless output on a working grasp:

```
hold_knife(): OK -- 5/5 digits in contact with the knife
chop(): OK -- 3/3 strokes struck the board
```

## Status

**Grasp.** `sim/scene_builder.place_hand_for_knife_grasp()` positions the
(fixed-base) hand from this hand's own measured grasp geometry plus the
knife's known geometry -- translation lands the palm's `grasp_site` on
`KNIFE_GRASP_ANCHOR_LOCAL` (a chef's-pinch choke-up point near the bolster,
not the handle midpoint); rotation (`_PALM_WORLD_ROTATION`) is derived from
a direct single-finger-curl probe of this hand, not a cross-model retarget.
`sim/skills.ShadowHand.hold_knife()` then does the fine correction: curls
every finger (plus the thumb, held to a reduced curl) in small increments,
freezing each digit the instant its distal body registers real contact via
`mjData.contact` -- never trusting a precomputed target angle. This produces
a real chef's pinch/"choke-up" grip (all four fingers wrap the handle, only
the thumb stays extended, pressing the blade's flat side near the bolster),
confirmed against a reference photo and currently holding 5/5 digits.

Fixed along the way: an earlier version of `_PALM_WORLD_ROTATION` had the
thumb mirrored onto the wrong end of the handle (toward the butt, same side
as the fingers, instead of opposing them near the bolster) -- confirmed via
direct per-digit local-frame measurement that no amount of curl-scale/
joint-target tuning could have fixed it, since the bug was structural
(hand orientation), not a tuning problem. Fixed by flipping two axes of that
rotation matrix and re-tuning `KNIFE_GRASP_ANCHOR_LOCAL`'s weight and
`THUMB_BASE_TARGET` against the corrected orientation.

**Chop.** `sim/skills.ShadowHand.chop()` raises the already-welded knife
clear of the board and strikes it back down, pivoting at `rh_WRJ1` -- the
only DOF that can move a held object at all, since the hand's base is fixed
(measured directly: `rh_WRJ1` gives a 3cm vertical stroke that reaches the
board, `rh_WRJ2` moves the knife under 1mm across its whole range). Each
downstroke is scored by the knife's own measured world height against a
fixed threshold (`STRIKE_HEIGHT_M`), not by polling `mjData.contact` --
MuJoCo's broad-phase was found to only generate the knife/board contact pair
on the very first downstroke and never again on repeat strikes, even though
the blade demonstrably reached the same height each time; the height check
is a reliable stand-in. Currently landing 3/3 strikes, stable (<1mm drift)
through 6+ chops on a single uninterrupted hold -- release-then-re-grasp
cycling was tried for continuous viewer demos and discarded (grasp quality
degrades each cycle, failing outright by the 3rd re-grasp), so `demo.py`'s
`--viewer` mode chops repeatedly on one hold instead of releasing.

## G1 (second robot)

`g1_demo.py` runs the same pipette-pickup-and-dip-into-the-rack routine as
above (`sim/record_pipette_pickup.py`), but on a fixed-pelvis Unitree G1
humanoid's right arm + 3-finger Dex3-style hand instead of the standalone
Shadow Hand -- `sim/g1_scene_builder.py` has the full reach/grasp-geometry
writeup. Unlike the Shadow Hand (a disembodied, freely-placeable forearm),
G1's hand pose is a consequence of a real 7-DOF arm chain solved via
numerical IK (`sim/arm_ik.py`), so this scene is also a genuine test of
reachability, not just rendering -- `g1_demo.py`'s headless report prints
the IK reach error and how close the pipette's nozzle got to the target
cavity point. The G1 arm/wrist (joint-limited, unlike Shadow's forearm)
can't track every leg of the Shadow Hand's original trajectory equally
well; `g1_demo.py`'s top-of-file comments document which legs are exact and
which have a documented few-cm residual, and why.

```
.venv\Scripts\python.exe g1_demo.py            # headless report
.venv\Scripts\python.exe g1_demo.py --viewer   # interactive viewer (post-grasp half only)
```

`sim/g1_scene_builder.py`'s `G1_XML_PATH` points at the vendored
`assets/unitree_g1` tree in this repo (MJCF + STL meshes, copied as-is from
the upstream Unitree G1 MuJoCo model).

## Web viewer (frontend server)

`server/` serves this repo's scenes as a live, in-browser 3D viewer --
pick a scene, hit Run, watch the scripted skill play back -- the same
geoms/meshes/poses wire format the `motion` project's Dooms Inference
viewer uses for its own in-browser MuJoCo scenes (see
`server/scene_export.py`'s module docstring for exactly how it maps onto
that project's code). The difference: Dooms Inference steps physics
*client-side* via a WASM MuJoCo build, because its scenes are static MJCF
robot assets it can compile directly in the browser. This repo's scenes
are built by actual `MjSpec` surgery and numerical IK
(`sim/scene_builder.py`, `sim/g1_scene_builder.py`) that only runs in
Python, so physics is stepped *server-side* here, with the existing
`sim/` code completely unmodified -- the browser only ever receives
exported geometry and a pose trajectory to play back.

```
.venv\Scripts\python.exe -m server.app        # http://localhost:8000
```

- `GET /api/scenes` -- list of runnable scenes
- `GET /api/scene/{id}` -- one-time geometry export (bodies/geoms/meshes) for the 3D viewer to build
- `GET /api/run/{id}` -- runs that scene's scripted skill server-side and returns the resulting pose trajectory
- `server/web/` -- the static frontend itself (plain three.js via CDN import map, no build step/Node toolchain needed): `index.html` + `js/sceneBuilder.js` (geometry decode, a near-verbatim port of the Dooms viewer's geometry code) + `js/main.js` (scene picker, Run button, playback loop)

Adding a new scene to the viewer means adding one `Scene` entry to
`server/scenes.py` (a `build()` that returns a fresh `(model, data)` and a
`run(capture)` that steps the skill, calling `capture(model, data)` after
each step/keyframe) -- no frontend changes needed.

## Scope

Local prototyping only -- a standalone sandbox, not wired into any other
backend/frontend. Wire it into a larger system only when explicitly asked
to.
