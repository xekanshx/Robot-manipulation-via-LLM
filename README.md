# MuJoCo Sim — LLM as robot policy-maker

A MuJoCo sandbox for simulating robot manipulation and generating data a VLA can be trained on.
The target product is a tool for robotics labs: upload an object (GLB), pick a robot, and get
physics-verified manipulation episodes on that object, recorded as a dataset.

The main app is **`llm_policy_maker/`**. It's a FastAPI backend with a plain three.js browser UI.
Python builds and steps the MuJoCo model, and the browser only draws it. You can:

- pick a scene (`empty`, `chem_lab`, `upload_bench`) and a robot (Shadow Hand x2, Unitree G1,
  SO-101, Franka Panda);
- upload a GLB, which is converted into a MuJoCo body with an automatic CoACD collision proxy and
  QA checks;
- place, rotate and resize the object in the 3D view, then drop it under real physics;
- run skills with real contact physics: a scripted Shadow Hand tube-hold and pick-place skill, and
  an LLM agent on the Panda that writes Python against a camera-based SDK and records
  LeRobot-style episodes.
<img width="2118" height="1108" alt="image" src="https://github.com/user-attachments/assets/9558b217-7695-439e-ac5e-11854a49ab24" />
<img width="1997" height="960" alt="image" src="https://github.com/user-attachments/assets/69665043-b807-4fc4-a3dc-e6fe1aa83663" />
<img width="1082" height="774" alt="image" src="https://github.com/user-attachments/assets/46876822-92cf-4375-99e4-c7792e014e38" />
<img width="2019" height="991" alt="image" src="https://github.com/user-attachments/assets/1772860a-e012-4039-8a4e-f9cccfe38483" />

## Setup

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```
.venv\Scripts\python.exe -m llm_policy_maker.app       # http://127.0.0.1:8100
.venv\Scripts\python.exe -m pytest tests               # tests
```

More commands are in `CLAUDE.md`. The live LLM agent needs Amazon Bedrock access; see
`docs/ARCHITECTURE.md`, "Phase 3b".

## Docs

| | |
|---|---|
| [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) | Purpose, workflow, roadmap |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Layout, system design, data flow |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Technical decisions and reasoning |
| [docs/STATUS.md](docs/STATUS.md) | Progress, pending work, open questions |

## Repo layout

```
llm_policy_maker/   the app: scenes, robots, uploads, collision proxies, skills, LLM agent, web UI
sim/                original scene builders, IK and kinematic mp4 recorders (Shadow Hand knife, G1 pipette)
server/             older FastAPI + three.js viewer for the sim/ scenes (port 8000)
assets/             vendored robots (Shadow Hand, G1, SO-101, Panda) and chem-lab meshes
tools/              generators and verification scripts
tests/              pytest suites
docs/               project knowledge (see above)
```

## Legacy demos

These are the original `sim/` demos, kinematic playback only:

```
.venv\Scripts\python.exe demo.py [--viewer]       # Shadow Hand holds a knife and chops
.venv\Scripts\python.exe g1_demo.py [--viewer]    # G1 picks up a pipette and dips it into the rack
.venv\Scripts\python.exe -m server.app            # old web viewer, http://localhost:8000
```

The old README's detailed write-up of these demos is in git history (before 2026-12-10).
