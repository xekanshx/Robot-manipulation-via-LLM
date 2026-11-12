"""Frontend server for this repo's MuJoCo scenes -- run a scripted skill,
export the resulting scene geometry + pose trajectory as JSON, and serve a
static three.js page (server/web/) that plays it back live in the browser.

Same wire format (geoms/meshes/poses) the Dooms Inference project's
in-browser viewer uses (see server/scene_export.py's module docstring) --
but physics is stepped here, server-side, with the existing sim/ code
unmodified, rather than in a WASM build in the browser: these scenes are
built with MjSpec surgery and numerical IK (sim/scene_builder.py,
sim/g1_scene_builder.py) that only runs in Python.

    .venv\\Scripts\\python.exe -m server.app        # http://localhost:8000
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from server.scene_export import export_scene
from server.scenes import SCENES

WEB_DIR = Path(__file__).resolve().parent / "web"

app = FastAPI(title="mujoco-sim frontend server")

# A trajectory this long would be a multi-megabyte JSON response and an
# unwatchably long loop; everything we run here is a few seconds of scripted
# motion at a 1-2ms physics timestep, so this is just a safety cap.
_MAX_FRAMES = 900


def _get_scene(scene_id: str):
    scene = SCENES.get(scene_id)
    if scene is None:
        raise HTTPException(404, f"unknown scene '{scene_id}'")
    return scene


@app.get("/api/scenes")
def list_scenes() -> list[dict]:
    return [{"id": s.id, "label": s.label} for s in SCENES.values()]


@app.get("/api/scene/{scene_id}")
def get_scene(scene_id: str) -> dict:
    scene = _get_scene(scene_id)
    model, data = scene.build()
    out = export_scene(model, data)
    out["dt"] = model.opt.timestep
    return out


@app.get("/api/run/{scene_id}")
def run_scene(scene_id: str) -> dict:
    scene = _get_scene(scene_id)
    frames: list[list[float]] = []

    def capture(model: mujoco.MjModel, data: mujoco.MjData) -> None:
        out = np.empty((model.nbody, 7), dtype=np.float32)
        out[:, 0:3] = data.xpos
        out[:, 3:7] = data.xquat
        frames.append(out.reshape(-1).tolist())

    result = scene.run(capture)

    model, _data = scene.build()
    dt = float(model.opt.timestep)

    if len(frames) > _MAX_FRAMES:
        stride = len(frames) / _MAX_FRAMES
        frames = [frames[int(i * stride)] for i in range(_MAX_FRAMES)]
        dt *= stride

    return {"ok": result.get("ok", True), "detail": result.get("detail", ""), "dt": dt, "nbody": model.nbody, "frames": frames}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


app.mount("/", StaticFiles(directory=WEB_DIR), name="web")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server.app:app", host="127.0.0.1", port=8000, reload=False)
