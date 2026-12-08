""""LLM as policy maker" -- web app entry point.

Pick a scene and a robot; the server composes them into one MuJoCo model
(llm_policy_maker/robots.build), and the browser draws its geometry and body
poses (llm_policy_maker/web/, export format: llm_policy_maker/export.py).

    .venv\\Scripts\\python.exe -m llm_policy_maker.app      # http://127.0.0.1:8100
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from llm_policy_maker.export import export, texture_files
from llm_policy_maker.robots import ROBOTS, build, robot_info
from llm_policy_maker.scenes import SCENES
from llm_policy_maker.skills import SKILLS, match_skill, skills_for, wants_followup_not_in_skill
from llm_policy_maker.uploads import (read_object, list_objects, save_upload, MAX_UPLOAD_BYTES,
                                      Placement, object_dir, read_placement, save_placement)
from llm_policy_maker.placement import settle
from server.scene_export import export_poses

WEB_DIR = Path(__file__).resolve().parent / "web"

app = FastAPI(title="LLM as policy maker")
# Mesh-heavy loads are ~10 MB of JSON; gzip roughly halves that.
app.add_middleware(GZipMiddleware, minimum_size=1024)

# Texture name -> image file, filled in as scenes are built.
_TEXTURE_FILES: dict[str, Path] = {}


@app.middleware("http")
async def _no_cache_static(request, call_next):
    """Plain static files with no build step: make browsers revalidate so UI
    edits show up on a normal reload."""
    response = await call_next(request)
    if not request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


@lru_cache(maxsize=None)
def _load(scene_id: str, robot_id: str, object_id: str | None = None,
          placement_revision: str | None = None) -> dict:
    model, data, spec = build(robot_id, scene_id, object_id)
    _TEXTURE_FILES.update(texture_files(spec))
    return {
        "scene_id": scene_id, "robot_id": robot_id, "object_id": object_id,
        "object_body": (model.body(f"uploaded_{object_id[:12]}").id if object_id else None),
        "label": f"{ROBOTS[robot_id].label} in {SCENES[scene_id].label}",
        "info": robot_info(model),
        "scene": export(model, data),
    }


@app.get("/api/scenes")
def list_scenes() -> list[dict]:
    return [{"id": s.id, "label": s.label, "description": s.description} for s in SCENES.values()]


@app.get("/api/robots")
def list_robots() -> list[dict]:
    return [{"id": r.id, "label": r.label, "description": r.description} for r in ROBOTS.values()]


@app.get("/api/load")
def load(scene: str, robot: str, object: str | None = None) -> dict:
    if scene not in SCENES:
        raise HTTPException(404, f"unknown scene '{scene}'")
    if robot not in ROBOTS:
        raise HTTPException(404, f"unknown robot '{robot}'")
    if object is not None:
        if scene != "upload_bench":
            raise HTTPException(422, "uploaded objects can only be loaded on upload_bench")
        try:
            meta = read_object(object)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(404, str(exc)) from exc
        if not meta["placeable"]:
            raise HTTPException(422, "object load or decomposition failed; it cannot be placed")
    try:
        revision = None
        if object is not None:
            path = object_dir(object) / "placement.json"
            if path.is_file():
                revision = hashlib.sha256(path.read_bytes()).hexdigest()
        return _load(scene, robot, object, revision)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/upload")
def upload(file: UploadFile = File(...), name: str = Form(...),
           longest_dimension_mm: str = Form(...), mass_g: str = Form(...)) -> dict:
    """Keep the request open; FastAPI runs this blocking CoACD path in a thread."""
    if (not file.filename or Path(file.filename).suffix.lower() != ".glb"
            or "/" in file.filename or "\\" in file.filename):
        raise HTTPException(422, "file must have a .glb extension")
    try:
        longest = float(longest_dimension_mm)
        mass = float(mass_g)
    except ValueError:
        raise HTTPException(422, "longest_dimension_mm and mass_g must be finite positive numbers") from None
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "GLB exceeds the 50 MB limit")
    try:
        meta = save_upload(content, name, longest, mass)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"object_id": meta["id"], "qa": meta["qa"], "placeable": meta["placeable"],
            "cache_hit": meta["cache_hit"], "piece_count": meta["piece_count"]}


@app.get("/api/objects")
def objects() -> list[dict]:
    return list_objects()


@app.get("/api/objects/{object_id}/placement")
def get_placement(object_id: str) -> dict:
    try:
        return read_placement(object_id)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc)) from exc


@app.delete("/api/objects/{object_id}/placement")
def delete_placement(object_id: str) -> dict:
    try:
        read_object(object_id)
        (object_dir(object_id) / "placement.json").unlink(missing_ok=True)
        return read_placement(object_id)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc)) from exc


class DropRequest(BaseModel):
    scene: str
    robot: str
    placement: Placement


@app.post("/api/objects/{object_id}/drop")
def drop_object(object_id: str, req: DropRequest) -> dict:
    if req.scene != "upload_bench":
        raise HTTPException(422, "uploaded objects can only be dropped on upload_bench")
    if req.robot not in ROBOTS:
        raise HTTPException(404, f"unknown robot '{req.robot}'")
    try:
        meta = read_object(object_id)
        if not meta["placeable"]:
            raise HTTPException(422, "object load or decomposition failed; it cannot be placed")
        result = settle(object_id, req.robot, req.placement)
        if result["status"] == "settled":
            save_placement(object_id, req.placement, result["settled"], result["settle_report"])
        return result
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc)) from exc


class TaskRequest(BaseModel):
    scene: str
    robot: str
    task: str


def _capture_poses(model, data) -> list[list[float]]:
    """Per-body [x, y, z, qw, qx, qy, qz], same shape as export()'s "poses"."""
    flat = export_poses(model, data)
    return [[round(v, 4) for v in flat[b * 7 : b * 7 + 7]] for b in range(model.nbody)]


@app.post("/api/run_task")
def run_task(req: TaskRequest) -> dict:
    """Run one skill chosen by `req.task` (see llm_policy_maker/skills) from a
    fresh build of scene+robot, recording a pose trajectory the browser plays
    back (format: _capture_poses, applied the same way as the static load)."""
    if req.scene not in SCENES:
        raise HTTPException(404, f"unknown scene '{req.scene}'")
    if req.robot not in ROBOTS:
        raise HTTPException(404, f"unknown robot '{req.robot}'")

    skill = match_skill(req.task, req.scene, req.robot)
    if skill is None:
        available = [s.label for s in skills_for(req.scene, req.robot)]
        hint = (f" Skills here: {', '.join(available)}." if available
                else " No skill is in the library yet for this scene/robot combination.")
        return {"matched": False, "reply": f"I don't have a skill matching \"{req.task}\".{hint}"}

    model, data, _ = build(req.robot, req.scene)
    fps = 20
    every = max(1, round(1 / fps / model.opt.timestep))
    frames: list[list[list[float]]] = []
    step_count = 0

    def on_step(m, d) -> None:
        nonlocal step_count
        step_count += 1
        if step_count % every == 0:
            frames.append(_capture_poses(m, d))

    result = skill.run(model, data, on_step)
    reply = result.detail
    if wants_followup_not_in_skill(req.task):
        reply += " Note: this skill only picks up and holds the tube -- there's no skill yet to place it back down."
    return {
        "matched": True, "skill_id": skill.id, "success": result.success,
        "reply": reply, "metrics": result.metrics, "fps": round(1 / (every * model.opt.timestep)),
        "frames": frames,
    }


@app.get("/api/textures/{name}")
def texture(name: str) -> FileResponse:
    path = _TEXTURE_FILES.get(name)
    if path is None or not path.is_file():
        raise HTTPException(404, f"unknown texture '{name}'")
    return FileResponse(path, headers={"Cache-Control": "max-age=3600"})


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


app.mount("/", StaticFiles(directory=WEB_DIR), name="web")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("llm_policy_maker.app:app", host="127.0.0.1", port=8100, reload=False)
