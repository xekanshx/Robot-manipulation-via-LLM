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
import threading
import time
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from llm_policy_maker.export import export, texture_files
from llm_policy_maker.robots import ROBOTS, build, robot_info
from llm_policy_maker.scenes import SCENES
from llm_policy_maker.skills import SKILLS, match_skill, skills_for, wants_followup_not_in_skill
from llm_policy_maker import inference, llm_connect
from llm_policy_maker.uploads import (dedupe_names, read_object, list_objects, save_upload, MAX_UPLOAD_BYTES,
                                      Placement, object_dir, read_placement, save_placement)
from llm_policy_maker.placement import settle, settle_bench
from llm_policy_maker import bench, uploads
from server.scene_export import export_poses

WEB_DIR = Path(__file__).resolve().parent / "web"

app = FastAPI(title="LLM as policy maker")
# Library names must be unique (user decision 2026-12-10); fix any older duplicates.
dedupe_names()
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


# Every Drop rewrites the layout, so bench loads get a small bounded cache
# keyed by the layout file's contents (a plain unbounded one would keep
# ~10 MB per layout ever seen).
@lru_cache(maxsize=8)
def _load_bench(robot_id: str, layout_revision: str) -> dict:
    instances = bench.placeable_instances()
    model, data, spec = build(robot_id, "upload_bench", bench=instances)
    _TEXTURE_FILES.update(texture_files(spec))
    names = bench.display_names(instances)
    return {
        "scene_id": "upload_bench", "robot_id": robot_id, "object_id": None, "object_body": None,
        "bench": [{**inst, "name": names[inst["iid"]],
                   "body": model.body(bench.body_name(inst["iid"])).id} for inst in instances],
        "label": f"{ROBOTS[robot_id].label} in {SCENES['upload_bench'].label}",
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
def load(scene: str, robot: str, object: str | None = None, bench_layout: bool = False) -> dict:
    """bench_layout=true (upload_bench only) loads every object in the saved
    bench layout; `object` loads one object with its legacy saved placement."""
    if scene not in SCENES:
        raise HTTPException(404, f"unknown scene '{scene}'")
    if robot not in ROBOTS:
        raise HTTPException(404, f"unknown robot '{robot}'")
    if bench_layout:
        if scene != "upload_bench" or object is not None:
            raise HTTPException(422, "bench_layout needs scene=upload_bench and no object")
        try:
            return _load_bench(robot, bench.revision())
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(422, str(exc)) from exc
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


def _read_upload(file: UploadFile, longest_dimension_mm: str, mass_g: str) -> tuple[bytes, float, float]:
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
    return content, longest, mass


def _upload_result(meta: dict) -> dict:
    return {"object_id": meta["id"], "qa": meta["qa"], "placeable": meta["placeable"],
            "cache_hit": meta["cache_hit"], "piece_count": meta["piece_count"]}


@app.post("/api/upload")
def upload(file: UploadFile = File(...), name: str = Form(...),
           longest_dimension_mm: str = Form(...), mass_g: str = Form(...)) -> dict:
    """Keep the request open; FastAPI runs this blocking CoACD path in a thread."""
    content, longest, mass = _read_upload(file, longest_dimension_mm, mass_g)
    try:
        meta = save_upload(content, name, longest, mass)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return _upload_result(meta)


# Background upload jobs: the browser starts one, then polls its stage so a
# multi-minute CoACD run shows live progress instead of one open request.
# In-memory only; jobs are dropped an hour after they finish.
_JOBS: dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()
_JOB_TTL_S = 3600


def _run_upload_job(job_id: str, content: bytes, name: str, longest: float, mass: float) -> None:
    def stage(name_: str) -> None:
        with _JOBS_LOCK:
            _JOBS[job_id].update(stage=name_, stage_started=time.time())
    try:
        meta = save_upload(content, name, longest, mass, progress=stage)
        update = {"result": _upload_result(meta)}
    except ValueError as exc:
        update = {"error": str(exc)}
    except Exception as exc:  # report, don't lose, unexpected pipeline errors
        update = {"error": f"upload failed: {exc}"}
    with _JOBS_LOCK:
        _JOBS[job_id].update(done=True, finished=time.time(), **update)


@app.post("/api/upload_jobs")
def start_upload_job(file: UploadFile = File(...), name: str = Form(...),
                     longest_dimension_mm: str = Form(...), mass_g: str = Form(...)) -> dict:
    content, longest, mass = _read_upload(file, longest_dimension_mm, mass_g)
    now = time.time()
    job_id = uuid.uuid4().hex
    with _JOBS_LOCK:
        for old in [k for k, j in _JOBS.items() if j["done"] and now - j["finished"] > _JOB_TTL_S]:
            del _JOBS[old]
        _JOBS[job_id] = {"stage": "queued", "started": now, "stage_started": now, "done": False}
    threading.Thread(target=_run_upload_job, args=(job_id, content, name, longest, mass),
                     daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/upload_jobs/{job_id}")
def upload_job_status(job_id: str) -> dict:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(404, "unknown upload job")
        now = time.time()
        out = {"stage": job["stage"], "done": job["done"],
               "elapsed_s": round(job.get("finished", now) - job["started"], 1),
               "stage_elapsed_s": round(job.get("finished", now) - job["stage_started"], 1)}
        for key in ("result", "error"):
            if key in job:
                out[key] = job[key]
    return out


@app.get("/api/objects")
def objects() -> list[dict]:
    return list_objects()


@app.delete("/api/objects/{object_id}")
def delete_object(object_id: str) -> dict:
    """Remove an uploaded object from the library and every copy of it on the table.
    Learned skills, grasp memory and sessions that mention the id are kept."""
    try:
        instances = uploads.delete_object(object_id)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {"deleted": object_id, "instances": instances}


@app.get("/api/objects/{object_id}/model.glb")
def object_model(object_id: str) -> FileResponse:
    """The original uploaded GLB, used by the Object dropdown's thumbnails.
    Object ids are content hashes, so the file never changes under an id."""
    try:
        path = object_dir(object_id) / "object.glb"
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if not path.is_file():
        raise HTTPException(404, f"no model for object '{object_id}'")
    return FileResponse(path, media_type="model/gltf-binary",
                        headers={"Cache-Control": "max-age=86400, immutable"})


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


# ------------------------------------------------------------ bench layout
class AddInstanceRequest(BaseModel):
    object_id: str


class BenchDropRequest(BaseModel):
    robot: str
    placement: Placement
    continue_from: str | None = None


@app.get("/api/bench")
def get_bench() -> dict:
    return {"instances": bench.read_bench(), "has_snapshot": bench.has_snapshot()}


@app.post("/api/bench/restore")
def restore_bench() -> dict:
    try:
        return {"instances": bench.restore_snapshot()}
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/bench/instances")
def add_bench_instance(req: AddInstanceRequest) -> dict:
    try:
        return bench.add_instance(req.object_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.delete("/api/bench/instances/{iid}")
def remove_bench_instance(iid: str) -> dict:
    try:
        bench.remove_instance(iid)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc)) from exc
    return {"instances": bench.read_bench()}


@app.post("/api/bench/instances/{iid}/reset")
def reset_bench_instance(iid: str) -> dict:
    try:
        return bench.reset_instance(iid)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/bench/instances/{iid}/drop")
def drop_bench_instance(iid: str, req: BenchDropRequest) -> dict:
    if req.robot not in ROBOTS:
        raise HTTPException(404, f"unknown robot '{req.robot}'")
    base, note = inference._continued_bench(req.continue_from, bench.revision())
    if base is not None:
        live = {inst["iid"] for inst in bench.placeable_instances()}
        base = [inst for inst in base if inst["iid"] in live]
    try:
        result = settle_bench(req.robot, iid, req.placement, instances=base)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc)) from exc
    if result["status"] == "settled":
        if base is not None:
            bench.save_chained_settle(base, iid, req.placement, result["poses"])
        else:
            bench.save_settle(iid, req.placement, result["poses"])
    if note:
        result["chain_note"] = note
    return result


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


class InferenceRequest(BaseModel):
    text: str
    robot: str
    scene: str
    mode: str = "infer"  # "learn" = Learn new skill panel; "offline" = saved skills, no LLM
    continue_from: str | None = None  # previous command in this chat: start where it left the table
    agent: str = "claude_code"  # infer/learn: "claude_code" (watcher session) or "api" (Connect via API)


@app.post("/api/inference/commands")
def create_inference_command(req: InferenceRequest) -> dict:
    """Queue a command for the coding agent (a Claude Code session watching
    with `python -m llm_policy_maker.inference wait`), or with agent "api"
    run it here through the connected LLM API."""
    conn = None
    if req.mode != "offline" and req.agent == "api":
        conn = llm_connect.current()
        if conn is None:
            raise HTTPException(409, "No API is connected. Open Connect via API in the sidebar first.")
    elif req.mode != "offline" and not inference.watcher_alive():
        # No queuing: with no Claude Code session watching, refuse (user decision 2026-12-11).
        raise HTTPException(409, "Claude Code not connected.")
    try:
        cmd = inference.create_command(req.text, req.robot, req.scene, req.mode, req.continue_from,
                                       agent=req.agent if req.mode != "offline" else "claude_code",
                                       llm={"provider": conn.provider, "model": conn.model} if conn else None)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if req.mode == "offline":
        # No agent involved: the server parses the text and runs a saved skill.
        from llm_policy_maker import offline
        threading.Thread(target=offline.run, args=(cmd["id"],), daemon=True).start()
    elif conn is not None:
        from llm_policy_maker import api_agent
        threading.Thread(target=api_agent.run, args=(cmd["id"],), daemon=True).start()
    return {"id": cmd["id"], "status": cmd["status"], "watcher": inference.watcher_alive()}


class LlmConnectRequest(BaseModel):
    provider: str
    api_key: str | None = None
    aws_access_key_id: str | None = None
    aws_secret_access_key: str | None = None
    aws_session_token: str | None = None
    aws_region: str | None = None
    aws_profile: str | None = None
    model: str | None = None
    effort: str = "high"
    max_cost_usd: float = llm_connect.DEFAULT_MAX_COST_USD


@app.get("/api/llm")
def llm_status() -> dict:
    """The connected API (never the key itself) plus the form's suggestions."""
    return {**llm_connect.status(), "options": llm_connect.suggestions()}


@app.post("/api/llm/connect")
def llm_connect_api(req: LlmConnectRequest) -> dict:
    """Check the credentials with a free call and keep them in this process's memory only."""
    try:
        return llm_connect.connect(**req.model_dump())
    except llm_connect.ConnectError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/llm/disconnect")
def llm_disconnect_api() -> dict:
    return llm_connect.disconnect()


@app.get("/api/inference/commands/{cid}")
def get_inference_command(cid: str) -> dict:
    try:
        cmd = inference.read_command(cid)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc)) from exc
    return {k: cmd[k] for k in ("id", "text", "status", "messages", "result", "objects")} | {
        "mode": cmd.get("mode", "infer"), "saved_skill": cmd.get("saved_skill"),
        "watcher": inference.watcher_alive()}


@app.get("/api/inference/commands/{cid}/frames")
def get_inference_frames(cid: str) -> dict:
    try:
        return inference.read_frames(cid)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/api/skills")
def learned_skill_list(robot: str | None = None) -> list[dict]:
    """Verified learned skills (learned_skills/index.json); `robot` keeps only that robot's."""
    from llm_policy_maker import learned_skills
    return [{"name": s["name"], "doc": s["doc"], "call": s["call"], "robot": s.get("robot"),
             "passed": s["verification"]["passed"], "trials": s["verification"]["trials"],
             "accepts": learned_skills.describe_accepts(s["accepts"]) if s.get("accepts") else None}
            for s in learned_skills.list_skills(robot)]


@app.get("/api/inference/watcher")
def inference_watcher() -> dict:
    return {"alive": inference.watcher_alive()}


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
