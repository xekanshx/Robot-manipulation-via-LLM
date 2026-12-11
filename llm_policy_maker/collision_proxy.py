"""Generate MuJoCo convex collision proxies and report layered QA.

Geometry alone cannot establish physical units or identify a meaningful opening.
Callers must supply scale and, for semantic openings, named interaction probes.
The generic cavity sample is only a best-effort geometric warning.
"""
from __future__ import annotations

import argparse
import io
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Callable, Literal

import mujoco
import numpy as np

from llm_policy_maker.scenes import base_spec
from llm_policy_maker.scenes.chem_lab import FRICTION, PROXY_GROUP, PROXY_RGBA


Status = Literal["pass", "fail", "unknown"]


@dataclass
class Result:
    success: bool
    detail: str
    metrics: dict = field(default_factory=dict)
    status: Status = "unknown"

    @classmethod
    def make(cls, status: Status, detail: str, **metrics) -> Result:
        return cls(status == "pass", detail, metrics, status)


@dataclass(frozen=True)
class Probe:
    name: str
    point: tuple[float, float, float]
    radius_m: float
    should_clear: bool


@dataclass
class LoadedMesh:
    mesh: object
    is_volume: bool
    volume_m3: float | None
    assumed_scale: float
    units_detected_from_file: bool
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class DecompositionParams:
    threshold: float = 0.05
    max_convex_hull: int = -1
    resolution: int = 2000
    mcts_nodes: int = 20
    mcts_iterations: int = 40
    mcts_max_depth: int = 3
    preprocess_resolution: int = 30
    seed: int = 0
    timeout_s: float = 300.0


@dataclass
class DecompositionResult:
    ok: bool
    pieces: list = field(default_factory=list)
    piece_count: int = 0
    total_hull_volume_m3: float | None = None
    params_used: DecompositionParams = field(default_factory=DecompositionParams)
    error: str | None = None


@dataclass
class PipelineReport:
    status: Status
    load: Result
    decomposition: Result
    geometry: Result
    cavity: Result
    physics: Result
    interaction: Result
    piece_count: int
    assumed_scale: float
    units_detected_from_file: bool
    mass_kg: float | None
    output_dir: str


def load_and_validate(path: str | Path | bytes, assumed_scale: float = 1.0,
                      max_faces: int = 500_000) -> LoadedMesh:
    """Load a transformed scene as a single mesh, in caller-declared meters."""
    if not math.isfinite(assumed_scale) or assumed_scale <= 0:
        raise ValueError("assumed_scale must be a finite positive meters-per-unit value")
    if max_faces < 1:
        raise ValueError("max_faces must be positive")
    from_bytes = isinstance(path, bytes)
    if not from_bytes:
        path = Path(path)
        if not path.is_file():
            raise ValueError(f"mesh file does not exist: {path}")
    try:
        import trimesh

        scene = (trimesh.load_scene(file_obj=io.BytesIO(path), file_type="glb")
                 if from_bytes else trimesh.load_scene(path))
        mesh = scene.to_mesh()
        if mesh is None or mesh.is_empty or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            raise ValueError("mesh is empty or has no usable faces")
        if len(mesh.faces) > max_faces:
            raise ValueError(f"mesh has {len(mesh.faces)} faces, above limit {max_faces}")
        # Process in place so OBJ/GLB visual materials survive the cleanup.
        mesh.process()
        if mesh.is_empty or len(mesh.faces) == 0:
            raise ValueError("mesh became empty after processing")
        if from_bytes or path.suffix.lower() == ".glb":
            # glTF uses Y-up; MuJoCo uses Z-up. Rotate before measuring bounds
            # or applying the caller's meters-per-unit scale.
            mesh.apply_transform(np.array([[1, 0, 0, 0], [0, 0, -1, 0],
                                           [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float))
        mesh.apply_scale(assumed_scale)
        bounds = np.asarray(mesh.bounds)
        if not np.isfinite(bounds).all() or np.any(bounds[1] - bounds[0] <= 1e-12):
            raise ValueError("mesh has non-finite or degenerate bounds")
        is_volume = bool(mesh.is_volume)
        volume = float(mesh.volume) if is_volume else None
        warnings = [] if is_volume else ["visual mesh is not a closed positive volume; volume ratio and density mass unavailable"]
        # OBJ and most mesh formats have no trustworthy physical unit declaration.
        # Trimesh's filename/size heuristics are deliberately not used.
        declared = bool(scene.metadata.get("units_declared", False))
        return LoadedMesh(mesh, is_volume, volume, assumed_scale, declared, warnings)
    except Exception as exc:
        source = "GLB bytes" if from_bytes else str(path)
        raise ValueError(f"could not load/validate mesh {source}: {exc}") from exc


def _coacd_worker(vertices: np.ndarray, faces: np.ndarray, kwargs: dict):
    import coacd
    return coacd.run_coacd(coacd.Mesh(vertices, faces), **kwargs)


def prepare_for_decomposition(mesh, max_faces: int = 20_000):
    """Return (mesh, CoACD preprocess_mode) for decomposition.

    CoACD voxel-remeshes any input it finds non-manifold (overlapping shells
    count), which can turn ~1k faces into ~90k and make decomposition minutes
    long. Closed input is instead decimated above max_faces and its shells are
    boolean-unioned with manifold3d, so CoACD can skip its remesh ("off").
    Input manifold3d rejects (open or broken meshes) keeps CoACD's own repair
    ("auto")."""
    import fast_simplification
    import manifold3d
    import trimesh

    if max_faces < 1:
        raise ValueError("max_faces must be positive")

    def repair(candidate):
        # Any manifold3d failure means "not safely repairable": keep CoACD's remesh.
        try:
            return _union_shells(candidate)
        except Exception:
            return None

    def _union_shells(candidate):
        manifold = manifold3d.Manifold(manifold3d.Mesh(
            np.asarray(candidate.vertices, dtype=np.float32),
            np.asarray(candidate.faces, dtype=np.uint32)))
        if manifold.status() != manifold3d.Error.NoError:
            return None
        shells = manifold.decompose()
        if not shells:
            return None
        united = manifold3d.Manifold.batch_boolean(shells, manifold3d.OpType.Add)
        output = united.to_mesh()
        result = trimesh.Trimesh(vertices=output.vert_properties[:, :3],
                                 faces=output.tri_verts, process=False)
        original_volume = abs(float(candidate.volume))
        if (result.is_empty or not result.is_watertight or original_volume <= 0
                or abs(float(result.volume) - original_volume) / original_volume > 0.5):
            return None
        return result

    if len(mesh.faces) > max_faces:
        # Collision hulls don't need visual detail; CoACD time grows with faces.
        try:
            vertices, faces = fast_simplification.simplify(
                np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.faces),
                target_reduction=1 - max_faces / len(mesh.faces))
            reduced = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        except Exception:
            reduced = None
        result = repair(reduced) if reduced is not None else None
        if result is not None:
            return result, "off"
    result = repair(mesh)
    return (result, "off") if result is not None else (mesh, "auto")


def decompose(mesh, params: DecompositionParams | None = None) -> DecompositionResult:
    params = params or DecompositionParams()
    try:
        import trimesh

        if params.timeout_s <= 0 or params.max_convex_hull == 0 or params.threshold <= 0:
            raise ValueError("invalid decomposition parameters")
        kwargs = asdict(params)
        timeout = kwargs.pop("timeout_s")
        prepared, mode = prepare_for_decomposition(mesh)
        kwargs["preprocess_mode"] = mode
        if mode == "off":
            kwargs.pop("preprocess_resolution")
        executor = ProcessPoolExecutor(max_workers=1)
        try:
            future = executor.submit(_coacd_worker, np.asarray(prepared.vertices), np.asarray(prepared.faces), kwargs)
            try:
                raw = future.result(timeout=timeout)
            except FutureTimeout:
                # shutdown(wait=False) alone leaves a CPU-bound CoACD worker alive.
                for process in (executor._processes or {}).values():
                    process.terminate()
                raise TimeoutError(f"CoACD exceeded {timeout:g} s")
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
        pieces = []
        for i, (vertices, indices) in enumerate(raw):
            piece = trimesh.Trimesh(vertices=vertices, faces=indices, process=False)
            if piece.is_empty or not piece.is_volume or piece.volume <= 0:
                raise ValueError(f"CoACD piece {i} is empty or not a positive closed volume")
            pieces.append(piece)
        if not pieces:
            raise ValueError("CoACD returned no pieces")
        return DecompositionResult(True, pieces, len(pieces),
                                   float(sum(p.volume for p in pieces)), params)
    except Exception as exc:
        return DecompositionResult(False, [], 0, None, params, str(exc))


def _safe_name(name: str, digest: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40] or "object"
    return f"{slug}_{digest[:12]}"


def load_cached_decomposition(path: str | Path, assumed_scale: float,
                              cache_dir: str | Path,
                              params: DecompositionParams | None = None) -> DecompositionResult | None:
    """Load the CoACD pieces cached by run_pipeline for these inputs."""
    import trimesh

    params = params or DecompositionParams()
    cache_params = asdict(params)
    cache_params.pop("timeout_s")
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    key = hashlib.sha256((digest + json.dumps(cache_params, sort_keys=True)
                          + str(assumed_scale)).encode()).hexdigest()
    cached = Path(cache_dir) / key
    manifest_path = cached / "manifest.json"
    if not manifest_path.is_file():
        # Objects decomposed under older default params (e.g. before the
        # 2026-12-11 mcts_iterations change) are keyed differently; reuse the
        # newest entry made from the same file at the same scale.
        matches = []
        for candidate in Path(cache_dir).glob("*/manifest.json"):
            try:
                info = json.loads(candidate.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if (info.get("source_sha256") == digest
                    and info.get("assumed_scale") == assumed_scale):
                matches.append(candidate)
        if not matches:
            return None
        manifest_path = max(matches, key=lambda p: p.stat().st_mtime)
        cached = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    pieces = [trimesh.load_mesh(cached / f"piece_{i}.obj", process=False)
              for i in range(manifest["piece_count"])]
    return DecompositionResult(True, pieces, len(pieces),
                               float(sum(p.volume for p in pieces)), params)


def _resolved_mass(loaded: LoadedMesh, mass_kg: float | None,
                   density_kg_m3: float) -> float:
    if mass_kg is None:
        if not loaded.is_volume or loaded.volume_m3 is None:
            raise ValueError("mass_kg is required when visual mesh volume is unknown")
        mass_kg = density_kg_m3 * loaded.volume_m3
    if not math.isfinite(mass_kg) or mass_kg <= 0:
        raise ValueError("mass_kg must be finite and positive")
    return float(mass_kg)


def _unit_rgba(color) -> list[float]:
    raw = np.asarray(color)
    values = raw.astype(float).reshape(-1)
    # trimesh keeps colors as uint8 0-255; float inputs are already 0-1.
    if np.issubdtype(raw.dtype, np.integer) or values.max() > 1:
        values = values / 255.0
    if len(values) == 3:
        values = np.append(values, 1.0)
    return values.tolist()


def _visual_appearance(mesh, out: Path, name: str, spec: mujoco.MjSpec) -> tuple[object, dict]:
    """Turn trimesh visuals into MuJoCo's explicit texture/material binding."""
    import trimesh

    visual = mesh.visual
    if isinstance(visual, trimesh.visual.ColorVisuals) and visual.kind is not None:
        colors = (visual.vertex_colors if visual.kind == "vertex"
                  else visual.face_colors)
        if np.all(colors == colors[0]):
            return mesh, {"rgba": _unit_rgba(colors[0])}
        if visual.kind == "face":
            # Split shared vertices so adjacent faces retain separate colors.
            triangles = mesh.vertices[mesh.faces].reshape(-1, 3)
            faces = np.arange(len(triangles)).reshape(-1, 3)
            mesh = trimesh.Trimesh(vertices=triangles, faces=faces, process=False)
            mesh.visual.vertex_colors = np.repeat(colors, 3, axis=0)
            visual = mesh.visual
        mesh.visual = visual.to_texture()
        visual = mesh.visual

    if not isinstance(visual, trimesh.visual.TextureVisuals):
        return mesh, {}
    material = visual.material
    image = getattr(material, "baseColorTexture", None)
    if image is None:
        image = getattr(material, "image", None)
    factor = getattr(material, "baseColorFactor", None)
    if factor is None:
        factor = getattr(material, "diffuse", None)
    rgba = _unit_rgba(factor) if factor is not None else [1.0] * 4
    if image is None:
        return mesh, ({"rgba": rgba} if factor is not None and rgba != [1.0] * 4 else {})

    image = image.convert("RGBA" if image.mode in ("RGBA", "LA", "P") else "RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    png = buffer.getvalue()
    texname = f"{name}_tex_{hashlib.sha256(png).hexdigest()[:10]}"
    path = out / f"{texname}.png"
    path.write_bytes(png)
    spec.add_texture(name=texname, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(path))
    matname = f"{texname}_mat"
    spec.add_material(name=matname, textures=["", texname], rgba=rgba)
    return mesh, {"material": matname}


def add_generated_body(spec: mujoco.MjSpec, name: str, loaded: LoadedMesh,
                       decomp: DecompositionResult, mass_kg: float | None,
                       out_dir: str | Path, density_kg_m3: float = 1000.0) -> mujoco.MjsBody:
    if not decomp.ok or not decomp.pieces:
        raise ValueError("cannot build body without successful decomposition")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", name):
        raise ValueError("body name must be an ASCII identifier of at most 64 characters")
    mass = _resolved_mass(loaded, mass_kg, density_kg_m3)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    visual = out / f"{name}.obj"
    # trimesh.copy() converts face colors through SciPy, which is optional.
    import trimesh
    source_visual = loaded.mesh.visual
    visual_mesh = (loaded.mesh if isinstance(source_visual, trimesh.visual.ColorVisuals)
                   and source_visual.kind == "face" else loaded.mesh.copy())
    visual_mesh, appearance = _visual_appearance(visual_mesh, out, name, spec)
    visual_mesh.export(visual)
    spec.add_mesh(name=f"{name}_visual", file=str(visual))
    body = spec.worldbody.add_body(name=name)
    body.add_freejoint(name=f"{name}_free")
    body.add_geom(name=f"{name}_visual_geom", type=mujoco.mjtGeom.mjGEOM_MESH,
                  meshname=f"{name}_visual", group=0, contype=0, conaffinity=0, mass=mass,
                  **appearance)
    for i, piece in enumerate(decomp.pieces):
        meshname = f"{name}_proxy_{i}"
        piece.export(out / f"{meshname}.obj")
        spec.add_mesh(name=meshname, file=str(out / f"{meshname}.obj"))
        body.add_geom(name=meshname, type=mujoco.mjtGeom.mjGEOM_MESH,
                      meshname=meshname, group=PROXY_GROUP, mass=0.0,
                      friction=FRICTION, rgba=PROXY_RGBA)
    return body


def geometry_qa(loaded: LoadedMesh, decomp: DecompositionResult,
                min_volume_ratio: float = 0.8, max_volume_ratio: float = 2.0,
                max_surface_error_fraction: float = 0.02,
                samples: int = 2000) -> Result:
    if not decomp.ok:
        return Result.make("fail", decomp.error or "decomposition failed")
    try:
        import trimesh

        points, _ = trimesh.sample.sample_surface(loaded.mesh, samples, seed=0)
        # Naive nearest avoids an undeclared rtree dependency. All hull
        # triangles go into one unprocessed soup so each point chunk is a
        # single vectorized pass (same minimum as looping piece by piece, a
        # few times faster); chunks cap peak memory for complex objects.
        triangles = np.concatenate([np.asarray(piece.triangles) for piece in decomp.pieces])
        soup = trimesh.Trimesh(triangles.reshape(-1, 3), np.arange(len(triangles) * 3).reshape(-1, 3),
                               process=False)
        nearest = np.empty(len(points))
        for start in range(0, len(points), 64):
            _, distance, _ = trimesh.proximity.closest_point_naive(soup, points[start:start + 64])
            nearest[start:start + 64] = distance
        p95 = float(np.percentile(nearest, 95))
        diag = float(np.linalg.norm(loaded.mesh.extents))
        ratio = (decomp.total_hull_volume_m3 / loaded.volume_m3
                 if loaded.volume_m3 and decomp.total_hull_volume_m3 is not None else None)
        metrics = {"surface_error_p95_m": p95, "surface_error_limit_m": diag * max_surface_error_fraction,
                   "volume_ratio": ratio}
        if p95 > metrics["surface_error_limit_m"]:
            return Result.make("fail", "surface approximation exceeds size-scaled tolerance", **metrics)
        if ratio is None:
            return Result.make("unknown", "visual mesh volume is unverifiable; surface approximation measured", **metrics)
        if not min_volume_ratio <= ratio <= max_volume_ratio:
            return Result.make("fail", "proxy volume ratio outside allowed band", **metrics)
        return Result.make("pass", "surface and volume checks passed", **metrics)
    except Exception as exc:
        return Result.make("unknown", f"geometry QA could not complete: {exc}")


def _contains(mesh, points: np.ndarray) -> np.ndarray:
    try:
        return np.asarray(mesh.contains(points), dtype=bool)
    except (ImportError, ModuleNotFoundError):
        # trimesh.contains normally uses optional rtree. A bounded, deterministic
        # ray fallback keeps simple meshes testable without another dependency.
        if len(mesh.faces) > 5000:
            raise ValueError("rtree is needed for occupancy checks on meshes over 5000 faces")
        triangles = np.asarray(mesh.triangles)
        origin = np.asarray(points, dtype=float)
        direction = np.array([1.0, 0.0000137, 0.0000311])
        counts = np.zeros(len(origin), dtype=int)
        for tri in triangles:
            edge1, edge2 = tri[1] - tri[0], tri[2] - tri[0]
            h = np.cross(direction, edge2)
            determinant = np.dot(edge1, h)
            if abs(determinant) < 1e-12:
                continue
            s = origin - tri[0]
            u = (s @ h) / determinant
            q = np.cross(s, edge1)
            v = (q @ direction) / determinant
            t = (q @ edge2) / determinant
            counts += ((u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-10))
        return counts % 2 == 1


def cavity_qa(loaded: LoadedMesh, decomp: DecompositionResult,
              probes: list[Probe] | None = None, grid_n: int = 15,
              missing_fraction_limit: float = 0.01) -> Result:
    if not decomp.ok:
        return Result.make("fail", decomp.error or "decomposition failed")
    try:
        if probes:
            points = np.array([p.point for p in probes], dtype=float)
            radii = np.array([p.radius_m for p in probes], dtype=float)
            if not np.isfinite(points).all() or not np.isfinite(radii).all() or np.any(radii <= 0):
                raise ValueError("probe points must be finite and radii must be positive")
            inside = np.zeros(len(probes), dtype=bool)
            for piece in decomp.pieces:
                inside |= _contains(piece, points)
                # The probe is a sphere: a center outside a thin wall can still
                # touch it. Match the radius-aware MuJoCo interaction check.
                if not inside.all():
                    import trimesh

                    _, distances, _ = trimesh.proximity.closest_point_naive(piece, points)
                    inside |= distances <= radii
            failed = [p.name for p, occupied in zip(probes, inside)
                      if occupied == p.should_clear]
            metrics = {p.name: {"proxy_occupied": bool(v), "should_clear": p.should_clear}
                       for p, v in zip(probes, inside)}
            return Result.make("fail" if failed else "pass",
                               f"probe occupancy mismatch: {', '.join(failed)}" if failed else "named occupancy probes passed",
                               **metrics)
        if not loaded.is_volume:
            return Result.make("unknown", "visual mesh is not watertight; generic inside/outside sampling is unreliable")
        axes = [np.linspace(a, b, grid_n + 2)[1:-1] for a, b in loaded.mesh.bounds.T]
        points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        visual = _contains(loaded.mesh, points)
        proxy = np.zeros(len(points), dtype=bool)
        for piece in decomp.pieces:
            proxy |= _contains(piece, points)
        # A sealed cavity is outside visual solid but inside a proxy.
        free = ~visual
        if not np.any(free):
            return Result.make("unknown", "generic grid has no sampled free space",
                               sealed_free_fraction=None, sampled_free_points=0)
        fraction = float(np.count_nonzero(free & proxy) / max(1, np.count_nonzero(free)))
        metrics = {"sealed_free_fraction": fraction, "sampled_free_points": int(np.count_nonzero(free))}
        if fraction > missing_fraction_limit:
            return Result.make("fail", "proxy occupies free space in visual mesh; cavity may be sealed", **metrics)
        return Result.make("pass", "generic free-space sample found no substantial sealed region", **metrics)
    except Exception as exc:
        return Result.make("unknown", f"cavity occupancy could not be verified: {exc}")


def _scene(loaded, decomp, mass_kg, out_dir, name="qa_object"):
    spec = base_spec()
    spec.option.impratio = 10
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    body = add_generated_body(spec, name, loaded, decomp, mass_kg, out_dir)
    body.pos = [0, 0, float(-loaded.mesh.bounds[0, 2] + 0.03)]
    model = spec.compile()
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    joints = np.where(model.jnt_bodyid == bid)[0]
    if len(joints) != 1 or model.jnt_type[joints[0]] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("generated body does not have exactly one freejoint")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data, bid


def _angle_deg(a, b):
    dot = min(1.0, abs(float(np.dot(a, b))))
    return float(np.degrees(2 * np.arccos(dot)))


def physics_qa(loaded: LoadedMesh, decomp: DecompositionResult,
               mass_kg: float | None, settle_s: float = 1.0,
               out_dir: str | Path = "collision_proxy_out",
               max_drift_m: float = 0.003, max_tilt_deg: float = 5.0,
               max_penetration_m: float = 0.005) -> Result:
    if not decomp.ok:
        return Result.make("fail", decomp.error or "decomposition failed")
    try:
        model, data, bid = _scene(loaded, decomp, mass_kg, out_dir)
        pre = (data.xpos[bid].copy(), data.xquat[bid].copy())
        fall_steps = max(1, int(2.0 / model.opt.timestep))
        for _ in range(fall_steps):
            mujoco.mj_step(model, data)
            if not np.isfinite(data.qvel).all() or not np.isfinite(data.qacc).all():
                return Result.make("fail", "non-finite state during fall")
        landed = (data.xpos[bid].copy(), data.xquat[bid].copy())
        penetration = 0.0
        for _ in range(max(1, int(settle_s / model.opt.timestep))):
            mujoco.mj_step(model, data)
            if not np.isfinite(data.qvel).all() or not np.isfinite(data.qacc).all():
                return Result.make("fail", "non-finite state during settle")
            if data.ncon:
                penetration = max(penetration, max(0.0, -min(float(c.dist) for c in data.contact)))
        drift = float(np.linalg.norm(data.xpos[bid] - landed[0]))
        tilt = _angle_deg(data.xquat[bid], landed[1])
        linear_speed = float(np.linalg.norm(data.qvel[:3]))
        angular_speed = float(np.linalg.norm(data.qvel[3:6]))
        metrics = {"pre_drop_z_m": float(pre[0][2]), "landed_z_m": float(landed[0][2]),
                   "post_settle_drift_m": drift, "post_settle_tilt_deg": tilt,
                   "max_contact_penetration_m": penetration,
                   "final_linear_speed_m_s": linear_speed, "final_angular_speed_rad_s": angular_speed}
        failed = (drift > max_drift_m or tilt > max_tilt_deg or penetration > max_penetration_m
                  or linear_speed > 0.01 or angular_speed > 0.2)
        return Result.make("fail" if failed else "pass",
                           "settle thresholds exceeded" if failed else "body compiled and settled", **metrics)
    except Exception as exc:
        return Result.make("fail", f"physics QA could not compile or run: {exc}")


def interaction_qa(loaded: LoadedMesh, decomp: DecompositionResult,
                   probes: list[Probe], mass_kg: float | None = None,
                   out_dir: str | Path = "collision_proxy_out") -> Result:
    if not probes:
        return Result.make("unknown", "no probes supplied; interaction QA requires object-specific probe points")
    if not decomp.ok:
        return Result.make("fail", decomp.error or "decomposition failed")
    try:
        results = {}
        for i, probe in enumerate(probes):
            if probe.radius_m <= 0 or not np.isfinite(probe.point).all():
                raise ValueError(f"invalid probe {probe.name}")
            spec = base_spec()
            body = add_generated_body(spec, f"interaction_{i}", loaded, decomp, mass_kg, out_dir)
            body.pos = [0, 0, float(-loaded.mesh.bounds[0, 2] + 0.03)]
            sphere = spec.worldbody.add_body(name=f"probe_{i}")
            sphere.add_freejoint()
            sphere.add_geom(name=f"probe_geom_{i}", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                            size=[probe.radius_m, 0, 0], mass=0.001)
            sphere.pos = [100, 0, 10]
            model = spec.compile()
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            for _ in range(int(2.0 / model.opt.timestep)):
                mujoco.mj_step(model, data)
            oid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"interaction_{i}")
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"probe_{i}")
            pos = data.xpos[oid] + data.xmat[oid].reshape(3, 3) @ np.asarray(probe.point)
            qadr = model.jnt_qposadr[model.body_jntadr[sid]]
            data.qpos[qadr:qadr + 3] = pos
            data.qpos[qadr + 3:qadr + 7] = [1, 0, 0, 0]
            data.qvel[model.jnt_dofadr[model.body_jntadr[sid]]:
                      model.jnt_dofadr[model.body_jntadr[sid]] + 6] = 0
            mujoco.mj_forward(model, data)
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"probe_geom_{i}")
            distances = []
            for _ in range(6):
                distances.extend(float(c.dist) for c in data.contact
                                 if gid in (c.geom1, c.geom2)
                                 and model.geom_group[c.geom2 if c.geom1 == gid else c.geom1] == PROXY_GROUP)
                mujoco.mj_step(model, data)
            touching = bool(distances)
            results[probe.name] = {"contact": touching, "should_clear": probe.should_clear,
                                   "min_distance_m": min(distances, default=None)}
        failed = [name for name, value in results.items() if value["contact"] == value["should_clear"]]
        return Result.make("fail" if failed else "pass",
                           f"interaction probe mismatch: {', '.join(failed)}" if failed else "interaction probes passed",
                           probes=results)
    except Exception as exc:
        return Result.make("fail", f"interaction QA could not run: {exc}")


def _failure_report(detail: str, out_dir: Path, scale: float, mass: float | None) -> PipelineReport:
    fail = Result.make("fail", detail)
    skip = Result.make("unknown", "not run because an earlier stage failed")
    return PipelineReport("fail", fail, skip, skip, skip, skip, skip, 0, scale, False, mass, str(out_dir))


def run_pipeline(path: str | Path, mass_kg: float | None, out_dir: str | Path,
                 probes: list[Probe] | None = None, params: DecompositionParams | None = None,
                 assumed_scale: float = 1.0, density_kg_m3: float = 1000.0,
                 cache_dir: str | Path | None = None, name: str = "object",
                 progress: Callable[[str], None] | None = None) -> PipelineReport:
    """progress, if given, is called with a short stage name as each stage starts."""
    out = Path(out_dir)
    stage = progress or (lambda _name: None)
    try:
        path = Path(path)
        params = params or DecompositionParams()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        safe = _safe_name(name, digest)
        stage("load")
        loaded = load_and_validate(path, assumed_scale)
        mass = _resolved_mass(loaded, mass_kg, density_kg_m3)
        load = Result.make("pass", "mesh loaded; scale is caller-assumed unless declared in source",
                           face_count=len(loaded.mesh.faces), warnings=loaded.warnings,
                           assumed_scale=assumed_scale, units_detected_from_file=loaded.units_detected_from_file)
        cache_params = asdict(params)
        # The deadline only limits execution; it does not affect the hulls.
        cache_params.pop("timeout_s")
        key = hashlib.sha256((digest + json.dumps(cache_params, sort_keys=True) + str(assumed_scale)).encode()).hexdigest()
        cached = Path(cache_dir) / key if cache_dir else None
        decomp = None
        if cached and (cached / "manifest.json").is_file():
            import trimesh
            manifest = json.loads((cached / "manifest.json").read_text())
            pieces = [trimesh.load_mesh(cached / f"piece_{i}.obj", process=False)
                      for i in range(manifest["piece_count"])]
            decomp = DecompositionResult(True, pieces, len(pieces), float(sum(p.volume for p in pieces)), params)
        if decomp is None:
            stage("decomposition")
            decomp = decompose(loaded.mesh, params)
            if decomp.ok and cached:
                cached.mkdir(parents=True, exist_ok=True)
                for i, piece in enumerate(decomp.pieces):
                    piece.export(cached / f"piece_{i}.obj")
                (cached / "manifest.json").write_text(json.dumps({"piece_count": decomp.piece_count,
                    "params": asdict(params), "source_sha256": digest, "assumed_scale": assumed_scale}))
        if not decomp.ok:
            fail = Result.make("fail", decomp.error or "decomposition failed")
            skip = Result.make("unknown", "not run because decomposition failed")
            return PipelineReport("fail", load, fail, skip, skip, skip, skip, 0,
                                  assumed_scale, loaded.units_detected_from_file, mass, str(out))
        decomposition = Result.make("pass", "convex pieces generated", piece_count=decomp.piece_count)
        stage("geometry")
        geometry = geometry_qa(loaded, decomp)
        stage("cavity")
        cavity = cavity_qa(loaded, decomp, probes)
        stage("physics")
        physics = physics_qa(loaded, decomp, mass, out_dir=out / safe)
        stage("interaction")
        interaction = interaction_qa(loaded, decomp, probes or [], mass, out / safe)
        statuses = [geometry.status, cavity.status, physics.status, interaction.status]
        status: Status = "fail" if "fail" in statuses else "unknown" if "unknown" in statuses else "pass"
        return PipelineReport(status, load, decomposition, geometry, cavity, physics, interaction,
                              decomp.piece_count, assumed_scale, loaded.units_detected_from_file, mass, str(out / safe))
    except Exception as exc:
        return _failure_report(f"pipeline failed: {exc}", out, assumed_scale, mass_kg)


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("collision_proxy_out"))
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--name", default="object")
    parser.add_argument("--mass-kg", type=float)
    parser.add_argument("--density-kg-m3", type=float, default=1000.0)
    parser.add_argument("--assumed-scale", type=float, default=1.0)
    parser.add_argument("--max-convex-hull", type=int, default=-1)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--timeout-s", type=float, default=300.0)
    parser.add_argument("--mcts-iterations", type=int, default=40)
    parser.add_argument("--probe", nargs=6, action="append", metavar=("NAME", "X", "Y", "Z", "RADIUS", "clear|blocked"))
    args = parser.parse_args()
    try:
        probes = [Probe(row[0], tuple(map(float, row[1:4])), float(row[4]), row[5] == "clear")
                  for row in (args.probe or [])]
        if any(row[5] not in ("clear", "blocked") for row in (args.probe or [])):
            parser.error("probe expectation must be clear or blocked")
    except ValueError as exc:
        parser.error(str(exc))
    params = DecompositionParams(threshold=args.threshold, max_convex_hull=args.max_convex_hull,
                                 timeout_s=args.timeout_s, mcts_iterations=args.mcts_iterations)
    report = run_pipeline(args.path, args.mass_kg, args.out_dir, probes, params,
                          args.assumed_scale, args.density_kg_m3, args.cache_dir, args.name)
    for category in ("load", "decomposition", "geometry", "cavity", "physics", "interaction"):
        result = getattr(report, category)
        print(f"{category}: {result.status.upper()} - {result.detail}")
        if result.metrics:
            print("  " + json.dumps(result.metrics, default=str, sort_keys=True))
    print(f"overall: {report.status.upper()} | pieces: {report.piece_count} | assumed_scale: {report.assumed_scale}")
    print("Exit codes: 0=pass, 1=fail, 2=unknown")
    return {"pass": 0, "fail": 1, "unknown": 2}[report.status]


if __name__ == "__main__":
    raise SystemExit(_main())
