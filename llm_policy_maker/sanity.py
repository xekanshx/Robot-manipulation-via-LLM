"""Plausibility checks on a placed object for the selected robot.

These are warnings shown after a Drop, never refusals: the user may want an
impossible object on purpose. Checks (2026-12-10):
- density from the mass and the collision-proxy volume (sum of the convex
  pieces, which are closed hulls), outside 10..25000 kg/m3 (foam..beyond gold);
- mass above the robot's payload;
- resting spot outside the robot's measured top-down reach.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from llm_policy_maker import profiles
from llm_policy_maker.scenes import SCENES

MIN_DENSITY_KG_M3 = 10.0
MAX_DENSITY_KG_M3 = 25000.0


def _mesh_volume(model: mujoco.MjModel, mesh_id: int) -> float:
    verts = model.mesh_vert[model.mesh_vertadr[mesh_id]:model.mesh_vertadr[mesh_id] + model.mesh_vertnum[mesh_id]]
    faces = model.mesh_face[model.mesh_faceadr[mesh_id]:model.mesh_faceadr[mesh_id] + model.mesh_facenum[mesh_id]]
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum())) / 6


def proxy_volume_m3(model: mujoco.MjModel, body_id: int) -> float:
    """Volume of a body's collision meshes (the CoACD pieces)."""
    return sum(_mesh_volume(model, model.geom_dataid[g]) for g in range(model.ngeom)
               if model.geom_bodyid[g] == body_id and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
               and (model.geom_contype[g] or model.geom_conaffinity[g]))


def instance_warnings(model: mujoco.MjModel, data: mujoco.MjData, robot_id: str, body: str,
                      scene_id: str = "upload_bench") -> list[str]:
    body_id = model.body(body).id
    mass = float(model.body_mass[body_id])
    out = []
    volume = proxy_volume_m3(model, body_id)
    if volume > 0:
        density = mass / volume
        if density > MAX_DENSITY_KG_M3:
            out.append(f"{mass*1000:.0f} g in {volume*1e6:.0f} cm3 is {density:,.0f} kg/m3, denser than any "
                       f"solid: check the mass")
        elif density < MIN_DENSITY_KG_M3:
            out.append(f"{mass*1000:.0f} g in {volume*1e6:.0f} cm3 is {density:.1f} kg/m3, lighter than foam: "
                       f"check the mass and size")
    profile = profiles.get(robot_id)
    if profile.payload_kg is not None and mass > profile.payload_kg:
        out.append(f"{mass:.2f} kg is over the robot's {profile.payload_kg:g} kg payload")
    if profile.topdown_reach_xy_m is not None:
        mount = SCENES[scene_id].mounts[robot_id]
        x, y = data.xpos[body_id][:2]
        distance = math.hypot(x - mount.pos[0], y - mount.pos[1])
        if distance > profile.topdown_reach_xy_m:
            out.append(f"{distance:.2f} m from the robot's base, beyond its {profile.topdown_reach_xy_m:.2f} m "
                       f"top-down reach: move it closer to the robot")
    return out
