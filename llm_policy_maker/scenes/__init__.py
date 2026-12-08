"""Scene registry for the "LLM as policy maker" app.

A scene = static world content (floor, light, furniture, objects) plus one
mounting pose per robot. Robots, scenes and (later) skills stay independent:
any robot can be loaded into any scene through its Mount.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import mujoco
import numpy as np

from llm_policy_maker.scenes.chem_lab import add_chem_lab
from llm_policy_maker.scenes.upload_bench import add_upload_bench


@dataclass(frozen=True)
class Mount:
    """Where a robot's base goes in a scene. `pos` is the robot's own base
    point (G1: pelvis, Shadow Hands: midpoint between the two forearms, arms:
    base link). `pedestal_half_xy` adds a box from the floor up to pos.z."""
    pos: tuple[float, float, float]
    yaw_deg: float = 0.0
    pedestal_half_xy: tuple[float, float] | None = None

    @property
    def quat(self) -> list[float]:
        a = np.radians(self.yaw_deg) / 2
        return [float(np.cos(a)), 0.0, 0.0, float(np.sin(a))]


def base_spec() -> mujoco.MjSpec:
    """Floor + overhead light, shared by every scene."""
    spec = mujoco.MjSpec()
    # MjSpec defaults to degrees; every angle we add (joint ranges) is radians.
    spec.compiler.degree = False
    spec.option.timestep = 0.002
    # Menagerie's Panda and G1 both ship integrator=implicitfast; match it.
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.worldbody.add_light(name="overhead", pos=[0, 0, 3.0], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
                            rgba=[0.55, 0.57, 0.6, 1])
    return spec


def add_pedestal(spec: mujoco.MjSpec, mount: Mount) -> None:
    hx, hy = mount.pedestal_half_xy
    z = mount.pos[2]
    spec.worldbody.add_geom(name="robot_pedestal", type=mujoco.mjtGeom.mjGEOM_BOX,
                            pos=[mount.pos[0], mount.pos[1], z / 2], size=[hx, hy, z / 2],
                            rgba=[0.3, 0.32, 0.36, 1])


@dataclass(frozen=True)
class Scene:
    id: str
    label: str
    description: str
    populate: Callable[[mujoco.MjSpec], None] = field(repr=False)
    mounts: dict[str, Mount] = field(repr=False)


def _empty(spec: mujoco.MjSpec) -> None:
    pass


SCENES: dict[str, Scene] = {
    s.id: s
    for s in (
        Scene(
            "empty", "Empty floor", "Just the floor and the robot.", _empty,
            mounts={
                "shadow_hand_x2": Mount((0.0, 0.0, 0.35)),
                "unitree_g1": Mount((0.0, 0.0, 0.793)),
                "so101": Mount((0.0, 0.0, 0.0)),
                "franka_panda": Mount((0.0, 0.0, 0.0)),
            },
        ),
        Scene(
            "chem_lab", "Chem lab",
            "Lab bench from hand_policy (G1 layout): tube rack + test tube, open and capped "
            "reagent bottles, tip box, pipette in a stand. All objects movable.",
            add_chem_lab,
            # Bench objects sit near the table's -x edge (x in [-0.58, -0.22]); every
            # robot works from that side, facing +x.
            mounts={
                # hand_policy's G1 stance (g1_scene_builder.DUAL_ARM_PELVIS_POS).
                "unitree_g1": Mount((-0.65, 0.0, 0.65)),
                # Forearms 0.20 m above the table; fingertips reach ~x=-0.43.
                "shadow_hand_x2": Mount((-0.80, 0.0, 0.95)),
                # On the tabletop, clear of the rack/bottle/tip box; ~0.32 m reach covers them.
                "so101": Mount((-0.50, -0.05, 0.75)),
                # On a pedestal behind the table edge, base level with the tabletop.
                "franka_panda": Mount((-0.85, 0.0, 0.75), pedestal_half_xy=(0.12, 0.12)),
            },
        ),
        Scene(
            "upload_bench", "Upload bench", "Clean table for viewing an uploaded GLB.",
            add_upload_bench,
            mounts={
                "unitree_g1": Mount((-0.65, 0.0, 0.65)),
                "shadow_hand_x2": Mount((-0.80, 0.0, 0.95)),
                "so101": Mount((-0.50, -0.05, 0.75)),
                "franka_panda": Mount((-0.85, 0.0, 0.75), pedestal_half_xy=(0.12, 0.12)),
            },
        ),
    )
}
