"""Robot registry for the "LLM as policy maker" app.

Each robot knows how to attach itself into any scene's MjSpec at a Mount
(see llm_policy_maker/scenes), under its own name prefix, and how to pose
itself after compiling (its MJCF's `home` keyframe, or a robot-specific pose).
`build(robot_id, scene_id)` composes scene + robot into a compiled model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np

import sim.g1_scene_builder as g1sb
from llm_policy_maker.scenes import SCENES, Mount, add_pedestal, base_spec
from sim.scene_builder import HAND_XML_PATH as SHADOW_RIGHT_XML

ASSETS = Path(__file__).resolve().parents[1] / "assets"
SHADOW_LEFT_XML = g1sb.SHADOW_HAND_LEFT_XML_PATH
SO101_XML = ASSETS / "so101" / "so101_new_calib.xml"
PANDA_XML = ASSETS / "franka_emika_panda" / "panda.xml"

SHADOW_HAND_SPACING_Y = 0.15
G1_STANDING_PELVIS_Z = 0.793  # the model's own default pelvis height


def _attach_file(spec: mujoco.MjSpec, xml: Path, prefix: str, mount: Mount) -> None:
    child = mujoco.MjSpec.from_file(str(xml))
    frame = spec.worldbody.add_frame(pos=list(mount.pos), quat=mount.quat)
    spec.attach(child, prefix=prefix, frame=frame)


# Shadow Hand "virtual arm": each forearm rides on a 6-DOF base (3 slides, then
# 3 hinges, all world-axis aligned at the forearm root) driven by position
# actuators, with gravity compensation on the whole hand, standing in for a
# real arm (user decision 2026-11-13). Slides come first, so base qpos[0:3] is
# exactly the forearm-root offset from the mount, and the hinges give
# R = Rx(a) @ Ry(b) @ Rz(c) applied to the forearm's own MJCF orientation.
SHADOW_BASE_JOINTS = ("x", "y", "z", "rx", "ry", "rz")
SHADOW_BASE_SLIDE = dict(range=0.6, kp=3000.0, kv=250.0, force=150.0)
SHADOW_BASE_HINGE = dict(range=np.pi, kp=150.0, kv=10.0, force=40.0)


def shadow_base_names(side: str) -> list[str]:
    """Joint (and actuator) names of one hand's 6-DOF base, in qpos order."""
    return [f"{side}_base_{j}" for j in SHADOW_BASE_JOINTS]


def _add_shadow_base(spec: mujoco.MjSpec, side: str, pos: np.ndarray) -> mujoco.MjsBody:
    base = spec.worldbody.add_body(name=f"{side}_base", pos=pos.tolist(), gravcomp=1.0)
    axes = np.eye(3)
    for k, j in enumerate(SHADOW_BASE_JOINTS):
        slide = k < 3
        p = SHADOW_BASE_SLIDE if slide else SHADOW_BASE_HINGE
        name = f"{side}_base_{j}"
        base.add_joint(name=name, axis=axes[k % 3].tolist(),
                       type=mujoco.mjtJoint.mjJNT_SLIDE if slide else mujoco.mjtJoint.mjJNT_HINGE,
                       range=[-p["range"], p["range"]], armature=0.01, damping=0.0)
        act = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                                ctrlrange=[-p["range"], p["range"]],
                                forcerange=[-p["force"], p["force"]], forcelimited=mujoco.mjtLimited.mjLIMITED_TRUE)
        act.set_to_position(kp=p["kp"], kv=p["kv"])
    # A tiny inert geom so the base body has mass/inertia of its own.
    base.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.005, 0, 0], mass=0.05,
                  contype=0, conaffinity=0, group=3)
    return base


def attach_shadow_hand_x2(spec: mujoco.MjSpec, mount: Mount) -> None:
    spec.option.impratio = 10
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    yaw = np.radians(mount.yaw_deg)
    side_vec = np.array([-np.sin(yaw), np.cos(yaw), 0.0]) * SHADOW_HAND_SPACING_Y
    center = np.array(mount.pos)
    for xml, side, forearm, sign in ((SHADOW_RIGHT_XML, "right", "right_rh_forearm", -1),
                                     (SHADOW_LEFT_XML, "left", "left_lh_forearm", +1)):
        base = _add_shadow_base(spec, side, center + sign * side_vec)
        child = mujoco.MjSpec.from_file(str(xml))
        spec.attach(child, prefix=f"{side}_", frame=base.add_frame(quat=mount.quat))
        spec.body(forearm).pos = [0.0, 0.0, 0.0]  # forearm root sits on the base
        # Gravity compensation for the whole hand (a real arm would hold it up).
        for b in spec.bodies:
            if b.name.startswith(f"{side}_") and b.name != f"{side}_base":
                b.gravcomp = 1.0


def pose_shadow_hand_x2(model: mujoco.MjModel, data: mujoco.MjData, mount: Mount) -> None:
    """Hold every actuator at its current joint position, so the hands stay
    put when physics is stepped (position actuators default to ctrl=0)."""
    hold_current_pose(model, data)


def hold_current_pose(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Set each joint/tendon position actuator's ctrl to its current length."""
    mujoco.mj_forward(model, data)
    for a in range(model.nu):
        lo, hi = model.actuator_ctrlrange[a]
        data.ctrl[a] = np.clip(data.actuator_length[a], lo, hi)


def attach_g1(spec: mujoco.MjSpec, mount: Mount) -> None:
    """Fixed-pelvis G1 with Shadow Hands on both wrists -- the same G1 variant
    the chem-lab skills use (sim/g1_scene_builder.py)."""
    if mount.yaw_deg:
        raise NotImplementedError("G1 mount yaw is not supported yet")
    g1sb._attach_fixed_g1(spec, prefix="g1_", pelvis_pos=np.array(mount.pos))


def pose_g1(model: mujoco.MjModel, data: mujoco.MjData, mount: Mount) -> None:
    """If the pelvis is lowered below standing height (hand_policy's chem-lab
    stance), bend hips/knees/ankles equally so the feet land on the floor
    instead of sinking through it. Display only: the pelvis is fixed, so this
    doesn't change what the arms can reach.

    Arms always start at hand_policy's own arm home pose
    (g1_scene_builder.HOME_QPOS_RIGHT/LEFT); at all-zeros the hands hang into
    the tabletop."""
    for joints_, home in ((g1sb.ARM_JOINTS_RIGHT, g1sb.HOME_QPOS_RIGHT), (g1sb.ARM_JOINTS_LEFT, g1sb.HOME_QPOS_LEFT)):
        for j, q in zip(joints_, home):
            data.qpos[model.joint(f"g1_{j}").qposadr[0]] = q
    if mount.pos[2] >= G1_STANDING_PELVIS_Z - 1e-3:
        return
    joints = {f"g1_{s}_{j}": k for s in ("left", "right")
              for j, k in (("hip_pitch_joint", -1.0), ("knee_joint", 2.0), ("ankle_pitch_joint", -1.0))}
    adr = {n: model.joint(n).qposadr[0] for n in joints}
    feet = [model.body(f"g1_{s}_ankle_roll_link").id for s in ("left", "right")]
    foot_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] in feet]

    def lowest_foot_z(a: float) -> float:
        for n, k in joints.items():
            data.qpos[adr[n]] = k * a
        mujoco.mj_kinematics(model, data)
        zs = []
        for g in foot_geoms:  # world z-min of each foot geom's oriented bounding box
            center, half = model.geom_aabb[g][:3], model.geom_aabb[g][3:]
            R = data.geom_xmat[g].reshape(3, 3)
            zs.append(data.geom_xpos[g][2] + R[2] @ center - np.abs(R[2]) @ half)
        return min(zs)

    lo, hi = 0.0, 1.2
    for _ in range(40):
        mid = (lo + hi) / 2
        if lowest_foot_z(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    lowest_foot_z(hi)


def attach_so101(spec: mujoco.MjSpec, mount: Mount) -> None:
    _attach_file(spec, SO101_XML, "so101_", mount)


def attach_panda(spec: mujoco.MjSpec, mount: Mount) -> None:
    _attach_file(spec, PANDA_XML, "panda_", mount)


def _rotate_z(v: np.ndarray, yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


def _apply_home_key(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Reset to the robot's own 'home' keyframe if its MJCF ships one."""
    for k in range(model.nkey):
        if model.key(k).name.endswith("home"):
            mujoco.mj_resetDataKeyframe(model, data, k)
            return


@dataclass(frozen=True)
class Robot:
    id: str
    label: str
    description: str
    attach: Callable[[mujoco.MjSpec, Mount], None] = field(repr=False)
    pose: Callable[[mujoco.MjModel, mujoco.MjData, Mount], None] | None = field(default=None, repr=False)


ROBOTS: dict[str, Robot] = {
    r.id: r
    for r in (
        Robot("shadow_hand_x2", "Shadow Hand x2",
              "Two Shadow Dexterous Hands (right + left), 24 DOF each, each on an actuated 6-DOF base.",
              attach_shadow_hand_x2, pose_shadow_hand_x2),
        Robot("unitree_g1", "Unitree G1",
              "Fixed-pelvis G1 humanoid with Shadow Hands on both wrists.", attach_g1, pose_g1),
        Robot("so101", "SO-101",
              "SO-101 (successor to SO-100) 5-DOF arm with a parallel-jaw gripper.", attach_so101),
        Robot("franka_panda", "Franka Panda",
              "Franka Emika Panda 7-DOF arm with its parallel-jaw gripper.", attach_panda),
    )
}


def build(robot_id: str, scene_id: str, object_id: str | None = None,
          spec_hook: Callable[[mujoco.MjSpec], None] | None = None,
          *, placement_override=None) -> tuple[mujoco.MjModel, mujoco.MjData, mujoco.MjSpec]:
    robot, scene = ROBOTS[robot_id], SCENES[scene_id]
    mount = scene.mounts[robot_id]
    spec = base_spec()
    scene.populate(spec)
    if object_id is not None:
        if scene_id != "upload_bench":
            raise ValueError("uploaded objects can only be loaded on upload_bench")
        from llm_policy_maker.uploads import add_saved_object
        add_saved_object(spec, object_id, placement_override)
    if mount.pedestal_half_xy:
        add_pedestal(spec, mount)
    robot.attach(spec, mount)
    if spec_hook is not None:
        spec_hook(spec)
    model = spec.compile()
    data = mujoco.MjData(model)
    _apply_home_key(model, data)
    if robot.pose:
        robot.pose(model, data, mount)
    mujoco.mj_forward(model, data)
    return model, data, spec


def robot_info(model: mujoco.MjModel) -> dict:
    """Small summary shown in the UI (and later useful context for the LLM)."""
    return {
        "nbody": int(model.nbody),
        "njoint": int(model.njnt),
        "nq": int(model.nq),
        "nu": int(model.nu),
        "joints": [model.joint(j).name for j in range(model.njnt)],
        "actuators": [model.actuator(a).name for a in range(model.nu)],
    }
