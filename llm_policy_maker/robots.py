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


def tune_so101(child: mujoco.MjSpec) -> None:
    """Jaw contacts as the Panda's pads (PANDA_PAD_*, 2026-12-11): with MuJoCo's default soft
    contact a 100 g box squeezed between the tapered jaws crept out on a 3 cm lift."""
    for body_name in ("gripper", "moving_jaw_so101_v1"):
        for geom in child.body(body_name).geoms:
            if geom.contype or geom.conaffinity:
                geom.solref = list(PANDA_PAD_SOLREF)
                geom.solimp = list(PANDA_PAD_SOLIMP)
                geom.solmix = PANDA_PAD_SOLMIX
                geom.condim = PANDA_PAD_CONDIM


def attach_so101(spec: mujoco.MjSpec, mount: Mount) -> None:
    child = mujoco.MjSpec.from_file(str(SO101_XML))
    tune_so101(child)
    frame = spec.worldbody.add_frame(pos=list(mount.pos), quat=mount.quat)
    spec.attach(child, prefix="so101_", frame=frame)


# SO-101 jaw (2026-12-11): the STS3215 servo is a position servo limited to 3.35 N m
# (the MJCF's forcerange). Its hinge sits ~6 cm from the jaw pads, so the pad force is
# torque / 0.06 m, at most ~56 N. The agent SDK's grip force sets the torque limit.
SO101_JAW_LEVER_M = 0.06
SO101_SERVO_MAX_NM = 3.35
SO101_GRIP_FORCE_N = SO101_SERVO_MAX_NM / SO101_JAW_LEVER_M  # the servo closes at stall torque, as the real arm does


def so101_grip_torque(model: mujoco.MjModel, force_n: float) -> None:
    """Pad force (N) -> the jaw servo's torque limit on a compiled model."""
    torque = min(SO101_SERVO_MAX_NM, float(force_n) * SO101_JAW_LEVER_M)
    model.actuator_forcerange[model.actuator("so101_gripper").id] = [-torque, torque]


# Panda physics (2026-12-10, see docs/DECISIONS.md). Menagerie's gripper is a weak
# position servo (100 N/m on the finger tendon): it squeezes ~1.5 N per finger on a
# 6 cm cube and ~0.5 N on a 2 cm rod. The real Franka Hand grips with up to 70 N.
# Here the servo is stiff and force-limited, so each finger pushes with the set
# force on any object width, at a limited closing speed. The arm's bodies have
# gravity compensation, as the real Panda's controller has; without it the arm
# sags 3-11 mm under its position servos.
PANDA_GRIP_KP = 20000.0           # N/m on the finger tendon (tendon length = per-finger travel)
PANDA_GRIP_KV = 300.0             # N s/m
PANDA_GRIP_FORCE_N = 20.0         # default squeeze per finger
PANDA_GRIP_MAX_FORCE_N = 70.0     # Franka Hand continuous force
PANDA_GRIP_SPEED_M_S = 0.05       # per finger: finger damping = force / speed
PANDA_GRIP_ACTUATOR = "panda_actuator8"
PANDA_FINGER_JOINTS = ("panda_finger_joint1", "panda_finger_joint2")
# Finger-pad contacts dominate the object's in the parameter mix (solmix). Measured
# 2026-12-10 (cube, 8 mm slab, 2 cm rod, 1 cm tube, upright 1 cm tube on the table):
# - MuJoCo's default (0.02, 1) / (0.9, 0.95) lets the pads sink ~4.5 mm into each
#   side of an upright 1 cm tube at 20 N, i.e. the fingers close on "nothing";
# - stiffer pads with damping ratio 1 bounce off flat faces (contacts flicker,
#   squeeze 20 +- 7 N) and a cube or slab slips out.
# This setting is ~3.7x the default stiffness, over-damped (ratio 2) and near-hard
# (impedance 0.95-0.99): squeeze is steady at the set force on every test shape and
# the upright tube stops at 7.0 mm at both 6 g and 60 g.
PANDA_PAD_SOLREF = (0.005, 2.0)
PANDA_PAD_SOLIMP = (0.95, 0.99, 0.001, 0.5, 2.0)
PANDA_PAD_SOLMIX = 1000.0
# Torsional friction (condim 4): a rubber pad's contact patch resists an object
# swinging about the line between the fingers (mug, hammer held off its centre).
PANDA_PAD_CONDIM = 4


def tune_panda(child: mujoco.MjSpec) -> None:
    """Apply the physics above to an un-prefixed Panda MjSpec."""
    for body in child.bodies:
        if body.name != "world":
            body.gravcomp = 1.0
    act = child.actuator("actuator8")
    gain = list(act.gainprm)
    gain[0] = PANDA_GRIP_KP * 0.04 / 255  # ctrl 0..255 -> tendon 0..0.04 m
    act.gainprm = gain
    bias = list(act.biasprm)
    bias[1], bias[2] = -PANDA_GRIP_KP, -PANDA_GRIP_KV
    act.biasprm = bias
    act.forcerange = [-2 * PANDA_GRIP_FORCE_N, 2 * PANDA_GRIP_FORCE_N]  # tendon splits it over two fingers
    for name in ("finger_joint1", "finger_joint2"):
        child.joint(name).damping = [PANDA_GRIP_FORCE_N / PANDA_GRIP_SPEED_M_S, 0, 0]
    for body_name in ("left_finger", "right_finger"):
        for geom in child.body(body_name).geoms:
            if geom.contype or geom.conaffinity:
                geom.solref = list(PANDA_PAD_SOLREF)
                geom.solimp = list(PANDA_PAD_SOLIMP)
                geom.solmix = PANDA_PAD_SOLMIX
                geom.condim = PANDA_PAD_CONDIM


def set_panda_grip(model: mujoco.MjModel, force_n: float, speed_m_s: float = PANDA_GRIP_SPEED_M_S) -> None:
    """Change the squeeze per finger and the closing speed of a compiled model."""
    act = model.actuator(PANDA_GRIP_ACTUATOR).id
    model.actuator_forcerange[act] = [-2 * force_n, 2 * force_n]
    for name in PANDA_FINGER_JOINTS:
        model.dof_damping[model.joint(name).dofadr[0]] = force_n / speed_m_s


def attach_panda(spec: mujoco.MjSpec, mount: Mount) -> None:
    child = mujoco.MjSpec.from_file(str(PANDA_XML))
    tune_panda(child)
    frame = spec.worldbody.add_frame(pos=list(mount.pos), quat=mount.quat)
    spec.attach(child, prefix="panda_", frame=frame)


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
          *, placement_override=None, bench=None,
          bench_override=None) -> tuple[mujoco.MjModel, mujoco.MjData, mujoco.MjSpec]:
    """bench: list of upload-bench instances (llm_policy_maker.bench) to add;
    bench_override: (iid, Placement) drops that instance from a new placement."""
    robot, scene = ROBOTS[robot_id], SCENES[scene_id]
    mount = scene.mounts[robot_id]
    spec = base_spec()
    scene.populate(spec)
    if object_id is not None:
        if scene_id != "upload_bench":
            raise ValueError("uploaded objects can only be loaded on upload_bench")
        from llm_policy_maker.uploads import add_saved_object
        add_saved_object(spec, object_id, placement_override)
    if bench:
        if scene_id != "upload_bench":
            raise ValueError("uploaded objects can only be loaded on upload_bench")
        from llm_policy_maker.bench import add_bench_to_spec
        add_bench_to_spec(spec, bench, bench_override)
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
