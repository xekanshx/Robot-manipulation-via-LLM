"""Per-robot profiles: the numbers skills and checks need instead of hard-coding them.

A skill reads `profile()` from the agent SDK (opening, TCP-to-fingertip offset,
grip force, payload, reach) so the same code can run on another robot of the
same end-effector type. Only robots with `sdk_supported` have an agent binding
(`llm_policy_maker/agent/sim_env.py`); the others are listed so the schema is
fixed and the gaps are explicit. A field is None when it is not measured yet.

The Panda's numbers come from the Menagerie MJCF plus `robots.tune_panda`
(2026-12-10): pad centre = finger body (0.0584 m) + pad box centre (0.0445 m)
along the hand's z axis; the fingertip end is 10.3 mm beyond the pad centre.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from llm_policy_maker import robots
from llm_policy_maker.scenes import SCENES


@dataclass(frozen=True)
class RobotProfile:
    id: str
    sdk_supported: bool
    end_effector: str                 # "parallel_gripper" | "jaw_gripper" | "dexterous_hand"
    hand_body: str | None             # body the TCP is attached to (prefixed name)
    tcp_local: tuple[float, float, float] | None  # TCP in hand_body frame: the grasp point
    tcp_to_fingertip_m: float | None  # TCP to the lowest finger point along the approach axis
    pad_height_m: float | None        # contact pad extent along the approach axis
    max_opening_m: float | None
    grip_force_default_n: float | None  # squeeze per finger
    grip_force_max_n: float | None
    grip_speed_m_s: float | None        # per finger
    payload_kg: float | None
    reach_m: float | None             # from the shoulder (first pitch joint)
    shoulder_offset: tuple[float, float, float] | None  # shoulder point relative to the mount
    topdown_reach_xy_m: float | None  # horizontal distance from the mount reachable pointing down, TCP 11 cm over the table
    note: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


PANDA_PAD_CENTRE_Z = 0.0584 + 0.0445

PROFILES: dict[str, RobotProfile] = {p.id: p for p in (
    RobotProfile(
        id="franka_panda", sdk_supported=True, end_effector="parallel_gripper",
        hand_body="panda_hand", tcp_local=(0.0, 0.0, PANDA_PAD_CENTRE_Z),
        tcp_to_fingertip_m=0.0103, pad_height_m=0.017, max_opening_m=0.08,
        grip_force_default_n=robots.PANDA_GRIP_FORCE_N, grip_force_max_n=robots.PANDA_GRIP_MAX_FORCE_N,
        grip_speed_m_s=robots.PANDA_GRIP_SPEED_M_S, payload_kg=3.0, reach_m=0.855,
        shoulder_offset=(0.0, 0.0, 0.333), topdown_reach_xy_m=0.78,
        note="TCP is the finger-pad centre. Top-down reach measured 0.80 m from the base at every bearing (pads 3-11 cm over the table); 0.78 keeps 2 cm for grasp yaw."),
    RobotProfile(
        id="so101", sdk_supported=False, end_effector="jaw_gripper",
        hand_body="so101_gripper", tcp_local=None, tcp_to_fingertip_m=None, pad_height_m=None,
        max_opening_m=None, grip_force_default_n=None, grip_force_max_n=None, grip_speed_m_s=None,
        payload_kg=None, reach_m=None, shoulder_offset=None, topdown_reach_xy_m=None,
        note="Rotating jaw on an STS3215 servo (3.35 N m limit in the MJCF). No SDK binding yet."),
    RobotProfile(
        id="shadow_hand_x2", sdk_supported=False, end_effector="dexterous_hand",
        hand_body=None, tcp_local=None, tcp_to_fingertip_m=None, pad_height_m=None,
        max_opening_m=None, grip_force_default_n=None, grip_force_max_n=None, grip_speed_m_s=None,
        payload_kg=None, reach_m=0.6, shoulder_offset=(0.0, 0.0, 0.0), topdown_reach_xy_m=None,
        note="Two hands on 6-DOF virtual bases (slides +-0.6 m, 150 N). Needs its own grasp interface."),
    RobotProfile(
        id="unitree_g1", sdk_supported=False, end_effector="dexterous_hand",
        hand_body=None, tcp_local=None, tcp_to_fingertip_m=None, pad_height_m=None,
        max_opening_m=None, grip_force_default_n=None, grip_force_max_n=None, grip_speed_m_s=None,
        payload_kg=None, reach_m=None, shoulder_offset=None, topdown_reach_xy_m=None,
        note="Fixed-pelvis G1 with Shadow Hands. Needs its own grasp interface."),
)}


def get(robot_id: str) -> RobotProfile:
    return PROFILES[robot_id]


def shoulder_world(robot_id: str, scene_id: str = "upload_bench") -> tuple[float, float, float] | None:
    profile = PROFILES[robot_id]
    if profile.shoulder_offset is None:
        return None
    mount = SCENES[scene_id].mounts[robot_id]
    return tuple(m + o for m, o in zip(mount.pos, profile.shoulder_offset))
