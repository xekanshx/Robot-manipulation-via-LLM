"""Per-robot profiles: the numbers skills and checks need instead of hard-coding them.

A skill reads `profile()` from the agent SDK (opening, TCP-to-fingertip offset,
grip force, payload, reach) so the same code can run on another robot of the
same end-effector type. Robots with `sdk_supported` have an agent binding
(`llm_policy_maker/agent/bindings.py`: since 2026-12-11 all four robots); a field is
None when it is not measured yet.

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
    arms: tuple[str, ...] = ("main",)  # SDK use_arm() names; two-armed robots drive one at a time
    finger_thickness_m: float | None = None  # one finger/jaw along the closing axis
    finger_half_width_m: float | None = None  # half the finger's width across the closing axis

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
        note="TCP is the finger-pad centre. Top-down reach measured 0.80 m from the base at every bearing (pads 3-11 cm over the table); 0.78 keeps 2 cm for grasp yaw.",
        finger_thickness_m=0.012, finger_half_width_m=0.011),
    RobotProfile(
        id="so101", sdk_supported=True, end_effector="jaw_gripper",
        hand_body="so101_gripper", tcp_local=None, tcp_to_fingertip_m=0.020, pad_height_m=0.020,
        max_opening_m=0.060, grip_force_default_n=robots.SO101_GRIP_FORCE_N,
        grip_force_max_n=robots.SO101_SERVO_MAX_NM / robots.SO101_JAW_LEVER_M, grip_speed_m_s=None,
        payload_kg=0.25, reach_m=0.38, shoulder_offset=(0.0389, 0.0, 0.0624), topdown_reach_xy_m=0.29,
        note="Rotating jaw on an STS3215 servo (3.35 N m, hinge ~6 cm from the pads). TCP is the fixed jaw's inner "
             "face at the pad centre (15 mm behind its tip); the moving jaw closes onto it along TCP +y. The fixed "
             "jaw tapers ~22 deg toward the tip. Opening is the jaw gap at the pad centre. Jaws point straight down only "
             "low over the table (r 0.12-0.27 m from the shoulder, TCP 3 cm up); tilting the approach away from the "
             "base by 35-65 deg reaches 0.38 m. reach_m is that tilted reach. Payload is a guess.",
        finger_thickness_m=0.016, finger_half_width_m=0.012),
    RobotProfile(
        id="shadow_hand_x2", sdk_supported=True, end_effector="dexterous_hand",
        hand_body="left_lh_palm / right_rh_palm", tcp_local=None, tcp_to_fingertip_m=None, pad_height_m=None,
        max_opening_m=None, grip_force_default_n=20.0, grip_force_max_n=60.0, grip_speed_m_s=None,
        payload_kg=None, reach_m=0.6, shoulder_offset=(0.0, 0.0, 0.0), topdown_reach_xy_m=None,
        note="Two hands on 6-DOF virtual bases (slides +-0.6 m, 150 N). TCP frame = [f s n] of the Phase 3a side "
             "grasp, TCP point = where thumb and fingers meet. Grip force is nominal: it sets the squeeze past "
             "first contact (20 N -> 0.10 rad).",
        arms=("right", "left")),
    RobotProfile(
        id="unitree_g1", sdk_supported=True, end_effector="dexterous_hand",
        hand_body="g1_left_sh_lh_palm / g1_right_sh_rh_palm", tcp_local=None, tcp_to_fingertip_m=None,
        pad_height_m=None, max_opening_m=None, grip_force_default_n=20.0, grip_force_max_n=60.0,
        grip_speed_m_s=None, payload_kg=None, reach_m=None, shoulder_offset=None, topdown_reach_xy_m=None,
        note="Fixed-pelvis G1 with Shadow Hands welded to the wrists; 7-DOF arms. Same TCP frame and nominal grip "
             "force as Shadow Hand x2.",
        arms=("right", "left")),
)}


def get(robot_id: str) -> RobotProfile:
    return PROFILES[robot_id]


def shoulder_world(robot_id: str, scene_id: str = "upload_bench") -> tuple[float, float, float] | None:
    profile = PROFILES[robot_id]
    if profile.shoulder_offset is None:
        return None
    mount = SCENES[scene_id].mounts[robot_id]
    return tuple(m + o for m, o in zip(mount.pos, profile.shoulder_offset))
