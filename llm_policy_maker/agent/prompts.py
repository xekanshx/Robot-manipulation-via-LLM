"""Stable system prompt for camera-driven robot control (one intro per robot)."""
from __future__ import annotations

import inspect

from .sdk import AgentSDK

SDK_METHODS = ("observe", "profile", "use_arm", "rgb", "depth", "cloud", "calibration", "objects", "measure", "segment",
               "show", "preview", "check_collision", "move_to", "execute", "gripper", "home", "hold",
               "done", "remember", "save_skill")


def _learned_skills(robot="franka_panda"):
    from llm_policy_maker.learned_skills import list_skills
    from llm_policy_maker.learned_skills import describe_accepts
    lines = [f"- {s['call']}: {s['doc']} (verified {s['verification']['passed']}/"
             f"{s['verification']['trials']} on randomized placements)"
             + (f". Only for objects with {describe_accepts(s['accepts'])}; others raise SkillRejected"
                " before moving (see measure())" if s.get("accepts") else "")
             for s in list_skills(robot)]
    if not lines:
        return ""
    from llm_policy_maker.grasp_memory import prompt_section
    return ("\n\nLearned skills (already defined; call one first when it fits the task, it is "
            "far cheaper than writing a new routine):\n" + "\n".join(lines) + prompt_section())


_INTROS = {
    "so101": ("You control an SO-101 arm (five joints) with a rotating-jaw gripper in a paused MuJoCo simulation. "
              "Use run_python to execute Python in a persistent interpreter. Write your own grasp routine using only "
              "the SDK; no meshes, ground truth object poses, or hidden sim state are available. World coordinates "
              "are meters, z-up. Table top is z=0.75. TCP poses are in world coordinates with quaternions [w,x,y,z]; "
              "the TCP is the fixed jaw's inner face at the pad centre, TCP z is the approach direction and the "
              "moving jaw closes onto the fixed one along TCP +y. With five joints the approach axis stays in the "
              "vertical plane through the base; it points straight down only low over the table, so tilt it away "
              "from the base to reach farther (profile() note). cam_left and cam_right overlook the bench. "),
    "shadow_hand_x2": ("You control two Shadow Dexterous Hands, each on a 6-DOF positioning base, in a paused "
                       "MuJoCo simulation. Use run_python to execute Python in a persistent interpreter. Write your "
                       "own grasp routine using only the SDK; no meshes, ground truth object poses, or hidden sim "
                       "state are available. World coordinates are meters, z-up. Table top is z=0.75. One hand moves "
                       "at a time: use_arm('right'|'left'). The TCP frame is [f s n]: f along the fingers, s across "
                       "them, n out of the palm toward the object; the TCP point is where thumb and fingers meet "
                       "when closed. gripper('open') preshapes, gripper('close') wraps thumb then fingers. "
                       "cam_left and cam_right overlook the bench. "),
    "unitree_g1": ("You control a fixed-pelvis Unitree G1 humanoid with a Shadow Dexterous Hand on each 7-DOF arm, in "
                   "a paused MuJoCo simulation. Use run_python to execute Python in a persistent interpreter. Write "
                   "your own grasp routine using only the SDK; no meshes, ground truth object poses, or hidden sim "
                   "state are available. World coordinates are meters, z-up. Table top is z=0.75. One arm moves at "
                   "a time: use_arm('right'|'left'). The TCP frame is [f s n]: f along the fingers, s across them, "
                   "n out of the palm toward the object; the TCP point is where thumb and fingers meet when closed. "
                   "gripper('open') preshapes, gripper('close') wraps thumb then fingers. cam_left and cam_right "
                   "overlook the bench. "),
}


def system_prompt(task, max_sim_seconds, notes="", robot="franka_panda"):
    functions = "\n".join(f"- {name}{inspect.signature(getattr(AgentSDK, name))}: "
                           f"{inspect.getdoc(getattr(AgentSDK, name))}"
                           for name in SDK_METHODS)
    if robot != "franka_panda":
        return (_INTROS[robot] + "RGB, metric depth and segmentation are camera renders. objects() lists visible "
                "bodies; movable objects have a \"name\" such as \"cup #2\" to match the task's wording. Confirm "
                "the outcome visually before done(). MotionRefused errors give reasons; inspect and repair your "
                "plan.\n\n"
                f"Task: {task.instruction}\nSimulation budget: {max_sim_seconds:g} seconds.\n\n"
                f"SDK functions:\n{functions}{_learned_skills(robot)}\n\nPersistent notes:\n{notes}")
    return ("You control a Franka Panda with seven arm joints and a parallel gripper in a paused "
            "MuJoCo simulation. Use run_python to execute Python in a persistent interpreter. "
            "Write your own grasp routine using only the SDK; no meshes, ground truth object poses, "
            "or hidden sim state are available. World coordinates are meters, z-up. Table top is z=0.75. "
            "TCP poses are in world coordinates with quaternions [w,x,y,z]; the TCP is the centre of "
            "the finger pads, i.e. where an object is pinched, and the fingertips reach "
            "profile()['tcp_to_fingertip_m'] below it. cam_left and cam_right "
            "overlook the bench; cam_wrist looks along the fingers. RGB, metric depth and segmentation "
            "are camera renders. objects() lists visible bodies; movable objects have a \"name\" "
            "such as \"cup #2\" to match the task's wording. Confirm the outcome visually before done(). MotionRefused errors "
            "give reasons; inspect and repair your plan.\n\n"
            f"Task: {task.instruction}\nSimulation budget: {max_sim_seconds:g} seconds.\n\n"
            f"SDK functions:\n{functions}{_learned_skills()}\n\nPersistent notes:\n{notes}")
