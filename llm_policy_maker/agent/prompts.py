"""Stable system prompt for camera-driven Panda control."""
from __future__ import annotations

import inspect

from .sdk import AgentSDK

SDK_METHODS = ("observe", "profile", "rgb", "depth", "cloud", "calibration", "objects", "segment", "show",
               "preview", "check_collision", "move_to", "execute", "gripper", "home", "hold",
               "done", "remember", "save_skill")


def _learned_skills():
    from llm_policy_maker.learned_skills import list_skills
    lines = [f"- {s['call']}: {s['doc']} (verified {s['verification']['passed']}/"
             f"{s['verification']['trials']} on randomized placements)" for s in list_skills()]
    if not lines:
        return ""
    from llm_policy_maker.grasp_memory import prompt_section
    return ("\n\nLearned skills (already defined; call one first when it fits the task, it is "
            "far cheaper than writing a new routine):\n" + "\n".join(lines) + prompt_section())


def system_prompt(task, max_sim_seconds, notes=""):
    functions = "\n".join(f"- {name}{inspect.signature(getattr(AgentSDK, name))}: "
                           f"{inspect.getdoc(getattr(AgentSDK, name))}"
                           for name in SDK_METHODS)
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
