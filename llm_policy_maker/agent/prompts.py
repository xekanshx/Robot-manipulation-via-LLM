"""Stable system prompt for camera-driven Panda control."""
from __future__ import annotations

import inspect

from .sdk import AgentSDK

SDK_METHODS = ("observe", "rgb", "depth", "cloud", "calibration", "objects", "segment", "show",
               "preview", "check_collision", "move_to", "execute", "gripper", "home", "hold",
               "done", "remember", "save_skill")


def system_prompt(task, max_sim_seconds, notes=""):
    functions = "\n".join(f"- {name}{inspect.signature(getattr(AgentSDK, name))}: "
                           f"{inspect.getdoc(getattr(AgentSDK, name))}"
                           for name in SDK_METHODS)
    return ("You control a Franka Panda with seven arm joints and a parallel gripper in a paused "
            "MuJoCo simulation. Use run_python to execute Python in a persistent interpreter. "
            "Write your own grasp routine using only the SDK; no meshes, ground truth object poses, "
            "or hidden sim state are available. World coordinates are meters, z-up. Table top is z=0.75. "
            "TCP poses are in world coordinates with quaternions [w,x,y,z]. cam_left and cam_right "
            "overlook the bench; cam_wrist looks along the fingers. RGB, metric depth and segmentation "
            "are camera renders. Confirm the outcome visually before done(). MotionRefused errors "
            "give reasons; inspect and repair your plan.\n\n"
            f"Task: {task.instruction}\nSimulation budget: {max_sim_seconds:g} seconds.\n\n"
            f"SDK functions:\n{functions}\n\nPersistent notes:\n{notes}")
