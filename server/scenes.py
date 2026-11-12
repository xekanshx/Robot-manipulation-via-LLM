"""Registry of runnable scenes for the web server: each entry knows how to
build a fresh (model, data) pair for geometry export, and how to run its
scripted skill while handing a (model, data) snapshot to a callback after
every physics step (for pose-trajectory capture -- see server/app.py).

Deliberately thin wrappers around the existing demo.py/g1_demo.py logic --
no sim/ module is modified. Each `run()` rebuilds its own model/data rather
than reusing the one `build()` returned, so geometry export (once, cheap)
and a scripted run (repeatable, same trajectory every time since nothing
here is randomized) stay independent.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import mujoco
import numpy as np

import sim.chem_scene_builder as csb
import sim.g1_scene_builder as g1sb
import sim.pipette_pickup_skill as pp_skill
from sim.scene_builder import build_scene
from sim.skills import HandGraspFailure, ShadowHand

Capture = Callable[[mujoco.MjModel, mujoco.MjData], None]


class Scene(Protocol):
    id: str
    label: str

    def build(self) -> tuple[mujoco.MjModel, mujoco.MjData]: ...
    def run(self, capture: Capture) -> dict: ...


@dataclass
class ShadowHandKnifeScene:
    id: str = "shadow_hand_knife"
    label: str = "Shadow Hand -- knife chop"

    def build(self) -> tuple[mujoco.MjModel, mujoco.MjData]:
        model, data, _spec = build_scene()
        return model, data

    def run(self, capture: Capture) -> dict:
        model, data, _spec = build_scene()
        hand = ShadowHand(model, data, on_step=lambda: capture(model, data))
        capture(model, data)  # initial (pre-grasp) frame
        try:
            n_contacted = hand.hold_knife()
            n_strikes = hand.chop(n_chops=3) if n_contacted > 0 else 0
            ok = n_contacted == 5 and n_strikes == 3
            return {"ok": ok, "detail": f"hold_knife: {n_contacted}/5, chop: {n_strikes}/3"}
        except HandGraspFailure as e:
            return {"ok": False, "detail": str(e)}


# Same routine g1_demo.py's run_headless uses to target the pipette dip.
_RACK_POS_XY = np.array([-0.12, 0.08])
_REST_XY = np.array([-0.12, -0.18])
_LIFT_HEIGHT = 0.0
_PENETRATION = -0.008


def _target_tip_world() -> np.ndarray:
    z = csb.TABLE_HEIGHT
    half_extents, _ = csb.object_footprint("purple_tube_rack")
    top_z = z + 2 * half_extents[2]
    cavity_xy = _RACK_POS_XY + np.array([0.35 * half_extents[0], 0.4 * half_extents[1]])
    return np.array([cavity_xy[0], cavity_xy[1], top_z + _PENETRATION])


@dataclass
class G1PipetteScene:
    id: str = "g1_pipette"
    label: str = "Unitree G1 -- pipette dip"

    def build(self) -> tuple[mujoco.MjModel, mujoco.MjData]:
        model, data = g1sb.build_attached_model(_RACK_POS_XY)
        return model, data

    def run(self, capture: Capture) -> dict:
        """Streams only the POST_GRASP (attached) half of the sequence, same
        restriction g1_demo.py's --viewer mode has: launch_passive-style
        streaming is bound to one compiled model for its whole session, and
        the pre-grasp bare-hand approach is a separate model."""
        target_tip_world = _target_tip_world()
        keyframes = [
            kf
            for kf in pp_skill.plan_pickup_and_deliver(_REST_XY, target_tip_world, lift_height=_LIFT_HEIGHT)
            if kf.attached
        ]

        model, data = g1sb.build_attached_model(_RACK_POS_XY)
        ik = g1sb.make_arm_ik(model)
        anchor_local = np.array([0.0, 0.0, csb.PIPETTE_GRASP_ANCHOR_Z])

        data.qpos[ik.qpos_adr] = g1sb.HOME_QPOS_RIGHT
        mujoco.mj_forward(model, data)

        prev = keyframes[0]
        wrist_mat, anchor_world = g1sb.solve_wrist_for_object_pose(
            prev.pipette_world_mat, prev.pipette_world_pos, g1sb.R_WRIST_PIPETTE, anchor_local,
        )
        g1sb.solve_arm(ik, data, anchor_world, g1sb._mat_to_quat(wrist_mat))
        g1sb.set_g1_grip(data, model, max(prev.wrap_frac, prev.pinch_frac))
        mujoco.mj_forward(model, data)
        capture(model, data)

        for kf in keyframes[1:]:
            n_substeps = max(1, round(kf.duration_s * 30))
            for i in range(1, n_substeps + 1):
                t = i / n_substeps
                mat = pp_skill.slerp_rotation(prev.pipette_world_mat, kf.pipette_world_mat, t)
                pos = prev.pipette_world_pos + (kf.pipette_world_pos - prev.pipette_world_pos) * t
                wrap = prev.wrap_frac + (kf.wrap_frac - prev.wrap_frac) * t
                pinch = prev.pinch_frac + (kf.pinch_frac - prev.pinch_frac) * t
                wrist_mat, anchor_world = g1sb.solve_wrist_for_object_pose(mat, pos, g1sb.R_WRIST_PIPETTE, anchor_local)
                g1sb.solve_arm(ik, data, anchor_world, g1sb._mat_to_quat(wrist_mat))
                g1sb.set_g1_grip(data, model, max(wrap, pinch))
                mujoco.mj_forward(model, data)
                capture(model, data)
            prev = kf

        return {"ok": True, "detail": "G1 right arm reached and dipped the pipette"}


SCENES: dict[str, Scene] = {s.id: s for s in (ShadowHandKnifeScene(), G1PipetteScene())}
