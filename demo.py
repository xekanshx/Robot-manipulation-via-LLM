"""Standalone local test: build the Shadow Hand + knife + board scene, run
hold_knife() + chop(), and report/visualize the result.

    .venv\\Scripts\\python.exe demo.py            # headless report
    .venv\\Scripts\\python.exe demo.py --viewer    # interactive mujoco.viewer

--viewer opens the window FIRST and runs hold_knife()/chop() live inside it
(via ShadowHand's on_step hook), rather than running them to completion
beforehand -- otherwise the window would only ever show the final frozen
post-chop pose, with no visible motion at all. Once the grasp is secured,
chop() is called repeatedly without ever releasing (confirmed stable through
6+ chops with <1mm drift) -- releasing and re-grasping was tried and
discarded: the knife settles a little differently after each release, and by
the 3rd re-grasp attempt hold_knife() failed outright (1/5 digits), so
repeated chopping on a single hold is the one that's actually reliable to
watch indefinitely.
"""
import sys
import time

import mujoco

from sim.scene_builder import build_scene
from sim.skills import ShadowHand, HandGraspFailure


def run_headless() -> None:
    model, data, spec = build_scene()
    hand = ShadowHand(model, data)
    try:
        n_contacted = hand.hold_knife()
        print(f"hold_knife(): OK -- {n_contacted}/5 digits in contact with the knife")
        n_strikes = hand.chop(n_chops=3)
        print(f"chop(): OK -- {n_strikes}/3 strokes struck the board")
    except HandGraspFailure as e:
        print(f"FAILED -- {e}")


def run_viewer() -> None:
    import mujoco.viewer

    model, data, spec = build_scene()
    with mujoco.viewer.launch_passive(model, data) as viewer:
        def on_step():
            viewer.sync()
            time.sleep(model.opt.timestep)

        hand = ShadowHand(model, data, on_step=on_step)

        try:
            n_contacted = hand.hold_knife()
            print(f"hold_knife(): OK -- {n_contacted}/5 digits in contact with the knife")
        except HandGraspFailure as e:
            print(f"FAILED -- {e}")
            n_contacted = 0

        while viewer.is_running() and n_contacted > 0:
            try:
                n_strikes = hand.chop(n_chops=3)
                print(f"chop(): OK -- {n_strikes}/3 strokes struck the board")
            except HandGraspFailure as e:
                print(f"FAILED -- {e}")
                break
            time.sleep(1.0)

        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()


def main() -> None:
    if "--viewer" in sys.argv:
        run_viewer()
    else:
        run_headless()


if __name__ == "__main__":
    main()
