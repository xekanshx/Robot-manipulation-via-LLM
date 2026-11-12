"""Open the chem-lab bench scene (sim/chem_scene_builder.py) in mujoco's
interactive passive viewer -- just the static scene, no stepping/skills.

    .venv\\Scripts\\python.exe -m sim.view_chem_scene
"""
import mujoco
import mujoco.viewer

from sim.chem_scene_builder import build_scene


def main() -> None:
    model, data, spec = build_scene()
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()


if __name__ == "__main__":
    main()
