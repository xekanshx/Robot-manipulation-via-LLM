"""Render the chem-lab bench scene (sim/chem_scene_builder.py) to a PNG, for
visual reference while tuning object placement/scale -- not a skill, no
physics stepping, just build + one offscreen frame from an overview camera.

    .venv\\Scripts\\python.exe -m sim.render_chem_scene [out.png]
"""
import sys

import mujoco
import numpy as np

from sim.chem_scene_builder import build_scene


def render(out_path: str) -> None:
    model, data, spec = build_scene()

    camera = mujoco.MjvCamera()
    camera.lookat = [0.0, 0.0, 0.85]
    camera.distance = 1.15
    camera.azimuth = 110
    camera.elevation = -25

    renderer = mujoco.Renderer(model, height=900, width=1200)
    renderer.update_scene(data, camera=camera)
    pixels = renderer.render()

    import PIL.Image
    PIL.Image.fromarray(pixels).save(out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "chem_scene.png"
    render(out)
