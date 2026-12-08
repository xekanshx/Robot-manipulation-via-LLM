"""The clean chem-lab table used for uploaded object viewing."""

import mujoco

import sim.chem_scene_builder as csb


def add_upload_bench(spec: mujoco.MjSpec) -> None:
    spec.option.impratio = 10
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    csb.add_table(spec)
