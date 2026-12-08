"""Verify a skill in physics and save visual evidence.

    .venv\\Scripts\\python.exe -m llm_policy_maker.skills.verify [--out DIR] [--side left]

Builds chem_lab + shadow_hand_x2, lets the bench settle, runs
hold_test_tube, prints the verdict, and writes:
  <out>/hold_test_tube_sheet.png   key frames side by side (two cameras)
  <out>/hold_test_tube_closeup.png the final grip, close up
"""
from __future__ import annotations

import argparse
import struct
import zlib
from pathlib import Path

import mujoco
import numpy as np

from llm_policy_maker.robots import build
from llm_policy_maker.skills.shadow_hand_hold_test_tube import (
    GripParams, hold_test_tube, tube_axis_world)

SETTLE_S = 1.0


def write_png(path: Path, img: np.ndarray) -> None:
    """Minimal RGB PNG writer (no Pillow dependency)."""
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(t: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + t + data + struct.pack(">I", zlib.crc32(t + data) & 0xFFFFFFFF)

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def cameras(target: np.ndarray) -> list[mujoco.MjvCamera]:
    cams = []
    for az, el, dist in ((-90, -10, 0.30), (180, -10, 0.30)):
        c = mujoco.MjvCamera()
        c.lookat[:] = target
        c.azimuth, c.elevation, c.distance = az, el, dist
        cams.append(c)
    return cams


def run(out: Path, side: str = "left", params: GripParams | None = None, frames: int = 6, quiet: bool = False):
    model, data, _ = build("shadow_hand_x2", "chem_lab")
    model.vis.global_.offwidth, model.vis.global_.offheight = 1024, 768
    mujoco.mj_step(model, data, int(SETTLE_S / model.opt.timestep))
    _, top, _ = tube_axis_world(model, data)

    snaps: list[np.ndarray] = []
    total = [0]
    renderer = mujoco.Renderer(model, 360, 480)
    cams = cameras(top + np.array([0, 0, 0.01]))
    every = int(0.5 / model.opt.timestep)

    def on_step(m, d):
        total[0] += 1
        if total[0] % every == 0:
            row = []
            for c in cams:
                c.lookat[:] = d.xpos[m.body("test_tube").id] + np.array([0, 0, 0.03])
                renderer.update_scene(d, c)
                row.append(renderer.render().copy())
            snaps.append(np.concatenate(row, axis=0))

    result = hold_test_tube(model, data, side=side, params=params, on_step=on_step if out else None)
    if not quiet:
        print(("PASS " if result.success else "FAIL ") + result.detail)
        for k, v in result.metrics.items():
            print(f"  {k}: {v}")
    if out:
        out.mkdir(parents=True, exist_ok=True)
        pick = np.linspace(0, len(snaps) - 1, min(frames, len(snaps))).astype(int)
        write_png(out / "hold_test_tube_sheet.png", np.ascontiguousarray(np.concatenate([snaps[i] for i in pick], axis=1)))
        big = mujoco.Renderer(model, 600, 800)
        c = mujoco.MjvCamera()
        c.lookat[:] = data.xpos[model.body("test_tube").id] + np.array([0, 0, 0.02])
        c.azimuth, c.elevation, c.distance = 150, -5, 0.30
        big.update_scene(data, c)
        write_png(out / "hold_test_tube_closeup.png", big.render())
        big.close()
    renderer.close()
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("verify_out"))
    ap.add_argument("--side", default="left")
    a = ap.parse_args()
    run(a.out, a.side)


if __name__ == "__main__":
    main()
