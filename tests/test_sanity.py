"""Plausibility warnings after a Drop (llm_policy_maker/sanity.py)."""
from __future__ import annotations

import pytest
import trimesh

from llm_policy_maker import uploads
from llm_policy_maker.robots import build
from llm_policy_maker.sanity import instance_warnings, proxy_volume_m3
from llm_policy_maker.uploads import Placement


@pytest.fixture(scope="module")
def box_id(tmp_path_factory):
    original = uploads.UPLOADS_DIR
    uploads.UPLOADS_DIR = tmp_path_factory.mktemp("sanity_uploads")
    try:
        mesh = trimesh.creation.box(extents=(.04, .06, .04))
        mesh.apply_translation((0, .03, 0))
        meta = uploads.save_upload(trimesh.Scene(mesh).export(file_type="glb"), "agent_box", 60, 100)
        yield meta["id"]
    finally:
        uploads.UPLOADS_DIR = original


def _warnings(object_id, robot="franka_panda", **placement):
    p = {"x_mm": -200.0, "y_mm": 100.0, "size_mm": 60.0, "mass_g": None, **placement}
    inst = {"iid": "0123abcd", "object_id": object_id,
            "placement": Placement.model_validate(p).model_dump(), "settled": None}
    model, data, _ = build(robot, "upload_bench", bench=[inst])
    return model, instance_warnings(model, data, robot, "bench_0123abcd")


def test_volume_and_plausible_box(box_id):
    model, warnings = _warnings(box_id)
    assert proxy_volume_m3(model, model.body("bench_0123abcd").id) == pytest.approx(.04 * .06 * .04, rel=0.05)
    assert warnings == []


def test_implausible_mass_payload_and_reach(box_id):
    _, heavy = _warnings(box_id, mass_g=9000)  # 9 kg in 96 cm3
    assert any("denser than any solid" in w for w in heavy)
    assert any("payload" in w for w in heavy)
    _, light = _warnings(box_id, mass_g=0.5)
    assert any("lighter than foam" in w for w in light)
    _, far = _warnings(box_id, x_mm=300.0)
    assert any("top-down reach" in w for w in far)
    # Robots without a profile for payload or reach still get the density check only.
    _, shadow = _warnings(box_id, robot="shadow_hand_x2", x_mm=300.0, mass_g=9000)
    assert any("denser" in w for w in shadow) and not any("reach" in w or "payload" in w for w in shadow)
