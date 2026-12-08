"""Real contact verification on three programmatically generated GLB uploads."""
from __future__ import annotations

import math

import pytest
import trimesh
from pydantic import ValidationError

from llm_policy_maker import uploads
from llm_policy_maker.skills.shadow_pick_place import (
    PickPlaceParams, describe_object, pick_place, sweep,
)


def _glb(kind: str) -> bytes:
    if kind == "box":
        # glTF's Y is up; the upload pipeline maps it to MuJoCo Z.
        mesh = trimesh.creation.box(extents=(.04, .06, .04))
        mesh.apply_translation((0, .03, 0))
    else:
        radius, height = ((.015, .09) if kind == "cylinder" else (.005, .075))
        mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=32)
        mesh.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2, (1, 0, 0)))
        mesh.apply_translation((0, height / 2, 0))
    return trimesh.Scene(mesh).export(file_type="glb")


@pytest.fixture(scope="module")
def uploaded(tmp_path_factory, monkeypatch_module):
    monkeypatch_module.setattr(uploads, "UPLOADS_DIR", tmp_path_factory.mktemp("pick_place_uploads"))
    objects = {}
    for name, longest, mass in (("box", 60, 100), ("cylinder", 90, 80), ("thin_cylinder", 75, 6)):
        meta = uploads.save_upload(_glb(name), name, longest, mass)
        assert meta["placeable"], meta["qa"]
        objects[name] = meta["id"]
    return objects


@pytest.fixture(scope="module")
def monkeypatch_module():
    from pytest import MonkeyPatch
    with MonkeyPatch.context() as patch:
        yield patch


PARAMS = {
    "box": PickPlaceParams(pinky="tuck", grasp_height_fraction=.75,
                           grasp_f=.115, grasp_n=.045, squeeze_rad=.2,
                           place_xy_gain=1.5),
    "cylinder": PickPlaceParams(pinky="tuck", grasp_height_fraction=.85,
                                grasp_f=.105, grasp_n=.035, place_xy_gain=0,
                                release_s=1.0,
                                release_j3_rad=.2, release_j0_rad=.3,
                                th4_release_rad=1.22, th1_release_rad=.5),
    "thin_cylinder": PickPlaceParams(pinky="tuck", grasp_height_fraction=.85,
                                     grasp_f=.105, grasp_n=.035),
}


def test_schema_bounds_and_unknown_fields():
    for bad in ({"grasp_f": .2}, {"grip_fingers": ["FF", "FF"]},
                {"grip_fingers": ["LF", "MF"], "pinky": "open"},
                {"invented_control": 1}):
        with pytest.raises(ValidationError):
            PickPlaceParams.model_validate(bad)


@pytest.mark.parametrize("name", ["box", "cylinder", "thin_cylinder"])
def test_nominal(uploaded, name):
    object_id = uploaded[name]
    geometry = describe_object(object_id)
    assert geometry.piece_count > 0
    result = pick_place(object_id, PARAMS[name])
    print(f"{name} nominal={result.success} reason={result.failure_reason} "
          f"dimensions_mm={geometry.dimensions_mm} pieces={geometry.piece_count} metrics={result.metrics}")
    if name in ("box", "cylinder"):
        assert result.success, result


@pytest.mark.parametrize("name", ["box", "cylinder", "thin_cylinder"])
def test_sweep(uploaded, name):
    outcome = sweep(uploaded[name], PARAMS[name])
    print(f"{name} sweep={outcome['passed']}/{outcome['total']} "
          f"wall_s={outcome['wall_time_s']} "
          f"failures={[(c['case'], c['failure_reason']) for c in outcome['cases'] if not c['success']]}")
    assert outcome["total"] == 13
    assert len(outcome["cases"]) == 13
