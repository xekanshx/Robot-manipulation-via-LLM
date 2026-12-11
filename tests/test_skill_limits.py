"""Skill limits: a learned skill's accepted measurements ("accepts" in index.json) are
checked from camera measurements before the skill moves anything."""
import json

import numpy as np
import pytest

from llm_policy_maker import learned_skills
from llm_policy_maker.agent.interpreter import Interpreter
from llm_policy_maker.learned_skills import check_accepts, describe_accepts

from tests.test_bindings import _sdk

SO101 = {"max": {"mass_g": 250}, "any_of": [{"max": {"width_m": 0.06}}, {"min": {"height_m": 0.03}}],
         "why": {"mass_g": "payload", "any_of": "too wide and too flat"}}


def test_check_accepts_rules():
    mug = {"width_m": 0.069, "height_m": 0.086, "length_m": 0.108, "mass_g": 150}
    phone = {"width_m": 0.074, "height_m": 0.008, "length_m": 0.156, "mass_g": 180}
    hammer = {"width_m": 0.019, "height_m": 0.151, "length_m": 0.081, "mass_g": 900}
    assert check_accepts(mug, SO101) == []                     # too wide, but tall enough to pinch the rim
    (why,) = check_accepts(phone, SO101)                       # too wide and too flat
    assert "74 mm is over the maximum 60 mm" in why and "8 mm is under the minimum 30 mm" in why
    assert check_accepts(hammer, SO101) == ["mass 900 g is over the maximum 250 g (payload)"]
    assert "unknown" in check_accepts(dict(mug, mass_g=None), SO101)[0]
    assert check_accepts(phone, None) == []
    with pytest.raises(ValueError):
        check_accepts(mug, {"max": {"colour": 1}})
    assert describe_accepts(SO101) == "mass <= 250 g, and footprint width <= 60 mm or height >= 30 mm"


def test_saved_limits_reject_before_moving(tmp_path, monkeypatch):
    """A saved skill with limits the object fails raises SkillRejected and the robot stays put;
    one whose limits it meets runs."""
    monkeypatch.setattr(learned_skills, "ROOT", tmp_path)
    src = "def nudge(name):\n    return observe()['tcp']['pos']\n"
    ver = {"task": "lift", "trials": 1, "passed": 1, "pass_rate": 1.0, "runs": []}
    learned_skills.save("nudge", src, "test", "nudge('x')", "lift", ver, robot="so101",
                        accepts={"max": {"width_m": 0.02}, "why": {"width_m": "test limit"}})
    env, sdk = _sdk("so101")
    try:
        m = sdk.measure(env.object_names[next(iter(env.object_names))])
        assert 0.035 < m["width_m"] < 0.045 and 0.055 < m["height_m"] < 0.065 and m["mass_g"] == 100
        q0 = env.data.qpos.copy()
        interp = Interpreter(sdk, library_source=learned_skills.library_source("so101"))
        out = interp.run(f"nudge({m['name']!r})")
        assert out["error"].startswith("SkillRejected: nudge on so101 can't handle")
        assert "over the maximum 20 mm (test limit)" in out["error"] and "Nothing was moved" in out["error"]
        assert np.array_equal(env.data.qpos, q0)
        index = json.loads((tmp_path / "so101" / "index.json").read_text())
        index["nudge"]["accepts"] = {"max": {"width_m": 0.06}}
        (tmp_path / "so101" / "index.json").write_text(json.dumps(index))
        interp = Interpreter(sdk, library_source=learned_skills.library_source("so101"))
        assert interp.run(f"nudge({m['name']!r})")["error"] is None
    finally:
        env.close()
