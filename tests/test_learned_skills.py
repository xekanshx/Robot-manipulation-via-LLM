"""Learned skills: save rules, randomized layouts, loading into sessions."""
import random

import pytest

from llm_policy_maker import learned_skills

SRC = "def pick_up(name):\n    return name\n"


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(learned_skills, "ROOT", tmp_path / "learned_skills")
    return tmp_path / "learned_skills"


def _verification(passed, trials=10):
    return {"task": "lift", "trials": trials, "passed": passed, "pass_rate": passed / trials, "runs": []}


def test_source_must_be_one_named_function():
    with pytest.raises(ValueError):
        learned_skills.check_source("pick_up", "def other():\n    pass\n")
    with pytest.raises(ValueError):
        learned_skills.check_source("pick_up", SRC + "x = 1\n")
    with pytest.raises(ValueError):
        learned_skills.check_source("Bad-Name", SRC)
    learned_skills.check_source("pick_up", SRC)


def test_save_needs_passing_verification(store):
    with pytest.raises(ValueError, match="below"):
        learned_skills.save("pick_up", SRC, "doc", "pick_up('cube')", "lift", _verification(7))
    assert not (store / "pick_up.py").exists()
    learned_skills.save("pick_up", SRC, "Lift a small box", "pick_up('cube')", "lift", _verification(9))
    assert [s["name"] for s in learned_skills.list_skills()] == ["pick_up"]
    ns = {}
    exec(learned_skills.library_source(), ns)
    assert ns["pick_up"]("cube") == "cube"


def test_skills_are_per_robot(store):
    learned_skills.save("pick_up", SRC, "Lift a small box", "pick_up('cube')", "lift", _verification(9))
    assert learned_skills.read_index()["pick_up"]["robot"] == "franka_panda"
    assert [s["name"] for s in learned_skills.list_skills("franka_panda")] == ["pick_up"]
    assert learned_skills.list_skills("so101") == []
    assert [s["name"] for s in learned_skills.list_skills()] == ["pick_up"]


def test_saved_skills_all_belong_to_the_panda():
    index = learned_skills.read_index()
    assert index and all(meta.get("robot") == "franka_panda" for meta in index.values())


def test_learned_skills_in_prompt(store):
    from llm_policy_maker.agent.prompts import system_prompt
    from llm_policy_maker.agent.tasks import make_task

    assert "Learned skills" not in system_prompt(make_task("lift"), 30)
    learned_skills.save("pick_up", SRC, "Lift a small box", "pick_up('cube')", "lift", _verification(10))
    assert "pick_up('cube'): Lift a small box (verified 10/10" in system_prompt(make_task("lift"), 30)


def test_randomized_bench_keeps_clear_of_others():
    bench = [
        {"iid": "t", "placement": {"size_mm": 60, "x_mm": 0, "y_mm": 0},
         "settled": {"pos": [0.0, 0.0, 0.77], "quat": [1, 0, 0, 0]}},
        {"iid": "o", "placement": {"size_mm": 100, "x_mm": 60, "y_mm": 0},
         "settled": {"pos": [0.06, 0.0, 0.78], "quat": [1, 0, 0, 0]}},
    ]
    rng = random.Random(1)
    for _ in range(30):
        out, offset = learned_skills.randomized_bench(bench, "t", rng)
        pos = next(i for i in out if i["iid"] == "t")["settled"]["pos"]
        assert ((pos[0] - 0.06) ** 2 + pos[1] ** 2) ** 0.5 >= 0.03 + 0.05 + learned_skills.GAP_M - 1e-9
        assert pos[2] == 0.77 and abs(offset["yaw_deg"]) <= learned_skills.YAW_DEG
    assert bench[0]["settled"]["pos"] == [0.0, 0.0, 0.77]  # input untouched
