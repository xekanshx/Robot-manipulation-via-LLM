import json

import pytest

from llm_policy_maker import grasp_memory as GM
from llm_policy_maker import learned_skills


@pytest.fixture
def mem(tmp_path, monkeypatch):
    monkeypatch.setattr(GM, "PATH", tmp_path / "grasp_memory.jsonl")
    GM._CACHE.update(mtime=None, rows=[])
    return GM


HIGH_ON_DOME = {"width": 0.6, "offset": 0.2, "angle": 0.7, "overlap": 0.9, "height": 0.85, "taper": 0.7}
LOW_STRAIGHT = {"width": 0.5, "offset": 0.05, "angle": 1.0, "overlap": 1.0, "height": 0.3, "taper": 0.0}


def test_prior_learns_from_failures(mem):
    assert mem.prior("mouse", HIGH_ON_DOME) == 0.0          # no evidence yet
    for _ in range(3):
        mem.record("mouse", HIGH_ON_DOME, "slipped", "slipped on the test lift")
        mem.record("cube", LOW_STRAIGHT, "success")
    assert mem.prior("mouse", HIGH_ON_DOME) < -0.3
    assert mem.prior("mouse", LOW_STRAIGHT) > 0.1
    # another object with the same failing features is warned too, more weakly
    assert mem.prior("ball", HIGH_ON_DOME) < 0
    assert mem.prior("ball", HIGH_ON_DOME) > mem.prior("mouse", HIGH_ON_DOME)


def test_writes_off_and_refused_rows(mem):
    mem.record("cube", LOW_STRAIGHT, "success", writes=False)
    assert mem.load() == []
    mem.record("cube", LOW_STRAIGHT, "refused", "collision")
    assert mem.prior("cube", LOW_STRAIGHT) == 0.0             # refusals are not physics evidence
    with pytest.raises(ValueError):
        mem.record("cube", LOW_STRAIGHT, "wobbled")


def test_snapshot_freezes_memory_for_replays(mem):
    mem.record("cube", LOW_STRAIGHT, "success")
    rows, n = mem.snapshot("ep1")
    assert n == 1
    mem.record("cube", HIGH_ON_DOME, "slipped", extra={"episode": "ep1", "n_before": n})
    mem.record("cube", HIGH_ON_DOME, "success", extra={"episode": "ep1", "n_before": n})
    again, n2 = mem.snapshot("ep1")                            # the replay sees what the first run saw
    assert n2 == 1 and again == rows
    assert len(mem.snapshot("ep2")[0]) == 3                    # a new episode sees everything


def test_summary_and_lessons(mem):
    for _ in range(3):
        mem.record("mouse", HIGH_ON_DOME, "dropped", "fell out while lifted")
        mem.record("bottle", LOW_STRAIGHT, "success")
    text = mem.prompt_section()
    assert "mouse: 0/3 grasps held; most common failure: fell out while lifted" in text
    assert "higher wall lean at the grasp" in text
    assert mem.object_key("agent_box #2") == "agent_box"


def test_saved_pick_any_is_a_valid_skill():
    index = learned_skills.read_index()
    if "pick_any" not in index:
        pytest.skip("pick_any not saved")
    source = (learned_skills.ROOT / "pick_any.py").read_text(encoding="utf-8")
    learned_skills.check_source("pick_any", source)
    assert index["pick_any"]["verification"]["pass_rate"] >= learned_skills.MIN_PASS_RATE
