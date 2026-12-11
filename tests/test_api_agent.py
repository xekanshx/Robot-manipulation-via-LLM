"""Connect via API: credentials kept in memory, and the server-run API agent
(fake provider clients; no paid calls)."""
from __future__ import annotations

import json
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest
import trimesh

from llm_policy_maker import api_agent, app as app_module, bench, inference, learned_skills, llm_connect, uploads


def _box_glb(extents=(.04, .06, .04)) -> bytes:
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation((0, extents[1] / 2, 0))
    return trimesh.Scene(mesh).export(file_type="glb")


@pytest.fixture
def table(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(inference, "ROOT", tmp_path / "inference")
    monkeypatch.setattr(llm_connect, "_CONN", None)
    # No saved skills here: an Inference command then skips the planner (tests/test_planner.py)
    # and goes straight to the step-by-step agent these tests exercise.
    monkeypatch.setattr(learned_skills, "ROOT", tmp_path / "skills")
    box = uploads.save_upload(_box_glb(), "cube", 60, 100)
    return bench.add_instance(box["id"])


# ------------------------------------------------------------ fake clients
class _Item(SimpleNamespace):
    """A Responses output item: attribute access plus model_dump like the SDK's."""

    def model_dump(self, **_):
        return {k: ([vars(c) for c in v] if k == "content" else v) for k, v in vars(self).items()}


class FakeOpenAI:
    """responses.create replaying scripted function calls (each turn: reasoning, text, call)."""

    def __init__(self, calls, usage=(1000, 100, 0)):
        self.calls, self.usage, self.requests = list(calls), usage, []
        self.responses = self

    def create(self, **kwargs):
        self.requests.append(kwargs)
        n = len(self.requests)
        u = SimpleNamespace(input_tokens=self.usage[0], output_tokens=self.usage[1],
                            input_tokens_details=SimpleNamespace(cached_tokens=self.usage[2]))
        reasoning = _Item(type="reasoning", id=f"rs_{n}", encrypted_content=f"enc{n}", summary=[])
        text = lambda s: _Item(type="message", role="assistant", id=f"msg_{n}",
                               content=[SimpleNamespace(type="output_text", text=s)])
        if not self.calls:
            return SimpleNamespace(output=[reasoning, text("All done.")], usage=u, incomplete_details=None)
        name, args = self.calls.pop(0)
        call = _Item(type="function_call", id=f"fc_{n}", call_id=f"call_{n}", name=name, arguments=json.dumps(args))
        return SimpleNamespace(output=[reasoning, text(f"step {n}"), call], usage=u, incomplete_details=None)


class _Stream:
    def __init__(self, response):
        self.response = response

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self.response


class FakeAnthropic:
    """beta.messages.stream replaying scripted tool_use blocks."""

    def __init__(self, calls, usage=(1000, 100)):
        self.calls, self.usage, self.requests = list(calls), usage, []
        self.beta = SimpleNamespace(messages=self)

    def stream(self, **kwargs):
        self.requests.append(kwargs)
        u = SimpleNamespace(input_tokens=self.usage[0], output_tokens=self.usage[1],
                            cache_read_input_tokens=0, cache_creation_input_tokens=0)
        if not self.calls:
            return _Stream(SimpleNamespace(content=[SimpleNamespace(type="text", text="Finished.")],
                                           stop_reason="end_turn", stop_details=None, usage=u))
        name, args = self.calls.pop(0)
        block = SimpleNamespace(type="tool_use", id=f"tu_{len(self.requests)}", name=name, input=args)
        return _Stream(SimpleNamespace(content=[block], stop_reason="tool_use", stop_details=None, usage=u))


# ------------------------------------------------------------- connecting
def test_connect_keeps_the_key_server_side(table, monkeypatch):
    monkeypatch.setattr(llm_connect, "_validate", lambda conn: None)
    client = TestClient(app_module.app)
    first = client.get("/api/llm").json()
    assert first["connected"] is False
    # The form's dropdowns: each provider lists its own models, and every one has a price.
    providers = {p["id"]: p for p in first["options"]["providers"]}
    assert set(providers) == {"anthropic", "openai", "bedrock"}
    for p in providers.values():
        ids = [m["id"] for m in p["models"]]
        assert p["default_model"] in ids and all(m["label"] for m in p["models"])
        assert all(llm_connect.known_price(i) for i in ids)
    assert providers["openai"]["default_model"] == "gpt-6.2-astra"
    assert "gpt-6.2-sol" in [m["id"] for m in providers["openai"]["models"]]
    assert "gpt-6.2-sol" not in [m["id"] for m in providers["anthropic"]["models"]]

    sent = client.post("/api/inference/commands", json={"text": "pick up the cube", "robot": "franka_panda",
                                                        "scene": "upload_bench", "agent": "api"})
    assert sent.status_code == 409  # nothing connected yet

    key = "sk-test-0123456789abcdef"
    out = client.post("/api/llm/connect", json={"provider": "anthropic", "api_key": key, "max_cost_usd": 2})
    assert out.status_code == 200, out.text
    body = out.json()
    assert body["connected"] and body["model"] == "claude-opus-5-5" and body["key_hint"] == "…cdef"
    assert body["price_in"] == 4.0 and body["max_cost_usd"] == 2
    status = client.get("/api/llm").text
    assert key not in status and key not in out.text
    assert llm_connect.current().secrets["api_key"] == key

    assert client.post("/api/llm/disconnect").json() == {"connected": False}
    assert llm_connect.current() is None


def test_connect_rejects_bad_input(table):
    with pytest.raises(llm_connect.ConnectError, match="API key"):
        llm_connect.connect("openai", api_key=" ", validate=False)
    with pytest.raises(llm_connect.ConnectError, match="isn't one of the OpenAI models"):
        llm_connect.connect("openai", api_key="sk-abcdefgh", model="some-new-model", validate=False)
    with pytest.raises(llm_connect.ConnectError, match="isn't one of"):  # right model, wrong provider
        llm_connect.connect("openai", api_key="sk-abcdefgh", model="claude-opus-5-5", validate=False)
    with pytest.raises(llm_connect.ConnectError, match="access key"):
        llm_connect.connect("bedrock", aws_access_key_id="AKIA123", validate=False)
    ok = llm_connect.connect("openai", api_key="sk-abcdefgh", model="gpt-6.1-terra", validate=False)
    assert (ok["price_in"], ok["price_out"]) == (1.0, 5.0)  # price comes from the model, not the form
    assert llm_connect.current().prices.cache_read == 0.05  # OpenAI's listed cached-input rate
    aws = llm_connect.connect("bedrock", aws_profile="mujoco-sim", validate=False)
    assert aws["model"] == "anthropic.claude-opus-5-5" and aws["key_hint"] == "profile mujoco-sim"


def test_bad_credentials_get_a_clear_message(table):
    with pytest.raises(llm_connect.ConnectError, match="no AWS profile"):
        llm_connect.connect("bedrock", aws_profile="no-such-profile-xyz")


# ------------------------------------------------------------- the agent
def test_openai_agent_drives_the_sim_and_replays(table):
    llm_connect.connect("openai", api_key="sk-abcdefgh", model="gpt-6.2-sol", validate=False)
    cmd = inference.create_command("look at the cube", "franka_panda", "upload_bench", "infer",
                                   agent="api", llm={"provider": "openai", "model": "gpt-6.2-sol"})
    assert cmd["status"] == "running" and cmd["agent"] == "api"
    assert inference.wait(timeout_s=0) is None  # the Claude Code watcher never claims API commands

    fake = FakeOpenAI([("run_python", {"code": "print(len(objects())); show(rgb('cam_left')); hold(0.5)"}),
                       ("run_python", {"code": "done(True, 'looked at it')"})])
    done = api_agent.run(cmd["id"], client=fake)
    session = json.loads((inference.session_dir(cmd["id"]) / "session.json").read_text(encoding="utf-8"))
    assert [s["error"] for s in session["steps"]] == [None, None]
    assert done["status"] == "done", done["result"]
    assert "looked at it" in done["result"]["summary"] and "2 turns" in done["result"]["summary"]
    assert done["result"]["frames"] == 10  # 0.5 s at 20 Hz, replayed from the recorded steps
    assert done["progress"]["turns"] == 2
    assert done["progress"]["cost_usd"] == pytest.approx(2 * (1000 * 2 + 100 * 10) / 1e6)
    assert [m["text"] for m in done["messages"] if m["role"] == "assistant"][:2] == ["step 1", "step 2"]

    first = fake.requests[0]  # Responses API: GPT-6.x only calls tools there
    assert first["model"] == "gpt-6.2-sol" and first["reasoning"] == {"effort": "high"}
    assert first["store"] is False and first["include"] == ["reasoning.encrypted_content"]
    assert first["tools"][0]["name"] == "run_python" and first["tools"][0]["strict"] is True
    assert first["instructions"]  # the system prompt
    user = first["input"][0]["content"]
    assert "look at the cube" in user[0]["text"] and "cube" in user[0]["text"]
    assert any(part["type"] == "input_image" for part in user)  # initial camera views
    second = fake.requests[1]["input"]
    # The first turn's output items come back unchanged and in order, reasoning included.
    assert [i.get("type") for i in second[1:4]] == ["reasoning", "message", "function_call"]
    assert second[1]["encrypted_content"] == "enc1"
    out = next(i for i in second if i.get("type") == "function_call_output")
    assert out["call_id"] == "call_1" and "sim time used" in out["output"]
    assert second[-1]["role"] == "user" and second[-1]["content"][1]["type"] == "input_image"  # show() image


def test_anthropic_agent_stops_at_the_cost_cap(table):
    llm_connect.connect("anthropic", api_key="sk-ant-abcdefgh", max_cost_usd=0.01, validate=False)
    cmd = inference.create_command("lift the cube", "franka_panda", "upload_bench", "infer", agent="api")
    fake = FakeAnthropic([("run_python", {"code": "hold(0.1)"}), ("run_python", {"code": "hold(0.1)"})],
                         usage=(2000, 500))
    done = api_agent.run(cmd["id"], client=fake)
    assert len(fake.requests) == 1  # 2000 in + 500 out on Opus 5.5 = $0.018, over the $0.01 cap
    req = fake.requests[0]
    assert req["model"] == "claude-opus-5-5" and req["thinking"] == {"type": "adaptive"}
    assert req["output_config"] == {"effort": "high"} and req["fallbacks"] == "default"
    assert req["tools"][0]["strict"] is True
    assert done["status"] == "failed" and "cost cap" in done["result"]["summary"]


def test_learn_mode_verifies_and_saves_through_tools(table, tmp_path, monkeypatch):
    monkeypatch.setattr(learned_skills, "ROOT", tmp_path / "skills")
    fake_result = {"task": "lift", "trials": 10, "passed": 9, "pass_rate": 0.9, "seed": 0,
                   "runs": [{"dx_m": 0, "dy_m": 0, "yaw_deg": 0, "success": True, "reason": "lifted",
                             "metrics": {}, "error": None, "sim_s": 3.0}] * 9
                   + [{"dx_m": .05, "dy_m": 0, "yaw_deg": 30, "success": False, "reason": "dropped",
                       "metrics": {}, "error": None, "sim_s": 3.0}]}
    monkeypatch.setattr(learned_skills, "verify", lambda *a, **k: fake_result)
    llm_connect.connect("anthropic", api_key="sk-ant-abcdefgh", validate=False)
    cmd = inference.create_command("learn to lift the cube", "franka_panda", "upload_bench", "learn", agent="api")
    source = "def lift_it(name):\n    return name\n"
    fake = FakeAnthropic([
        ("run_python", {"code": "hold(0.2)"}),
        ("verify_skill", {"source": source, "call": "lift_it('cube')", "target": table["iid"],
                          "task": "lift", "receiver": ""}),
        ("save_skill", {"name": "lift_it", "doc": "Lifts the named object."}),
        ("run_python", {"code": "done(True, 'learned lift_it')"}),
    ])
    done = api_agent.run(cmd["id"], client=fake)
    assert {t["name"] for t in fake.requests[0]["tools"]} == {"run_python", "verify_skill", "save_skill"}
    assert "LEARN MODE" in fake.requests[0]["system"]
    tool_result = fake.requests[2]["messages"][-1]["content"][0]
    assert tool_result["type"] == "tool_result" and "9/10 passed" in tool_result["content"][0]["text"]
    assert done["status"] == "done" and done["saved_skill"] == "lift_it", done["result"]
    assert (tmp_path / "skills" / "lift_it.py").read_text(encoding="utf-8") == source


def test_api_run_without_connection_closes_the_command(table):
    cmd = inference.create_command("lift the cube", "franka_panda", "upload_bench", "infer", agent="api")
    done = api_agent.run(cmd["id"], client=FakeAnthropic([]))
    assert done["status"] == "failed" and "disconnected" in done["result"]["summary"]
