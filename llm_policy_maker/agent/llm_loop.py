"""Manual append-only Anthropic Messages tool loop, with an offline fake."""
from __future__ import annotations

from dataclasses import dataclass
import time
from types import SimpleNamespace

import anthropic
from anthropic import AnthropicBedrockMantle
from anthropic.lib.middleware import BetaFallbackState, BetaRefusalFallbackMiddleware
from contextlib import nullcontext

from .prompts import system_prompt

PRICES = {"input": 4.0, "output": 20.0, "cache_read": .20, "cache_write": 5.0}  # Opus 5.5 $/MTok; cache write = 1.25x input
TOOL = {"name": "run_python", "description": "Execute Python against the live local robot SDK.",
        "strict": True, "eager_input_streaming": True,
        "input_schema": {"type": "object", "properties": {"code": {"type": "string"}},
                         "required": ["code"], "additionalProperties": False}}


def bedrock_client(aws_profile="mujoco-sim", aws_region="us-east-1",
                   fallback_model="anthropic.claude-opus-4-8", **kwargs):
    """Construct a Mantle client; credentials are resolved by the named AWS profile."""
    middleware = ([BetaRefusalFallbackMiddleware([{"model": fallback_model}], betas=())]
                  if fallback_model else [])
    return AnthropicBedrockMantle(aws_profile=aws_profile, aws_region=aws_region,
                                 middleware=middleware, **kwargs)


def request_kwargs(model, prompt, history, effort):
    return dict(model=model, system=prompt, messages=history, tools=[TOOL],
                tool_choice={"type": "auto"}, max_tokens=64000,
                thinking={"type": "adaptive"}, output_config={"effort": effort},
                cache_control={"type": "ephemeral"})


@dataclass
class LoopResult:
    turns: int
    cost: float
    reason: str
    transcript: list


class _FakeStream:
    def __init__(self, response):
        self.response = response
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False
    def get_final_message(self):
        return self.response


class FakeClient:
    """Replay code strings as tool-use turns with the Messages stream shape."""
    def __init__(self, codes):
        self.codes = iter(codes)
        self.messages = self
        self.beta = SimpleNamespace(messages=self)
        self.requests = []
    def stream(self, **kwargs):
        self.requests.append(kwargs)
        try:
            code = next(self.codes)
        except StopIteration:
            return _FakeStream(SimpleNamespace(content=[], stop_reason="end_turn", stop_details=None,
                         usage=SimpleNamespace(input_tokens=0, output_tokens=0, cache_read_input_tokens=0)))
        block = SimpleNamespace(type="tool_use", id=f"fake_{len(self.requests)}", name="run_python",
                                input={"code": code})
        return _FakeStream(SimpleNamespace(content=[block], stop_reason="tool_use", stop_details=None,
                         usage=SimpleNamespace(input_tokens=100, output_tokens=50, cache_read_input_tokens=0)))


def run_loop(client, interpreter, task, *, model="anthropic.claude-opus-5-5", effort="high",
             max_turns=30, max_wall_seconds=900, prices=None, fallback=True):
    """Run streamed tool turns; never alter historical assistant content."""
    prices = prices or PRICES
    sdk = interpreter.sdk
    notes_path = sdk.memory_dir/"notes.md"
    notes = notes_path.read_text(encoding="utf-8") if notes_path.exists() else ""
    prompt = system_prompt(task, sdk.env.max_sim_seconds, notes)
    history = [{"role": "user", "content": task.instruction}]
    transcript = []
    cost = 0.0
    started = time.monotonic()
    reason = "max turns"
    fallback_state = BetaFallbackState() if fallback else nullcontext()
    with fallback_state:
      for turn in range(max_turns):
        if time.monotonic()-started > max_wall_seconds:
            reason = "wall time exhausted"
            break
        if sdk.env.remaining <= 0:
            reason = "simulation budget exhausted"
            break
        kwargs = request_kwargs(model, prompt, history, effort)
        endpoint = client.beta.messages if fallback else client.messages
        try:
            with endpoint.stream(**kwargs) as stream:
                response = stream.get_final_message()
        except anthropic.RateLimitError as exc:
            reason = f"rate limit: {exc}"
            break
        except anthropic.APIStatusError as exc:
            reason = f"API status {exc.status_code}: {exc}"
            break
        except anthropic.APIConnectionError as exc:
            reason = f"API connection: {exc}"
            break
        usage = response.usage
        counts = {key: int(getattr(usage, key, 0) or 0) for key in
                  ("input_tokens", "output_tokens", "cache_read_input_tokens",
                              "cache_creation_input_tokens")}
        cost += (counts["input_tokens"]*prices["input"] + counts["output_tokens"]*prices["output"]
                 + counts["cache_read_input_tokens"]*prices["cache_read"]
                 + counts["cache_creation_input_tokens"]*prices.get("cache_write", prices["input"]*1.25))/1e6
        entry = {"turn": turn+1, "usage": counts, "codes": [], "results": [],
                 "stop_reason": response.stop_reason}
        transcript.append(entry)
        history.append({"role": "assistant", "content": response.content})
        if response.stop_reason == "refusal":
            entry["stop_details"] = str(getattr(response, "stop_details", None))
            reason = "refusal"
            break
        if response.stop_reason == "max_tokens":
            reason = "max_tokens error"
            break
        if response.stop_reason == "end_turn":
            reason = "done" if sdk.done_decision is not None else "end_turn without done"
            break
        results = []
        for block in response.content:
            if getattr(block, "type", None) != "tool_use":
                continue
            payload = block.input
            if block.name != "run_python" or not isinstance(payload, dict) or not isinstance(payload.get("code"), str) or set(payload) != {"code"}:
                result = {"stdout": "", "error": "invalid run_python input: expected {code: string}", "images": []}
            else:
                entry["codes"].append(payload["code"])
                result = interpreter.run(payload["code"])
            entry["results"].append({"stdout": result["stdout"], "error": result["error"]})
            content = [{"type": "text", "text": result["stdout"] +
                        ("\nERROR: "+result["error"] if result["error"] else "")}] + result["images"]
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "is_error": result["error"] is not None, "content": content})
        if results:
            history.append({"role": "user", "content": results})
        if sdk.done_decision is not None:
            reason = "done"
            break
    return LoopResult(len(transcript), cost, reason, transcript)
