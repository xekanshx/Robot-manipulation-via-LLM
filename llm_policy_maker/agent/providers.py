"""One tool-calling turn, the same shape for Anthropic, Bedrock and OpenAI.

The API agent (llm_policy_maker/api_agent.py) keeps a provider-neutral,
append-only history:

    {"role": "user", "text": str, "images": [base64 png, ...]}
    {"role": "assistant", "native": <provider's own assistant message>, "tool_calls": [...]}
    {"role": "tool", "results": [{"id", "text", "is_error", "images"}]}

Each adapter turns that into its provider's request. Assistant turns are
passed back exactly as the provider returned them (Anthropic thinking blocks
must come back unchanged).
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import json


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict | None  # None: the arguments were not valid JSON
    raw: str = ""


@dataclass
class Turn:
    stop: str  # tool_use | end_turn | max_tokens | refusal
    text: str
    tool_calls: list[ToolCall]
    usage: dict  # input, output, cache_read, cache_write (tokens)
    native: object = None
    detail: str = ""  # refusal category etc.


@dataclass
class ToolSpec:
    name: str
    description: str
    properties: dict
    required: list[str] = field(default_factory=list)

    def schema(self) -> dict:
        return {"type": "object", "properties": self.properties, "required": self.required or list(self.properties),
                "additionalProperties": False}


class ProviderError(RuntimeError):
    """The API call failed; the message is safe to show in the chat."""


# --------------------------------------------------------------- Anthropic
class AnthropicAdapter:
    """First-party API (server-side refusal fallback) or Bedrock Mantle
    (client-side fallback middleware, already on the client)."""

    def __init__(self, client, model: str, effort: str, bedrock: bool = False):
        self.client, self.model, self.effort, self.bedrock = client, model, effort, bedrock

    def session(self):
        if self.bedrock:
            from anthropic.lib.middleware import BetaFallbackState
            return BetaFallbackState()
        return nullcontext()

    @staticmethod
    def _image(b64: str) -> dict:
        return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}}

    def _messages(self, history: list[dict]) -> list[dict]:
        out = []
        for h in history:
            if h["role"] == "user":
                out.append({"role": "user", "content": [*map(self._image, h["images"]),
                                                        {"type": "text", "text": h["text"]}]})
            elif h["role"] == "assistant":
                out.append({"role": "assistant", "content": h["native"]})
            else:
                out.append({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": r["id"], "is_error": r["is_error"],
                     "content": [{"type": "text", "text": r["text"] or "(no output)"}, *map(self._image, r["images"])]}
                    for r in h["results"]]})
        return out

    def turn(self, system: str, history: list[dict], tools: list[ToolSpec]) -> Turn:
        import anthropic

        kwargs = dict(model=self.model, system=system, messages=self._messages(history),
                      tools=[{"name": t.name, "description": t.description, "input_schema": t.schema(),
                              "strict": True, "eager_input_streaming": True} for t in tools],
                      tool_choice={"type": "auto"}, max_tokens=64000, thinking={"type": "adaptive"},
                      output_config={"effort": self.effort}, cache_control={"type": "ephemeral"})
        if not self.bedrock:
            kwargs.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        try:
            with self.client.beta.messages.stream(**kwargs) as stream:
                response = stream.get_final_message()
        except anthropic.AuthenticationError as exc:
            raise ProviderError("the API key was rejected") from exc
        except anthropic.RateLimitError as exc:
            raise ProviderError("rate limited by the API; try again shortly") from exc
        except anthropic.APIStatusError as exc:
            raise ProviderError(f"API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise ProviderError("couldn't reach the API") from exc
        u = response.usage
        usage = {"input": int(getattr(u, "input_tokens", 0) or 0), "output": int(getattr(u, "output_tokens", 0) or 0),
                 "cache_read": int(getattr(u, "cache_read_input_tokens", 0) or 0),
                 "cache_write": int(getattr(u, "cache_creation_input_tokens", 0) or 0)}
        calls, texts = [], []
        for block in response.content:
            kind = getattr(block, "type", None)
            if kind == "text":
                texts.append(block.text)
            elif kind == "tool_use":
                calls.append(ToolCall(block.id, block.name, block.input if isinstance(block.input, dict) else None))
        stop = response.stop_reason
        detail = ""
        if stop == "refusal":
            sd = getattr(response, "stop_details", None)
            detail = getattr(sd, "category", None) or ""
        elif stop not in ("tool_use", "max_tokens"):
            stop = "tool_use" if calls else "end_turn"
        return Turn(stop, "\n".join(t for t in texts if t.strip()), calls, usage, response.content, detail)


# ------------------------------------------------------------------ OpenAI
class OpenAIAdapter:
    """OpenAI Responses API with function tools (GPT-6.x models need Responses
    for tool calling; Chat Completions refuses tools on them). Stateless:
    store=False, and each turn's output items (reasoning included, with its
    encrypted content) go back unchanged in the next input. A function result
    carries text; camera images from the tool calls follow in one user message."""

    def __init__(self, client, model: str, effort: str):
        self.client, self.model, self.effort = client, model, effort

    def session(self):
        return nullcontext()

    @staticmethod
    def _image(b64: str) -> dict:
        return {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"}

    def _input(self, history: list[dict]) -> list[dict]:
        out = []
        for h in history:
            if h["role"] == "user":
                out.append({"role": "user", "content": [{"type": "input_text", "text": h["text"]},
                                                        *map(self._image, h["images"])]})
            elif h["role"] == "assistant":
                out.extend(h["native"])  # the turn's output items, in order
            else:
                images = []
                for r in h["results"]:
                    text = r["text"] or "(no output)"
                    out.append({"type": "function_call_output", "call_id": r["id"],
                                "output": ("ERROR\n" if r["is_error"] else "") + text})
                    images += r["images"]
                if images:
                    out.append({"role": "user", "content": [
                        {"type": "input_text", "text": "Images returned by the tool calls above:"},
                        *map(self._image, images)]})
        return out

    def turn(self, system: str, history: list[dict], tools: list[ToolSpec]) -> Turn:
        import openai

        try:
            response = self.client.responses.create(
                model=self.model, instructions=system, input=self._input(history),
                tools=[{"type": "function", "name": t.name, "description": t.description,
                        "parameters": t.schema(), "strict": True} for t in tools],
                tool_choice="auto", reasoning={"effort": self.effort}, max_output_tokens=32000,
                store=False, include=["reasoning.encrypted_content"])
        except openai.AuthenticationError as exc:
            raise ProviderError("the API key was rejected") from exc
        except openai.RateLimitError as exc:
            raise ProviderError("rate limited by the API (or out of credit); try again shortly") from exc
        except openai.APIStatusError as exc:
            raise ProviderError(f"API error {exc.status_code}: {exc.message}") from exc
        except openai.APIConnectionError as exc:
            raise ProviderError("couldn't reach the API") from exc

        u = response.usage
        details = getattr(u, "input_tokens_details", None)
        cached = int(getattr(details, "cached_tokens", 0) or 0)
        written = int(getattr(details, "cache_write_tokens", 0) or 0)
        usage = {"input": max(0, int(getattr(u, "input_tokens", 0) or 0) - cached - written),
                 "output": int(getattr(u, "output_tokens", 0) or 0), "cache_read": cached, "cache_write": written}
        calls, texts, refusal = [], [], ""
        for item in response.output or []:
            if item.type == "function_call":
                raw = item.arguments or ""
                try:
                    args = json.loads(raw)
                    args = args if isinstance(args, dict) else None
                except json.JSONDecodeError:
                    args = None
                calls.append(ToolCall(item.call_id, item.name, args, raw))
            elif item.type == "message":
                for part in item.content or []:
                    if part.type == "output_text":
                        texts.append(part.text)
                    elif part.type == "refusal":
                        refusal = part.refusal or "refused"
        native = [item.model_dump(mode="json", exclude_none=True) for item in response.output or []]
        reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
        if refusal or reason == "content_filter":
            stop = "refusal"
        elif reason == "max_output_tokens":
            stop = "max_tokens"
        else:
            stop = "tool_use" if calls else "end_turn"
        return Turn(stop, "\n".join(texts).strip(), calls, usage, native, detail=refusal)


def adapter_for(conn, client=None):
    """conn: llm_connect.Connection. `client` overrides the real SDK client (tests)."""
    from llm_policy_maker.llm_connect import make_client

    client = client if client is not None else make_client(conn)
    if conn.provider == "openai":
        return OpenAIAdapter(client, conn.model, conn.effort)
    return AnthropicAdapter(client, conn.model, conn.effort, bedrock=conn.provider == "bedrock")
