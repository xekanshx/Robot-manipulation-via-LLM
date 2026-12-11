"""Connect via API: the LLM credentials the browser enters in the sidebar.

User decisions (2026-12-11): providers Anthropic, OpenAI and AWS Bedrock;
the key is kept in this server process's memory only (never written to disk,
never sent back to the browser; re-enter it after a restart); the Inference
and Learn panels use it only when their agent switch is set to "API"; every
command stops once its running cost passes the cap (default $5).

Connecting checks the credentials with a free call (Anthropic/OpenAI:
retrieve the chosen model; Bedrock: STS GetCallerIdentity), never a paid one.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import threading

PROVIDERS = ("anthropic", "openai", "bedrock")
PROVIDER_LABELS = {"anthropic": "Anthropic", "openai": "OpenAI", "bedrock": "AWS Bedrock"}
EFFORTS = ("low", "medium", "high")
DEFAULT_MODEL = {"anthropic": "claude-opus-5-5", "openai": "gpt-6.2-astra", "bedrock": "anthropic.claude-opus-5-5"}
DEFAULT_MAX_COST_USD = 5.0
# Refusal fallback model (Anthropic models only; Bedrock uses the client-side middleware).
BEDROCK_FALLBACK_MODEL = "anthropic.claude-opus-4-8"

# $/MTok (input, output[, cached input]), used for the cost cap. Anthropic:
# first-party prices (Bedrock bills separately and may differ). OpenAI:
# developers.openai.com/api/docs/pricing, Standard tier, as read 2026-12-11.
# Cache rates not listed are derived per provider in `Prices`.
KNOWN_PRICES = {
    "claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50),
    "claude-fable-5-2": (8.0, 40.0), "claude-opus-4-8": (5.0, 25.0),
    "gpt-6.2-astra": (8.0, 40.0, 0.40), "gpt-6.2-sol": (2.0, 10.0, 0.10),
    "gpt-6.1-terra": (1.0, 5.0, 0.05), "gpt-6-luna": (0.10, 0.50, 0.01),
}
# The models the browser offers per provider (id, label). Only these connect:
# each has a known price, so the cost cap is always computable.
MODELS = {
    "anthropic": [("claude-opus-5-5", "Claude Opus 5.5"), ("claude-sonnet-5-5", "Claude Sonnet 5.5"),
                  ("claude-haiku-5-5", "Claude Haiku 5.5"), ("claude-fable-5-2", "Claude Fable 5.2")],
    "openai": [("gpt-6.2-astra", "GPT-6.2 Astra"), ("gpt-6.2-sol", "GPT-6.2 Sol"),
               ("gpt-6.1-terra", "GPT-6.1 Terra"), ("gpt-6-luna", "GPT-6 Luna")],
    "bedrock": [("anthropic.claude-opus-5-5", "Claude Opus 5.5"), ("anthropic.claude-sonnet-5-5", "Claude Sonnet 5.5"),
                ("anthropic.claude-haiku-5-5", "Claude Haiku 5.5")],
}


def known_price(model: str) -> tuple[float, ...] | None:
    return KNOWN_PRICES.get(model.removeprefix("anthropic.").removeprefix("global.").removeprefix("us."))


@dataclass
class Prices:
    input: float
    output: float
    cache_read: float
    cache_write: float

    @classmethod
    def for_provider(cls, provider: str, price_in: float, price_out: float,
                     cached: float | None = None) -> "Prices":
        # OpenAI: cached input as listed (else 10% of input); cache writes 1.25x input (the listed
        # 30-minute write rate for GPT-6.2 Astra and Sol; assumed the same for the others).
        if provider == "openai":
            return cls(price_in, price_out, price_in * 0.1 if cached is None else cached, price_in * 1.25)
        # Anthropic: cache reads 0.05x input on Opus 5.5 ($0.20 on $4); use 0.1x as a safe upper bound
        # elsewhere; cache writes 1.25x input.
        read = 0.20 if abs(price_in - 4.0) < 1e-9 else price_in * 0.1
        return cls(price_in, price_out, read, price_in * 1.25)

    def cost(self, usage: dict) -> float:
        return (usage.get("input", 0) * self.input + usage.get("output", 0) * self.output
                + usage.get("cache_read", 0) * self.cache_read
                + usage.get("cache_write", 0) * self.cache_write) / 1e6


@dataclass
class Connection:
    provider: str
    model: str
    effort: str
    max_cost_usd: float
    prices: Prices
    secrets: dict = field(repr=False)  # never returned by status()
    key_hint: str = ""

    def public(self) -> dict:
        return {"connected": True, "provider": self.provider, "provider_label": PROVIDER_LABELS[self.provider],
                "model": self.model, "effort": self.effort, "max_cost_usd": self.max_cost_usd,
                "price_in": self.prices.input, "price_out": self.prices.output, "key_hint": self.key_hint,
                "aws_region": self.secrets.get("aws_region"), "aws_profile": self.secrets.get("aws_profile")}


_LOCK = threading.Lock()
_CONN: Connection | None = None


class ConnectError(ValueError):
    """Bad input or credentials the provider rejected; the message is safe to show."""


def _hint(secret: str | None) -> str:
    return f"…{secret[-4:]}" if secret and len(secret) >= 8 else ""


def connect(provider: str, *, api_key: str | None = None, aws_access_key_id: str | None = None,
            aws_secret_access_key: str | None = None, aws_session_token: str | None = None,
            aws_region: str | None = None, aws_profile: str | None = None, model: str | None = None,
            effort: str = "high", max_cost_usd: float = DEFAULT_MAX_COST_USD, validate: bool = True) -> dict:
    """Store (in memory) and check one set of credentials. Replaces any previous connection."""
    global _CONN
    if provider not in PROVIDERS:
        raise ConnectError(f"provider must be one of {', '.join(PROVIDERS)}")
    if effort not in EFFORTS:
        raise ConnectError(f"effort must be one of {', '.join(EFFORTS)}")
    if not (max_cost_usd and max_cost_usd > 0):
        raise ConnectError("the cost cap must be more than $0")
    model = (model or "").strip() or DEFAULT_MODEL[provider]
    if model not in {m for m, _ in MODELS[provider]}:
        raise ConnectError(f"'{model}' isn't one of the {PROVIDER_LABELS[provider]} models offered")
    price_in, price_out, *cached = known_price(model)

    secrets: dict = {}
    if provider in ("anthropic", "openai"):
        api_key = (api_key or "").strip()
        if not api_key:
            raise ConnectError("enter an API key")
        secrets["api_key"] = api_key
        hint = _hint(api_key)
    else:
        secrets["aws_region"] = (aws_region or "").strip() or "us-east-1"
        profile = (aws_profile or "").strip()
        if profile:
            secrets["aws_profile"] = profile
            hint = f"profile {profile}"
        else:
            key_id, secret = (aws_access_key_id or "").strip(), (aws_secret_access_key or "").strip()
            if not (key_id and secret):
                raise ConnectError("enter an access key ID and secret access key, or an AWS profile name")
            secrets.update(aws_access_key=key_id, aws_secret_key=secret)
            if (aws_session_token or "").strip():
                secrets["aws_session_token"] = aws_session_token.strip()
            hint = _hint(key_id)

    conn = Connection(provider, model, effort, float(max_cost_usd),
                      Prices.for_provider(provider, float(price_in), float(price_out), *cached), secrets, hint)
    if validate:
        _validate(conn)
    with _LOCK:
        _CONN = conn
    return conn.public()


def disconnect() -> dict:
    global _CONN
    with _LOCK:
        _CONN = None
    return status()


def status() -> dict:
    with _LOCK:
        conn = _CONN
    return conn.public() if conn else {"connected": False}


def current() -> Connection | None:
    with _LOCK:
        return _CONN


def suggestions() -> dict:
    return {"providers": [{"id": p, "label": PROVIDER_LABELS[p], "default_model": DEFAULT_MODEL[p],
                           "models": [{"id": m, "label": label} for m, label in MODELS[p]]} for p in PROVIDERS],
            "efforts": list(EFFORTS), "default_max_cost_usd": DEFAULT_MAX_COST_USD}


def make_client(conn: Connection):
    """The SDK client for this connection (built per run; holds the key only in memory)."""
    s = conn.secrets
    if conn.provider == "anthropic":
        import anthropic
        return anthropic.Anthropic(api_key=s["api_key"])
    if conn.provider == "openai":
        import openai
        return openai.OpenAI(api_key=s["api_key"])
    from llm_policy_maker.agent.llm_loop import bedrock_client
    if "aws_profile" in s:
        return bedrock_client(aws_profile=s["aws_profile"], aws_region=s["aws_region"],
                              fallback_model=BEDROCK_FALLBACK_MODEL)
    return bedrock_client(aws_profile=None, aws_region=s["aws_region"], fallback_model=BEDROCK_FALLBACK_MODEL,
                          aws_access_key=s["aws_access_key"], aws_secret_key=s["aws_secret_key"],
                          aws_session_token=s.get("aws_session_token"))


def _validate(conn: Connection) -> None:
    """Free checks only: no tokens are billed."""
    s = conn.secrets
    try:
        if conn.provider == "anthropic":
            import anthropic
            try:
                make_client(conn).models.retrieve(conn.model)
            except anthropic.AuthenticationError as exc:
                raise ConnectError("Anthropic rejected the API key") from exc
            except anthropic.NotFoundError as exc:
                raise ConnectError(f"Anthropic has no model '{conn.model}' for this key") from exc
            except anthropic.APIConnectionError as exc:
                raise ConnectError("couldn't reach api.anthropic.com") from exc
        elif conn.provider == "openai":
            import openai
            try:
                make_client(conn).models.retrieve(conn.model)
            except openai.AuthenticationError as exc:
                raise ConnectError("OpenAI rejected the API key") from exc
            except openai.NotFoundError as exc:
                raise ConnectError(f"OpenAI has no model '{conn.model}' for this key") from exc
            except openai.APIConnectionError as exc:
                raise ConnectError("couldn't reach api.openai.com") from exc
        else:
            import boto3
            import botocore.exceptions
            try:
                if "aws_profile" in s:
                    session = boto3.Session(profile_name=s["aws_profile"], region_name=s["aws_region"])
                else:
                    session = boto3.Session(aws_access_key_id=s["aws_access_key"],
                                            aws_secret_access_key=s["aws_secret_key"],
                                            aws_session_token=s.get("aws_session_token"),
                                            region_name=s["aws_region"])
                session.client("sts").get_caller_identity()
            except botocore.exceptions.ProfileNotFound as exc:
                raise ConnectError(f"no AWS profile named '{s['aws_profile']}'") from exc
            except (botocore.exceptions.ClientError, botocore.exceptions.NoCredentialsError) as exc:
                raise ConnectError("AWS rejected these credentials") from exc
            except botocore.exceptions.EndpointConnectionError as exc:
                raise ConnectError("couldn't reach AWS") from exc
    except ConnectError:
        raise
    except Exception as exc:  # noqa: BLE001 - report any other failure without echoing secrets
        raise ConnectError(f"couldn't check the credentials ({type(exc).__name__})") from exc
