"""Model adapter contracts for RFB.

No third-party SDKs are used: every real provider adapter (OpenAI-compatible
or Anthropic) speaks HTTP through :mod:`urllib.request`, which keeps the
benchmark reproducible and audit-friendly with only ``numpy`` installed.

API keys are read from environment variables named in the model config.
They are never written to logs or returned in error messages.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

Message = Mapping[str, str]


class ModelError(RuntimeError):
    """Base class for adapter/configuration failures."""


class ModelConfigurationError(ModelError):
    """The model configuration or local credential setup is invalid."""


class ModelRequestError(ModelError):
    """The provider request failed after all retry attempts."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        attempts: int = 1,
        retryable: bool = False,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.attempts = attempts
        self.retryable = retryable
        self.request_id = request_id


class BudgetExceeded(ModelError):
    """The pre-registered call/token/time/cost budget would be exceeded."""


@dataclass
class Usage:
    tokens_in: int = 0
    tokens_out: int = 0
    estimated: bool = False

    @property
    def total(self) -> int:
        return self.tokens_in + self.tokens_out

    def as_dict(self) -> dict[str, Any]:
        return {
            "tokens_in": int(self.tokens_in),
            "tokens_out": int(self.tokens_out),
            "tokens_total": int(self.total),
            "estimated": bool(self.estimated),
        }


@dataclass
class ModelReply:
    text: str
    model: str
    provider: str
    usage: Usage = field(default_factory=Usage)
    latency_ms: float = 0.0
    retries: int = 0
    request_id: str | None = None
    finish_reason: str | None = None
    cost_usd: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "model": self.model,
            "provider": self.provider,
            "usage": self.usage.as_dict(),
            "latency_ms": round(self.latency_ms, 3),
            "retries": int(self.retries),
            "request_id": self.request_id,
            "finish_reason": self.finish_reason,
            "cost_usd": self.cost_usd,
        }


@runtime_checkable
class Model(Protocol):
    name: str
    provider: str

    def complete(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> ModelReply: ...


@dataclass
class BudgetTracker:
    """Deterministic, auditable resource budget shared by all providers.

    ``max_*`` values of ``None`` mean unlimited for that dimension.  Every
    attempt (including retries) is charged as one call; tokens/costs are
    charged only when the provider returns usage metadata (or an estimate).
    """

    max_calls: int | None = None
    max_tokens_in: int | None = None
    max_tokens_out: int | None = None
    max_wall_seconds: float | None = None
    max_cost_usd: float | None = None
    calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    wall_seconds: float = 0.0
    cost_usd: float = 0.0
    _started_at: float = field(default_factory=time.monotonic, repr=False)

    # -- accounting -----------------------------------------------------
    def charge_call(self, n: int = 1) -> None:
        if self.max_calls is not None and self.calls + n > self.max_calls:
            raise BudgetExceeded(
                f"call budget exceeded: {self.calls} + {n} > {self.max_calls}"
            )
        self.calls += n

    def charge_usage(
        self,
        usage: Usage,
        *,
        cost_usd: float | None = None,
        wall_seconds: float | None = None,
    ) -> None:
        if self.max_tokens_in is not None and self.tokens_in + usage.tokens_in > self.max_tokens_in:
            raise BudgetExceeded(
                f"input-token budget exceeded: {self.tokens_in + usage.tokens_in} > {self.max_tokens_in}"
            )
        if self.max_tokens_out is not None and self.tokens_out + usage.tokens_out > self.max_tokens_out:
            raise BudgetExceeded(
                f"output-token budget exceeded: {self.tokens_out + usage.tokens_out} > {self.max_tokens_out}"
            )
        add_cost = float(cost_usd) if cost_usd is not None else 0.0
        if self.max_cost_usd is not None and self.cost_usd + add_cost > self.max_cost_usd + 1e-12:
            raise BudgetExceeded(
                f"cost budget exceeded: {self.cost_usd + add_cost:.6f} > {self.max_cost_usd}"
            )
        add_wall = float(wall_seconds) if wall_seconds is not None else 0.0
        if self.max_wall_seconds is not None and self.elapsed + add_wall > self.max_wall_seconds:
            raise BudgetExceeded(
                f"wall-time budget exceeded: {self.elapsed + add_wall:.3f}s > {self.max_wall_seconds}s"
            )
        self.tokens_in += usage.tokens_in
        self.tokens_out += usage.tokens_out
        self.cost_usd += add_cost
        if add_wall:
            self.wall_seconds += add_wall

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self._started_at

    def snapshot(self) -> dict[str, Any]:
        elapsed = round(self.elapsed, 3)
        return {
            "calls": self.calls,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "tokens_total": self.tokens_in + self.tokens_out,
            "elapsed_seconds": elapsed,
            "cost_usd": round(self.cost_usd, 6),
            "limits": {
                "max_calls": self.max_calls,
                "max_tokens_in": self.max_tokens_in,
                "max_tokens_out": self.max_tokens_out,
                "max_wall_seconds": self.max_wall_seconds,
                "max_cost_usd": self.max_cost_usd,
            },
        }


def estimate_tokens(text: str) -> int:
    """Conservative fallback estimate when a provider omits usage.

    Roughly one token per 3 characters for mixed Chinese/English text, with
    a floor of one token for non-empty strings.
    """
    if not text:
        return 0
    return max(1, (len(text) + 2) // 3)


def usage_from_response(
    raw_usage: Mapping[str, Any] | None,
    *,
    prompt_text: str,
    completion_text: str,
) -> Usage:
    """Normalise OpenAI-style or Anthropic-style usage objects."""
    if not raw_usage:
        return Usage(
            tokens_in=estimate_tokens(prompt_text),
            tokens_out=estimate_tokens(completion_text),
            estimated=True,
        )
    tokens_in = int(raw_usage.get("prompt_tokens", raw_usage.get("input_tokens", 0)) or 0)
    tokens_out = int(
        raw_usage.get("completion_tokens", raw_usage.get("output_tokens", 0)) or 0
    )
    return Usage(tokens_in=tokens_in, tokens_out=tokens_out, estimated=False)


def format_messages(messages: Sequence[Message]) -> str:
    return "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)


def cost_from_pricing(pricing: Mapping[str, Any] | None, usage: Usage) -> float | None:
    """Return cost in USD using prices per million tokens, if configured."""
    if not pricing:
        return None
    try:
        p_in = float(pricing.get("input_per_mtok", 0.0))
        p_out = float(pricing.get("output_per_mtok", 0.0))
    except (TypeError, ValueError):
        return None
    cost = usage.tokens_in * p_in / 1_000_000 + usage.tokens_out * p_out / 1_000_000
    return round(cost, 8)


def reply_to_record(reply: ModelReply) -> dict[str, Any]:
    return dataclasses.asdict(reply)


def scrub_secret(text: str, secret: str | None) -> str:
    """Remove a credential from text that may become an error message or log."""
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text
