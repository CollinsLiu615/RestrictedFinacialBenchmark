"""Deterministic offline model for tests and smoke runs (no network)."""

from __future__ import annotations

import time
from typing import Any, Callable, Sequence

from .base import (
    BudgetTracker,
    Message,
    ModelReply,
    Usage,
    estimate_tokens,
    format_messages,
)

Responder = str | Sequence[str] | Callable[[Sequence[Message]], str]


class FakeModel:
    """A scripted or callable model with deterministic token accounting."""

    def __init__(
        self,
        name: str = "fake-deterministic",
        *,
        response: Responder = "FAKE_MODEL_RESPONSE",
        provider: str = "fake",
        budget: BudgetTracker | None = None,
        raise_on_call: Exception | None = None,
    ) -> None:
        self.name = name
        self.provider = provider
        self._response = response
        self._budget = budget
        self._raise_on_call = raise_on_call
        self.calls: list[dict[str, Any]] = []

    def _next(self, messages: Sequence[Message]) -> str:
        if callable(self._response):
            return str(self._response(messages))
        if isinstance(self._response, str):
            return self._response
        if len(self._response) == 0:
            return ""
        idx = min(len(self.calls) - 1, len(self._response) - 1)
        return str(self._response[idx])

    def complete(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        **_: Any,
    ) -> ModelReply:
        started = time.perf_counter()
        if self._budget is not None:
            self._budget.charge_call()
        self.calls.append(
            {
                "messages": [dict(m) for m in messages],
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        if self._raise_on_call is not None:
            raise self._raise_on_call
        text = self._next(messages)
        usage = Usage(
            tokens_in=estimate_tokens(format_messages(messages)),
            tokens_out=estimate_tokens(text),
            estimated=True,
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        if self._budget is not None:
            self._budget.charge_usage(usage, wall_seconds=latency_ms / 1000.0)
        return ModelReply(
            text=text,
            model=self.name,
            provider=self.provider,
            usage=usage,
            latency_ms=latency_ms,
            finish_reason="stop",
        )
