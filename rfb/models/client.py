"""Drop-in chat client for the runner's ``ModelEndpoint``.

The runner historically called ``rfb.agents.LLMClient``.  This class keeps the
same ``chat(user_prompt, system=..., temperature=..., max_tokens=...) -> str``
surface, but routes requests through the provider-neutral adapters in this
package, so calls get retry handling, budget accounting and cost estimates.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .base import (
    BudgetTracker,
    Message,
    Model,
    ModelConfigurationError,
    ModelReply,
    Usage,
)
from .registry import make_model


class LLMClient:
    """Lazy, budget-aware drop-in replacement for ``rfb.agents.LLMClient``."""

    def __init__(
        self,
        endpoint: Any,
        timeout: float = 120.0,
        max_retries: int = 2,
        budget: BudgetTracker | None = None,
        model: Model | None = None,
        defaults: Mapping[str, Any] | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.timeout = timeout
        self.max_retries = max_retries
        self.budget = budget
        self._model = model
        self._defaults = dict(defaults or {})
        self.n_calls = 0
        self.n_failures = 0
        self.total_usage = Usage()
        self.total_cost_usd = 0.0
        self.last_reply: ModelReply | None = None

    # ------------------------------------------------------------------ model
    def _endpoint_config(self) -> dict[str, Any]:
        ep = self.endpoint
        extra = dict(getattr(ep, "extra", {}) or {})
        cfg: dict[str, Any] = {
            "provider": getattr(ep, "provider", "openai") or "openai",
            "base_url": getattr(ep, "base_url", ""),
            "model_id": getattr(ep, "model_id", ""),
            "api_key_env": getattr(ep, "api_key_env", ""),
            "extra": extra,
            "max_retries": self.max_retries,
            "timeout_seconds": self.timeout,
        }
        if getattr(ep, "cost_per_1k_tokens", 0.0):
            cfg["cost_per_1k_tokens"] = float(ep.cost_per_1k_tokens)
        if "max_tokens" in extra:
            cfg["max_tokens"] = extra["max_tokens"]
        return cfg

    def _get_model(self) -> Model:
        if self._model is None:
            name = getattr(self.endpoint, "name", "model")
            self._model = make_model(
                name, self._endpoint_config(), defaults=self._defaults, budget=self.budget
            )
        return self._model

    # ------------------------------------------------------------------- chat
    def chat(
        self,
        user_prompt: str,
        system: str = "",
        temperature: float = 0.0,
        max_tokens: int = 4096,
        *,
        messages: Sequence[Message] | None = None,
        **kwargs: Any,
    ) -> str:
        """Return completion text; counters mirror ``rfb.agents.LLMClient``."""
        msgs: list[dict[str, str]] = list(messages or [])
        if not msgs:
            if system:
                msgs.append({"role": "system", "content": system})
            msgs.append({"role": "user", "content": user_prompt})
        try:
            reply = self._get_model().complete(
                msgs,
                max_tokens=max_tokens,
                temperature=temperature,
                **kwargs,
            )
        except Exception:
            self.n_failures += 1
            raise
        self.n_calls += 1
        self.last_reply = reply
        self.total_usage.tokens_in += reply.usage.tokens_in
        self.total_usage.tokens_out += reply.usage.tokens_out
        self.total_usage.estimated = self.total_usage.estimated or reply.usage.estimated
        if reply.cost_usd is not None:
            self.total_cost_usd += reply.cost_usd
        return reply.text

    def usage_snapshot(self) -> dict[str, Any]:
        data = self.total_usage.as_dict()
        data.update(
            {
                "calls": self.n_calls,
                "failures": self.n_failures,
                "cost_usd": round(self.total_cost_usd, 8),
            }
        )
        if self.budget is not None:
            data["budget"] = self.budget.snapshot()
        return data


def client_from_config(
    name: str,
    *,
    config_path: str | None = None,
    budget: BudgetTracker | None = None,
    timeout: float = 120.0,
    max_retries: int = 2,
) -> LLMClient:
    """Build a chat client straight from the flat ``configs/models.json``."""
    from .registry import load_model_config

    doc = load_model_config(config_path)
    if name not in doc["models"]:
        raise ModelConfigurationError(
            f"unknown model {name!r}; available: {', '.join(sorted(doc['models']))}"
        )
    model = make_model(
        name, doc["models"][name], defaults=doc.get("defaults"), budget=budget
    )
    cfg = doc["models"][name]
    endpoint = type(
        "Endpoint",
        (),
        {
            "name": name,
            "base_url": cfg.get("base_url", ""),
            "model_id": cfg.get("model_id", name),
            "api_key_env": cfg.get("api_key_env", ""),
            "extra": cfg.get("extra", {}),
            "provider": cfg.get("provider", "openai"),
            "cost_per_1k_tokens": cfg.get("cost_per_1k_tokens", 0.0),
        },
    )()
    return LLMClient(
        endpoint, timeout=timeout, max_retries=max_retries, budget=budget, model=model
    )
