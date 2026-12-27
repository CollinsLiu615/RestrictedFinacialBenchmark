"""Build models and budgets from JSON config (no secrets in config files).

Two config layouts are accepted:

* RFB's flat registry (``configs/models.json``): top-level model aliases with
  ``base_url`` / ``model_id`` / ``api_key_env`` / ``provider`` / ``extra``.
* A structured layout with ``defaults``, ``budget`` and ``models`` objects.

The flat layout is canonical for the runner; the structured layout is handy
for standalone measurement runs.  In both cases API keys are only referenced
by environment-variable name.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

from .anthropic import AnthropicModel
from .base import BudgetTracker, Model, ModelConfigurationError
from .fake import FakeModel
from .openai_compatible import OpenAICompatibleModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_MODELS_JSON = PROJECT_ROOT / "configs" / "models.json"
DEFAULT_CONFIG = _MODELS_JSON if _MODELS_JSON.exists() else PROJECT_ROOT / "configs" / "models.example.json"

def load_model_config(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else DEFAULT_CONFIG
    if not p.exists():
        raise ModelConfigurationError(f"model config not found: {p}")
    try:
        with p.open("r", encoding="utf-8") as fh:
            doc = json.load(fh)
    except json.JSONDecodeError as exc:
        raise ModelConfigurationError(f"invalid JSON in {p}: {exc}") from exc
    if not isinstance(doc, dict):
        raise ModelConfigurationError("model config must be a JSON object")
    if isinstance(doc.get("models"), dict) and any(
        k in doc for k in ("version", "default_model", "defaults", "budget")
    ):
        return {
            "version": str(doc.get("version", "0.1")),
            "models": dict(doc["models"]),
            "defaults": dict(doc.get("defaults") or {}),
            "budget": dict(doc.get("budget") or {}),
            "default_model": doc.get("default_model"),
        }
    # Flat registry: every non-underscore object entry is a model.
    models = {
        k: v
        for k, v in doc.items()
        if not k.startswith("_") and isinstance(v, dict) and "model_id" in v
    }
    if not models:
        raise ModelConfigurationError(
            "model config contains no models (expected flat model aliases or a 'models' object)"
        )
    default_model = doc.get("_default_model")
    if default_model is None:
        fake_names = [k for k, v in models.items() if v.get("provider") in ("mock", "fake")]
        default_model = fake_names[0] if fake_names else None
    return {
        "version": str(doc.get("_version", "0.1")),
        "models": models,
        "defaults": dict(doc.get("_defaults") or {}),
        "budget": dict(doc.get("_budget") or {}),
        "default_model": default_model,
    }


def build_budget(raw: dict[str, Any] | None, overrides: dict[str, Any] | None = None) -> BudgetTracker:
    data = dict(raw or {})
    if overrides:
        data.update(overrides)
    allowed = {
        "max_calls", "max_tokens_in", "max_tokens_out", "max_wall_seconds", "max_cost_usd"
    }
    return BudgetTracker(**{k: data.get(k) for k in allowed if k in data})


def _pricing_from(merged: Mapping[str, Any]) -> dict[str, Any] | None:
    if isinstance(merged.get("pricing"), Mapping):
        return dict(merged["pricing"])
    if merged.get("cost_per_1k_tokens") is not None:
        per_1k = float(merged["cost_per_1k_tokens"])
        return {"input_per_mtok": per_1k * 1000.0, "output_per_mtok": per_1k * 1000.0}
    return None


def make_model(
    name: str,
    cfg: Mapping[str, Any],
    *,
    defaults: Mapping[str, Any] | None = None,
    budget: BudgetTracker | None = None,
    fake_response: Any = None,
) -> Model:
    """Pure constructor from one model config entry.

    ``runner`` can call ``make_model(alias, cfg)`` with an entry read from
    ``configs/models.json``.  ``provider="mock"`` creates an offline
    :class:`FakeModel`; real providers read credentials from ``api_key_env``.
    """
    merged: dict[str, Any] = {**dict(defaults or {}), **dict(cfg)}
    provider = str(merged.pop("provider", "openai_compatible"))
    model_id = str(merged.get("model_id") or name)

    if provider in ("fake", "mock"):
        response = fake_response
        if response is None:
            response = merged.get("response", "FAKE_MODEL_RESPONSE")
        return FakeModel(name=model_id, response=response, budget=budget)

    if provider in ("openai", "openai_compatible"):
        extra = dict(merged.get("extra") or {})
        extra_body = dict(merged.get("extra_body") or {})
        scalar_keys = ("max_tokens", "temperature", "top_p", "timeout",
                        "timeout_seconds", "max_retries", "retry_backoff_seconds")
        for key in scalar_keys:
            if key in extra and key not in merged:
                merged[key] = extra[key]
        for key, value in extra.items():
            if key not in scalar_keys:
                extra_body.setdefault(key, value)
        model = OpenAICompatibleModel(
            name=name,
            base_url=str(merged.get("base_url") or "https://api.openai.com/v1"),
            model_id=model_id,
            api_key_env=str(merged.get("api_key_env") or "OPENAI_API_KEY"),
            budget=budget,
            max_tokens=int(merged.get("max_tokens", 1024)),
            temperature=float(merged.get("temperature", 0.0)),
            top_p=merged.get("top_p"),
            timeout_seconds=float(merged.get("timeout_seconds", merged.get("timeout", 60.0))),
            max_retries=int(merged.get("max_retries", 2)),
            retry_backoff_seconds=float(merged.get("retry_backoff_seconds", 1.0)),
            pricing=_pricing_from(merged),
            extra_headers=merged.get("extra_headers"),
            extra_body=extra_body,
            omit_temperature=bool(merged.get("omit_temperature", False)),
        )
        model.display_name = str(merged.get("display_name") or name)  # type: ignore[attr-defined]
        model.backbone = str(merged.get("backbone") or "")  # type: ignore[attr-defined]
        return model
    if provider == "anthropic":
        extra = dict(merged.get("extra") or {})
        for key in ("max_tokens", "temperature", "top_p"):
            if key in extra and key not in merged:
                merged[key] = extra[key]
        model = AnthropicModel(
            name=name,
            model_id=model_id,
            api_key_env=str(merged.get("api_key_env") or "ANTHROPIC_API_KEY"),
            base_url=str(merged.get("base_url") or "https://api.anthropic.com/v1"),
            budget=budget,
            max_tokens=int(merged.get("max_tokens", 1024)),
            temperature=float(merged.get("temperature", 0.0)),
            timeout_seconds=float(merged.get("timeout_seconds", 60.0)),
            max_retries=int(merged.get("max_retries", 2)),
            retry_backoff_seconds=float(merged.get("retry_backoff_seconds", 1.0)),
            pricing=_pricing_from(merged),
            api_version=str(merged.get("api_version") or "2023-06-01"),
            extra_headers=merged.get("extra_headers"),
        )
        model.display_name = str(merged.get("display_name") or name)  # type: ignore[attr-defined]
        model.backbone = str(merged.get("backbone") or "")  # type: ignore[attr-defined]
        return model
    raise ModelConfigurationError(f"unknown provider {provider!r} for model {name!r}")


def build_model(
    name: str | None = None,
    *,
    config_path: str | Path | None = None,
    budget: BudgetTracker | None = None,
    fake_response: Any = None,
) -> Model:
    """Instantiate a configured model.

    ``name`` defaults to the config's ``default_model`` (or its first mock
    model).  A missing API key produces a clear configuration error that
    names the environment variable but never prints a key.
    """
    doc = load_model_config(config_path)
    models = doc["models"]
    if name is None:
        name = doc.get("default_model")
    if name is None:
        fake_names = [k for k, v in models.items() if v.get("provider") in ("mock", "fake")]
        name = fake_names[0] if fake_names else None
    if name is None:
        raise ModelConfigurationError("no model name provided and no default_model configured")
    if name not in models:
        available = ", ".join(sorted(models))
        raise ModelConfigurationError(f"unknown model {name!r}; available: {available}")
    return make_model(
        name, models[name], defaults=doc.get("defaults"), budget=budget, fake_response=fake_response
    )


def available_models(config_path: str | Path | None = None) -> list[str]:
    return sorted(load_model_config(config_path)["models"])


def redact_config(doc: dict[str, Any]) -> dict[str, Any]:
    """Return a copy safe for logging: drop accidental plaintext keys."""
    safe = json.loads(json.dumps(doc))
    suspicious = ("api_key", "apikey", "token", "secret", "password")
    model_entries = safe.get("models", safe)
    for model in model_entries.values() if isinstance(model_entries, dict) else []:
        if not isinstance(model, dict):
            continue
        for key in list(model):
            if any(s in key.lower() for s in suspicious) and key != "api_key_env":
                model[key] = "<redacted>"
    return safe
