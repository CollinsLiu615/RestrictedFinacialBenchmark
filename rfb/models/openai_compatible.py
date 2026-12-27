"""OpenAI-compatible chat-completions adapter (stdlib urllib only)."""

from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request
from typing import Any, Mapping, Sequence

from .base import (
    BudgetExceeded,
    BudgetTracker,
    Message,
    ModelConfigurationError,
    ModelReply,
    ModelRequestError,
    Usage,
    cost_from_pricing,
    estimate_tokens,
    format_messages,
    scrub_secret,
    usage_from_response,
)

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


class OpenAICompatibleModel:
    """Minimal adapter for ``POST {base_url}/chat/completions``."""

    provider = "openai_compatible"

    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        model_id: str,
        api_key_env: str = "",
        budget: BudgetTracker | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float | None = None,
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        retry_backoff_seconds: float = 1.0,
        pricing: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        extra_body: Mapping[str, Any] | None = None,
        api_key: str | None = None,
        omit_temperature: bool = False,
    ) -> None:
        if not base_url:
            raise ModelConfigurationError("base_url is required")
        if not model_id:
            raise ModelConfigurationError("model_id is required")
        if api_key is None:
            if not api_key_env:
                raise ModelConfigurationError("api_key_env is required")
            api_key = os.environ.get(api_key_env, "")
        if not api_key:
            raise ModelConfigurationError(
                f"missing API key: set environment variable {api_key_env!r} for model {name!r}"
            )
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self._api_key = api_key
        self.budget = budget
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.top_p = top_p
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))
        self.pricing = dict(pricing) if pricing else None
        self.extra_headers = dict(extra_headers or {})
        self.extra_body = dict(extra_body or {})
        # Some providers (e.g. SubQ) reject any temperature other than 1.0.
        # When configured, the field is omitted entirely so the provider's
        # documented default applies; the difference is disclosed in the
        # model card (spec/04-protocol.md §1.4).
        self.omit_temperature = bool(omit_temperature)

    # ------------------------------------------------------------------ public
    def complete(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> ModelReply:
        started = time.perf_counter()
        body: dict[str, Any] = {
            "model": self.model_id,
            "messages": [dict(m) for m in messages],
            "max_tokens": int(max_tokens if max_tokens is not None else self.max_tokens),
            "stream": False,
        }
        if not self.omit_temperature:
            body["temperature"] = float(temperature if temperature is not None else self.temperature)
        if self.top_p is not None:
            body["top_p"] = float(self.top_p)
        for key in ("stop", "seed", "response_format", "reasoning_effort"):
            if key in kwargs and kwargs[key] is not None:
                body[key] = kwargs[key]
        for key, value in self.extra_body.items():
            if key not in ("model", "messages", "stream"):
                body[key] = value

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": f"Bearer {self._api_key}",
            "User-Agent": "rfb-model-adapter/0.1",
            **self.extra_headers,
        }
        url = f"{self.base_url}/chat/completions"
        prompt_text = format_messages(messages)
        attempts = 0
        last_error: ModelRequestError | None = None
        started_all = time.perf_counter()

        for attempt in range(self.max_retries + 1):
            attempts += 1
            if self.budget is not None:
                self.budget.charge_call()
            retry_after: float | None = None
            try:
                status, payload, resp_headers = self._post(url, headers, body)
                if status >= 400:
                    detail = scrub_secret(_provider_error_message(payload, status), self._api_key)
                    if status in RETRYABLE_STATUS and attempt < self.max_retries:
                        last_error = ModelRequestError(
                            detail, status=status, attempts=attempts, retryable=True
                        )
                        retry_after = _parse_retry_after(resp_headers)
                        self._sleep(attempt, retry_after)
                        continue
                    raise ModelRequestError(
                        detail, status=status, attempts=attempts, retryable=status in RETRYABLE_STATUS
                    )
                reply = self._parse(payload, prompt_text, attempts, time.perf_counter() - started)
                if self.budget is not None:
                    self.budget.charge_usage(
                        reply.usage,
                        cost_usd=reply.cost_usd,
                        wall_seconds=reply.latency_ms / 1000.0,
                    )
                reply.retries = attempts - 1
                reply.latency_ms = (time.perf_counter() - started_all) * 1000.0
                return reply
            except BudgetExceeded:
                raise
            except ModelRequestError:
                raise
            except (TimeoutError, urllib.error.URLError, OSError) as exc:
                msg = f"network error calling {self.provider} model {self.name!r}: {type(exc).__name__}"
                if attempt < self.max_retries:
                    last_error = ModelRequestError(msg, attempts=attempts, retryable=True)
                    self._sleep(attempt, retry_after)
                    continue
                raise ModelRequestError(msg, attempts=attempts, retryable=True) from exc
        # Defensive: loop always returns or raises.
        raise last_error or ModelRequestError(
            f"model {self.name!r} failed without a response", attempts=attempts
        )

    # ----------------------------------------------------------------- internal
    def _sleep(self, attempt: int, retry_after: float | None) -> None:
        delay = self.retry_backoff_seconds * (2 ** attempt)
        if retry_after is not None:
            delay = max(delay, retry_after)
        # Full jitter is still deterministic enough; seed not needed for tests
        # because tests set retry_backoff_seconds=0.
        if delay > 0:
            time.sleep(min(delay, 30.0))

    def _post(
        self, url: str, headers: Mapping[str, str], body: Mapping[str, Any]
    ) -> tuple[int, dict[str, Any], Mapping[str, str]]:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(url, data=data, headers=dict(headers), method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as resp:
                raw = resp.read()
                payload = _decode_json(raw)
                return int(resp.status), payload, dict(resp.headers.items())
        except urllib.error.HTTPError as exc:
            raw = exc.read() if hasattr(exc, "read") else b""
            payload = _decode_json(raw)
            return int(exc.code), payload, dict(exc.headers.items()) if exc.headers else {}
        except urllib.error.URLError as exc:
            raise TimeoutError("request failed") from exc

    def _parse(
        self, payload: Mapping[str, Any], prompt_text: str, attempts: int, _elapsed: float
    ) -> ModelReply:
        if "choices" not in payload or not payload["choices"]:
            raise ModelRequestError(
                f"provider response for {self.name!r} has no choices",
                attempts=attempts,
                retryable=False,
            )
        choice = payload["choices"][0] or {}
        message = choice.get("message") or {}
        content = message.get("content")
        if content is None:
            # Some reasoning models expose only reasoning_content.  We do not
            # silently treat hidden reasoning as the answer.
            content = ""
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", "")) if isinstance(part, dict) else str(part)
                for part in content
            )
        text = str(content)
        usage = usage_from_response(
            payload.get("usage"), prompt_text=prompt_text, completion_text=text
        )
        request_id = payload.get("id") or payload.get("request_id")
        return ModelReply(
            text=text,
            model=str(payload.get("model") or self.model_id),
            provider=self.provider,
            usage=usage,
            retries=attempts - 1,
            request_id=str(request_id) if request_id else None,
            finish_reason=choice.get("finish_reason"),
            cost_usd=cost_from_pricing(self.pricing, usage),
        )


def _decode_json(raw: bytes) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        obj = json.loads(raw.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        return {"raw": raw.decode("utf-8", errors="replace")[:1000]}
    if isinstance(obj, dict):
        return obj
    return {"raw": obj}


def _provider_error_message(payload: Mapping[str, Any], status: int) -> str:
    err = payload.get("error")
    if isinstance(err, dict):
        msg = err.get("message") or err.get("type") or json.dumps(err, ensure_ascii=False)
        return f"provider error {status}: {str(msg)[:500]}"
    if err:
        return f"provider error {status}: {str(err)[:500]}"
    # FastAPI-style providers (e.g. ECNU) return {"detail": {...}} or
    # {"detail": "..."} instead of {"error": ...}.
    detail = payload.get("detail")
    if isinstance(detail, dict):
        msg = detail.get("message") or detail.get("type") or json.dumps(detail, ensure_ascii=False)
        return f"provider error {status}: {str(msg)[:500]}"
    if detail:
        return f"provider error {status}: {str(detail)[:500]}"
    if "raw" in payload:
        return f"provider error {status}: {str(payload['raw'])[:500]}"
    return f"provider error {status}"


def _parse_retry_after(headers: Mapping[str, str]) -> float | None:
    for key, value in headers.items():
        if key.lower() == "retry-after":
            try:
                return max(0.0, float(value))
            except (TypeError, ValueError):
                return None
    return None
