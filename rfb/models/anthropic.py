"""Anthropic Messages API adapter (stdlib urllib only)."""

from __future__ import annotations

import json
import os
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
from .openai_compatible import RETRYABLE_STATUS, _decode_json, _parse_retry_after, _provider_error_message


class AnthropicModel:
    provider = "anthropic"

    def __init__(
        self,
        *,
        name: str,
        model_id: str,
        api_key_env: str = "",
        base_url: str = "https://api.anthropic.com/v1",
        budget: BudgetTracker | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        retry_backoff_seconds: float = 1.0,
        pricing: Mapping[str, Any] | None = None,
        api_version: str = "2023-06-01",
        extra_headers: Mapping[str, str] | None = None,
        api_key: str | None = None,
    ) -> None:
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
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.api_version = api_version
        self.budget = budget
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))
        self.pricing = dict(pricing) if pricing else None
        self.extra_headers = dict(extra_headers or {})

    def complete(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> ModelReply:
        system_parts = [str(m.get("content", "")) for m in messages if m.get("role") == "system"]
        chat = [
            {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
            for m in messages
            if m.get("role") != "system"
        ]
        if not chat:
            raise ModelConfigurationError("Anthropic adapter requires at least one non-system message")
        # Anthropic requires the first message to be from the user.
        if chat[0]["role"] != "user":
            chat.insert(0, {"role": "user", "content": "(continue)"})
        body: dict[str, Any] = {
            "model": self.model_id,
            "max_tokens": int(max_tokens if max_tokens is not None else self.max_tokens),
            "temperature": float(temperature if temperature is not None else self.temperature),
            "messages": chat,
        }
        if system_parts:
            body["system"] = "\n\n".join(system_parts)
        for key in ("top_p", "top_k", "stop_sequences", "tool_choice"):
            if key in kwargs and kwargs[key] is not None:
                body[key] = kwargs[key]

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "x-api-key": self._api_key,
            "anthropic-version": self.api_version,
            "User-Agent": "rfb-model-adapter/0.1",
            **self.extra_headers,
        }
        url = f"{self.base_url}/messages"
        prompt_text = format_messages(messages)
        attempts = 0
        started_all = time.perf_counter()
        last_error: ModelRequestError | None = None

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
                reply = self._parse(payload, prompt_text, attempts)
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
        raise last_error or ModelRequestError(
            f"model {self.name!r} failed without a response", attempts=attempts
        )

    def _sleep(self, attempt: int, retry_after: float | None) -> None:
        delay = self.retry_backoff_seconds * (2 ** attempt)
        if retry_after is not None:
            delay = max(delay, retry_after)
        if delay > 0:
            time.sleep(min(delay, 30.0))

    def _post(
        self, url: str, headers: Mapping[str, str], body: Mapping[str, Any]
    ) -> tuple[int, dict[str, Any], Mapping[str, str]]:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(url, data=data, headers=dict(headers), method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as resp:
                return int(resp.status), _decode_json(resp.read()), dict(resp.headers.items())
        except urllib.error.HTTPError as exc:
            raw = exc.read() if hasattr(exc, "read") else b""
            return int(exc.code), _decode_json(raw), dict(exc.headers.items()) if exc.headers else {}
        except urllib.error.URLError as exc:
            raise TimeoutError("request failed") from exc

    def _parse(self, payload: Mapping[str, Any], prompt_text: str, attempts: int) -> ModelReply:
        content_blocks = payload.get("content") or []
        text_parts: list[str] = []
        for block in content_blocks:
            if isinstance(block, str):
                text_parts.append(block)
            elif isinstance(block, dict) and block.get("type") in ("text", "output_text", None):
                text_parts.append(str(block.get("text", "")))
        text = "".join(text_parts)
        usage = usage_from_response(
            payload.get("usage"), prompt_text=prompt_text, completion_text=text
        )
        request_id = payload.get("id")
        return ModelReply(
            text=text,
            model=str(payload.get("model") or self.model_id),
            provider=self.provider,
            usage=usage,
            retries=attempts - 1,
            request_id=str(request_id) if request_id else None,
            finish_reason=payload.get("stop_reason"),
            cost_usd=cost_from_pricing(self.pricing, usage),
        )
