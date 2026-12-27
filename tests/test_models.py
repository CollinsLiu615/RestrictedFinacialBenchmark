# -*- coding: utf-8 -*-
"""Offline tests for the RFB model adapters (T-005).

Run with:
    python3 -m unittest discover -s tests -p 'test_models.py' -v

No external network, no API key, and no third-party package is required.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rfb.models import (
    AnthropicModel,
    BudgetExceeded,
    BudgetTracker,
    FakeModel,
    LLMClient,
    ModelConfigurationError,
    ModelRequestError,
    OpenAICompatibleModel,
    Usage,
    build_budget,
    build_model,
    client_from_config,
    load_model_config,
    make_model,
    redact_config,
)
from rfb.models.base import scrub_secret
from rfb.models import __main__ as models_cli


class _Handler(BaseHTTPRequestHandler):
    server_version = "RFBTest/1.0"

    def log_message(self, fmt, *args):  # silence test server
        return

    def do_POST(self):  # noqa: N802 (http.server API)
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            body = {"_raw": raw.decode("utf-8", errors="replace")}
        self.server.requests.append(  # type: ignore[attr-defined]
            {
                "path": self.path,
                "headers": {k.lower(): v for k, v in self.headers.items()},
                "body": body,
            }
        )
        queue = self.server.responses  # type: ignore[attr-defined]
        item = queue.popleft() if queue else (500, {"error": {"message": "no queued response"}}, {})
        status, payload, headers = item
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)


class MockProviderTestCase(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.server.requests = []  # type: ignore[attr-defined]
        self.server.responses = deque()  # type: ignore[attr-defined]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def queue(self, *items):
        for item in items:
            self.server.responses.append(item)  # type: ignore[attr-defined]

    def last_request(self):
        return self.server.requests[-1]  # type: ignore[attr-defined]


class TestConfigAndRegistry(unittest.TestCase):
    def test_flat_registry_is_loaded(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "models.json"
            path.write_text(
                json.dumps(
                    {
                        "_comment": "x",
                        "_default_model": "dry",
                        "dry": {
                            "base_url": "",
                            "model_id": "mock",
                            "api_key_env": "NOPE",
                            "provider": "mock",
                        },
                        "real": {
                            "base_url": "https://example.invalid/v1",
                            "model_id": "m1",
                            "api_key_env": "RFB_TEST_KEY",
                            "provider": "openai",
                            "cost_per_1k_tokens": 0.002,
                        },
                    }
                ),
                encoding="utf-8",
            )
            doc = load_model_config(path)
            self.assertEqual(doc["default_model"], "dry")
            self.assertEqual(sorted(doc["models"]), ["dry", "real"])
            model = build_model(config_path=path)
            self.assertIsInstance(model, FakeModel)
            with mock.patch.dict(os.environ, {"RFB_TEST_KEY": "sk-test"}):
                self.assertIsInstance(
                    build_model("real", config_path=path), OpenAICompatibleModel
                )

    def test_example_config_loads(self):
        root = Path(__file__).resolve().parents[1]
        doc = load_model_config(root / "configs" / "models.example.json")
        self.assertIn("mock-momentum", doc["models"])
        self.assertIn("example-anthropic", doc["models"])
        self.assertIsInstance(build_model("mock-momentum", config_path=root / "configs" / "models.example.json"), FakeModel)

    def test_structured_config_is_accepted(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "models.json"
            path.write_text(
                json.dumps(
                    {
                        "version": "0.1",
                        "default_model": "fake",
                        "defaults": {"max_tokens": 128},
                        "budget": {"max_calls": 2},
                        "models": {"fake": {"provider": "fake", "model_id": "f"}},
                    }
                ),
                encoding="utf-8",
            )
            doc = load_model_config(path)
            self.assertEqual(doc["defaults"]["max_tokens"], 128)
            self.assertEqual(doc["budget"]["max_calls"], 2)
            self.assertIsInstance(build_model(config_path=path), FakeModel)

    def test_missing_key_is_a_clear_configuration_error_without_secret(self):
        cfg = {
            "base_url": "http://127.0.0.1:9/v1",
            "model_id": "m",
            "api_key_env": "RFB_TEST_MISSING_KEY",
            "provider": "openai",
        }
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RFB_TEST_MISSING_KEY", None)
            with self.assertRaises(ModelConfigurationError) as ctx:
                make_model("m", cfg)
        self.assertIn("RFB_TEST_MISSING_KEY", str(ctx.exception))
        self.assertNotIn("sk-", str(ctx.exception))

    def test_redact_config_hides_plaintext_keys(self):
        doc = {"models": {"a": {"api_key": "sk-leak", "api_key_env": "SAFE"}}}
        safe = redact_config(doc)
        self.assertEqual(safe["models"]["a"]["api_key"], "<redacted>")
        self.assertEqual(safe["models"]["a"]["api_key_env"], "SAFE")

    def test_scrub_secret(self):
        self.assertEqual(scrub_secret("bad sk-123 key", "sk-123"), "bad [REDACTED] key")
        self.assertEqual(scrub_secret("nothing", None), "nothing")


class TestBudgetAndFake(unittest.TestCase):
    def test_budget_limits(self):
        budget = BudgetTracker(max_calls=2, max_tokens_in=10, max_tokens_out=5, max_cost_usd=0.1)
        budget.charge_call()
        budget.charge_call()
        with self.assertRaises(BudgetExceeded):
            budget.charge_call()
        budget.charge_usage(Usage(tokens_in=4, tokens_out=2), cost_usd=0.01)
        with self.assertRaises(BudgetExceeded):
            budget.charge_usage(Usage(tokens_in=7, tokens_out=0))
        with self.assertRaises(BudgetExceeded):
            budget.charge_usage(Usage(tokens_in=1, tokens_out=4))
        with self.assertRaises(BudgetExceeded):
            budget.charge_usage(Usage(tokens_in=1, tokens_out=1), cost_usd=1.0)
        snap = budget.snapshot()
        self.assertEqual(snap["calls"], 2)
        self.assertEqual(snap["tokens_in"], 4)
        self.assertEqual(snap["tokens_out"], 2)

    def test_budget_wall_time(self):
        budget = BudgetTracker(max_wall_seconds=10)
        with self.assertRaises(BudgetExceeded):
            budget.charge_usage(Usage(), wall_seconds=11)

    def test_build_budget(self):
        b = build_budget({"max_calls": 3, "max_cost_usd": 1.5}, {"max_calls": 4})
        self.assertEqual(b.max_calls, 4)
        self.assertEqual(b.max_cost_usd, 1.5)

    def test_fake_model_usage_and_script(self):
        budget = BudgetTracker(max_calls=3)
        model = FakeModel(response=["one", "two", "three"], budget=budget)
        r1 = model.complete([{"role": "user", "content": "hello"}])
        r2 = model.complete([{"role": "user", "content": "hello"}])
        r3 = model.complete([{"role": "user", "content": "hello"}])
        self.assertEqual([r1.text, r2.text, r3.text], ["one", "two", "three"])
        self.assertTrue(r1.usage.estimated)
        self.assertEqual(budget.calls, 3)

    def test_fake_budget_blocks(self):
        model = FakeModel(budget=BudgetTracker(max_calls=1))
        model.complete([{"role": "user", "content": "x"}])
        with self.assertRaises(BudgetExceeded):
            model.complete([{"role": "user", "content": "x"}])


class TestOpenAIAdapter(MockProviderTestCase):
    def _model(self, **kwargs):
        return OpenAICompatibleModel(
            name="test-openai",
            base_url=self.base_url,
            model_id="test-model",
            api_key="sk-test-secret",
            retry_backoff_seconds=0,
            **kwargs,
        )

    def test_success_parses_usage_and_cost(self):
        self.queue(
            (
                200,
                {
                    "id": "chatcmpl-1",
                    "model": "test-model-2026",
                    "choices": [
                        {"message": {"role": "assistant", "content": '{"weights":[1]}'}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
                },
                {},
            )
        )
        budget = BudgetTracker(max_calls=2)
        model = self._model(
            budget=budget, pricing={"input_per_mtok": 1.0, "output_per_mtok": 2.0}
        )
        reply = model.complete([{"role": "user", "content": "hi"}], max_tokens=32, temperature=0.2)
        self.assertEqual(reply.text, '{"weights":[1]}')
        self.assertEqual((reply.usage.tokens_in, reply.usage.tokens_out), (11, 7))
        self.assertFalse(reply.usage.estimated)
        self.assertAlmostEqual(reply.cost_usd, 11e-6 + 14e-6)
        self.assertEqual(reply.retries, 0)
        self.assertEqual(reply.request_id, "chatcmpl-1")
        self.assertEqual(reply.finish_reason, "stop")
        req = self.last_request()
        self.assertEqual(req["path"], "/v1/chat/completions")
        self.assertEqual(req["headers"]["authorization"], "Bearer sk-test-secret")
        self.assertEqual(req["body"]["model"], "test-model")
        self.assertEqual(req["body"]["max_tokens"], 32)
        self.assertEqual(req["body"]["temperature"], 0.2)
        self.assertEqual(req["body"]["messages"], [{"role": "user", "content": "hi"}])
        self.assertEqual(budget.calls, 1)
        self.assertEqual(budget.tokens_in, 11)
        self.assertEqual(budget.tokens_out, 7)

    def test_retries_500_then_succeeds(self):
        self.queue(
            (500, {"error": {"message": "boom"}}, {}),
            (
                200,
                {
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 1},
                },
                {},
            ),
        )
        budget = BudgetTracker(max_calls=3)
        reply = self._model(budget=budget, max_retries=2).complete(
            [{"role": "user", "content": "hi"}]
        )
        self.assertEqual(reply.text, "ok")
        self.assertEqual(reply.retries, 1)
        self.assertEqual(budget.calls, 2)
        self.assertEqual(len(self.server.requests), 2)  # type: ignore[attr-defined]

    def test_retries_429_with_retry_after_zero(self):
        self.queue(
            (429, {"error": {"message": "slow down"}}, {"Retry-After": "0"}),
            (
                200,
                {"choices": [{"message": {"content": "ok"}}], "usage": {}},
                {},
            ),
        )
        reply = self._model(max_retries=1).complete([{"role": "user", "content": "hi"}])
        self.assertEqual(reply.text, "ok")
        self.assertEqual(reply.retries, 1)

    def test_non_retryable_401_raises_once(self):
        self.queue((401, {"error": {"message": "bad key sk-test-secret"}}, {}))
        with self.assertRaises(ModelRequestError) as ctx:
            self._model(max_retries=3).complete([{"role": "user", "content": "hi"}])
        self.assertEqual(ctx.exception.status, 401)
        self.assertEqual(ctx.exception.attempts, 1)
        self.assertFalse(ctx.exception.retryable)
        self.assertEqual(len(self.server.requests), 1)  # type: ignore[attr-defined]
        self.assertNotIn("sk-test-secret", str(ctx.exception))
        self.assertIn("[REDACTED]", str(ctx.exception))

    def test_retry_exhaustion(self):
        self.queue(
            (503, {"error": {"message": "down"}}, {}),
            (503, {"error": {"message": "down"}}, {}),
            (503, {"error": {"message": "down"}}, {}),
        )
        budget = BudgetTracker(max_calls=10)
        with self.assertRaises(ModelRequestError) as ctx:
            self._model(max_retries=2, budget=budget).complete(
                [{"role": "user", "content": "hi"}]
            )
        self.assertEqual(ctx.exception.attempts, 3)
        self.assertEqual(budget.calls, 3)

    def test_missing_usage_is_estimated(self):
        self.queue(
            (200, {"choices": [{"message": {"content": "hello there"}}], "usage": {}}, {})
        )
        reply = self._model().complete([{"role": "user", "content": "hi"}])
        self.assertTrue(reply.usage.estimated)
        self.assertGreater(reply.usage.tokens_in, 0)
        self.assertGreater(reply.usage.tokens_out, 0)

    def test_malformed_response_raises(self):
        self.queue((200, {"unexpected": True}, {}))
        with self.assertRaises(ModelRequestError):
            self._model().complete([{"role": "user", "content": "hi"}])

    def test_extra_body_cannot_override_messages_or_model(self):
        self.queue((200, {"choices": [{"message": {"content": "ok"}}], "usage": {}}, {}))
        self._model(extra_body={"model": "evil", "messages": [], "seed": 7}).complete(
            [{"role": "user", "content": "hi"}]
        )
        body = self.last_request()["body"]
        self.assertEqual(body["model"], "test-model")
        self.assertEqual(body["messages"], [{"role": "user", "content": "hi"}])
        self.assertEqual(body["seed"], 7)


class TestAnthropicAdapter(MockProviderTestCase):
    def _model(self, **kwargs):
        return AnthropicModel(
            name="test-claude",
            model_id="claude-test",
            api_key="sk-ant-test",
            base_url=self.base_url,
            retry_backoff_seconds=0,
            **kwargs,
        )

    def test_success_splits_system_and_parses_content(self):
        self.queue(
            (
                200,
                {
                    "id": "msg_1",
                    "model": "claude-test",
                    "content": [{"type": "text", "text": "hello "}, {"type": "text", "text": "world"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 9, "output_tokens": 3},
                },
                {},
            )
        )
        budget = BudgetTracker(max_calls=3)
        reply = self._model(
            budget=budget, pricing={"input_per_mtok": 3.0, "output_per_mtok": 15.0}
        ).complete(
            [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hi"},
            ],
            max_tokens=12,
            temperature=0.5,
        )
        self.assertEqual(reply.text, "hello world")
        self.assertEqual(reply.provider, "anthropic")
        self.assertEqual(reply.finish_reason, "end_turn")
        self.assertEqual((reply.usage.tokens_in, reply.usage.tokens_out), (9, 3))
        self.assertAlmostEqual(reply.cost_usd, 9 * 3e-6 + 3 * 15e-6)
        req = self.last_request()
        self.assertEqual(req["path"], "/v1/messages")
        self.assertEqual(req["headers"]["x-api-key"], "sk-ant-test")
        self.assertIn("anthropic-version", req["headers"])
        self.assertEqual(req["body"]["system"], "be brief")
        self.assertEqual(req["body"]["messages"], [{"role": "user", "content": "hi"}])
        self.assertEqual(req["body"]["max_tokens"], 12)
        self.assertEqual(budget.calls, 1)

    def test_retry_then_success(self):
        self.queue(
            (529, {"error": {"message": "overloaded"}}, {}),
            (
                200,
                {"content": [{"type": "text", "text": "ok"}], "usage": {"input_tokens": 1, "output_tokens": 1}},
                {},
            ),
        )
        reply = self._model(max_retries=1).complete([{"role": "user", "content": "hi"}])
        self.assertEqual(reply.text, "ok")
        self.assertEqual(reply.retries, 1)

    def test_starts_with_assistant_is_prefixed(self):
        self.queue((200, {"content": [{"type": "text", "text": "ok"}], "usage": {}}, {}))
        self._model().complete(
            [{"role": "assistant", "content": "earlier"}, {"role": "user", "content": "hi"}]
        )
        roles = [m["role"] for m in self.last_request()["body"]["messages"]]
        self.assertEqual(roles[0], "user")

    def test_no_api_key(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RFB_TEST_ANTHROPIC_KEY", None)
            with self.assertRaises(ModelConfigurationError):
                AnthropicModel(
                    name="x",
                    model_id="y",
                    api_key_env="RFB_TEST_ANTHROPIC_KEY",
                )


class TestChatClientCompat(MockProviderTestCase):
    def test_chat_and_counters_with_openai_endpoint(self):
        self.queue(
            (
                200,
                {
                    "choices": [{"message": {"content": "pong"}}],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 2},
                },
                {},
            )
        )
        endpoint = type(
            "E",
            (),
            {
                "name": "test",
                "base_url": self.base_url,
                "model_id": "m",
                "api_key_env": "RFB_TEST_OPENAI_KEY",
                "extra": {"max_tokens": 64, "reasoning_effort": "low"},
                "provider": "openai",
                "cost_per_1k_tokens": 0.001,
            },
        )()
        with mock.patch.dict(os.environ, {"RFB_TEST_OPENAI_KEY": "sk-test"}):
            client = LLMClient(endpoint, timeout=10, max_retries=0)
            text = client.chat("hello", system="sys", max_tokens=32)
        self.assertEqual(text, "pong")
        self.assertEqual(client.n_calls, 1)
        self.assertEqual(client.n_failures, 0)
        self.assertEqual(client.total_usage.tokens_in, 4)
        self.assertEqual(client.total_usage.tokens_out, 2)
        self.assertAlmostEqual(client.total_cost_usd, 6 * 0.001 / 1000)
        snap = client.usage_snapshot()
        self.assertEqual(snap["calls"], 1)
        self.assertEqual(snap["tokens_total"], 6)
        req = self.last_request()["body"]
        self.assertEqual(req["messages"][0], {"role": "system", "content": "sys"})
        self.assertEqual(req["messages"][1], {"role": "user", "content": "hello"})

    def test_chat_counts_failures(self):
        self.queue((401, {"error": {"message": "no"}}, {}))
        endpoint = type(
            "E",
            (),
            {
                "name": "test",
                "base_url": self.base_url,
                "model_id": "m",
                "api_key_env": "RFB_TEST_OPENAI_KEY",
                "extra": {},
                "provider": "openai",
                "cost_per_1k_tokens": 0.0,
            },
        )()
        with mock.patch.dict(os.environ, {"RFB_TEST_OPENAI_KEY": "sk-test"}):
            client = LLMClient(endpoint, timeout=10, max_retries=0)
            with self.assertRaises(ModelRequestError):
                client.chat("hello")
        self.assertEqual(client.n_calls, 0)
        self.assertEqual(client.n_failures, 1)

    def test_client_from_config_mock(self):
        root = Path(__file__).resolve().parents[1]
        client = client_from_config("mock-momentum", config_path=str(root / "configs" / "models.example.json"))
        self.assertEqual(client.chat("hi"), "FAKE_MODEL_RESPONSE")
        self.assertEqual(client.n_calls, 1)


class TestCLI(unittest.TestCase):
    def test_list(self):
        import io
        from contextlib import redirect_stdout

        root = Path(__file__).resolve().parents[1]
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = models_cli.main(
                ["--config", str(root / "configs" / "models.example.json"), "list"]
            )
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        names = {row["name"] for row in data["models"]}
        self.assertIn("mock-momentum", names)

    def test_ping_mock(self):
        import io
        from contextlib import redirect_stdout

        root = Path(__file__).resolve().parents[1]
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = models_cli.main(
                [
                    "--config",
                    str(root / "configs" / "models.example.json"),
                    "ping",
                    "--name",
                    "mock-momentum",
                ]
            )
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["reply"]["text"], "FAKE_MODEL_RESPONSE")
        self.assertEqual(data["budget"]["calls"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
