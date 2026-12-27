# -*- coding: utf-8 -*-
"""Tests for key-file loading, reasoning_effort passthrough and provider error parsing."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rfb.models import (
    ModelConfigurationError,
    OpenAICompatibleModel,
    make_model,
)
from rfb.models.keyfile import (
    describe_key_file,
    key_env_names,
    load_key_file_to_env,
    map_key_file,
    parse_key_file,
)
from rfb.models.openai_compatible import _provider_error_message

SAMPLE_KEY_FILE = """\
使用的三个模型和各自的来源及使用的推理强度：
ecnu-plus（实际为Qwen-4-35B-A3B)（使用Xhigh）：sk-test-ecnu-000000000
https://chat.ecnu.edu.cn/open/api/v1
DeepSeek V4.1 Flash 1214（使用max）：sk-test-ds-0000000000
https://api.deepseek.com
SubQ Savant 1.5（使用max）：sk-test-subq-000000000
https://api.subq.ai/v1/
"""


class TestKeyFile(unittest.TestCase):
    def test_parse_and_map(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "Key.txt"
            p.write_text(SAMPLE_KEY_FILE, encoding="utf-8")
            entries = parse_key_file(p)
            self.assertEqual(len(entries), 3)
            self.assertEqual([e["url"] for e in entries], [
                "https://chat.ecnu.edu.cn/open/api/v1",
                "https://api.deepseek.com",
                "https://api.subq.ai/v1",
            ])
            mapping = map_key_file(p)
            self.assertEqual(sorted(mapping), ["DEEPSEEK_API_KEY", "ECNU_API_KEY",
                                               "SUBQ_API_KEY"])
            self.assertEqual(mapping["ECNU_API_KEY"], "sk-test-ecnu-000000000")
            self.assertEqual(mapping["DEEPSEEK_API_KEY"], "sk-test-ds-0000000000")
            self.assertEqual(mapping["SUBQ_API_KEY"], "sk-test-subq-000000000")
            self.assertEqual(key_env_names(p), ["DEEPSEEK_API_KEY", "ECNU_API_KEY",
                                                "SUBQ_API_KEY"])

    def test_describe_never_leaks_tokens(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "Key.txt"
            p.write_text(SAMPLE_KEY_FILE, encoding="utf-8")
            desc = describe_key_file(p)
            blob = json.dumps(desc, ensure_ascii=False)
            for token in ("sk-test-ecnu-000000000", "sk-test-ds-0000000000",
                           "sk-test-subq-000000000"):
                self.assertNotIn(token, blob)
            self.assertTrue(all(d["env"] for d in desc))

    def test_load_into_env_respects_existing_and_override(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "Key.txt"
            p.write_text(SAMPLE_KEY_FILE, encoding="utf-8")
            backup = {k: os.environ.get(k) for k in
                      ("ECNU_API_KEY", "DEEPSEEK_API_KEY", "SUBQ_API_KEY")}
            try:
                for k in backup:
                    os.environ.pop(k, None)
                os.environ["ECNU_API_KEY"] = "preexisting"
                loaded = load_key_file_to_env(p)
                self.assertNotIn("ECNU_API_KEY", loaded)  # 已有环境变量优先
                self.assertEqual(os.environ["ECNU_API_KEY"], "preexisting")
                self.assertEqual(os.environ["DEEPSEEK_API_KEY"],
                                 "sk-test-ds-0000000000")
                loaded2 = load_key_file_to_env(p, override=True)
                self.assertIn("ECNU_API_KEY", loaded2)
                self.assertEqual(os.environ["ECNU_API_KEY"],
                                 "sk-test-ecnu-000000000")
            finally:
                for k, v in backup.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            parse_key_file("/nonexistent/key.txt")

    def test_workspace_key_file_if_present(self):
        p = ROOT / "api-Key" / "Key.txt"
        if not p.exists():
            self.skipTest("api-Key/Key.txt not present")
        names = key_env_names(p)
        self.assertEqual(names, ["DEEPSEEK_API_KEY", "ECNU_API_KEY", "SUBQ_API_KEY"])


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        self.server.bodies.append(body)  # type: ignore[attr-defined]
        payload = {"id": "x", "model": body.get("model"),
                   "choices": [{"message": {"content": "ok"},
                                 "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 3, "completion_tokens": 1}}
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class TestOmitTemperatureAndEffort(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.server.bodies = []  # type: ignore[attr-defined]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def test_omit_temperature(self):
        model = OpenAICompatibleModel(
            name="t", base_url=self.base_url, model_id="m",
            api_key="sk-test", retry_backoff_seconds=0, omit_temperature=True)
        model.complete([{"role": "user", "content": "hi"}], max_tokens=8,
                        temperature=0.2)
        body = self.server.bodies[-1]  # type: ignore[attr-defined]
        self.assertNotIn("temperature", body)
        self.assertEqual(body["max_tokens"], 8)

    def test_temperature_included_by_default(self):
        model = OpenAICompatibleModel(
            name="t", base_url=self.base_url, model_id="m",
            api_key="sk-test", retry_backoff_seconds=0)
        model.complete([{"role": "user", "content": "hi"}], max_tokens=8,
                        temperature=0.2)
        body = self.server.bodies[-1]  # type: ignore[attr-defined]
        self.assertEqual(body["temperature"], 0.2)

    def test_make_model_passes_omit_temperature_and_reasoning_effort(self):
        os.environ["RFB_TEST_KEY"] = "sk-test"
        try:
            model = make_model("m", {
                "base_url": self.base_url, "model_id": "m",
                "api_key_env": "RFB_TEST_KEY", "provider": "openai_compatible",
                "omit_temperature": True,
                "extra": {"reasoning_effort": "max", "max_tokens": 32},
            })
            self.assertTrue(getattr(model, "omit_temperature"))
            model.complete([{"role": "user", "content": "hi"}], max_tokens=8,
                            temperature=0.0)
            body = self.server.bodies[-1]  # type: ignore[attr-defined]
            self.assertNotIn("temperature", body)
            self.assertEqual(body.get("reasoning_effort"), "max")
        finally:
            os.environ.pop("RFB_TEST_KEY", None)

    def test_make_model_missing_key_clear_error(self):
        with self.assertRaises(ModelConfigurationError) as ctx:
            make_model("m", {
                "base_url": self.base_url, "model_id": "m",
                "api_key_env": "RFB_DEFINITELY_NOT_SET",
                "provider": "openai_compatible",
            })
        self.assertIn("RFB_DEFINITELY_NOT_SET", str(ctx.exception))


class TestProviderErrorParsing(unittest.TestCase):
    def test_ecnu_detail_format(self):
        payload = {"detail": {"type": "model_concurrency_exceeded",
                               "message": "当前模型并发请求数已达上限，请稍后重试",
                               "max_concurrency": 5}}
        msg = _provider_error_message(payload, 429)
        self.assertIn("429", msg)
        self.assertIn("并发", msg)

    def test_standard_error_format(self):
        msg = _provider_error_message({"error": {"message": "boom"}}, 500)
        self.assertIn("boom", msg)

    def test_detail_string(self):
        msg = _provider_error_message({"detail": "token 无效"}, 401)
        self.assertIn("token 无效", msg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
