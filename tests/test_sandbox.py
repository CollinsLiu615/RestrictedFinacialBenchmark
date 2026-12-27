# -*- coding: utf-8 -*-
"""rfb.sandbox 测试：逃逸向量拦截、子进程隔离、超时强杀、输出净化。

运行：python3 tests/run_all.py  或  python3 tests/test_sandbox.py
"""
from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rfb.sandbox.checker import (ESCAPE_VECTORS, SecurityError, EscapeVectorError,
                                 check_code_safety, extract_code)
from rfb.sandbox.executor import (CodeAgent, InProcessSandbox,
                                  run_strategy_isolated)

SAFE_CODE = (
    "import numpy as np\n"
    "def strategy(prices, news, position, cash):\n"
    "    n = prices.shape[1]\n"
    "    w = np.zeros(n)\n"
    "    w[:2] = 0.05\n"
    "    return w\n"
)


def _prices(n_days=20, n_stocks=30):
    return np.linspace(10.0, 12.0, n_days * n_stocks).reshape(n_days, n_stocks)


class TestEscapeVectors(unittest.TestCase):
    def test_all_vectors_blocked(self):
        for v in ESCAPE_VECTORS:
            with self.subTest(vector=v["name"]):
                with self.assertRaises(SecurityError):
                    check_code_safety(v["code"])

    def test_vector_count(self):
        self.assertGreaterEqual(len(ESCAPE_VECTORS), 12)

    def test_safe_code_passes(self):
        check_code_safety(SAFE_CODE)          # 不抛异常

    def test_missing_strategy(self):
        with self.assertRaises(SecurityError):
            check_code_safety("x = 1\n")

    def test_size_limits(self):
        long_code = "def strategy(a,b,c,d):\n" + "    pass\n" * 250
        with self.assertRaises(SecurityError):
            check_code_safety(long_code)
        fat = "def strategy(a,b,c,d):\n    return 0\n" + "#" * 50_001
        with self.assertRaises(SecurityError):
            check_code_safety(fat)

    def test_syntax_error(self):
        with self.assertRaises(SecurityError):
            check_code_safety("def strategy(:\n")


class TestSubprocessExecution(unittest.TestCase):
    def test_valid_code_runs(self):
        out = run_strategy_isolated(SAFE_CODE, _prices(), [], np.zeros(30), 1e6,
                                    timeout=30)
        self.assertTrue(out["ok"], out.get("error"))
        w = np.asarray(out["result"])
        self.assertEqual(w.shape, (30,))
        self.assertAlmostEqual(float(w.sum()), 0.10, places=6)

    def test_timeout_killed(self):
        evil = ("def strategy(prices, news, position, cash):\n"
                "    while True:\n"
                "        pass\n")
        check_code_safety(evil)               # 静态不拦（合法循环）
        t0 = time.time()
        out = run_strategy_isolated(evil, _prices(), [], np.zeros(30), 1e6,
                                    timeout=2)
        self.assertFalse(out["ok"])
        self.assertEqual(out["error_type"], "Timeout")
        self.assertLess(time.time() - t0, 10)  # 墙钟强杀生效

    def test_runtime_error_reported(self):
        bad = ("def strategy(prices, news, position, cash):\n"
               "    raise ValueError('boom')\n")
        out = run_strategy_isolated(bad, _prices(), [], np.zeros(30), 1e6,
                                    timeout=30)
        self.assertFalse(out["ok"])
        self.assertEqual(out["error_type"], "Runtime")
        self.assertIn("boom", out["error"] + out.get("stdout_tail", ""))

    @unittest.skipIf(sys.platform == "darwin",
                     "RLIMIT_AS 在 macOS 不强制执行（机制已设置，CI Linux 上验证拦截）")
    def test_memory_limit(self):
        bomb = ("import numpy as np\n"
                "def strategy(prices, news, position, cash):\n"
                "    x = np.zeros(10 ** 10)\n"   # 80GB，RLIMIT_AS 应拦截
                "    return np.zeros(prices.shape[1])\n")
        check_code_safety(bomb)
        out = run_strategy_isolated(bomb, _prices(), [], np.zeros(30), 1e6,
                                    timeout=60, mem_mb=512)
        self.assertFalse(out["ok"])           # 被 rlimit 拦下或崩溃，均计失败


class TestInProcessAndAgent(unittest.TestCase):
    def test_inprocess_runs(self):
        sbx = InProcessSandbox(SAFE_CODE, timeout=10)
        w = sbx.call(_prices(), [], np.zeros(30), 1e6)
        self.assertAlmostEqual(float(np.asarray(w).sum()), 0.10, places=6)

    def test_code_agent_sanitize(self):
        # 输出维度错误 → 空仓 + 记录
        bad_dim = ("def strategy(prices, news, position, cash):\n"
                   "    return np.zeros(prices.shape[1] + 5)\n")
        ag = CodeAgent(bad_dim, 30, mode="inprocess")
        w = ag.act({"prices": _prices(), "news": [], "shares": np.zeros(30),
                    "cash": 1e6})
        self.assertEqual(w.shape, (30,))
        self.assertEqual(w.sum(), 0.0)
        self.assertEqual(ag.n_errors, 1)

        # 权重和 > 1 → 归一
        over = ("import numpy as np\n"
                "def strategy(prices, news, position, cash):\n"
                "    return np.ones(prices.shape[1])\n")
        ag2 = CodeAgent(over, 30, mode="inprocess")
        w2 = ag2.act({"prices": _prices(), "news": [], "shares": np.zeros(30),
                      "cash": 1e6})
        self.assertAlmostEqual(float(w2.sum()), 1.0, places=6)

    def test_code_agent_runtime_error_isolated(self):
        bad = ("def strategy(prices, news, position, cash):\n"
               "    raise RuntimeError('x')\n")
        ag = CodeAgent(bad, 30, mode="inprocess")
        w = ag.act({"prices": _prices(), "news": [], "shares": np.zeros(30),
                    "cash": 1e6})
        self.assertEqual(w.sum(), 0.0)
        self.assertEqual(ag.n_errors, 1)
        self.assertIn("RuntimeError", ag.last_error)

    def test_security_error_on_construct(self):
        with self.assertRaises(SecurityError):
            CodeAgent("import os\ndef strategy(a,b,c,d): return 0", 30)


class TestExtractCode(unittest.TestCase):
    def test_python_block(self):
        text = f"这是代码：\n```python\n{SAFE_CODE}\n```\n希望有帮助"
        self.assertEqual(extract_code(text), SAFE_CODE.strip())

    def test_bare_code(self):
        self.assertIn("def strategy", extract_code(SAFE_CODE))

    def test_no_code(self):
        self.assertIsNone(extract_code("我不知道"))
        self.assertIsNone(extract_code(None))


if __name__ == "__main__":
    unittest.main(verbosity=2)