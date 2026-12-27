#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RFB 全量测试入口：python3 tests/run_all.py

发现 tests/test_*.py 并以 unittest 运行（无需 pytest）。
T-002 验收标准：本入口全绿。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    loader = unittest.TestLoader()
    # tests/ 不是包：各 test 文件自带 sys.path 引导，直接以 tests/ 为顶层发现
    suite = loader.discover(str(ROOT / "tests"), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())