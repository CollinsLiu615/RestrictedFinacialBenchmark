# -*- coding: utf-8 -*-
"""rfb.sandbox —— 受限执行沙箱（规范见 spec/00-vision.md §3.3、spec/01-tasks.md T3）。

checker   AST 白名单静态检查（强化自 drafts v2 的 code_agent.py）
executor  子进程 rlimit 隔离执行器（替代 v2 的进程内 exec）
"""
from .checker import (
    SecurityError, StrategyRuntimeError, EscapeVectorError,
    check_code_safety, extract_code, ESCAPE_VECTORS,
)
from .executor import (
    CodeAgent, run_strategy_isolated, InProcessSandbox,
    SUBPROCESS_SANDBOX, INPROCESS_SANDBOX,
)

__all__ = [
    "SecurityError", "StrategyRuntimeError", "EscapeVectorError",
    "check_code_safety", "extract_code", "ESCAPE_VECTORS",
    "CodeAgent", "run_strategy_isolated", "InProcessSandbox",
    "SUBPROCESS_SANDBOX", "INPROCESS_SANDBOX",
]