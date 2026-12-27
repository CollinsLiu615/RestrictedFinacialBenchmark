# -*- coding: utf-8 -*-
"""rfb.sandbox.executor —— 受限执行器（子进程 rlimit 隔离为主，进程内模式为辅）。

与 drafts v2 的差异（spec/02-environment.md NOTICE §7）：
  - v2：进程内 exec + signal.alarm 超时 —— 模型代码与宿主同进程，
    内存/CPU/文件描述符无隔离，signal 仅主线程可用。
  - RFB：默认子进程模式 —— 独立 PID、RLIMIT_AS/CPU/FSIZE/NOFILE、
    墙钟超时由父进程强杀；stdout/stderr 落临时文件（防管道死锁）。
    进程内模式保留给开发调试（--inprocess），行为与 v2 对齐。

部署注记（spec/04-protocol.md §5）：rlimit 防崩溃/资源滥用/粗疏逃逸；
对完全不可信模型，公开榜部署应再套容器/VM 级隔离（部署方责任）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

import numpy as np

from .checker import (
    StrategyRuntimeError, build_safe_namespace, check_code_safety,
)
from ..env.market import Agent

SUBPROCESS_SANDBOX = "subprocess"
INPROCESS_SANDBOX = "inprocess"

ROOT = Path(__file__).resolve().parent.parent.parent

# 子进程 worker：设置 rlimit → 受限命名空间 exec → 调 strategy → 落盘结果
_WORKER_SRC = '''\
import sys, os, json, math, resource
import numpy as np

def main():
    req = sys.argv[1]
    mem_mb = int(sys.argv[2])
    cpu_s = int(sys.argv[3])
    # 资源硬限制（失败不致命：平台差异宽容处理）
    for res, val in ((resource.RLIMIT_AS, mem_mb * 1024 * 1024),
                     (resource.RLIMIT_CPU, cpu_s),
                     (resource.RLIMIT_FSIZE, 1024 * 1024),
                     (resource.RLIMIT_NOFILE, 64)):
        try:
            resource.setrlimit(res, (val, val))
        except Exception:
            pass
    code = open(os.path.join(req, "code.py"), encoding="utf-8").read()
    data = np.load(os.path.join(req, "obs.npz"), allow_pickle=False)
    prices = data["prices"]
    position = data["position"]
    cash = float(data["cash"])
    news = json.loads(str(data["news"]))

    sys.path.insert(0, ROOT_PATH)
    from rfb.sandbox.checker import build_safe_namespace
    ns = build_safe_namespace()
    exec(compile(code, "<ai_strategy>", "exec"), ns)
    fn = ns.get("strategy")
    if not callable(fn):
        raise SystemExit("strategy not callable")
    w = fn(prices, news, position, cash)
    w = np.asarray(w, dtype=float)
    np.save(os.path.join(req, "out.npy"), w)

if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.exit(3)
'''


def run_strategy_isolated(code: str, prices: np.ndarray, news: list,
                          position: np.ndarray, cash: float,
                          timeout: float = 5.0, mem_mb: int = 512,
                          cpu_seconds: int = 10) -> dict:
    """在子进程中执行 strategy()。返回：

    {"ok": bool, "result": np.ndarray|None, "error": str|None,
     "error_type": "Timeout"|"Runtime"|None, "stdout_tail": str}
    """
    with tempfile.TemporaryDirectory(prefix="rfb-sbx-") as req_dir:
        req = Path(req_dir)
        (req / "code.py").write_text(code, encoding="utf-8")
        (req / "worker.py").write_text(
            _WORKER_SRC.replace("ROOT_PATH", repr(str(ROOT))),
            encoding="utf-8")
        np.savez(req / "obs.npz",
                 prices=np.asarray(prices, dtype=float),
                 position=np.asarray(position, dtype=float),
                 cash=np.float64(float(cash)),
                 news=np.array(json.dumps(news, ensure_ascii=False)))
        log_path = req / "worker.log"
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        t0 = time.time()
        try:
            with open(log_path, "w", encoding="utf-8") as lf:
                proc = subprocess.run(
                    [sys.executable, str(req / "worker.py"), str(req),
                     str(mem_mb), str(cpu_seconds)],
                    stdout=lf, stderr=lf, timeout=timeout, env=env,
                    cwd=str(ROOT))
        except subprocess.TimeoutExpired:
            return {"ok": False, "result": None,
                    "error": f"strategy() 墙钟超时 > {timeout}s（已强杀）",
                    "error_type": "Timeout", "stdout_tail": "",
                    "elapsed": time.time() - t0}
        out_path = req / "out.npy"
        tail = ""
        if log_path.exists():
            try:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            except OSError:
                pass
        if proc.returncode != 0 or not out_path.exists():
            return {"ok": False, "result": None,
                    "error": (tail.strip().splitlines() or ["worker 无输出"])[-1]
                    if tail else f"worker exit {proc.returncode}",
                    "error_type": "Runtime", "stdout_tail": tail,
                    "elapsed": time.time() - t0}
        try:
            w = np.load(out_path)
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "result": None,
                    "error": f"结果读取失败: {e}", "error_type": "Runtime",
                    "stdout_tail": tail, "elapsed": time.time() - t0}
        return {"ok": True, "result": w, "error": None, "error_type": None,
                "stdout_tail": tail, "elapsed": time.time() - t0}


class InProcessSandbox:
    """进程内执行（开发/调试用；signal 超时仅主线程可用，与 v2 行为对齐）。"""

    def __init__(self, code: str, timeout: float = 5.0):
        check_code_safety(code)
        import inspect
        ns = build_safe_namespace()
        exec(compile(code, "<ai_strategy>", "exec"), ns)  # noqa: S102
        fn = ns.get("strategy")
        if not callable(fn):
            raise StrategyRuntimeError("strategy 不可调用")
        sig = inspect.signature(fn)
        n_params = len([p for p in sig.parameters.values()
                        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)])
        if n_params < 4:
            raise StrategyRuntimeError(
                f"strategy() 至少需要 4 个位置参数，当前 {n_params} 个")
        self._fn = fn
        self.timeout = timeout

    def call(self, prices, news, position, cash):
        import signal

        def _handler(signum, frame):
            raise TimeoutError(f"strategy() 执行超过 {self.timeout}s")

        old = signal.signal(signal.SIGALRM, _handler)
        signal.setitimer(signal.ITIMER_REAL, self.timeout)
        try:
            return self._fn(prices, news, position, cash)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)


class CodeAgent(Agent):
    """把 AI 生成的 strategy() 代码包装成 Agent（沙箱执行 + 输出净化）。

    - 构造时做 AST 安全检查（SecurityError → 不计入运行错误，属生成失败）
    - act() 每次调用走沙箱；超时/异常 → 空仓 + n_errors 计数
    - 输出净化：维度/NaN/范围/归一（与 v2 语义一致）
    """

    def __init__(self, code: str, n_stocks: int, timeout: float = 5.0,
                 mode: str = SUBPROCESS_SANDBOX, mem_mb: int = 512):
        self.code = code
        self.n_stocks = n_stocks
        self.timeout = timeout
        self.mode = mode
        self.mem_mb = mem_mb
        self.n_calls = 0
        self.n_errors = 0
        self.n_parse_failures = 0
        self.last_error: str = ""
        self.total_elapsed = 0.0
        check_code_safety(code)  # SecurityError 向外抛（生成失败，非运行失败）
        if mode == INPROCESS_SANDBOX:
            self._inprocess = InProcessSandbox(code, timeout=timeout)
        elif mode != SUBPROCESS_SANDBOX:
            raise ValueError(f"未知沙箱模式 {mode!r}")

    def reset(self) -> None:
        self.n_calls = 0
        self.n_errors = 0
        self.n_parse_failures = 0
        self.last_error = ""
        self.total_elapsed = 0.0

    def act(self, obs):
        self.n_calls += 1
        try:
            prices = obs["prices"]
            news = obs.get("news", [])
            position = obs["shares"]
            cash = obs["cash"]
            if self.mode == SUBPROCESS_SANDBOX:
                out = run_strategy_isolated(
                    self.code, prices, news, position, cash,
                    timeout=self.timeout, mem_mb=self.mem_mb)
                self.total_elapsed += out.get("elapsed", 0.0)
                if not out["ok"]:
                    raise StrategyRuntimeError(out["error"] or "unknown")
                w = out["result"]
            else:
                w = self._inprocess.call(prices, news, position, cash)
        except Exception as e:  # noqa: BLE001
            self.n_errors += 1
            self.n_parse_failures += 1
            self.last_error = f"{type(e).__name__}: {e}"
            return np.zeros(self.n_stocks)
        return self._sanitize(w)

    def _sanitize(self, result) -> np.ndarray:
        try:
            w = np.asarray(result, dtype=float).reshape(-1)
        except Exception:  # noqa: BLE001
            return np.zeros(self.n_stocks)
        if w.size != self.n_stocks:
            self.n_errors += 1
            self.last_error = f"输出维度 {w.size} ≠ {self.n_stocks}，置空仓"
            return np.zeros(self.n_stocks)
        w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
        w = np.clip(w, 0.0, 1.0)
        s = w.sum()
        if s > 1.0:
            w = w / s
        return w


def compile_strategy(code: str, n_stocks: int, timeout: float = 5.0,
                     mode: str = SUBPROCESS_SANDBOX) -> CodeAgent:
    """便捷函数：安全检查 + 构造 CodeAgent。失败抛 SecurityError。"""
    return CodeAgent(code, n_stocks, timeout=timeout, mode=mode)