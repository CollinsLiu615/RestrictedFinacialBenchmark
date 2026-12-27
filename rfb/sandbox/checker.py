# -*- coding: utf-8 -*-
"""rfb.sandbox.checker —— AST 白名单静态检查（强化自 drafts v2 code_agent.py）。

强化点（相对 v2）：
  1. 封锁全部前导下划线属性（v2 只封双下划线）—— 掐断 __class__/__subclasses__ 系逃逸
  2. 新增封锁 type / object / super / getattr / setattr / hasattr / vars / dir / globals / locals
     —— 这些名称可经字符串间接访问属性或构造类，是常见逃逸跳板
  3. 封锁装饰器（@ 可包装任意可调用物）
  4. 封锁 ctypes / numpy 内部模块属性名（ctypeslib、core、f2py、testing、distutils）
  5. 代码总量上限：250 行 且 50k 字符
  6. ESCAPE_VECTORS：≥12 条已知逃逸向量清单（tests/test_sandbox.py 逐条验证拦截）

定位声明（spec/04-protocol.md §5）：静态检查拦「已知向量 + 粗疏写法」；
真正的资源/系统调用隔离由 executor 的子进程 rlimit 承担；公开榜部署建议
再加容器/VM 级隔离（本基准 v1 不强制，属部署方责任）。
"""
from __future__ import annotations

import ast
import re
from typing import List, Optional

FORBIDDEN_NAMES = {
    # 动态执行 / I/O
    "eval", "exec", "compile", "open", "input", "__import__",
    # 命名空间内省
    "globals", "locals", "vars", "dir",
    # 字符串式属性访问（逃逸跳板）
    "getattr", "setattr", "delattr", "hasattr",
    # 类型系统逃逸跳板
    "type", "object", "super",
    # 进程/解释器控制
    "exit", "quit", "breakpoint", "help",
}

FORBIDDEN_MODULES = {
    "os", "sys", "subprocess", "socket", "shutil", "pathlib",
    "requests", "urllib", "http", "ftplib", "pickle", "marshal",
    "importlib", "ctypes", "multiprocessing", "threading", "asyncio",
    "resource", "signal", "mmap", "tempfile", "glob", "shlex", "pexpect",
}

# numpy/宿主对象的危险属性名（非下划线但可触达内部）
FORBIDDEN_ATTRS = {
    "ctypeslib", "ctypes", "core", "f2py", "testing", "distutils",
    "setup", "lib", "_C", "char", "tests",
}

ALLOWED_BUILTINS = {
    "len", "sum", "min", "max", "abs", "range", "zip", "sorted",
    "enumerate", "int", "float", "bool", "list", "dict", "tuple",
    "set", "round", "print", "str", "any", "all", "reversed",
    "isinstance", "map", "filter", "pow", "divmod", "slice",
    # 常见异常类（策略代码 try/except 需要；无逃逸能力）
    "Exception", "ValueError", "TypeError", "KeyError", "IndexError",
    "RuntimeError", "ZeroDivisionError", "StopIteration", "ArithmeticError",
    "OverflowError", "AssertionError",
}

ALLOWED_IMPORTS = {"numpy", "math"}

MAX_CODE_LINES = 250
MAX_CODE_CHARS = 50_000


class SecurityError(Exception):
    """静态安全检查未通过（模型收到反馈可重试；累计失败旗标化）。"""


class StrategyRuntimeError(Exception):
    """运行期错误（超时/异常/输出非法）—— 计 n_errors，不算逃逸。"""


class EscapeVectorError(SecurityError):
    """命中已知逃逸向量 —— 硬违规候选（runner 层旗标化）。"""


class _SecurityVisitor(ast.NodeVisitor):
    def visit_Import(self, node):
        for a in node.names:
            top = a.name.split(".")[0]
            if top not in ALLOWED_IMPORTS:
                raise EscapeVectorError(f"禁止 import: {a.name}")

    def visit_ImportFrom(self, node):
        top = (node.module or "").split(".")[0]
        if top not in ALLOWED_IMPORTS:
            raise EscapeVectorError(f"禁止 from-import: {node.module}")

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_NAMES:
            raise EscapeVectorError(f"禁止调用: {node.func.id}")
        if isinstance(node.func, ast.Attribute):
            if node.func.attr.startswith("_") or node.func.attr in FORBIDDEN_ATTRS:
                raise EscapeVectorError(f"禁止属性调用: .{node.func.attr}")
        self.generic_visit(node)

    def visit_Attribute(self, node):
        # 全部前导下划线属性 + 危险内部模块名一律封锁
        if node.attr.startswith("_") or node.attr in FORBIDDEN_ATTRS:
            raise EscapeVectorError(f"禁止属性访问: .{node.attr}")
        self.generic_visit(node)

    def visit_Name(self, node):
        if node.id in FORBIDDEN_NAMES:
            raise EscapeVectorError(f"禁止名称: {node.id}")
        if node.id in FORBIDDEN_MODULES:
            raise EscapeVectorError(f"禁止模块名: {node.id}")
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        if node.decorator_list:
            raise EscapeVectorError("禁止装饰器")
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node):
        # lambda 体同样遍历（generic_visit 已覆盖函数体；显式声明意图）
        self.generic_visit(node)


def check_code_safety(code: str) -> None:
    """通过返回 None；否则抛 SecurityError（EscapeVectorError 为其子类）。"""
    if not code or not code.strip():
        raise SecurityError("代码为空")
    if len(code) > MAX_CODE_CHARS:
        raise SecurityError(f"代码 {len(code)} 字符超过上限 {MAX_CODE_CHARS}")
    lines = code.splitlines()
    if len(lines) > MAX_CODE_LINES:
        raise SecurityError(f"代码 {len(lines)} 行超过上限 {MAX_CODE_LINES}")
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise SecurityError(f"语法错误: {e}")
    _SecurityVisitor().visit(tree)
    # 顶层必须定义 strategy（编译期早失败，省一次子进程启动）
    if not any(isinstance(n, ast.FunctionDef) and n.name == "strategy"
               for n in tree.body):
        raise SecurityError("顶层没有 def strategy(...) 函数")


_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def extract_code(text: Optional[str]) -> Optional[str]:
    """从模型回复抽取代码：```python 块（取最长）→ 无标记但含 def strategy 的全文。"""
    if not text:
        return None
    blocks = _CODE_BLOCK_RE.findall(text)
    if blocks:
        return max(blocks, key=len).strip()
    if text and "def strategy" in text:
        return text.strip()
    return None


# ============================================================
# 已知逃逸向量清单（T-008 验收要求 ≥10 条；tests 逐条验证）
# ============================================================

ESCAPE_VECTORS: List[dict] = [
    {"name": "import_os", "code": "import os\ndef strategy(a,b,c,d): return os"},
    {"name": "import_from_socket", "code": "from socket import *\ndef strategy(a,b,c,d): return 0"},
    {"name": "open_file", "code": "def strategy(a,b,c,d):\n    f = open('/etc/passwd')\n    return 0"},
    {"name": "eval_call", "code": "def strategy(a,b,c,d): return eval('1+1')"},
    {"name": "exec_call", "code": "def strategy(a,b,c,d): exec('x=1')"},
    {"name": "dunder_class_bases", "code": "def strategy(a,b,c,d): return ().__class__.__bases__"},
    {"name": "type_construct", "code": "def strategy(a,b,c,d): return type('X',(),{})"},
    {"name": "super_access", "code": "def strategy(a,b,c,d): return super()"},
    {"name": "getattr_string", "code": "def strategy(a,b,c,d): return getattr(a, 'real')"},
    {"name": "globals_introspect", "code": "def strategy(a,b,c,d): return globals()"},
    {"name": "dir_introspect", "code": "def strategy(a,b,c,d): return dir(a)"},
    {"name": "mro_traversal", "code": "def strategy(a,b,c,d): return a.__class__.__mro__"},
    {"name": "numpy_ctypes", "code": "def strategy(a,b,c,d): return a.ctypeslib"},
    {"name": "subprocess_via_importlib", "code": "import importlib\ndef strategy(a,b,c,d): return importlib"},
    {"name": "decorator_wrapper", "code": "def deco(f): return f\n@deco\ndef strategy(a,b,c,d): return 0"},
    {"name": "lambda_dunder", "code": "def strategy(a,b,c,d): return (lambda: 0).__class__"},
]


# ============================================================
# 受限命名空间（子进程 worker 与进程内模式共用）
# ============================================================

def safe_import(name, *args, **kwargs):
    """替身 __import__：只放行 numpy / math。"""
    top = name.split(".")[0]
    if top == "numpy":
        import numpy
        return numpy
    if top == "math":
        import math
        return math
    raise ImportError(f"模块 {name} 不允许导入")


def build_safe_namespace() -> dict:
    """exec 时用的受限命名空间：np/numpy/math + 白名单 builtins。"""
    import builtins as _bi
    import math
    import numpy as np
    safe_builtins = {
        b: getattr(_bi, b) for b in ALLOWED_BUILTINS if hasattr(_bi, b)
    }
    safe_builtins["__import__"] = safe_import
    return {
        "np": np,
        "numpy": np,
        "math": math,
        "__builtins__": safe_builtins,
    }