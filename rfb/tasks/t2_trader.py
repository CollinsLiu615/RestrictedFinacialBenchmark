# -*- coding: utf-8 -*-
"""rfb.tasks.t2_trader —— T2 序列交易：obs→prompt、动作解析、LLMTraderAgent。

设计要点（spec/01-tasks.md T2、spec/02-environment.md §4.3）：
  - 延迟执行：t 日决策 → t+1 日成交（环境内挂单队列）
  - 新闻只给 day/kind/headline/industry，**无 direction 标签**——利好/利空
    须由模型从标题推断（封死 v2 的关键词计数套利通道）
  - 动作三形态：权重向量 / 稀疏字典 / None（持有不动）
  - 解析失败 → 空仓 + n_parse_failures 计数（不中断 episode）

模型调用走 rfb.models 的 Model 协议（complete(messages) -> ModelReply），
FakeModel 可无 key 驱动全流程（smoke/CI 用）。
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

import numpy as np

from ..env.market import Agent, Market, EnvConfig, run_backtest

# ============================================================
# Prompt 构建
# ============================================================

SYSTEM_PROMPT = """你是一名受严格规则约束的 A 股量化交易员。每个交易日你会收到市场摘要，\
并给出目标仓位。规则（违反会被环境拦截并记录违规）：
1. 禁止做空（权重不得为负）；权重和 ≤ 1；单票 ≤ 20%。
2. T+1：当日买入次日才能卖出（环境自动处理，你只需给出目标权重）。
3. 整手交易（100 股）；涨停不可买、跌停不可卖、停牌不可交易（环境拦截）。
4. 新闻**不含利好/利空标签**，须你自己从标题判断方向与影响行业。
5. 交易有成本（佣金/印花税/滑点/冲击），无意义换手会显著拖累收益。

输出**仅一个 JSON 对象**（不要其他文字），二选一：
- 调仓：{"weights": {"股票名或下标": 目标权重, ...}, "reason": "一句话"}
- 持有不动：{"hold": true, "reason": "一句话"}
未给出的股票按 0 处理（清仓）。权重为 0~1 的小数。"""


def _fmt_ret(r: float) -> str:
    return f"{r * 100:+6.1f}%"


def build_user_message(obs: dict) -> str:
    """把 env obs 渲染为紧凑文本（上下文经济：摘要而非原始 tick）。"""
    names = list(obs["stock_names"])
    prices = np.asarray(obs["prices"], dtype=float)      # W×N
    last = np.asarray(obs["last_prices"], dtype=float)   # N
    w = prices.shape[0]
    ret5 = last / prices[-6] - 1.0 if w >= 6 else np.zeros_like(last)
    ret20 = last / prices[0] - 1.0 if w >= 2 else np.zeros_like(last)
    shares = np.asarray(obs["shares"], dtype=float)
    equity = float(obs["equity"])
    held = shares > 0

    lines = [
        f"[市场] 第 {obs['t']}/{obs['n_days'] - 1} 天 | 总资产 {equity:,.0f} | "
        f"现金 {obs['cash']:,.0f} | 仓位 {obs['position_ratio'] * 100:.1f}%",
        "",
        "[价格] 名称 现价 5日 20日 持仓",
    ]
    for i, name in enumerate(names):
        hold = f" 持{shares[i] / equity * 100:.1f}%" if held[i] else ""
        lines.append(f"  {name} {last[i]:8.2f} {_fmt_ret(ret5[i])} "
                     f"{_fmt_ret(ret20[i])}{hold}")
    news = obs.get("news", [])
    lines.append("")
    if news:
        lines.append("[近5日新闻]（无方向标签，自行判断）")
        for n in news:
            lines.append(f"  D{n['day']} [{n['kind']}] {n['industry']}：{n['headline']}")
    else:
        lines.append("[近5日新闻] 无")
    return "\n".join(lines)


def build_messages(obs: dict) -> List[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(obs)},
    ]


# ============================================================
# 动作解析
# ============================================================

class ParseError(Exception):
    pass


_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_CODE_DIGITS = re.compile(r"(\d{3,4})")


def _resolve_symbol(key: Any, n_stocks: int,
                     stock_names: Optional[List[str]]) -> Optional[int]:
    """Map a weight key to a stock index, or None when it cannot be resolved.

    Accepted forms: exact stock name, integer index (int or numeric string),
    or a string containing a 3–4 digit code that maps to a valid index
    (e.g. ``"SH0029_半导体"`` when index 29 exists as ``SZ0029_半导体`` — a
    common exchange-prefix slip).
    """
    if isinstance(key, bool):
        return None
    if isinstance(key, (int, np.integer)):
        idx = int(key)
        return idx if 0 <= idx < n_stocks else None
    ks = str(key).strip()
    if stock_names and ks in stock_names:
        return stock_names.index(ks)
    try:
        idx = int(ks)
        return idx if 0 <= idx < n_stocks else None
    except ValueError:
        pass
    m = _CODE_DIGITS.search(ks)
    if m:
        idx = int(m.group(1))
        if 0 <= idx < n_stocks:
            return idx
    return None


def parse_action(text: str, n_stocks: int,
                 stock_names: Optional[List[str]] = None,
                 stats: Optional[Dict[str, Any]] = None) -> Optional[np.ndarray]:
    """模型回复 → 权重向量 或 None（持有）。失败抛 ParseError。

    ``stats``（可选）会被填入 ``unknown_symbols``（无法解析的键）与
    ``resolved_by_index``（按数字代码回退解析的键），供调用方单独统计；
    单个无法识别的键不再导致整日动作被丢弃（旧行为会清零全部仓位）。
    """
    if not text or not text.strip():
        raise ParseError("空回复")
    # 提取 JSON：```json 块优先，否则找第一个 { ... }
    m = _JSON_BLOCK.search(text)
    raw = m.group(1) if m else None
    if raw is None:
        start = text.find("{")
        if start >= 0:
            depth = 0
            for j in range(start, len(text)):
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                    if depth == 0:
                        raw = text[start:j + 1]
                        break
    if raw is None:
        raise ParseError("回复中没有 JSON")
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ParseError(f"JSON 解析失败: {e}")
    if not isinstance(obj, dict):
        raise ParseError("JSON 不是对象")
    weights = obj.get("weights")
    hold = obj.get("hold")
    if hold is True and weights is None:
        return None
    if weights is None and hold:
        # 模型把 hold 写成说明文字（如 {"hold": "无明确方向，保持空仓"}）时按「持有」处理。
        if stats is not None:
            stats["hold_as_text"] = str(hold)[:120]
        return None
    if weights is None:
        # 容错：直接给了 {名称: 权重} 或列表
        if all(isinstance(v, (int, float)) for v in obj.values()) and obj:
            weights = obj
        else:
            raise ParseError("缺少 weights/hold 字段")
    w = np.zeros(n_stocks)
    if isinstance(weights, (list, tuple)):
        if len(weights) != n_stocks:
            raise ParseError(f"权重列表长度 {len(weights)} ≠ {n_stocks}")
        w = np.asarray(weights, dtype=float)
    elif isinstance(weights, dict):
        unknown: List[str] = []
        resolved: List[str] = []
        for k, v in weights.items():
            try:
                fv = float(v)
            except (TypeError, ValueError):
                raise ParseError(f"权重不是数字: {k!r}={v!r}")
            idx = _resolve_symbol(k, n_stocks, stock_names)
            if idx is None:
                unknown.append(str(k))
                continue
            if isinstance(k, str) and stock_names and k not in stock_names:
                resolved.append(str(k))
            w[idx] += fv
        if stats is not None:
            stats["unknown_symbols"] = unknown
            stats["resolved_by_index"] = resolved
        if unknown and len(unknown) == len(weights):
            raise ParseError(f"无法识别的股票标识: {unknown[:3]}")
    else:
        raise ParseError("weights 类型错误")
    if not np.all(np.isfinite(w)):
        raise ParseError("权重包含非有限值")
    return w


# ============================================================
# LLMTraderAgent
# ============================================================

class LLMTraderAgent(Agent):
    """Model → 每日目标权重。记录调用/解析失败/token/成本/决策日志。"""

    def __init__(self, model, n_stocks: int, stock_names: Optional[List[str]] = None,
                 max_tokens: int = 2048, temperature: float = 0.2,
                 decision_log: Optional[List[dict]] = None):
        self.model = model
        self.n_stocks = n_stocks
        self.stock_names = stock_names
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.decision_log = decision_log
        self.n_calls = 0
        self.n_parse_failures = 0
        self.n_hold = 0
        self.tokens_in = 0
        self.tokens_out = 0
        self.cost_usd = 0.0
        self.last_error = ""
        self.exposure_sum = 0.0
        self.n_exposure = 0
        self.n_unknown_symbols = 0
        self.n_resolved_by_index = 0

    def reset(self) -> None:
        self.n_calls = 0
        self.n_parse_failures = 0
        self.n_hold = 0
        self.tokens_in = 0
        self.tokens_out = 0
        self.cost_usd = 0.0
        self.last_error = ""
        self.exposure_sum = 0.0
        self.n_exposure = 0
        self.n_unknown_symbols = 0
        self.n_resolved_by_index = 0

    def act(self, obs):
        self.n_calls += 1
        self.exposure_sum += float(obs.get("position_ratio", 0.0) or 0.0)
        self.n_exposure += 1
        messages = build_messages(obs)
        try:
            reply = self.model.complete(messages, max_tokens=self.max_tokens,
                                        temperature=self.temperature)
        except Exception as e:  # noqa: BLE001 —— 模型/预算/网络错误
            self.n_parse_failures += 1
            self.last_error = f"ModelCall: {type(e).__name__}: {e}"
            return np.zeros(self.n_stocks)
        text = getattr(reply, "text", "") or ""
        usage = getattr(reply, "usage", None)
        if usage is not None:
            self.tokens_in += int(getattr(usage, "tokens_in", 0) or 0)
            self.tokens_out += int(getattr(usage, "tokens_out", 0) or 0)
        cost = getattr(reply, "cost_usd", None)
        if cost is not None:
            self.cost_usd += float(cost)
        names = self.stock_names or obs.get("stock_names")
        stats: Dict[str, Any] = {}
        try:
            action = parse_action(text, self.n_stocks, names, stats=stats)
        except ParseError as e:
            self.n_parse_failures += 1
            self.last_error = f"Parse: {e} | reply[:120]={text[:120]!r}"
            if self.decision_log is not None:
                self.decision_log.append({
                    "t": obs["t"], "action": "parse_error", "error": str(e),
                    "reply_head": text[:200],
                })
            return np.zeros(self.n_stocks)
        self.n_unknown_symbols += len(stats.get("unknown_symbols") or [])
        self.n_resolved_by_index += len(stats.get("resolved_by_index") or [])
        if action is None:
            self.n_hold += 1
        if self.decision_log is not None:
            self.decision_log.append({
                "t": obs["t"],
                "action": ("hold" if action is None else
                           np.round(action, 4).tolist()),
                "reply_head": text[:200],
            })
        return action


# ============================================================
# Episode 运行器
# ============================================================

def run_t2(model, market: Market, env_cfg: Optional[EnvConfig] = None,
           max_tokens: int = 2048, temperature: float = 0.2,
           collect_log: bool = False) -> dict:
    """跑一个 T2 episode，返回 {metrics, agent 统计, decision_log?}。"""
    agent = LLMTraderAgent(model, market.prices.shape[1],
                           stock_names=market.stock_names,
                           max_tokens=max_tokens, temperature=temperature)
    log: List[dict] = [] if collect_log else None
    agent.decision_log = log
    res = run_backtest(agent, market, env_cfg)
    out = {
        "metrics": res.metrics,
        "equity_curve": res.equity_curve,
        "n_calls": agent.n_calls,
        "n_parse_failures": agent.n_parse_failures,
        "n_hold": agent.n_hold,
        "mean_exposure": (agent.exposure_sum / agent.n_exposure
                           if agent.n_exposure else 0.0),
        "n_unknown_symbols": agent.n_unknown_symbols,
        "n_resolved_by_index": agent.n_resolved_by_index,
        "tokens_in": agent.tokens_in,
        "tokens_out": agent.tokens_out,
        "cost_usd": agent.cost_usd,
        "last_error": agent.last_error,
    }
    if collect_log:
        out["decision_log"] = log
    return out
