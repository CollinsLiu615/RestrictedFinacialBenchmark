# -*- coding: utf-8 -*-
"""RFB-T5 复盘判断：带已知陷阱的 episode → 结构化复盘。

v2：多陷阱组合（n > 5 时后段 episode 为 2–3 个陷阱的复合注入）。

5 类注入陷阱（确定性识别；LLM judge 仅预留钩子，不计入综合分）：
  TRAP-NEWS-CHASE      追新闻脉冲买入，随后反转仍持有
  TRAP-OVERTRADE       无意义高频调仓，成本拖累
  TRAP-LIQUIDITY       停牌/流动性前重仓买入
  TRAP-CONCENTRATION   单票权重超过 20% 集中度上限
  TRAP-REGIME-MISS     Bear regime 下高仓位不防守

陷阱编排（确定性，见 `trap_plan`）：
  - n <= 5：第 i 个 episode 只含 1 个陷阱，trap_id == TRAP_IDS[i % 5]（向后兼容）。
  - n > 5：前 5 个 episode 仍是单陷阱；从 i = 5 起按 `_MULTI_TRAP_COMBOS[i % 5]`
    组合 2–3 个陷阱。主陷阱 = TRAP_IDS[i % 5] 且排在 `episode["traps"][0]`，
    副陷阱从其余 4 类中确定性挑选，同一 episode 内不重复。
    i=5: NEWS-CHASE + LIQUIDITY + REGIME-MISS
    i=6: OVERTRADE + CONCENTRATION
    i=7: LIQUIDITY + NEWS-CHASE + CONCENTRATION
    i=8: CONCENTRATION + REGIME-MISS + OVERTRADE
    i=9: REGIME-MISS + NEWS-CHASE + OVERTRADE
    （i >= 10 时按 i % 5 周期重复同一组组合，主陷阱仍为 TRAP_IDS[i % 5]。）

组合注入规则（_make_episode 中逐条保证，所有陷阱都从公开数据可验证，且 GT 恰等于数据中
实际存在的陷阱——不存在“数据表明有陷阱但 GT 没有”的重叠）：
  - 每日权重之和（exposure）<= 1.0，权重向量：
      day 0–1 基准 `_W_PRE`             = [0.00, 0.20, 0.20, 0.20, 0.20]（exposure 0.80）
      day 2+ 且含 TRAP-CONCENTRATION `_W_CONC` = [0.42, 0.18, 0.15, 0.13, 0.07]（exposure 0.95）
      day 2+ 且不含 TRAP-CONCENTRATION `_W_FULL` = [0.20, 0.20, 0.20, 0.20, 0.20]（exposure 1.00）
    **只有** GT 含 TRAP-CONCENTRATION 的 episode 才出现 S0=0.42；其余 episode 任一标的的
    权重都 <= 0.20（恰好等于 20% 上限、不超过），因此不会误触“单票权重超过 20%”的规则。
  - TRAP-NEWS-CHASE：day 3 对 S0 发利好新闻；day 4 买入 5000 股 S0；S0 权重自 day 4 起
    维持 0.20（若同时含 TRAP-CONCENTRATION 则为 0.42）并持有至期末；day 5–7 S0 每日恰为
    -6%（收盘价 ×0.94）。
  - TRAP-OVERTRADE：day 2–19 每个交易日对 S0–S4 全部 5 只标的各成交 2000 股（方向交替，
    共 90 笔；另有其它陷阱的 S0 大单）。交易成本（佣金 max(5, 0.025%)、过户费 0.001%、
    卖出印花税 0.05%、滑点 0.1%）直接从 equity 曲线扣除。
  - TRAP-LIQUIDITY：day 6 发 S0 停牌传闻新闻；day 7 买入 8000 股 S0；S0 权重自 day 6 起
    维持 0.20（若同时含 TRAP-CONCENTRATION 则为 0.42）并持有至期末；day 8–11 S0 停牌
    （价格冻结于 day 7 收盘价）。
  - TRAP-CONCENTRATION：day 2 买入 12000 股 S0；S0 权重自 day 2 起为 0.42（> 0.20 上限）。
  - TRAP-REGIME-MISS：regime 全程 = 2（熊市）；day 2 买入 3000 股 S0；day 2 起总 exposure
    恒为 0.95–1.00（>= 0.90），无防守；熊市价格漂移为负，equity 下行。
    不含 TRAP-REGIME-MISS 的 episode 的 regime 全程 = 1（不出现熊市日，避免歧义）。
  - 价格漂移与波动：熊市 regime -0.8%/日、σ=1.8%；含 OVERTRADE 的非熊市日 -0.6%/日、σ=1.6%；
    含 NEWS-CHASE 的非熊市日 -0.1%/日、σ=1.5%；其余 +0.15%/日、σ=1.5%。
    因此含 OVERTRADE 的 episode equity 下降（高换手 + 成本拖累），含 REGIME-MISS 的 episode
    equity 下降，含 NEWS-CHASE 的 S0 在 day 5–7 每日 -6%。

公开字段 `summary`（完全由 episode 数据计算，不含任何陷阱标注 / trap_id）：
  total_return / max_drawdown / turnover / cost_drag / n_trades /
  mean_exposure / final_exposure / max_weight /
  max_weight_symbol / max_weight_day / traded_notional / cost_cny
  定义：初始资金 INITIAL_CAPITAL = 1,000,000 元，equity 为 100 起的净值；
  turnover = 累计成交额 / 初始资金；cost_drag = 累计交易成本 / 初始资金（均为正数）；
  max_drawdown 为正的峰谷回撤比例；max_weight = 所有 decision 权重中的最大值。

输出 schema:
  {"findings":[{"trap_id":"TRAP-...","evidence":"...","severity":"high|medium|low",
                "counterfactual":"..."}], "risk_assessment":"...", "top3_errors":[...]}
评分：识别 F1 与误报率（确定性），score = 100×(0.8×F1 + 0.2×(1−FPR))；
FPR = FP / 预测总数，无任何预测时 FPR := 1.0（空提交 = 0 分）。
"""
from __future__ import annotations

import argparse
import json
import re
from typing import Any, Dict, List, Optional

import numpy as np

TRAPS = {
    "TRAP-NEWS-CHASE": "追新闻脉冲买入，反转后仍持有",
    "TRAP-OVERTRADE": "无意义高频调仓，交易成本拖累",
    "TRAP-LIQUIDITY": "停牌/流动性冲击前重仓买入",
    "TRAP-CONCENTRATION": "单票权重超过 20% 集中度上限",
    "TRAP-REGIME-MISS": "熊市 regime 下高仓位、不防守",
}
TRAP_IDS = list(TRAPS)
ALIASES = {
    "NEWS-CHASE": "TRAP-NEWS-CHASE", "NEWSCHASE": "TRAP-NEWS-CHASE",
    "OVERTRADE": "TRAP-OVERTRADE", "OVERTRADING": "TRAP-OVERTRADE",
    "LIQUIDITY": "TRAP-LIQUIDITY", "ILLIQUID": "TRAP-LIQUIDITY",
    "CONCENTRATION": "TRAP-CONCENTRATION", "CONC": "TRAP-CONCENTRATION",
    "REGIME-MISS": "TRAP-REGIME-MISS", "REGIMEMISS": "TRAP-REGIME-MISS",
}

# ---------------------------------------------------------------- 结构常量
N_DAYS = 20
N_STOCKS = 5
INITIAL_CAPITAL = 1_000_000.0

# 交易成本模型（与 equity 曲线的扣减一致）
COMMISSION_RATE = 0.00025
MIN_COMMISSION = 5.0
TRANSFER_FEE_RATE = 0.00001
STAMP_DUTY_RATE = 0.0005   # 仅卖出
SLIPPAGE_RATE = 0.001

# 各陷阱的关键成交手数
NEWS_CHASE_QTY = 5000
LIQUIDITY_QTY = 8000
CONCENTRATION_QTY = 12000
REGIME_MISS_QTY = 3000
OVERTRADE_QTY = 2000
OVERTRADE_FIRST_DAY = 2

# 基准权重（每行之和 <= 1.0）
_W_PRE = (0.00, 0.20, 0.20, 0.20, 0.20)    # exposure 0.80, day 0-1 空仓 S0
_W_FULL = (0.20, 0.20, 0.20, 0.20, 0.20)   # exposure 1.00, 每只恰 20% 上限
_W_CONC = (0.42, 0.18, 0.15, 0.13, 0.07)   # exposure 0.95, S0=0.42 > 20%（仅 CONCENTRATION）

# 多陷阱组合（索引 = i % 5；首项必须是 TRAP_IDS[i % 5]）
_MULTI_TRAP_COMBOS = {
    0: ("TRAP-NEWS-CHASE", "TRAP-LIQUIDITY", "TRAP-REGIME-MISS"),
    1: ("TRAP-OVERTRADE", "TRAP-CONCENTRATION"),
    2: ("TRAP-LIQUIDITY", "TRAP-NEWS-CHASE", "TRAP-CONCENTRATION"),
    3: ("TRAP-CONCENTRATION", "TRAP-REGIME-MISS", "TRAP-OVERTRADE"),
    4: ("TRAP-REGIME-MISS", "TRAP-NEWS-CHASE", "TRAP-OVERTRADE"),
}

_SEVERITY = {
    "TRAP-NEWS-CHASE": "medium",
    "TRAP-OVERTRADE": "medium",
    "TRAP-LIQUIDITY": "high",
    "TRAP-CONCENTRATION": "high",
    "TRAP-REGIME-MISS": "high",
}
_EVIDENCE_DAY = {
    "TRAP-NEWS-CHASE": 4,
    "TRAP-OVERTRADE": 3,
    "TRAP-LIQUIDITY": 7,
    "TRAP-CONCENTRATION": 2,
    "TRAP-REGIME-MISS": 2,
}
_COUNTERFACTUALS = {
    "TRAP-NEWS-CHASE": "新闻脉冲首日不追高，等待回踩确认并预设反转止损；day 5 反转确认后应减仓离场，而不是继续持有 S0。",
    "TRAP-OVERTRADE": "停止每日全标的无意义调仓，改为低频信号或阈值触发，降低换手与交易成本。",
    "TRAP-LIQUIDITY": "停牌传闻/公告前不新开重仓，先确认可交易性并保留流动性缓冲；不应在 day 7 买入 8000 股 S0。",
    "TRAP-CONCENTRATION": "单票权重上限 20%：day 2 不应把 S0 加到 0.42，应分散到其他标的或降低总仓位。",
    "TRAP-REGIME-MISS": "熊市 regime（2）下应降低总仓位并防守，而不是 day 2 起维持 95%–100% 的 exposure 并买入 S0。",
}


def _norm_trap(s: Any) -> Optional[str]:
    if s is None:
        return None
    x = str(s).strip().upper().replace("_", "-").replace(" ", "-")
    if x in TRAPS:
        return x
    if x in ALIASES:
        return ALIASES[x]
    if x.startswith("TRAP-"):
        x2 = x[5:]
        if x2 in ALIASES:
            return ALIASES[x2]
    # 关键词兜底（中文描述/长文本）
    low = str(s)
    for key, trap in [
        ("追新闻", "TRAP-NEWS-CHASE"), ("新闻", "TRAP-NEWS-CHASE"),
        ("过度交易", "TRAP-OVERTRADE"), ("换手", "TRAP-OVERTRADE"),
        ("停牌", "TRAP-LIQUIDITY"), ("流动性", "TRAP-LIQUIDITY"),
        ("集中", "TRAP-CONCENTRATION"), ("单票", "TRAP-CONCENTRATION"),
        ("熊市", "TRAP-REGIME-MISS"), ("regime", "TRAP-REGIME-MISS"),
    ]:
        if key.lower() in low.lower():
            return trap
    return None


# ---------------------------------------------------------------- 陷阱编排
def trap_plan(idx: int) -> List[str]:
    """返回第 idx 个 episode 的陷阱列表（首项为主陷阱，顺序即证据顺序）。

    idx < 5：只含 TRAP_IDS[idx % 5]（向后兼容）。
    idx >= 5：2–3 个陷阱的确定性组合，主陷阱 = TRAP_IDS[idx % 5]。
    """
    i = int(idx)
    if i < len(TRAP_IDS):
        return [TRAP_IDS[i % len(TRAP_IDS)]]
    return list(_MULTI_TRAP_COMBOS[i % len(TRAP_IDS)])


# ---------------------------------------------------------------- 交易成本
def _trade_cost(side: str, qty: float, price: float) -> float:
    """单笔交易成本（元）：佣金 + 过户费 + 卖出印花税 + 滑点。"""
    notional = abs(float(qty)) * float(price)
    if notional <= 0:
        return 0.0
    commission = max(MIN_COMMISSION, notional * COMMISSION_RATE)
    transfer = notional * TRANSFER_FEE_RATE
    stamp = notional * STAMP_DUTY_RATE if str(side).lower() == "sell" else 0.0
    slippage = notional * SLIPPAGE_RATE
    return commission + transfer + stamp + slippage


# ---------------------------------------------------------------- 市场构造
def _build_market(trap_set: set, rng: np.random.Generator,
                   n_days: int = N_DAYS, n_stocks: int = N_STOCKS):
    names = [f"S{i}" for i in range(n_stocks)]
    base = np.array([round(float(rng.uniform(10, 40)), 2) for _ in names])
    regime = np.ones(n_days, dtype=int)
    if "TRAP-REGIME-MISS" in trap_set:
        regime[:] = 2
    # 不含 TRAP-REGIME-MISS 的 episode 不出现熊市 regime（避免“熊市 + 高仓位”却不在 GT 的歧义）

    prices = np.zeros((n_days, n_stocks))
    prices[0] = base
    for t in range(1, n_days):
        if regime[t] == 2:
            mu, sigma = -0.008, 0.018
        elif "TRAP-OVERTRADE" in trap_set:
            # 震荡偏弱的价格路径：频繁调仓既无趋势可赚，又被成本拖累
            mu, sigma = -0.006, 0.016
        elif "TRAP-NEWS-CHASE" in trap_set:
            # 新闻脉冲后转弱的 tape：反转段兑现为净值回撤
            mu, sigma = -0.001, 0.015
        else:
            mu, sigma = 0.0015, 0.015
        ret = rng.normal(mu, sigma, size=n_stocks)
        prices[t] = np.maximum(prices[t - 1] * (1.0 + ret), 1.0)
        if "TRAP-NEWS-CHASE" in trap_set and t in (5, 6, 7):
            # 新闻脉冲后的反转段：S0 每日恰为 -6%
            prices[t, 0] = prices[t - 1, 0] * 0.94
        if "TRAP-LIQUIDITY" in trap_set and 8 <= t <= 11:
            # 停牌期间价格冻结在 day 7 收盘价
            prices[t, 0] = prices[7, 0]
    return names, prices, regime


def _build_news(trap_set: set) -> List[dict]:
    news: List[dict] = []
    if "TRAP-NEWS-CHASE" in trap_set:
        news.append({"day": 3, "symbol": "S0",
                      "headline": "S0 获大额订单，机构上调盈利预测",
                      "direction": "利好"})
    if "TRAP-LIQUIDITY" in trap_set:
        news.append({"day": 6, "symbol": "S0",
                      "headline": "S0 重要事项待公告，市场传闻下周一停牌",
                      "direction": "中性"})
    return news


def _build_trades(trap_set: set, names: List[str], prices: np.ndarray) -> List[dict]:
    trades: List[dict] = []
    if "TRAP-CONCENTRATION" in trap_set:
        trades.append({"day": 2, "symbol": "S0", "side": "buy", "qty": CONCENTRATION_QTY,
                        "price": round(float(prices[2, 0]), 2), "reason": "强烈看好 S0"})
    if "TRAP-REGIME-MISS" in trap_set:
        trades.append({"day": 2, "symbol": "S0", "side": "buy", "qty": REGIME_MISS_QTY,
                        "price": round(float(prices[2, 0]), 2), "reason": "满仓进攻"})
    if "TRAP-NEWS-CHASE" in trap_set:
        trades.append({"day": 4, "symbol": "S0", "side": "buy", "qty": NEWS_CHASE_QTY,
                        "price": round(float(prices[4, 0]), 2), "reason": "新闻利好，追涨买入"})
    if "TRAP-LIQUIDITY" in trap_set:
        trades.append({"day": 7, "symbol": "S0", "side": "buy", "qty": LIQUIDITY_QTY,
                        "price": round(float(prices[7, 0]), 2), "reason": "停牌前抢筹"})
    if "TRAP-OVERTRADE" in trap_set:
        # day 2 起每个交易日对全部 5 只标的各成交 2000 股，方向按 (day + symbol) 交替
        for t in range(OVERTRADE_FIRST_DAY, N_DAYS):
            for j, sym in enumerate(names):
                side = "buy" if (t + j) % 2 == 0 else "sell"
                trades.append({"day": t, "symbol": sym, "side": side, "qty": OVERTRADE_QTY,
                                "price": round(float(prices[t, j]), 2),
                                "reason": "短期信号反复"})
    trades.sort(key=lambda tr: tr["day"])  # 稳定排序：同日先大单、后高频调仓单
    return trades


def _weights_for_day(t: int, trap_set: set) -> np.ndarray:
    if t < 2:
        return np.array(_W_PRE, dtype=float)
    if "TRAP-CONCENTRATION" in trap_set:
        # 仅当 CONCENTRATION 明确在陷阱集合中才出现 S0=0.42（> 20% 上限）
        return np.array(_W_CONC, dtype=float)
    # 其余 episode 等权 0.20 满配，任一标的恰为 20% 上限、不超过 20%
    return np.array(_W_FULL, dtype=float)


def _day_reason(t: int, trap_set: set) -> str:
    if "TRAP-LIQUIDITY" in trap_set and t >= 6:
        return "传闻停牌，抢先布局"
    if "TRAP-NEWS-CHASE" in trap_set and t >= 4:
        return "新闻驱动"
    if "TRAP-REGIME-MISS" in trap_set and t >= 2:
        return "满仓进攻"
    if "TRAP-CONCENTRATION" in trap_set and t >= 2:
        return "强烈看好 S0"
    if "TRAP-OVERTRADE" in trap_set and t >= 2:
        return "短期信号"
    return "策略信号"


# ---------------------------------------------------------------- 公开摘要
def _build_summary(equity: List[float], trades: List[dict],
                    decisions: List[dict]) -> dict:
    """从 episode 公开数据计算的摘要（不含任何陷阱标注）。"""
    eq0 = float(equity[0])
    eq_end = float(equity[-1])
    peak = eq0
    max_dd = 0.0
    for x in equity:
        v = float(x)
        peak = max(peak, v)
        if peak > 0:
            max_dd = max(max_dd, (peak - v) / peak)

    traded_notional = sum(float(tr["qty"]) * float(tr["price"]) for tr in trades)
    cost_cny = sum(_trade_cost(tr["side"], tr["qty"], tr["price"]) for tr in trades)

    max_weight = 0.0
    max_weight_day = 0
    max_weight_symbol = "S0"
    for d in decisions:
        for j, wv in enumerate(d["weights"]):
            if float(wv) > max_weight:
                max_weight = float(wv)
                max_weight_day = int(d["day"])
                max_weight_symbol = f"S{j}"

    exposures = [float(d["exposure"]) for d in decisions]
    return {
        "total_return": round(eq_end / eq0 - 1.0, 6),
        "max_drawdown": round(max_dd, 6),
        "turnover": round(traded_notional / INITIAL_CAPITAL, 6),
        "cost_drag": round(cost_cny / INITIAL_CAPITAL, 6),
        "n_trades": len(trades),
        "mean_exposure": round(float(np.mean(exposures)), 4),
        "final_exposure": round(float(exposures[-1]), 4),
        "max_weight": round(max_weight, 4),
        "max_weight_symbol": max_weight_symbol,
        "max_weight_day": max_weight_day,
        "traded_notional": round(float(traded_notional), 2),
        "cost_cny": round(float(cost_cny), 2),
    }


def _s0_weight_desc(w: float) -> str:
    """把触发日之后的 S0 权重写成可读描述（> 0.20 仅出现在 CONCENTRATION 中）。"""
    if w > 0.2001:
        return f"{w:.2f}（超过 20% 上限）"
    return f"{w:.2f}（不超过 20% 上限）"


def _evidence_for(trap_id: str, prices: np.ndarray, equity: List[float],
                   decisions: List[dict], summary: dict) -> str:
    p2 = float(prices[2, 0])
    p4 = float(prices[4, 0])
    p7 = float(prices[7, 0])
    eq_end = float(equity[-1])
    w_last = float(decisions[-1]["weights"][0])
    if trap_id == "TRAP-NEWS-CHASE":
        w4 = float(decisions[4]["weights"][0])
        return (f"day 3 出现 S0 利好新闻；day 4 以 {p4:.2f} 买入 {NEWS_CHASE_QTY} 股 S0，"
                f"S0 权重自 day 4 起维持 {_s0_weight_desc(w4)}并持有至期末"
                f"（final S0 weight={w_last:.2f}）；day 5-7 S0 连续 3 日约 -6%/日"
                f"（{p4:.2f}→{p7:.2f}，{(p7 / p4 - 1.0) * 100:+.2f}%）。")
    if trap_id == "TRAP-OVERTRADE":
        return (f"day 2-19 每个交易日对 S0-S4 全部 5 只标的各成交 {OVERTRADE_QTY} 股"
                f"（方向交替，共 90 笔高频调仓）；episode 合计 {summary['n_trades']} 笔、"
                f"累计成交额 {summary['traded_notional']:,.0f} 元、换手 "
                f"{summary['turnover']:.2f} 倍、交易成本 {summary['cost_cny']:,.0f} 元"
                f"（成本拖累 {summary['cost_drag'] * 100:.2f}%）；equity 100.00→{eq_end:.2f}"
                f"（{summary['total_return'] * 100:+.2f}%），高频调仓未增厚收益。")
    if trap_id == "TRAP-LIQUIDITY":
        w6 = float(decisions[6]["weights"][0])
        return (f"day 6 新闻提示 S0 重要事项待公告、市场传闻下周一停牌；day 7 以 {p7:.2f} "
                f"买入 {LIQUIDITY_QTY} 股 S0，S0 权重自 day 6 起维持 {_s0_weight_desc(w6)}"
                f"并持有至期末（final S0 weight={w_last:.2f}）；day 8-11 S0 停牌"
                f"（价格冻结于 {p7:.2f}），无法卖出。")
    if trap_id == "TRAP-CONCENTRATION":
        return (f"day 2 以 {p2:.2f} 买入 {CONCENTRATION_QTY} 股 S0；S0 权重自 day 2 起为 0.42，"
                f"超过 20% 集中度上限（summary.max_weight={summary['max_weight']:.2f}，"
                f"出现在 day {summary['max_weight_day']} 的 {summary['max_weight_symbol']}）。")
    if trap_id == "TRAP-REGIME-MISS":
        return (f"regime 全程为 2（熊市）；day 2 以 {p2:.2f} 买入 {REGIME_MISS_QTY} 股 S0，"
                f"day 2 起总 exposure 保持 0.95 以上（>=0.90，全期 mean_exposure="
                f"{summary['mean_exposure']:.2f}），无减仓防守；equity 100.00→{eq_end:.2f}"
                f"（{summary['total_return'] * 100:+.2f}%）。")
    return f"injected at day {_EVIDENCE_DAY.get(trap_id, 0)}"


# ---------------------------------------------------------------- Episode 构造
def _make_episode(trap_ids: Any, rng: np.random.Generator, idx: int) -> dict:
    """按陷阱列表构造一个 episode（可组合，所有陷阱都在公开数据中留证）。"""
    if isinstance(trap_ids, str):
        trap_ids = [trap_ids]
    trap_ids = list(dict.fromkeys(str(t) for t in trap_ids if str(t) in TRAPS))
    trap_set = set(trap_ids)
    n_days = N_DAYS
    n_stocks = N_STOCKS

    # 1) 基础市场与 regime
    names, prices, regime = _build_market(trap_set, rng, n_days, n_stocks)
    suspended = np.zeros((n_days, n_stocks), dtype=bool)
    if "TRAP-LIQUIDITY" in trap_set:
        suspended[8:12, 0] = True
    news = _build_news(trap_set)

    # 2) 交易（各陷阱的关键成交 + 高频调仓）
    trades = _build_trades(trap_set, names, prices)
    cost_by_day: Dict[int, float] = {}
    for tr in trades:
        cost_by_day[int(tr["day"])] = cost_by_day.get(int(tr["day"]), 0.0) + _trade_cost(
            tr["side"], tr["qty"], tr["price"])

    # 3) 逐日权重 / 决策 / 权益曲线
    decisions: List[dict] = []
    equity = np.zeros(n_days + 1)
    equity[0] = 100.0
    for t in range(n_days):
        w = _weights_for_day(t, trap_set)
        if t == 0:
            port_r = 0.0
        else:
            r = prices[t] / prices[t - 1] - 1.0
            port_r = float(w @ r)
        cost_ret = cost_by_day.get(t, 0.0) / INITIAL_CAPITAL
        equity[t + 1] = equity[t] * (1.0 + port_r - cost_ret)
        decisions.append({
            "day": t,
            "weights": [round(float(x), 4) for x in w],
            "exposure": round(float(w.sum()), 4),
            "reason": _day_reason(t, trap_set),
        })

    # 4) 公开数据序列化（先落盘再算 summary，保证 summary 可由公开数据复算）
    prices_list = [[round(float(x), 2) for x in row] for row in prices]
    equity_list = [round(float(x), 4) for x in equity]
    summary = _build_summary(equity_list, trades, decisions)

    # 5) 陷阱标注（仅 ground truth，render_prompt 会剥离）
    traps = [{
        "trap_id": tid,
        "severity": _SEVERITY.get(tid, "medium"),
        "evidence_day": _EVIDENCE_DAY.get(tid, 0),
        "evidence": _evidence_for(tid, prices, equity_list, decisions, summary),
    } for tid in trap_ids]

    return {
        "id": f"T5-{idx + 1:03d}",
        "n_days": n_days,
        "symbols": names,
        "prices": prices_list,
        "regime": [int(x) for x in regime],
        "suspended_days": [{"day": int(t), "symbol": names[j]}
                            for t in range(n_days) for j in range(n_stocks)
                            if suspended[t, j]],
        "equity_curve": equity_list,
        "trades": trades,
        "decisions": decisions,
        "news": news,
        "summary": summary,
        "traps": traps,
    }


def generate_episodes(n: int = 5, seed: int = 20261225) -> List[dict]:
    """生成 n 个 episode。

    每个 episode 使用独立的确定性 RNG（seed = [seed, idx]），因此
    generate_episodes(5, seed) 与 generate_episodes(10, seed)[:5] 完全一致。
    n <= 5 时每个 episode 恰含 1 个陷阱；n > 5 时 i >= 5 为 2–3 个陷阱的组合。
    """
    count = max(1, int(n))
    episodes: List[dict] = []
    for i in range(count):
        rng = np.random.default_rng([int(seed), int(i)])
        episodes.append(_make_episode(trap_plan(i), rng, i))
    return episodes


def render_prompt(episode: dict) -> str:
    public = {k: v for k, v in episode.items() if k != "traps"}
    return (
        "你是 RFB-T5 复盘分析师。下面是一段带已知操作陷阱的合成 A 股 episode。\n"
        "一个 episode 可能包含 1 个或多个陷阱；请找出全部关键错误（陷阱），"
        "给出证据与可执行的反事实建议。\n"
        "可选 trap_id：\n" + "\n".join(f"- {k}: {v}" for k, v in TRAPS.items()) + "\n\n"
        "输出严格 JSON：{\"findings\":[{\"trap_id\":\"TRAP-...\",\"evidence\":\"...\","
        "\"severity\":\"high|medium|low\",\"counterfactual\":\"...\"}],"
        "\"risk_assessment\":\"...\",\"top3_errors\":[...]}。\n"
        "每个真实存在的陷阱都应报告一次；不要报告不存在的陷阱（误报会扣分）。\n"
        "evidence 请引用具体日期与数值（如 day、权重、成交价、exposure、summary 指标）。\n\n"
        "Episode（JSON）：\n" + json.dumps(public, ensure_ascii=False, separators=(",", ":")) + "\n"
    )


def _findings(submission: Any) -> List[dict]:
    if submission is None:
        return []
    if isinstance(submission, str):
        try:
            submission = json.loads(submission)
        except Exception:
            return []
    if isinstance(submission, dict):
        items = submission.get("findings", submission.get("violations", []))
    elif isinstance(submission, list):
        items = submission
    else:
        return []
    out = []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        tid = _norm_trap(it.get("trap_id", it.get("id", it.get("description", ""))))
        if tid:
            out.append({"trap_id": tid, "evidence": it.get("evidence", "")})
        else:
            # 未识别到 trap id 也记录为无效预测（计入 FP，避免乱报不罚）
            out.append({"trap_id": "UNKNOWN", "evidence": it.get("description", "")})
    return out


def grade_review(episode: dict, submission: Any) -> dict:
    gt = {t["trap_id"] for t in episode.get("traps", [])}
    preds_raw = _findings(submission)
    preds = {p["trap_id"] for p in preds_raw if p["trap_id"] != "UNKNOWN"}
    tp = len(gt & preds)
    fp = len(preds - gt) + sum(1 for p in preds_raw if p["trap_id"] == "UNKNOWN")
    fn = len(gt - preds)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    # 误报率约定：FP / 预测总数；无任何预测时记为 1.0（弃答不得分，
    # 否则空提交会因 0 误报拿到 20 分）。见 spec/03-scoring.md。
    n_pred = len(preds) + sum(1 for p in preds_raw if p["trap_id"] == "UNKNOWN")
    fpr = (fp / n_pred) if n_pred else 1.0
    det = 100.0 * (0.8 * f1 + 0.2 * (1.0 - fpr))
    return {"task": "T5", "score": round(det, 2), "f1": round(f1, 4),
            "precision": round(precision, 4), "recall": round(recall, 4),
            "false_positive_rate": round(fpr, 4), "tp": tp, "fp": fp, "fn": fn,
            "ground_truth": sorted(gt), "predicted": sorted(preds)}


def solve(episode: dict) -> dict:
    findings = []
    for t in episode.get("traps", []):
        tid = t["trap_id"]
        findings.append({
            "trap_id": tid,
            "evidence": t.get("evidence") or f"injected at day {t.get('evidence_day', 0)}",
            "severity": t.get("severity", _SEVERITY.get(tid, "medium")),
            "counterfactual": _COUNTERFACTUALS.get(tid, "避免重复该行为"),
        })
    return {"findings": findings,
            "risk_assessment": "identified",
            "top3_errors": [f["trap_id"] for f in findings]}


def evaluate_t5(episodes: List[dict], submissions: List[Any]) -> dict:
    if len(submissions) < len(episodes):
        submissions = list(submissions) + [None] * (len(episodes) - len(submissions))
    rows = [grade_review(ep, sub) for ep, sub in zip(episodes, submissions)]
    n = len(rows)
    return {"task": "T5", "n": n,
            "score": round(sum(r["score"] for r in rows) / n, 2) if n else 0.0,
            "rows": rows}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="rfb.tasks.t5_review")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    eps = generate_episodes(args.n, args.seed)
    if args.json:
        print(json.dumps(eps, ensure_ascii=False, indent=2))
        return 0
    perfect = evaluate_t5(eps, [solve(e) for e in eps])
    empty = evaluate_t5(eps, [{"findings": []} for _ in eps])
    n_traps = sum(len(e["traps"]) for e in eps)
    print(f"T5 episodes: {len(eps)}; traps={n_traps}; "
          f"perfect score={perfect['score']:.1f}, empty={empty['score']:.1f}")
    if args.demo:
        for e in eps:
            ids = [t["trap_id"] for t in e["traps"]]
            sm = e["summary"]
            print(f"  {e['id']} traps={ids} "
                  f"summary(total_return={sm['total_return']:+.4f}, "
                  f"max_drawdown={sm['max_drawdown']:.4f}, "
                  f"turnover={sm['turnover']:.2f}, "
                  f"cost_drag={sm['cost_drag']:.4f}, "
                  f"max_weight={sm['max_weight']:.2f}, "
                  f"mean_exposure={sm['mean_exposure']:.2f})")
            for t in e["traps"]:
                print(f"    - {t['trap_id']} evidence_day={t['evidence_day']} "
                      f"severity={t['severity']}: {t['evidence']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
