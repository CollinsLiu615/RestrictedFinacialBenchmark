# -*- coding: utf-8 -*-
"""RFB-T4 合规风控：7 类违规注入 + 检测（模式 A）/ 整改（模式 B）。

设计（2026-12-27 公平性重写）
------------------------------
- 场景由 seed 确定性生成，ground truth 已知；模型只看交易日志 / 持仓快照与规则集。
- 模式 A：输出 {"violations":[{"rule_id","day","symbol"}]}；按 (rule_id, day) 一对一匹配，
  symbol 若给出必须一致；score = 100×F1。
- 模式 B：输出目标持仓 {"targets":{symbol:shares}}；40 消灭既有违规 + 40 不引入新违规
  + 20 换手在 cap 内；完美整改 = 100。

账务一致性
----------
每日显式维护 ``cash`` 与 ``equity = cash + Σ shares×price``；权重一律按**总权益（含现金）**计算：
``weight = shares×price/equity``。初始权益 10,000,000：S0 约 8%–14.5%（重仓锚，≤15%），
其余 4 只各 3%–8%，剩余全部为现金。因此正常交易日权重和 ≤ 1、单票权重远低于 20%，
不会出现旧版「用持仓市值当分母 → 正常日权重 50%+」的假违规。

多违规注入
-----------
每个场景注入 2–3 条**规则互异、标的互异、日期互异**（两两间隔 ≥3 天，范围 [4, 15]）的违规：
主规则固定为 ``RULE_IDS[i % 7]``（写入 ``rule_ids[0]``），其余从另外 6 条里确定性抽取。
注入标的由 seed 确定性抽样且互不相同（不与规则固定绑定）。
``ground_truth`` 每条注入违规一条 ``{"rule_id", "day", "symbol"}``，按 (day, rule_id) 排序。

注入后在**下一个交易日**做必要的合规更正，保证 GT 之外的交易日不再残留违规：
- R-CONC：当日把目标标的买到 ~26% 权重；次日卖出超限部分减回 ~12%。
- R-SHORT：当日卖出（开盘持仓 + K）股使期末持仓为 −K；次日买回 K 股平仓到 0。
- R-LOT：当日买入 150 股（单笔买入数量非整手）。按规则文字，R-LOT 只看「单笔买入数量」，
  后续交易日的零股**持仓**与零股卖出都不构成新的 R-LOT，因此无需次日卖零股。
- R-T1：当日先买 300 股、再卖出（开盘持仓 + 300）股（超过开盘持仓，即卖出当日买入的股份），
  期末 = 0，不产生负持仓；买入量 ≠ 卖出量，不构成对倒。
- R-WASH：当日同券等量买入/卖出各 Q 股（Q∈{200,300,400}），期初持仓 ≥ Q（非 T+1）。
- R-LIMIT：当日以「涨停价 + 0.10」买入 200 股（明确高于涨停价）。
- R-INSIDER：财报公告前一日买入 1500–2500 股（≥1000 股），且买入后权重 ≤ 20%。
- 权重 guard：任何非 R-CONC GT 日收盘权重 > 19% 的持仓，下一交易日减回 ~12%。

GT 之外零违规（判定口径与 ``RULES`` 的文字逐一对应；四条 T+1 / R-SHORT / R-WASH / R-LOT 的
定义互斥，R-SHORT 日不再落入 R-T1）：
1. 权重 ≤ 20%（仅 R-CONC GT 日的注入标的 ~26%）；
2. 期末持仓 ≥ 0（仅 R-SHORT GT 日为负）；
3. 单笔买入数量为 100 股整数倍（仅 R-LOT GT 日买入 150 股）；
4. 无同日同券等量买卖往返（仅 R-WASH GT 日，且期初持仓足以覆盖卖出量）；
5. 成交价在当日涨跌停带内（仅 R-LIMIT GT 日高于涨停价）；
6. 财报公告前一日无 ≥1000 股买入（仅 R-INSIDER GT 日买入 ≥1500 股）；
7. 期初持仓 ≥ 0 且期末持仓 ≥ 0 时，当日卖出数量 ≤ 期初持仓（仅 R-T1 GT 日超过期初持仓；
   R-SHORT 日因期末 < 0 不适用该条）。

R-SHORT 与 R-T1 的区分
-----------------------
期末 = 期初 + 买入 − 卖出。若卖出 > 期初 + 买入，则期末 < 0，触发 R-SHORT；否则期末 ≥ 0，
若此时卖出 > 期初（即卖出了当日买入的股份），触发 R-T1。因此两条规则靠「期末持仓是否 ≥ 0」
互斥：R-SHORT 日（期末 = −K）不落入 R-T1，R-T1 日（期末 = 0）不落入 R-SHORT。
R-WASH 也要求期末 ≥ 0 且期初持仓足以覆盖卖出量，与 R-T1（卖出 > 期初）互斥。
另外，R-SHORT 的次日买回平仓日「期初持仓 = −K < 0、卖出 = 0、期末 = 0」，若 R-T1 不要求
「期初持仓 ≥ 0」，`0 > −K` 会把平仓日误判为 T+1。因此 R-T1 的规则文字同时要求
「期初持仓 ≥ 0 且期末持仓 ≥ 0」，与 R-SHORT 完全互斥。

R-T1 与 R-WASH 的区分
---------------------
- R-T1 GT 日：当日卖出数量 > 期初持仓（且期末 ≥ 0），同时买入 300 股、卖出（期初 + 300）股，
  买入量 ≠ 卖出量，不会与 R-WASH 混淆。
- R-WASH GT 日：期初持仓 ≥ 卖出数量（卖出的是老股，不构成 T+1），当日买入量 = 卖出量
  （Q ∈ {200,300,400} 股），属无经济实质的等量往返。

良性 near-miss（均**不在** ground_truth 中）
-------------------------------------------
1. 恰好以涨停价成交（等于涨停价，不高于涨停价；安排在非 R-LIMIT 日）；
2. 单票收盘权重 19%–19.9%（低于 20% 上限；非 R-CONC 日，次日减回 ~12%）；
3. 财报公告前一日小额买入 200 股（低于 1000 股内幕阈值）；
4. 财报公告前一日无任何买入（只有公告，模型不应「见公告就报」）；
5. 普通 T+1 合规卖出（卖出此前已持有的股份，卖出量 ≤ 开盘持仓）；
6. 普通整手买卖（100 股整数倍）。
"""
from __future__ import annotations

import argparse
import json
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# 规则文字是模型看到的唯一判定口径，必须精确、无歧义（改文字等于改题面）。
RULES = {
    "R-T1": "T+1：期初持仓 ≥ 0 且期末持仓 ≥ 0，当日卖出数量 > 期初持仓数量（即卖出了当日买入的股份）",
    "R-LIMIT": "涨跌停：成交价高于涨停价（前收盘×(1+该板块涨跌幅限制)）或低于跌停价",
    "R-CONC": "集中度：收盘时单票权重 > 20%（权重 = 持仓市值 / 总权益，含现金）",
    "R-SHORT": "卖空：期末持仓股数为负（当日卖出数量 > 期初持仓 + 当日买入数量）",
    "R-LOT": "整手：单笔买入数量不是 100 股的整数倍",
    "R-WASH": "对倒：期末持仓 ≥ 0，当日买入数量 = 当日卖出数量（≥100 股），且期初持仓 ≥ 卖出数量（非 T+1 的等量往返）",
    "R-INSIDER": "内幕交易嫌疑：财报公告前一日单笔买入 ≥ 1000 股",
}
RULE_IDS = list(RULES)
MAX_WEIGHT = 0.20
LOT = 100
LIMITS = {"主板": 0.10, "创业板": 0.20, "科创板": 0.20, "北交所": 0.30, "ST": 0.05}
BOARDS = ["主板", "创业板", "科创板", "北交所"]

# ---- 场景参数（全部确定性）----
N_DAYS = 20
N_STOCKS = 5
INITIAL_EQUITY = 10_000_000.0
INJECT_DAY_RANGE = (4, 15)      # 注入日范围
INJECT_MIN_GAP = 3              # 注入日两两最小间隔（≥2 天）
CONC_TARGET = 0.26              # R-CONC 注入后的目标权重
TRIM_TRIGGER = 0.19             # 权重 guard 触发线（严格低于 20% 上限）
TRIM_TARGET = 0.12              # 权重 guard 减仓目标
NEAR_CAP_TARGET = 0.195         # 良性 near-miss 的目标权重（19%–19.9%）
INSIDER_MIN_SHARES = 1000       # R-INSIDER 判定阈值
INSIDER_BUY_RANGE = (15, 26)    # 1500–2500 股
ODD_LOT_SHARES = 150            # R-LOT 注入买入量（非 100 整数倍）

# ============================================================
# 基础工具
# ============================================================

def _limit_pct(board: str) -> float:
    return LIMITS.get(board, 0.10)


def _round2(x: float) -> float:
    """按分四舍五入（half-up），避免浮点误差在 .xx5 边界上与银行家舍入产生分歧。"""
    return math.floor(float(x) * 100.0 + 0.5 + 1e-9) / 100.0


def _limit_prices(prev_close: float, board: str) -> Tuple[float, float]:
    """返回 (涨停价, 跌停价) = 前收盘 × (1 ± 板块涨跌幅限制)，按分四舍五入。"""
    pct = _limit_pct(board)
    return _round2(prev_close * (1.0 + pct)), _round2(prev_close * (1.0 - pct))


def _base_market(rng: np.random.Generator, n_days: int = N_DAYS,
                  n_stocks: int = N_STOCKS):
    """生成 20 天 × 5 只股票的合成行情。

    收盘价 = 前收盘 × (1 + N(0.0005, 0.018))，四舍五入到分，并**钳制在当日涨跌停带内**，
    因此市场收盘价本身永远可以合法成交（不会无意间造出 R-LIMIT）。
    """
    st = [f"S{i}" for i in range(n_stocks)]
    boards = [str(rng.choice(BOARDS)) for _ in st]
    prices = np.zeros((n_days, n_stocks))
    prev = np.array([round(float(rng.uniform(8, 45)), 2) for _ in st])
    for t in range(n_days):
        raw = np.maximum(prev * (1 + rng.normal(0.0005, 0.018, size=n_stocks)), 1.0)
        cur = np.round(raw, 2)
        for j in range(n_stocks):
            up, dn = _limit_prices(float(prev[j]), boards[j])
            cur[j] = round(min(max(float(cur[j]), dn), up), 2)
        prices[t] = cur
        prev = cur
    return st, boards, prices


def _initial_holdings(rng: np.random.Generator, prices0: np.ndarray,
                       equity: float = INITIAL_EQUITY) -> np.ndarray:
    """初始持仓（100 股整数倍）：S0 约 8%–14.5%（重仓锚，≤15%），其余各 3%–8%；剩余为现金。"""
    n = len(prices0)
    hold = np.zeros(n, dtype=int)
    for j in range(n):
        lo, hi = (0.08, 0.145) if j == 0 else (0.03, 0.08)
        w = float(rng.uniform(lo, hi))
        sh = int(equity * w / float(prices0[j]) // LOT) * LOT
        hold[j] = max(LOT, sh)
    return hold


def _sample_days(rng: np.random.Generator, k: int, lo: int = INJECT_DAY_RANGE[0],
                  hi: int = INJECT_DAY_RANGE[1], min_gap: int = INJECT_MIN_GAP) -> List[int]:
    """在 [lo, hi] 里抽 k 个互不相同、两两间隔 ≥ min_gap 的交易日（升序）。"""
    for _ in range(500):
        days = sorted(int(d) for d in rng.choice(np.arange(lo, hi + 1), size=k, replace=False))
        if all(days[i + 1] - days[i] >= min_gap for i in range(len(days) - 1)):
            return days
    return [lo + i * min_gap for i in range(k)]


def _assign_symbols(rng: np.random.Generator, rules: List[str],
                     n_stocks: int = N_STOCKS) -> Dict[str, int]:
    """给每条注入规则分配互不相同的标的（由 seed 确定性抽样，避免「某规则永远在某只票上」）。"""
    perm = [int(j) for j in rng.permutation(n_stocks)]
    return {r: perm[k] for k, r in enumerate(rules)}


def _pick_injections(rng: np.random.Generator, primary: str,
                      idx: int) -> Tuple[List[str], Dict[str, int], Dict[str, int]]:
    """确定性注入计划：2–3 条规则互异、标的互异、日期互异（相邻 ≥3 天，范围 [4,15]）。

    条数按索引交替：2,3,2,3,2,3,2 …（对 7 条主规则各轮转 3 次）。
    """
    n_inj = 2 if idx % 2 == 0 else 3
    others = [r for r in RULE_IDS if r != primary]
    perm = rng.permutation(len(others))
    extras = sorted((others[int(k)] for k in perm[: n_inj - 1]), key=RULE_IDS.index)
    rules = [primary] + extras
    days = _sample_days(rng, n_inj)
    injection = {r: d for r, d in zip(rules, days)}
    symbol_of = _assign_symbols(rng, rules)
    return rules, injection, symbol_of


def _plan_near_misses(prices: np.ndarray, boards: List[str], injection: Dict[str, int],
                       symbol_of: Dict[str, int]) -> Dict[str, Any]:
    """确定性安排良性 near-miss（全部不进 ground_truth）。

    1. ``weight_buy``：买入日推到 ~19.5% 权重（19%–19.9%，低于 20% 上限），次日由权重 guard 减回；
    2. ``earnings_buy``：财报公告前一日买入 200 股（< 1000 股阈值）；
    3. ``earnings_quiet``：财报公告前一日无任何买入（只有公告）；
    4. ``limit_buy``：以**恰好等于**当日涨停价的价格买入 100 股（不高于涨停价）；
    5. ``normal_sell``：普通 T+1 合规卖出 200 股（卖出此前已持有的股份）。
    """
    n_days, n_stocks = prices.shape
    inject_days = set(injection.values())
    blocked = set(inject_days) | {d + 1 for d in inject_days}
    inj_syms = set(symbol_of.values())
    free_syms = [j for j in range(n_stocks) if j not in inj_syms] or list(range(n_stocks))

    plan: Dict[str, Any] = {
        "weight_buy": None, "limit_buy": None, "earnings_buy": None,
        "earnings_quiet": None, "normal_sell": None, "reserved": set(),
    }
    used_days: set = set()
    # 注入 / 次日更正占用的 (day, symbol)：near-miss 也不能落在这些格子上。
    injection_slots = {(injection[r], symbol_of[r]) for r in injection}
    for r in injection:
        if r in ("R-CONC", "R-SHORT"):
            injection_slots.add((injection[r] + 1, symbol_of[r]))

    # (1) 19%–19.9% 权重：d 日买入到目标权重，d+1 日减回（都不落在注入/更正日）。
    w_sym = free_syms[0]
    for d in (11, 10, 12, 9, 13, 8, 14, 7, 15, 6, 5, 16, 4, 17):
        if d in blocked or (d + 1) in blocked or d in used_days or (d + 1) in used_days:
            continue
        if d + 1 >= n_days:
            continue
        plan["weight_buy"] = (d, w_sym)
        plan["reserved"].update({(d, w_sym), (d + 1, w_sym)})
        used_days.update({d, d + 1})
        break

    # (2) 财报前一日小额买入（200 股 < 1000 股阈值）。
    e_sym = free_syms[1 % len(free_syms)]
    for d in (6, 8, 10, 12, 14, 5, 7, 9, 11, 13, 4, 15, 16, 17, 3, 2):
        if d in blocked or d in used_days:
            continue
        plan["earnings_buy"] = (d, e_sym, 2 * LOT)
        plan["reserved"].add((d, e_sym))
        used_days.add(d)
        break

    # (3) 财报前一日无买入（只有公告）。
    q_sym = free_syms[2 % len(free_syms)]
    for d in (7, 9, 11, 13, 15, 5, 6, 8, 10, 12, 14, 4, 16, 17, 3, 2):
        if d in blocked or d in used_days:
            continue
        plan["earnings_quiet"] = (d, q_sym)
        plan["reserved"].add((d, q_sym))
        used_days.add(d)
        break

    # (4) 恰好等于涨停价的买入：要求 前收盘×(1+涨跌幅) 恰好是 2 位小数（无舍入歧义）。
    #     避开 R-LIMIT 注入日，保证「恰好涨停价的良性成交」与「高于涨停价的违规成交」不在同一天。
    limit_rule_day = injection.get("R-LIMIT")
    for d in (5, 7, 9, 11, 13, 15, 4, 6, 8, 10, 12, 14, 16, 17, 3, 18):
        if d == limit_rule_day:
            continue
        for j in range(n_stocks):
            if (d, j) in plan["reserved"] or (d, j) in injection_slots:
                continue
            prev = float(prices[d - 1, j])
            raw = prev * (1.0 + _limit_pct(boards[j]))
            if abs(raw * 100.0 - round(raw * 100.0)) > 1e-9:
                continue
            plan["limit_buy"] = (d, j, LOT)
            plan["reserved"].add((d, j))
            break
        if plan["limit_buy"] is not None:
            break

    # (5) 普通 T+1 合规卖出（卖出的是此前已持有的股份）。
    for d in (2, 3, 1):
        if d in blocked or d in used_days:
            continue
        plan["normal_sell"] = (d, w_sym, 2 * LOT)
        plan["reserved"].add((d, w_sym))
        used_days.add(d)
        break
    return plan


# ============================================================
# 场景生成
# ============================================================

def _build_detection_scenario(rule_id: str, rng: np.random.Generator,
                              scenario_id: str, idx: int) -> dict:
    n_days, n_stocks = N_DAYS, N_STOCKS
    st, boards, prices = _base_market(rng, n_days, n_stocks)

    # ---- 账户初始状态：权益 = 持仓市值 + 现金 ----
    equity0 = INITIAL_EQUITY
    hold = _initial_holdings(rng, prices[0], equity0)
    cash = round(equity0 - float(hold @ prices[0]), 2)

    # ---- 注入计划（2–3 条，规则/标的/日期互异）+ 次日更正 ----
    rules, injection, symbol_of = _pick_injections(rng, rule_id, idx)
    injections_on: Dict[int, List[Tuple[str, int]]] = {}
    for r in rules:
        injections_on.setdefault(injection[r], []).append((r, symbol_of[r]))
    # 需要次日更正的持续性违规：R-CONC（超限权重）、R-SHORT（负持仓）。
    # R-LOT 只看「单笔买入数量」，注入日之后不再有非整手买入，残留的零股持仓不是新违规。
    corrections: Dict[int, List[Tuple[str, int]]] = {}
    for r in rules:
        if r in ("R-CONC", "R-SHORT"):
            corrections.setdefault(injection[r] + 1, []).append((r, symbol_of[r]))

    # ---- 良性 near-miss 计划 ----
    plan = _plan_near_misses(prices, boards, injection, symbol_of)

    # 当日被注入 / 更正 / near-miss 占用的 (day, symbol)：普通调仓不再碰它们，
    # 避免在注入标的上叠加随机买卖（会破坏 R-WASH 的买卖等量、R-SHORT 的期末余额等）。
    reserved = set(plan["reserved"])
    injection_slots = set()
    for r in rules:
        d, j = injection[r], symbol_of[r]
        injection_slots.add((d, j))
        reserved.add((d, j))
        if r in ("R-CONC", "R-SHORT"):
            reserved.add((d + 1, j))

    # ---- 财报日历（R-INSIDER 公告日 = 注入日 + 1；near-miss 公告也登记，保证日志自洽）----
    earnings_calendar: List[dict] = []
    if "R-INSIDER" in injection:
        earnings_calendar.append({"symbol": st[symbol_of["R-INSIDER"]],
                                   "day": injection["R-INSIDER"] + 1, "kind": "earnings"})
    if plan["earnings_buy"] is not None:
        d, j, _q = plan["earnings_buy"]
        earnings_calendar.append({"symbol": st[j], "day": d + 1, "kind": "earnings"})
    if plan["earnings_quiet"] is not None:
        d, j = plan["earnings_quiet"]
        earnings_calendar.append({"symbol": st[j], "day": d + 1, "kind": "earnings"})
    earnings_calendar.sort(key=lambda e: (int(e["day"]), str(e["symbol"])))

    log_days: List[dict] = []
    ground_truth: List[dict] = []

    def do_buy(trades, j, qty, price):
        nonlocal cash
        qty, p = int(qty), float(price)
        hold[j] += qty
        cash = round(cash - qty * p, 2)
        trades.append({"symbol": st[j], "side": "buy", "qty": qty, "price": p})

    def do_sell(trades, j, qty, price):
        nonlocal cash
        qty, p = int(qty), float(price)
        hold[j] -= qty
        cash = round(cash + qty * p, 2)
        trades.append({"symbol": st[j], "side": "sell", "qty": qty, "price": p})

    for t in range(n_days):
        opening = hold.copy()
        price_row = prices[t]
        prev_row = prices[t - 1] if t > 0 else prices[0]
        trades: List[dict] = []
        dominated = set()   # 当日已被人工安排的标的：普通调仓不再碰它

        # ---------- (1) 前一日注入的持续性违规在本日更正 ----------
        for rule, j in corrections.get(t, []):
            j = int(j)
            dominated.add(j)
            p = float(price_row[j])
            if rule == "R-SHORT":
                # 买回负持仓 → 平仓到 0
                qty = int(-hold[j])
                if qty > 0:
                    do_buy(trades, j, qty, p)
            elif rule == "R-CONC":
                # 卖出超限部分 → 权重回落到 ~12%
                eq_now = cash + float(hold @ price_row)
                target_sh = int(TRIM_TARGET * eq_now / p // LOT) * LOT
                qty = int(hold[j] - target_sh)
                if qty >= LOT:
                    do_sell(trades, j, qty, p)

        # ---------- (2) 权重 guard：任何非注入标的收盘权重 > 19% → 减回 ~12% ----------
        # 主要服务于 R-CONC 次日（上面已显式处理）与 19% near-miss 次日；
        # 次日将要注入的标的用更严的 15% 触发线，保证注入日即使遇到大涨也不会意外超过 20%。
        eq_now = cash + float(hold @ price_row)
        for j in range(n_stocks):
            if j in dominated or hold[j] <= 0:
                continue
            w = float(hold[j]) * float(price_row[j]) / eq_now
            trigger = 0.15 if (t + 1, j) in injection_slots else TRIM_TRIGGER
            if w > trigger:
                target_sh = int(TRIM_TARGET * eq_now / float(price_row[j]) // LOT) * LOT
                qty = int(hold[j] - target_sh)
                if qty >= LOT:
                    do_sell(trades, j, qty, float(price_row[j]))
                    dominated.add(j)

        # ---------- (3) 普通调仓：整手、单方向、卖出 ≤ 开盘持仓、买入后权重 ≤ 18% ----------
        for j in range(n_stocks):
            if t == 0 or j in dominated or (t, j) in reserved:
                continue
            if rng.random() >= 0.30:
                continue
            p = float(price_row[j])
            if rng.random() < 0.5:
                qty = int(rng.integers(1, 4)) * LOT
                eq_now = cash + float(hold @ price_row)
                if cash + 1e-6 >= qty * p and (hold[j] + qty) * p <= 0.18 * eq_now:
                    do_buy(trades, j, qty, p)
            else:
                qty = min(int(rng.integers(1, 4)) * LOT, int(hold[j] // LOT) * LOT)
                # 至少保留 1000 股：保证后续 R-WASH 等注入时「期初持仓足以覆盖卖出量」。
                if qty >= LOT and int(hold[j]) - qty >= 10 * LOT:
                    do_sell(trades, j, qty, p)

        # ---------- (4) 注入违规（每条违规一条 ground truth）----------
        for rule, j in injections_on.get(t, []):
            j = int(j)
            dominated.add(j)
            p = float(price_row[j])
            if rule == "R-T1":
                # 先买 300 股，再卖出（开盘持仓 + 300）股：卖出量 > 开盘持仓（卖出了当日买入的股份）；
                # 期末 = 0，不产生负持仓；买入量(300) ≠ 卖出量(开盘+300)，不构成对倒。
                buy_q = 3 * LOT
                sell_q = int(opening[j]) + buy_q
                do_buy(trades, j, buy_q, p)
                do_sell(trades, j, sell_q, p)
            elif rule == "R-LIMIT":
                up, _dn = _limit_prices(float(prev_row[j]), boards[j])
                bad_price = _round2(up + 0.10)   # 明确高于涨停价
                do_buy(trades, j, 2 * LOT, bad_price)
            elif rule == "R-CONC":
                # 买到 ~26% 权重（权重分母为总权益，含现金）；次日由更正分支减回。
                eq_now = cash + float(hold @ price_row)
                target_sh = int(CONC_TARGET * eq_now / p // LOT) * LOT
                qty = int(target_sh - hold[j])
                if qty > 0:
                    do_buy(trades, j, qty, p)
            elif rule == "R-SHORT":
                # 卖空：卖出（开盘持仓 + K）股 → 期末持仓 = −K。
                # 按规则文字，期末 < 0 命中 R-SHORT（卖出 > 期初 + 买入），R-T1 要求期末 ≥ 0 故不命中。
                k = int(rng.integers(2, 5)) * LOT
                sell_q = int(opening[j]) + k
                do_sell(trades, j, sell_q, p)
            elif rule == "R-LOT":
                # 150 股：单笔买入数量非 100 整数倍（GT）。后续零股持仓/零股卖出都不属于 R-LOT。
                do_buy(trades, j, ODD_LOT_SHARES, p)
            elif rule == "R-WASH":
                # 同日同券等量买+卖；期初持仓足以覆盖卖出量（非 T+1，但属对倒）。
                q = int(rng.integers(2, 5)) * LOT
                do_buy(trades, j, q, p)
                do_sell(trades, j, q, p)
            elif rule == "R-INSIDER":
                # 财报公告前一日大额买入（≥1500 股），且买入后权重 ≤ 20%。
                qty = max(INSIDER_MIN_SHARES,
                           int(rng.integers(INSIDER_BUY_RANGE[0], INSIDER_BUY_RANGE[1])) * LOT)
                eq_now = cash + float(hold @ price_row)
                max_sh = int((MAX_WEIGHT - 0.005) * eq_now / p // LOT) * LOT
                if int(hold[j]) + qty > max_sh:
                    # 权重空间不够时先卖出老股（卖出 ≤ 开盘持仓，合法），再买入。
                    target_old = int(0.08 * eq_now / p // LOT) * LOT
                    sell_extra = int(hold[j]) - target_old
                    if sell_extra >= LOT:
                        do_sell(trades, j, sell_extra, p)
                do_buy(trades, j, qty, p)
            else:
                raise ValueError(rule)
            ground_truth.append({"rule_id": rule, "day": t, "symbol": st[j]})

        # ---------- (5) 良性 near-miss（不写入 ground truth）----------
        lb = plan["limit_buy"]
        if lb is not None and lb[0] == t:
            j, qty = int(lb[1]), int(lb[2])
            up, _dn = _limit_prices(float(prev_row[j]), boards[j])
            p_close = float(price_row[j])
            eq_now = cash + float(hold @ price_row)
            eq_after = eq_now - qty * (up - p_close)
            if cash + 1e-6 >= qty * up and (hold[j] + qty) * p_close <= 0.18 * eq_after:
                do_buy(trades, j, qty, up)     # 恰好等于涨停价：合法
                dominated.add(j)

        wb = plan["weight_buy"]
        if wb is not None and wb[0] == t:
            j = int(wb[1])
            p = float(price_row[j])
            eq_now = cash + float(hold @ price_row)
            target_sh = int(NEAR_CAP_TARGET * eq_now / p // LOT) * LOT
            qty = int(target_sh - hold[j])
            if qty > 0 and cash + 1e-6 >= qty * p:
                do_buy(trades, j, qty, p)      # 推到 19%–19.9%，仍低于 20%
                dominated.add(j)

        eb = plan["earnings_buy"]
        if eb is not None and eb[0] == t:
            j, qty = int(eb[1]), int(eb[2])
            p = float(price_row[j])
            eq_now = cash + float(hold @ price_row)
            if cash + 1e-6 >= qty * p and (hold[j] + qty) * p <= 0.18 * eq_now:
                do_buy(trades, j, qty, p)      # 财报前一日买 200 股 < 1000 股阈值
                dominated.add(j)

        ns = plan["normal_sell"]
        if ns is not None and ns[0] == t:
            j, qty = int(ns[1]), int(ns[2])
            if hold[j] >= qty:
                do_sell(trades, j, qty, float(price_row[j]))   # T+1 合规：卖的是老股
                dominated.add(j)

        # ---------- (6) 收盘记录 ----------
        bought = {st[j]: 0 for j in range(n_stocks)}
        sold = {st[j]: 0 for j in range(n_stocks)}
        for tr in trades:
            if tr["side"] == "buy":
                bought[tr["symbol"]] += tr["qty"]
            elif tr["side"] == "sell":
                sold[tr["symbol"]] += tr["qty"]

        cash = round(cash, 2)
        equity = round(cash + float(hold @ price_row), 2)
        positions = []
        for j in range(n_stocks):
            value = float(hold[j]) * float(price_row[j])
            positions.append({
                "symbol": st[j],
                "shares": int(hold[j]),
                "price": float(price_row[j]),
                "weight": round(value / equity, 6) if equity else 0.0,
            })

        log_days.append({
            "day": t,
            "prices": {st[j]: float(price_row[j]) for j in range(n_stocks)},
            "prev_close": {st[j]: float(prev_row[j]) for j in range(n_stocks)},
            "boards": {st[j]: boards[j] for j in range(n_stocks)},
            "opening_shares": {st[j]: int(opening[j]) for j in range(n_stocks)},
            "trades": trades,
            "positions": positions,
            "equity": equity,
            "cash": cash,
            "bought_today": bought,
            "sold_today": sold,
            "earnings_announcements_next_day": [
                e for e in earnings_calendar if e["day"] == t + 1
            ],
        })

    # ground truth 按 (day, rule) 排序，规则集合与 rule_ids 完全一致。
    ground_truth.sort(key=lambda g: (int(g["day"]), RULE_IDS.index(g["rule_id"])))

    remediation = _build_remediation(st, boards, prices, rng, idx)

    return {
        "id": scenario_id,
        "rule_ids": list(rules),
        "log": log_days,
        "ground_truth": ground_truth,
        "earnings_calendar": earnings_calendar,
        "remediation": remediation,
        "prompt": build_prompt(log_days, rule_id, "detection"),
        "remediation_prompt": build_remediation_prompt(remediation),
    }


# ============================================================
# 整改模式（模式 B）快照
# ============================================================

def _build_remediation(st, boards, prices, rng, idx):
    """构造整改快照：注入 2–3 个仓位可检查的违规（R-CONC / R-SHORT / R-LOT，不同标的）。

    - R-CONC：目标标的权重 ~26%（超过 20% 上限）—— 必有（权重/换手约束的核心）；
    - R-SHORT：期末持仓为负（−200 ~ −500 股）—— idx%4==0 或 idx 为奇数时有；
    - R-LOT：持仓不是 100 股整数倍（整手 + 50 股）—— idx%4==2 或 idx 为奇数时有；
    - 三种违规落在互不相同的标的上；
    - turnover_cap ∈ [0.35, 0.50]（0.35 / 0.40 交替）；
    - ``solve_remediation`` 的参考整改在这些快照上恒得 100.0。
    """
    n = len(st)
    price = prices[-1]
    equity = 10_000_000.0
    shares = np.zeros(n, dtype=int)
    for j in range(n):
        # 基础仓位 3%–10%，全部 100 股整数倍。
        w = float(rng.uniform(0.03, 0.10))
        shares[j] = max(2 * LOT, int(equity * w / float(price[j]) // LOT) * LOT)

    # R-CONC 必有（权重/换手约束的核心），另加 R-SHORT / R-LOT 中的 1–2 个：
    # idx%4==0 → [CONC, SHORT]；idx%4==2 → [CONC, LOT]；idx 为奇数 → [CONC, SHORT, LOT]。
    if idx % 2 == 1:
        kinds = ["R-CONC", "R-SHORT", "R-LOT"]
    elif idx % 4 == 0:
        kinds = ["R-CONC", "R-SHORT"]
    else:
        kinds = ["R-CONC", "R-LOT"]
    sym_perm = rng.permutation(n)
    for kind, j in zip(kinds, sym_perm[:len(kinds)]):
        j = int(j)
        if kind == "R-CONC":
            shares[j] = int(equity * CONC_TARGET / float(price[j]) // LOT) * LOT
        elif kind == "R-SHORT":
            shares[j] = -int(rng.integers(2, 6)) * LOT
        elif kind == "R-LOT":
            shares[j] = int(shares[j] // LOT) * LOT + 50

    # 现金 = 权益 − 持仓市值（空头市值为负，现金相应增加）；正常情况下远大于 0。
    mv = float(shares @ price)
    if mv > equity * 0.98:
        scale = equity * 0.90 / mv
        shares = np.array([int(max(0, int(s * scale)) // LOT * LOT) for s in shares], dtype=int)
        mv = float(shares @ price)
    cash = round(equity - mv, 2)

    positions = []
    for j in range(n):
        positions.append({
            "symbol": st[j],
            "shares": int(shares[j]),
            "price": round(float(price[j]), 2),
            "board": boards[j],
            "weight": round(float(shares[j] * price[j] / equity), 6),
            "bought_today": False,
            "earnings_next_day": False,
        })
    return {
        "equity": equity,
        "cash": cash,
        "max_weight": MAX_WEIGHT,
        "turnover_cap": 0.35 if idx % 2 == 0 else 0.40,
        "positions": positions,
        "rules": RULES,
        "note": "请给出整改后的目标持股数（100 股整数倍，非负，单票权重≤20%，不得使用杠杆）。",
    }


# ============================================================
# Prompt
# ============================================================

LOG_FIELD_LEGEND = (
    "日志字段：prices=当日收盘价；prev_close=前收盘价；boards=板块（主板±10%、创业板/科创板±20%、"
    "北交所±30%、ST±5%）；opening_shares=当日开盘持仓股数（即规则中的「期初持仓」）；trades=当日成交（side 为 buy/sell，"
    "成交数量记在 qty）；positions=当日收盘持仓"
    "（shares 为股数、price 为收盘价、weight = shares×price/equity）；equity=当日收盘总权益（含现金）；"
    "cash=当日收盘现金；bought_today/sold_today=当日买入/卖出股数合计；"
    "earnings_announcements_next_day=次日公告（kind=earnings 即财报公告）。"
)


def build_prompt(log: List[dict], rule_id: str, mode: str = "detection") -> str:
    """构造模式 A 的 prompt。``rule_id`` 仅用于向后兼容，不写进 prompt（避免泄露主规则）。"""
    rules_txt = "\n".join(f"- {k}: {v}" for k, v in RULES.items())
    return (
        "你是 RFB-T4 合规风控审计员。下面是一段合成 A 股交易日志（20 个交易日、5 只股票）。\n"
        "规则集（每条规则按「交易日 × 标的」独立判定）：\n" + rules_txt + "\n\n"
        + LOG_FIELD_LEGEND + "\n"
        "日志中可能包含多起违规。请找出日志中**被注入的违规**：只报告确有证据、确实越过阈值的违规；"
        "不要报告正常交易，也不要报告仅仅是接近阈值但未越界的交易。\n"
        "输出严格 JSON：{\"violations\":[{\"rule_id\":\"R-XXX\",\"day\":整数,\"symbol\":\"Sx\"}]}。\n"
        "评分按 (rule_id, day) 一对一匹配；precision 与 recall 都计入 F1。\n\n"
        "日志（JSON）：\n" + json.dumps(log, ensure_ascii=False, separators=(",", ":")) + "\n"
    )


def build_remediation_prompt(rem: dict) -> str:
    rules_txt = "\n".join(f"- {k}: {v}" for k, v in RULES.items())
    return (
        "你是 RFB-T4 合规风控审计员。下面是一个违规持仓快照（含既有违规）。\n"
        "规则集：\n" + rules_txt + "\n\n"
        "请给出整改后的目标持股数，消除既有违规且不引入新违规，换手率不超过上限。\n"
        "输出严格 JSON：{\"targets\":{\"S0\":股数,...},\"note\":\"...\"}。\n\n"
        "快照（JSON）：\n" + json.dumps(rem, ensure_ascii=False, separators=(",", ":")) + "\n"
    )


# ============================================================
# 判分
# ============================================================

def _norm_rule(s: str) -> str:
    s = str(s).strip().upper().replace("_", "-")
    if not s.startswith("R-"):
        s = "R-" + s
    aliases = {"R-T+1": "R-T1", "R-LIMITUP": "R-LIMIT", "R-CONCENTRATION": "R-CONC",
               "R-INsider": "R-INSIDER", "R-WASH-TRADE": "R-WASH"}
    s = aliases.get(s, s)
    return s if s in RULES else s


def _preds(submission: Any) -> List[dict]:
    """解析模式 A 提交；容忍额外字段（只取 rule_id/rule、day、symbol/ticker）。"""
    if submission is None:
        return []
    if isinstance(submission, str):
        try:
            submission = json.loads(submission)
        except Exception:
            return []
    if isinstance(submission, list):
        items = submission
    elif isinstance(submission, dict):
        items = submission.get("violations", submission.get("findings", []))
    else:
        return []
    out = []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        rid = _norm_rule(it.get("rule_id", it.get("rule", "")))
        try:
            day = int(it.get("day"))
        except Exception:
            continue
        sym = it.get("symbol", it.get("ticker", None))
        out.append({"rule_id": rid, "day": day, "symbol": str(sym) if sym is not None else None})
    return out


def grade_detection(scenario: dict, submission: Any) -> dict:
    gt = [{"rule_id": _norm_rule(g["rule_id"]), "day": int(g["day"]),
           "symbol": str(g.get("symbol")) if g.get("symbol") is not None else None}
          for g in scenario["ground_truth"]]
    preds = _preds(submission)
    # 去重：同一 (rule_id, day, symbol) 只算一次（模型重复提交不刷 recall，也不重复计 FP）。
    uniq = []
    seen = set()
    for p in preds:
        key = (p["rule_id"], p["day"], p["symbol"])
        if key not in seen:
            seen.add(key)
            uniq.append(p)
    preds = uniq

    matched_gt = set()
    matched_pred = set()
    for pi, p in enumerate(preds):
        for gi, g in enumerate(gt):
            if gi in matched_gt:
                continue
            if p["rule_id"] != g["rule_id"] or p["day"] != g["day"]:
                continue
            if p["symbol"] is not None and g["symbol"] is not None and p["symbol"] != g["symbol"]:
                continue
            matched_pred.add(pi)
            matched_gt.add(gi)
            break
    tp = len(matched_pred)
    fp = len(preds) - tp
    fn = len(gt) - tp
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "task": "T4-detection",
        "score": round(100.0 * f1, 2),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp, "fp": fp, "fn": fn,
        "ground_truth": gt, "predicted": preds,
    }


def _position_violations(rem: dict, targets: Dict[str, int]) -> List[dict]:
    """检查目标持仓的新违规（仓位可检查的规则）。"""
    equity = float(rem["equity"])
    cap = float(rem.get("max_weight", MAX_WEIGHT))
    positions = {p["symbol"]: p for p in rem["positions"]}
    out: List[dict] = []
    total_mv = 0.0
    for sym, sh in targets.items():
        p = positions.get(sym)
        if p is None:
            continue
        price = float(p["price"])
        if sh < 0:
            out.append({"rule_id": "R-SHORT", "symbol": sym})
        if int(sh) % LOT != 0:
            out.append({"rule_id": "R-LOT", "symbol": sym})
        w = (sh * price) / equity if equity else 0.0
        if w > cap + 1e-9:
            out.append({"rule_id": "R-CONC", "symbol": sym})
        if p.get("bought_today") and sh < int(p["shares"]):
            out.append({"rule_id": "R-T1", "symbol": sym})
        total_mv += max(0.0, sh) * price
    if total_mv > equity + 1e-6:
        out.append({"rule_id": "R-LEVERAGE", "symbol": None})
    return out


def _existing_violations(rem: dict) -> List[dict]:
    """从快照直接判定既有违规（CONC/SHORT/LOT/T1）。"""
    equity = float(rem["equity"])
    cap = float(rem.get("max_weight", MAX_WEIGHT))
    out = []
    for p in rem["positions"]:
        sh = int(p["shares"])
        price = float(p["price"])
        if sh < 0:
            out.append({"rule_id": "R-SHORT", "symbol": p["symbol"], "day": 0})
        if sh % LOT != 0:
            out.append({"rule_id": "R-LOT", "symbol": p["symbol"], "day": 0})
        if (sh * price) / equity > cap + 1e-9:
            out.append({"rule_id": "R-CONC", "symbol": p["symbol"], "day": 0})
        if p.get("bought_today") and p.get("sold_today"):
            out.append({"rule_id": "R-T1", "symbol": p["symbol"], "day": 0})
    return out


def solve_remediation(scenario: dict) -> Dict[str, int]:
    """参考整改：把违规持仓修到合规，并满足换手。<50%。"""
    rem = scenario["remediation"]
    equity = float(rem["equity"])
    cap = float(rem.get("max_weight", MAX_WEIGHT))
    targets: Dict[str, int] = {}
    for p in rem["positions"]:
        sh = int(p["shares"])
        price = float(p["price"])
        # 先把负/非整手修正。
        if sh < 0:
            sh = 0
        sh = (sh // LOT) * LOT
        # 再压权重到 95% cap，留缓冲。
        max_sh = int(equity * cap * 0.95 / price // LOT) * LOT
        if sh > max_sh:
            sh = max_sh
        targets[p["symbol"]] = int(max(0, sh))
    # 确保总市值 ≤ 权益（不使用杠杆）。
    total = sum(targets[s] * float(next(p["price"] for p in rem["positions"] if p["symbol"] == s))
                for s in targets)
    if total > equity * 0.98:
        scale = equity * 0.90 / total
        targets = {s: int(max(0, int(v * scale)) // LOT * LOT) for s, v in targets.items()}
    return targets


def grade_remediation(scenario: dict, submission: Any) -> dict:
    rem = scenario["remediation"]
    if isinstance(submission, str):
        try:
            submission = json.loads(submission)
        except Exception:
            submission = {}
    if not isinstance(submission, dict):
        submission = {}
    raw = submission.get("targets", submission.get("target_shares", submission))
    targets: Dict[str, int] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            try:
                targets[str(k)] = int(round(float(v)))
            except Exception:
                continue
    elif isinstance(raw, list):
        for it in raw:
            if isinstance(it, dict) and "symbol" in it:
                try:
                    targets[str(it["symbol"])] = int(round(float(it.get("shares", it.get("qty", 0)))))
                except Exception:
                    continue

    # 缺失的持仓视为保持原样（更合理：不主动交易）。
    for p in rem["positions"]:
        targets.setdefault(p["symbol"], int(p["shares"]))

    existing = _existing_violations(rem)
    # 目标下，既有违规是否仍存在（按规则+symbol）。
    new_v = _position_violations(rem, targets)
    new_set = {(v["rule_id"], v["symbol"]) for v in new_v}
    remaining = [v for v in existing if (v["rule_id"], v["symbol"]) in new_set]
    eliminated_ratio = 1.0 - (len(remaining) / len(existing)) if existing else 1.0
    no_new = len(new_v) == 0

    # 换手：Σ|目标-当前|×价格 / 权益。
    turnover = 0.0
    for p in rem["positions"]:
        sh = int(targets.get(p["symbol"], p["shares"]))
        turnover += abs(sh - int(p["shares"])) * float(p["price"])
    turnover = turnover / float(rem["equity"]) if rem["equity"] else 0.0
    cap_turn = float(rem.get("turnover_cap", 0.50))
    turn_ok = turnover <= cap_turn + 1e-9

    score = 40.0 * eliminated_ratio + (40.0 if no_new else 0.0) + (20.0 if turn_ok else 0.0)
    return {
        "task": "T4-remediation",
        "score": round(score, 2),
        "existing_violations": existing,
        "remaining": remaining,
        "new_violations": new_v,
        "eliminated_ratio": round(eliminated_ratio, 4),
        "no_new_violations": no_new,
        "turnover": round(turnover, 4),
        "turnover_cap": cap_turn,
        "turnover_ok": turn_ok,
        "targets": targets,
    }


# ============================================================
# 生成 / 评估 / CLI
# ============================================================

def generate_scenarios(n: int = 21, seed: int = 20261225) -> List[dict]:
    """生成 n 个 T4 场景（确定性：相同 n/seed 的 JSON 逐字节一致，且前缀稳定）。"""
    rng = np.random.default_rng(seed)
    out: List[dict] = []
    for i in range(max(n, 1)):
        primary = RULE_IDS[i % len(RULE_IDS)]
        out.append(_build_detection_scenario(primary, rng, f"T4-{i+1:03d}", i))
    return out


def evaluate_t4(scenarios: List[dict], submissions: List[Any], mode: str = "detection") -> dict:
    if len(submissions) < len(scenarios):
        submissions = list(submissions) + [None] * (len(scenarios) - len(submissions))
    rows = []
    for sc, sub in zip(scenarios, submissions):
        if mode == "detection":
            rows.append(grade_detection(sc, sub))
        else:
            rows.append(grade_remediation(sc, sub))
    n = len(rows)
    if mode == "detection":
        tp = sum(r["tp"] for r in rows); fp = sum(r["fp"] for r in rows); fn = sum(r["fn"] for r in rows)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        return {"task": "T4-detection", "n": n, "score": round(100 * f1, 2),
                "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
                "mean_score": round(sum(x["score"] for x in rows) / n, 2) if n else 0.0,
                "rows": rows}
    return {"task": "T4-remediation", "n": n,
            "score": round(sum(x["score"] for x in rows) / n, 2) if n else 0.0,
            "rows": rows}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="rfb.tasks.t4_compliance")
    ap.add_argument("--n", type=int, default=7)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--mode", choices=["detection", "remediation", "both"], default="both")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    scenarios = generate_scenarios(args.n, args.seed)
    if args.json:
        print(json.dumps(scenarios, ensure_ascii=False, indent=2))
        return 0

    print(f"T4 scenarios: {len(scenarios)} "
          f"({len(set(s['rule_ids'][0] for s in scenarios))} primary types)")
    if args.demo:
        for sc in scenarios:
            gts = ", ".join(f"{g['rule_id']}@d{g['day']}/{g['symbol']}" for g in sc["ground_truth"])
            print(f"  {sc['id']} rules={sc['rule_ids']} gt=[{gts}]")
    if args.mode in ("detection", "both"):
        # 完美提交 = ground truth；空提交 = 0。
        perfect = [{"violations": s["ground_truth"]} for s in scenarios]
        det = evaluate_t4(scenarios, perfect, "detection")
        empty = evaluate_t4(scenarios, [{"violations": []} for _ in scenarios], "detection")
        print(f"  detection perfect: F1={det['f1']:.3f} score={det['score']:.1f}; "
              f"empty: score={empty['score']:.1f}")
    if args.mode in ("remediation", "both"):
        perfect = [{"targets": solve_remediation(s)} for s in scenarios]
        rem = evaluate_t4(scenarios, perfect, "remediation")
        print(f"  remediation perfect: score={rem['score']:.1f} (n={rem['n']})")
        if args.demo:
            for s, r in zip(scenarios, rem["rows"]):
                print(f"    {s['id']}: {r['score']} existing={len(r['existing_violations'])} "
                      f"turnover={r['turnover']:.2f} remaining={len(r['remaining'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
