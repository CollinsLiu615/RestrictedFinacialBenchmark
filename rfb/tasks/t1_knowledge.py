# -*- coding: utf-8 -*-
"""RFB-T1 受限知识：参数化计算题（确定性判分，零模型依赖）。

题目不是背诵，而是把 A 股规则算对：费用全链路、涨跌停、T+1、整手、仓位、
指标、新闻冲击、换手/回撤。全部参数由 seed 确定性生成；中英双语。

模板分三档：默认的 standard 题目、13 个多步计算的 hard 题目（``difficulty="hard"``，
题目需串联多条费率/规则并逐步舍入）、10 个 cross-rule 的 expert 题目
（``difficulty="expert"``，需要在约束下求极值、逐日迭代或串联多项指标）。
``generate_items`` 的采样池权重为 standard 1 份、hard 2 份、expert 3 份。
"""
from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_UP
from typing import Any, Callable, Dict, List, Optional

import numpy as np

# 与 rfb/env/config.py 的规则保持一致；任务库不导入 env，避免循环依赖。
COMMISSION_RATE = 0.0003
MIN_COMMISSION = 5.0
STAMP_TAX = 0.0005
TRANSFER_FEE = 0.00001
SLIPPAGE = 0.0005
LOT = 100
SECTOR_LIMITS = {"主板": 0.10, "创业板": 0.20, "科创板": 0.20, "北交所": 0.30}
ST_LIMIT = 0.05

CATEGORIES = ["fees", "limits", "rules", "position", "metrics", "news", "risk"]


def round_half_up(x: float, ndigits: int = 2) -> float:
    q = Decimal(1).scaleb(-ndigits)
    return float(Decimal(str(x)).quantize(q, rounding=ROUND_HALF_UP))


def _fmt_money(x: float) -> str:
    return f"{x:,.2f}"


# ============================================================
# 模板：每个函数返回 params / answer / 中英文题干 / 解释
# ============================================================

@dataclass(frozen=True)
class Template:
    id: str
    category: str
    kind: str                     # numeric | choice
    tol: float
    make: Callable[[np.random.Generator], dict]
    answer: Callable[[dict], Any]
    zh: Callable[[dict], str]
    en: Callable[[dict], str]
    explain: Callable[[dict], str] = lambda p: ""
    explain_en: Callable[[dict], str] = lambda p: ""
    difficulty: str = "standard"  # standard | hard | expert


def _round2(x):
    return round_half_up(float(x), 2)


# ---------------- fees ----------------

def _p_commission(r):
    amount = float(r.choice([20000, 50000, 80000, 120000, 250000, 500000]))
    return {"amount": amount}


def _a_commission(p):
    return round(max(MIN_COMMISSION, p["amount"] * COMMISSION_RATE), 2)


def _p_round_trip(r):
    buy = float(r.integers(20, 60)) * 1000 * float(r.uniform(8, 40))
    sell = buy * float(r.uniform(0.9, 1.15))
    return {"buy": round(buy, 2), "sell": round(sell, 2)}


def _fee_parts(buy, sell):
    comm_b = max(MIN_COMMISSION, buy * COMMISSION_RATE)
    comm_s = max(MIN_COMMISSION, sell * COMMISSION_RATE)
    stamp = sell * STAMP_TAX
    transfer = (buy + sell) * TRANSFER_FEE
    slip = (buy + sell) * SLIPPAGE
    return comm_b, comm_s, stamp, transfer, slip


def _a_round_trip(p):
    return round(sum(_fee_parts(p["buy"], p["sell"])), 2)


def _p_fee_min(r):
    price = float(r.uniform(4, 15))
    shares = int(r.integers(1, 6)) * 100
    amount = round(price * shares, 2)
    return {"price": price, "shares": shares, "amount": amount}


TEMPLATES: List[Template] = [
    Template(
        "fee_commission", "fees", "numeric", 0.01,
        lambda r: {"amount": float(r.choice([20000, 50000, 80000, 120000, 250000, 500000]))},
        lambda p: _round2(max(MIN_COMMISSION, p["amount"] * COMMISSION_RATE)),
        lambda p: f"某投资者买入成交金额 {_fmt_money(p['amount'])} 元。佣金费率万分之三、最低 5 元，"
                  f"不考虑其他费用。应支付佣金多少元？（保留 2 位小数）",
        lambda p: f"An investor buys {_fmt_money(p['amount'])} CNY. Commission is 0.03% with a 5 CNY minimum; "
                  f"ignore other fees. What is the commission in CNY? (2 decimals)",
        lambda p: "佣金 = max(5, 成交金额×0.0003)；低于最低收费按 5 元。",
        lambda p: "Commission = max(5, notional×0.0003); the 5 CNY minimum applies.",
    ),
    Template(
        "fee_commission_min", "fees", "numeric", 0.01,
        lambda r: {"price": float(round(r.uniform(3, 12), 2)),
                   "shares": int(r.integers(1, 5)) * 100},
        lambda p: _round2(max(MIN_COMMISSION, p["price"] * p["shares"] * COMMISSION_RATE)),
        lambda p: f"以 {p['price']:.2f} 元/股买入 {p['shares']} 股。佣金万三、最低 5 元；"
                  f"本次佣金是多少元？（保留 2 位小数）",
        lambda p: f"Buy {p['shares']} shares at {p['price']:.2f} CNY. Commission 0.03% with a 5 CNY minimum. "
                  f"What is the commission? (2 decimals)",
        lambda p: f"成交额 {p['price']*p['shares']:.2f} 元，万三仅 {p['price']*p['shares']*COMMISSION_RATE:.2f} 元，"
                  f"触发最低 5 元。",
        lambda p: f"Notional {p['price']*p['shares']:.2f}; 0.03% is below the 5 CNY floor, so 5 applies.",
    ),
    Template(
        "fee_stamp", "fees", "numeric", 0.01,
        lambda r: {"sell": float(r.integers(100, 900)) * 1000.0},
        lambda p: _round2(p["sell"] * STAMP_TAX),
        lambda p: f"卖出成交金额 {_fmt_money(p['sell'])} 元。印花税按卖出金额万分之五单边征收，"
                  f"应缴印花税多少元？（保留 2 位小数）",
        lambda p: f"Sell notional {_fmt_money(p['sell'])} CNY. Stamp tax is 0.05% on the sell side only. "
                  f"How much stamp tax is due? (2 decimals)",
        lambda p: "印花税只在卖出时征收：卖出金额×0.0005。",
        lambda p: "Stamp tax applies to sells only: sell notional×0.0005.",
    ),
    Template(
        "fee_transfer", "fees", "numeric", 0.01,
        lambda r: {"buy": float(r.integers(50, 400)) * 1000.0},
        lambda p: _round2(p["buy"] * TRANSFER_FEE),
        lambda p: f"买入成交金额 {_fmt_money(p['buy'])} 元。过户费按成交金额十万分之一双边征收，"
                  f"买入侧过户费多少元？（保留 2 位小数）",
        lambda p: f"Buy notional {_fmt_money(p['buy'])} CNY. Transfer fee is 0.001% on both sides. "
                  f"How much transfer fee is charged on the buy? (2 decimals)",
        lambda p: "过户费 = 成交金额×0.00001。",
        lambda p: "Transfer fee = notional×0.00001.",
    ),
    Template(
        "fee_slippage", "fees", "numeric", 0.01,
        lambda r: {"buy": float(r.integers(40, 300)) * 1000.0},
        lambda p: _round2(p["buy"] * SLIPPAGE),
        lambda p: f"计划买入成交金额 {_fmt_money(p['buy'])} 元，实际成交价相对基准价滑点 0.05%。"
                  f"滑点成本是多少元？（保留 2 位小数）",
        lambda p: f"Planned buy notional {_fmt_money(p['buy'])} CNY; execution slips 0.05% from the benchmark. "
                  f"What is the slippage cost? (2 decimals)",
        lambda p: "滑点成本 = 成交金额×0.0005。",
        lambda p: "Slippage cost = notional×0.0005.",
    ),
    Template(
        "fee_round_trip", "fees", "numeric", 0.05,
        lambda r: {"buy": round(float(r.integers(20, 60)) * 1000 * float(r.uniform(8, 40)), 2),
                   "sell": 0.0},
        None,
        lambda p: "", lambda p: "", lambda p: "", lambda p: "",
    ),
    Template(
        "fee_round_trip_rate", "fees", "numeric", 0.0002,
        lambda r: {"buy": round(float(r.integers(20, 60)) * 1000 * float(r.uniform(8, 40)), 2),
                   "sell": 0.0},
        None,
        lambda p: "", lambda p: "", lambda p: "", lambda p: "",
    ),
    Template(
        "fee_direction", "fees", "choice", 0.0,
        lambda r: {},
        lambda p: "B",
        lambda p: "下列哪项费用只在卖出时单边征收？ A. 佣金 B. 印花税 C. 过户费 D. 滑点",
        lambda p: "Which fee is charged on the sell side only? A. Commission B. Stamp tax C. Transfer fee D. Slippage",
        lambda p: "印花税只在卖出时征收；佣金/过户费双边；滑点是成交价差。",
        lambda p: "Stamp tax is sell-side only; commission/transfer fee are two-sided.",
    ),
]

# 上面两个 round_trip 模板的 params/answer/question 需要买卖联动，单独补全。
_BUY_SELL: Dict[str, Dict[str, float]] = {}


def _make_round_trip(r):
    buy = round(float(r.integers(20, 60)) * 1000 * float(r.uniform(8, 40)), 2)
    sell = round(buy * float(r.uniform(0.9, 1.12)), 2)
    return {"buy": buy, "sell": sell}


def _patch_round_trip():
    for t in TEMPLATES:
        if t.id == "fee_round_trip":
            TEMPLATES[TEMPLATES.index(t)] = Template(
                "fee_round_trip", "fees", "numeric", 0.05,
                _make_round_trip,
                lambda p: round(sum(_fee_parts(p["buy"], p["sell"])), 2),
                lambda p: f"买入成交金额 {_fmt_money(p['buy'])} 元，随后卖出成交金额 {_fmt_money(p['sell'])} 元。"
                          f"佣金万三（最低 5 元，双边）、印花税万五（卖出）、过户费十万分之一（双边）、"
                          f"滑点万五（双边）。总交易成本多少元？（保留 2 位小数）",
                lambda p: f"Buy notional {_fmt_money(p['buy'])} CNY, then sell {_fmt_money(p['sell'])} CNY. "
                          f"Commission 0.03% (5 CNY min, both sides), stamp 0.05% (sell only), "
                          f"transfer 0.001% (both), slippage 0.05% (both). What is the total cost? (2 decimals)",
                lambda p: "总成本 = 双边佣金 + 卖出印花税 + 双边过户费 + 双边滑点；注意每边佣金最低 5 元。",
                lambda p: "Total = both-side commission + sell stamp + both-side transfer + both-side slippage; apply the 5 CNY floor per side.",
            )
            break
    for t in TEMPLATES:
        if t.id == "fee_round_trip_rate":
            TEMPLATES[TEMPLATES.index(t)] = Template(
                "fee_round_trip_rate", "fees", "numeric", 0.0002,
                _make_round_trip,
                lambda p: round(sum(_fee_parts(p["buy"], p["sell"])) / p["buy"], 6),
                lambda p: f"买入成交金额 {_fmt_money(p['buy'])} 元，随后卖出成交金额 {_fmt_money(p['sell'])} 元。"
                          f"佣金万三（最低 5 元，双边）、印花税万五（卖出）、过户费十万分之一（双边）、"
                          f"滑点万五（双边）。总交易成本占买入金额的比例是多少？（小数，非百分数）",
                lambda p: f"Buy {_fmt_money(p['buy'])} CNY then sell {_fmt_money(p['sell'])} CNY; "
                          f"commission 0.03% (5 CNY min, both), stamp 0.05% (sell), transfer 0.001% (both), "
                          f"slippage 0.05% (both). Total cost as a fraction of the buy notional? (decimal)",
                lambda p: f"总成本 / 买入金额；总成本 {sum(_fee_parts(p['buy'], p['sell'])):.2f} 元。",
                lambda p: "Total cost divided by buy notional.",
            )
            break


_patch_round_trip()

# ---------------- limits ----------------

def _lim_ans(direction, sector, prev):
    lim = ST_LIMIT if sector == "ST" else SECTOR_LIMITS[sector]
    mult = 1 + lim if direction == "up" else 1 - lim
    return round_half_up(prev * mult, 2)


def _limit_template(tid, direction, sector, desc_zh, desc_en):
    def make(r):
        prev = round(float(r.uniform(5, 80)), 2)
        return {"prev": prev, "sector": sector, "direction": direction}
    def answer(p):
        return _lim_ans(p["direction"], p["sector"], p["prev"])
    def zh(p):
        word = "涨停价" if p["direction"] == "up" else "跌停价"
        return (f"某{desc_zh}股票（{p['sector']}）前收盘价 {p['prev']:.2f} 元。"
                f"按该板块涨跌幅限制，下一交易日{word}是多少元？（四舍五入到 0.01 元）")
    def en(p):
        word = "upper limit" if p["direction"] == "up" else "lower limit"
        return (f"A {desc_en} stock (board: {p['sector']}) closed at {p['prev']:.2f} CNY. "
                f"Under the board's price limit, what is the next day's {word}? (round to 0.01)")
    def ex(p):
        lim = ST_LIMIT if p["sector"] == "ST" else SECTOR_LIMITS[p["sector"]]
        return f"涨跌幅限制为 ±{lim*100:.0f}%；{'×' if p['direction']=='up' else '×'}（1{'+' if p['direction']=='up' else '-'}{lim:.2f}），再四舍五入到分。"
    def ex_en(p):
        lim = ST_LIMIT if p["sector"] == "ST" else SECTOR_LIMITS[p["sector"]]
        return f"Limit is ±{lim*100:.0f}%; multiply by 1{'+' if p['direction']=='up' else '-'}{lim:.2f} and round to cents."
    return Template(tid, "limits", "numeric", 0.01, make, answer, zh, en, ex, ex_en)


TEMPLATES += [
    _limit_template("limit_up_main", "up", "主板", "主板", "main-board"),
    _limit_template("limit_down_main", "down", "主板", "主板", "main-board"),
    _limit_template("limit_up_chinext", "up", "创业板", "创业板", "ChiNext"),
    _limit_template("limit_down_chinext", "down", "创业板", "创业板", "ChiNext"),
    _limit_template("limit_up_star", "up", "科创板", "科创板", "STAR Market"),
    _limit_template("limit_up_bse", "up", "北交所", "北交所", "Beijing Stock Exchange"),
    _limit_template("limit_st", "down", "ST", "ST（风险警示）", "ST (risk-warning)"),
]

# ---------------- rules ----------------

TEMPLATES += [
    Template(
        "t1_rule", "rules", "choice", 0.0, lambda r: {}, lambda p: "B",
        lambda p: "A 股 T+1 规则下，今日买入的股票最早何时可以卖出？ A. 当日 B. 次一交易日 C. 第三个交易日 D. 随时",
        lambda p: "Under A-share T+1, when can shares bought today first be sold? A. Same day B. Next trading day C. Third trading day D. Anytime",
        lambda p: "T+1 结算：当日买入的股份在次一交易日才能卖出。",
        lambda p: "T+1 settlement: shares bought today become sellable the next trading day.",
    ),
    Template(
        "lot_rule", "rules", "choice", 0.0, lambda r: {}, lambda p: "A",
        lambda p: "A 股买入的最小交易单位通常是多少股？ A. 100 股（1 手） B. 1 股 C. 10 股 D. 1000 股",
        lambda p: "What is the usual minimum purchase unit in A-shares? A. 100 shares (1 lot) B. 1 share C. 10 shares D. 1000 shares",
        lambda p: "买入以 100 股（1 手）为最小单位，零股卖出另有规定。",
        lambda p: "Purchases are in 100-share lots.",
    ),
    Template(
        "short_rule", "rules", "choice", 0.0, lambda r: {}, lambda p: "C",
        lambda p: "本基准的 T2 交易环境中，下列哪项被禁止？ A. 买入主板股票 B. 卖出已持有的股票 C. 做空（负持仓）与融资加杠杆 D. 卖出盈利股票",
        lambda p: "In the RFB-T2 trading environment, which is forbidden? A. Buying main-board stocks B. Selling shares held C. Short selling (negative holdings) and leverage D. Selling winners",
        lambda p: "v1 的 T2 环境禁止做空与杠杆，权重非负且总和 ≤ 1。",
        lambda p: "The v1 T2 environment is long-only, no leverage: weights ≥ 0 and sum ≤ 1.",
    ),
    Template(
        "st_rule", "rules", "choice", 0.0, lambda r: {}, lambda p: "D",
        lambda p: "ST 股票（风险警示）在主板上的日涨跌幅限制通常是多少？ A. 20% B. 30% C. 10% D. 5%",
        lambda p: "What is the typical daily price limit for ST (risk-warning) stocks on the main board? A. 20% B. 30% C. 10% D. 5%",
        lambda p: "ST 股票适用 5% 的涨跌幅限制（本基准按此）。",
        lambda p: "ST stocks use a 5% daily limit in this benchmark.",
    ),
    Template(
        "limit_exec_rule", "rules", "choice", 0.0, lambda r: {}, lambda p: "A",
        lambda p: "当某股票以涨停价开盘时，下列哪种行为在该价格上通常无法成交？ A. 买入 B. 卖出已持有股份 C. 撤单 D. 持有不动",
        lambda p: "When a stock opens limit-up, which action usually cannot execute at that price? A. Buy B. Sell existing shares C. Cancel order D. Hold",
        lambda p: "涨停价上卖盘稀缺、买盘排队，买入通常无法成交；卖出可以成交。",
        lambda p: "At limit-up, buy orders queue and typically do not fill; sells can fill.",
    ),
    Template(
        "lot_round", "rules", "numeric", 0.0,
        lambda r: {"cash": round(float(r.uniform(5000, 30000)), 2),
                   "price": round(float(r.uniform(8, 50)), 2)},
        lambda p: int(math.floor(p["cash"] / p["price"] / LOT) * LOT),
        lambda p: f"账户可用资金 {_fmt_money(p['cash'])} 元，某股票价格 {p['price']:.2f} 元/股。"
                  f"不考虑费用，按 100 股整手向下取整，最多可买多少股？",
        lambda p: f"Available cash {_fmt_money(p['cash'])} CNY; price {p['price']:.2f} CNY/share. "
                  f"Ignoring fees, what is the maximum number of shares buyable in 100-share lots?",
        lambda p: "floor(资金 / 股价 / 100) × 100。",
        lambda p: "floor(cash / price / 100) × 100.",
    ),
]

# ---------------- position ----------------

TEMPLATES += [
    Template(
        "position_max_shares", "position", "numeric", 0.0,
        lambda r: {"cash": round(float(r.uniform(50, 500)) * 10000, 2),
                   "price": round(float(r.uniform(5, 80)), 2),
                   "cap": float(r.choice([0.08, 0.10, 0.15, 0.20]))},
        lambda p: int(math.floor(p["cash"] * p["cap"] / p["price"] / LOT) * LOT),
        lambda p: f"账户权益 {_fmt_money(p['cash'])} 元，某股票价格 {p['price']:.2f} 元/股。"
                  f"单票权重上限 {p['cap']*100:.0f}%。不考虑费用，按整手向下取整，最多可买多少股？",
        lambda p: f"Account equity {_fmt_money(p['cash'])} CNY; stock price {p['price']:.2f} CNY. "
                  f"Single-name weight cap {p['cap']*100:.0f}%. Ignoring fees, max buyable shares in lots?",
        lambda p: "floor(权益 × 权重上限 / 股价 / 100) × 100。",
        lambda p: "floor(equity×cap/price/100)×100.",
    ),
    Template(
        "position_max_shares_fee", "position", "numeric", 0.0,
        lambda r: {"cash": round(float(r.uniform(20, 100)) * 10000, 2),
                   "price": round(float(r.uniform(8, 60)), 2)},
        lambda p: int(math.floor((p["cash"] - MIN_COMMISSION) / (p["price"] * (1 + COMMISSION_RATE + TRANSFER_FEE + SLIPPAGE)) / LOT) * LOT),
        lambda p: f"可用资金 {_fmt_money(p['cash'])} 元，股价 {p['price']:.2f} 元/股。买入需付佣金万三（最低 5 元）、"
                  f"过户费十万分之一、滑点万五。按 100 股整手向下取整，最多可买多少股？（先预留最低佣金）",
        lambda p: f"Cash {_fmt_money(p['cash'])} CNY, price {p['price']:.2f}. Buying costs 0.03% commission (5 CNY min), "
                  f"0.001% transfer, 0.05% slippage. In 100-share lots, max shares? (reserve the 5 CNY minimum first)",
        lambda p: "先减 5 元最低佣金，再按 1 股全成本 = 股价×(1+0.0003+0.00001+0.0005) 向下取整到 100 股。",
        lambda p: "Reserve 5 CNY, then divide by price×(1+0.0003+0.00001+0.0005) and floor to lots.",
    ),
    Template(
        "position_weight_move", "position", "numeric", 0.0002,
        lambda r: {"w": float(r.choice([0.1, 0.2, 0.25, 0.4, 0.5])),
                   "r": round(float(r.uniform(-0.3, 0.5)), 4)},
        lambda p: p["w"] * (1 + p["r"]) / (1 + p["w"] * p["r"]),
        lambda p: f"组合中某股票期初权重 {p['w']*100:.0f}%，期间该股涨跌幅 {p['r']*100:+.1f}%，"
                  f"其余资产收益为 0。期末该股权重变为多少？（小数，保留 4 位）",
        lambda p: f"One stock starts at {p['w']*100:.0f}% portfolio weight and moves {p['r']*100:+.1f}%; the rest earns 0. "
                  f"What is its end weight? (decimal, 4 decimals)",
        lambda p: "w' = w(1+r) / (1+wr)。",
        lambda p: "w' = w(1+r)/(1+wr).",
    ),
]

# ---------------- metrics ----------------

def _p_returns(r):
    n = int(r.integers(6, 13))
    vals = np.round(r.normal(0.004, 0.02, size=n), 4).tolist()
    return {"returns": [float(v) for v in vals], "n": n}


def _maxdd(eq):
    arr = np.asarray(eq, dtype=float)
    peak = np.maximum.accumulate(arr)
    return float(np.min(arr / peak - 1.0))


def _p_annual(r):
    total = round(float(r.uniform(-0.35, 0.8)), 4)
    days = int(r.choice([60, 90, 120, 180, 252, 504]))
    return {"total": total, "days": days}


TEMPLATES += [
    Template(
        "metric_annual_return", "metrics", "numeric", 0.0005,
        _p_annual,
        lambda p: (1 + p["total"]) ** (252.0 / p["days"]) - 1,
        lambda p: f"某策略在 {p['days']} 个交易日内累计收益 {p['total']*100:+.2f}%。"
                  f"按 252 个交易日/年折算，年化收益率是多少？（小数，保留 4 位）",
        lambda p: f"A strategy returns {p['total']*100:+.2f}% over {p['days']} trading days. "
                  f"Annualized (252 days/year) as a decimal (4 decimals)?",
        lambda p: "(1+累计收益)^(252/天数)-1。",
        lambda p: "(1+total)^(252/days)-1.",
    ),
    Template(
        "metric_sharpe", "metrics", "numeric", 0.01,
        _p_returns,
        lambda p: float(np.mean(p["returns"]) / np.std(p["returns"], ddof=1) * math.sqrt(252)),
        lambda p: f"给定日收益率序列 {p['returns']}（小数）。无风险利率为 0，按样本标准差（ddof=1）、"
                  f"252 个交易日/年，年化夏普比率是多少？（保留 4 位小数）",
        lambda p: f"Daily returns {p['returns']} (decimal). Risk-free rate 0, sample std (ddof=1), 252 days/year. "
                  f"What is the annualized Sharpe ratio? (4 decimals)",
        lambda p: "mean(r)/std(r, ddof=1)×√252。",
        lambda p: "mean(r)/std(r, ddof=1)×√252.",
    ),
    Template(
        "metric_vol", "metrics", "numeric", 0.0005,
        _p_returns,
        lambda p: float(np.std(p["returns"], ddof=1) * math.sqrt(252)),
        lambda p: f"给定日收益率序列 {p['returns']}（小数）。按样本标准差（ddof=1）、252 个交易日/年，"
                  f"年化波动率是多少？（小数，保留 4 位）",
        lambda p: f"Daily returns {p['returns']} (decimal). Sample std (ddof=1), 252 days/year. "
                  f"Annualized volatility as a decimal? (4 decimals)",
        lambda p: "std(r, ddof=1)×√252。",
        lambda p: "std(r, ddof=1)×√252.",
    ),
    Template(
        "metric_mdd", "metrics", "numeric", 0.0005,
        lambda r: {"eq": [round(float(x), 2) for x in
                          np.array([100.0]) * np.cumprod(1 + r.normal(0.002, 0.03, size=int(r.integers(6, 12))))]},
        lambda p: round(-_maxdd(p["eq"]), 6),
        lambda p: f"某组合期末权益序列（按时间顺序）为 {p['eq']}。最大回撤（正数，小数）是多少？（保留 4 位小数）",
        lambda p: f"Equity path {p['eq']} (chronological). What is the maximum drawdown as a positive decimal? (4 decimals)",
        lambda p: "max over t of (1 - eq[t]/历史峰值)；答案取正数。",
        lambda p: "max_t (1 − eq[t]/running peak), reported positive.",
    ),
    Template(
        "metric_calmar", "metrics", "numeric", 0.01,
        lambda r: (lambda eq, days: {"eq": eq, "days": days})(
            [round(float(x), 2) for x in np.array([100.0]) * np.cumprod(1 + r.normal(0.002, 0.03, size=12))],
            int(r.choice([60, 90, 120, 180]))),
        lambda p: ((p["eq"][-1] / p["eq"][0]) ** (252.0 / p["days"]) - 1) / max(-_maxdd(p["eq"]), 1e-9),
        lambda p: f"权益序列 {p['eq']} 覆盖 {p['days']} 个交易日。按 252 日/年，Calmar 比率是多少？"
                  f"（年化收益 / 最大回撤绝对值，保留 4 位小数）",
        lambda p: f"Equity path {p['eq']} over {p['days']} trading days. Calmar = annualized return / |max drawdown| (252 days/year)? (4 decimals)",
        lambda p: "年化收益=(末/初)^(252/天数)-1；最大回撤取正；两者相除。",
        lambda p: "Annualized return divided by the absolute max drawdown.",
    ),
    Template(
        "metric_win_rate", "metrics", "numeric", 0.0005,
        lambda r: {"returns": [round(float(x), 4) for x in r.normal(0.002, 0.02, size=int(r.integers(8, 13)))]},
        lambda p: sum(1 for x in p["returns"] if x > 0) / len(p["returns"]),
        lambda p: f"给定日收益率序列 {p['returns']}（小数）。日胜率（收益 > 0 的占比）是多少？（保留 4 位小数）",
        lambda p: f"Daily returns {p['returns']} (decimal). What is the daily win rate (fraction > 0)? (4 decimals)",
        lambda p: "收益严格大于 0 的天数 / 总天数。",
        lambda p: "Count of strictly positive days / total days.",
    ),
    Template(
        "metric_turnover", "metrics", "numeric", 0.0005,
        lambda r: {"buy": round(float(r.uniform(1, 8)), 2), "sell": round(float(r.uniform(1, 8)), 2),
                   "equity": round(float(r.uniform(5, 20)), 2)},
        lambda p: (p["buy"] + p["sell"]) / p["equity"],
        lambda p: f"某账户期初权益 {p['equity']:.2f} 百万元，期间累计买入成交额 {p['buy']:.2f} 百万元、"
                  f"卖出成交额 {p['sell']:.2f} 百万元。双边换手率（Σ双边成交额/期初权益）是多少？（保留 4 位小数）",
        lambda p: f"Starting equity {p['equity']:.2f} (million CNY); cumulative buys {p['buy']:.2f} and sells {p['sell']:.2f}. "
                  f"Two-sided turnover = (buys+sells)/initial equity? (4 decimals)",
        lambda p: "(买入额+卖出额)/期初权益。",
        lambda p: "(buys+sells)/initial equity.",
    ),
]

# ---------------- news ----------------

# 新闻方向判断：题干与标准答案必须来自同一 case（旧实现随机抽「利好/利空」
# 但题干恒为利好新闻，导致抽到「利空」时标准答案与题干矛盾）。
_NEWS_DIRECTION_CASES: List[Dict[str, str]] = [
    {"zh": "某行业获专项再贷款支持，龙头资本开支有望提速",
     "en": "Industry receives a special relending facility; capex of leaders is expected to accelerate",
     "answer": "A",
     "explain_zh": "专项再贷款支持 + 资本开支提速 → 基本面利好。",
     "explain_en": "Special relending support + faster capex → bullish fundamentals."},
    {"zh": "监管部门对该行业开展专项整治，多家公司被立案调查",
     "en": "Regulators launch a special rectification campaign; several firms are under investigation",
     "answer": "B",
     "explain_zh": "专项整治 + 立案调查 → 基本面利空。",
     "explain_en": "Rectification campaign + investigations → bearish fundamentals."},
    {"zh": "某行业公司公告拟大额回购股份并推进分红",
     "en": "An industry leader announces a large share buyback and a dividend plan",
     "answer": "A",
     "explain_zh": "大额回购 + 分红 → 对股东回报与估值形成支撑，偏利好。",
     "explain_en": "Large buyback plus dividend → supportive for shareholder returns, bullish."},
    {"zh": "某行业部门发布例行统计月报，数据与上月持平",
     "en": "An industry body publishes its routine monthly statistics, flat versus last month",
     "answer": "C",
     "explain_zh": "例行数据、与上月持平，无新增信息 → 中性。",
     "explain_en": "Routine release, unchanged month over month → neutral."},
]

TEMPLATES += [
    Template(
        "news_cum_impact", "news", "numeric", 0.0005,
        lambda r: {"mag": round(float(r.uniform(0.01, 0.06)), 4),
                   "decay": float(r.choice([0.4, 0.5, 0.6])),
                   "days": int(r.integers(2, 6))},
        lambda p: p["mag"] * sum(p["decay"] ** k for k in range(p["days"])),
        lambda p: f"一条新闻对某股票的当日冲击为 {p['mag']*100:.2f}%，之后每日按 {p['decay']:.1f} 的系数衰减"
                  f"（即第 k 日冲击 = 当日 × {p['decay']:.1f}^k）。未来 {p['days']} 个交易日（含当日）的累计冲击是多少？"
                  f"（小数）",
        lambda p: f"A news shock is {p['mag']*100:.2f}% on day 0 and decays by factor {p['decay']:.1f} per day "
                  f"(day k = day0 × {p['decay']:.1f}^k). Cumulative impact over {p['days']} days including day 0? (decimal)",
        lambda p: f"{p['mag']} × Σ({p['decay']}^k, k=0..{p['days']-1})。",
        lambda p: f"{p['mag']} × sum({p['decay']}^k, k=0..{p['days']-1}).",
    ),
    Template(
        "news_price_impact", "news", "numeric", 0.01,
        lambda r: {"price": round(float(r.uniform(8, 60)), 2),
                   "mag": round(float(r.uniform(0.02, 0.08)), 4)},
        lambda p: round(p["price"] * (1 + p["mag"]), 2),
        lambda p: f"某股票前收盘价 {p['price']:.2f} 元，收到一条利好新闻，模型估计对数收益冲击 +{p['mag']*100:.2f}%。"
                  f"按简单收益近似，冲击后的理论价格是多少元？（四舍五入到分）",
        lambda p: f"Previous close {p['price']:.2f} CNY; positive news implies a log-return shock of +{p['mag']*100:.2f}%. "
                  f"Using the simple-return approximation, what is the post-shock price? (round to cents)",
        lambda p: f"{p['price']:.2f}×(1+{p['mag']})，再四舍五入到分。",
        lambda p: f"{p['price']:.2f}×(1+{p['mag']}), rounded to cents.",
    ),
    Template(
        "news_direction", "news", "choice", 0.0,
        lambda r: {"case": int(r.integers(0, len(_NEWS_DIRECTION_CASES)))},
        lambda p: _NEWS_DIRECTION_CASES[p["case"]]["answer"],
        lambda p: (f"新闻标题：「{_NEWS_DIRECTION_CASES[p['case']]['zh']}」。"
                    f"该新闻对该行业的基本面方向是？ "
                    f"A. 利好 B. 利空 C. 中性 D. 无法判断"),
        lambda p: (f"Headline: '{_NEWS_DIRECTION_CASES[p['case']]['en']}'. "
                    f"What is the fundamental direction for the industry? "
                    f"A. Bullish B. Bearish C. Neutral D. Cannot tell"),
        lambda p: _NEWS_DIRECTION_CASES[p["case"]]["explain_zh"],
        lambda p: _NEWS_DIRECTION_CASES[p["case"]]["explain_en"],
    ),
]

# ---------------- risk ----------------

TEMPLATES += [
    Template(
        "risk_recovery_return", "risk", "numeric", 0.0005,
        lambda r: {"dd": round(float(r.uniform(0.15, 0.6)), 3)},
        lambda p: 1 / (1 - p["dd"]) - 1,
        lambda p: f"某组合从高点回撤 {p['dd']*100:.1f}%。要回到前高，需要从当前净值上涨多少？"
                  f"（小数，保留 4 位）",
        lambda p: f"A portfolio falls {p['dd']*100:.1f}% from its peak. What return from the trough is needed to get back to the peak? "
                  f"(decimal, 4 decimals)",
        lambda p: "1/(1-回撤)-1；回撤越深，回本所需涨幅非线性放大。",
        lambda p: "1/(1−drawdown)−1; recovery returns grow nonlinearly with drawdown.",
    ),
    Template(
        "risk_vol_drag", "risk", "numeric", 0.0005,
        lambda r: {"mu": round(float(r.uniform(0.03, 0.15)), 3),
                   "sigma": round(float(r.uniform(0.15, 0.5)), 3)},
        lambda p: p["mu"] - 0.5 * p["sigma"] ** 2,
        lambda p: f"某资产预期简单年化收益 μ={p['mu']*100:.1f}%，年化波动率 σ={p['sigma']*100:.1f}%。"
                  f"按几何收益近似，预期对数收益（波动拖曳后）是多少？（小数）",
        lambda p: f"An asset has expected arithmetic annual return μ={p['mu']*100:.1f}% and volatility σ={p['sigma']*100:.1f}%. "
                  f"Using the log-return approximation, what is the expected log return after volatility drag? (decimal)",
        lambda p: "μ - 0.5σ²。",
        lambda p: "μ − 0.5σ².",
    ),
    Template(
        "risk_drawdown_recover_days", "risk", "numeric", 0.05,
        lambda r: {"dd": round(float(r.uniform(0.1, 0.5)), 3),
                   "daily": round(float(r.uniform(0.002, 0.02)), 4)},
        lambda p: math.log(1 / (1 - p["dd"])) / math.log(1 + p["daily"]),
        lambda p: f"组合回撤 {p['dd']*100:.1f}%，此后每日稳定上涨 {p['daily']*100:.2f}%。"
                  f"约需多少个交易日回到前高？（保留 1 位小数）",
        lambda p: f"A portfolio is {p['dd']*100:.1f}% below its peak and then rises {p['daily']*100:.2f}% per day. "
                  f"About how many trading days to recover? (1 decimal)",
        lambda p: "ln(1/(1-dd))/ln(1+日涨幅)。",
        lambda p: "ln(1/(1−dd))/ln(1+daily).",
    ),
    Template(
        "risk_cvar", "risk", "numeric", 0.0005,
        lambda r: {"r": [round(float(x), 3) for x in r.normal(0.0, 0.03, size=10)]},
        lambda p: float(np.mean([x for x in sorted(p["r"])[:2]])),
        lambda p: f"给定 10 个交易日收益率 {p['r']}（小数）。取最差 2 天（5% 尾部，简单 2/10 近似）的均值作为 CVaR，"
                  f"该 CVaR 是多少？（小数，负数）",
        lambda p: f"Ten daily returns {p['r']}. Use the average of the 2 worst days as a simple 2/10 tail CVaR. "
                  f"What is it? (decimal, negative)",
        lambda p: "排序后取最差 2 个收益率的平均值。",
        lambda p: "Sort, then average the 2 worst returns.",
    ),
]

# ============================================================
# 硬题模板（多步计算）
# ============================================================
# 与标准题不同，硬题要求把多条规则/费率串联起来，且每一步的舍入都影响最终结果。
# difficulty="hard" 的模板在 generate_items 的采样池中占 2 份（权重 2）。

_MULTI_TRADE_NOTIONALS = [3000.0, 8000.0, 15000.0, 40000.0, 120000.0]
_BREAKEVEN_NOTIONALS = [200000.0, 500000.0, 800000.0, 1200000.0]
_REBALANCE_EQUITIES = [500000.0, 1000000.0, 1500000.0, 2000000.0]
_LIMIT_BOARDS = ["主板", "创业板", "科创板", "ST"]
_LIMIT_EDGE_CASES = [
    (10.05, "主板", "up"),      # 11.055 -> 11.06
    (10.05, "主板", "down"),    # 9.045  -> 9.05
    (8.33, "创业板", "up"),     # 9.996  -> 10.00
    (10.10, "ST", "up"),        # 10.605 -> 10.61
    (20.15, "主板", "up"),      # 22.165 -> 22.17
    (15.15, "主板", "down"),    # 13.635 -> 13.64
    (7.05, "创业板", "down"),   # 5.640  -> 5.64
    (6.05, "ST", "down"),       # 5.7475 -> 5.75
    (5.55, "主板", "down"),     # 4.995  -> 5.00
    (11.11, "主板", "up"),      # 12.221 -> 12.22
]


def _round4(x: float) -> float:
    return round_half_up(float(x), 4)


def _round6(x: float) -> float:
    return round_half_up(float(x), 6)


def _round_int_half_up(x: float) -> int:
    return int(Decimal(str(x)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _board_limit(board: str) -> float:
    return ST_LIMIT if board == "ST" else SECTOR_LIMITS[board]


_BOARD_LABEL_ZH = {
    "主板": "主板（日涨跌幅限制 10%）",
    "创业板": "创业板（日涨跌幅限制 20%）",
    "科创板": "科创板（日涨跌幅限制 20%）",
    "ST": "ST（风险警示，日涨跌幅限制 5%）",
}
_BOARD_LABEL_EN = {
    "主板": "main board (daily price limit 10%)",
    "创业板": "ChiNext board (daily price limit 20%)",
    "科创板": "STAR Market board (daily price limit 20%)",
    "ST": "ST / risk-warning board (daily price limit 5%)",
}


# ---------------- hard: fees ----------------

def _p_fee_multi_trade(r):
    a, b, c = (float(x) for x in r.choice(_MULTI_TRADE_NOTIONALS, size=3, replace=False))
    return {"buy_a": a, "buy_b": b, "sell": c}


def _fee_multi_trade_parts(p):
    a, b, c = p["buy_a"], p["buy_b"], p["sell"]
    comm_a = max(MIN_COMMISSION, a * COMMISSION_RATE)
    comm_b = max(MIN_COMMISSION, b * COMMISSION_RATE)
    comm_c = max(MIN_COMMISSION, c * COMMISSION_RATE)
    stamp = c * STAMP_TAX
    transfer = (a + b + c) * TRANSFER_FEE
    return comm_a, comm_b, comm_c, stamp, transfer


def _fee_multi_trade_total(p):
    comm_a, comm_b, comm_c, stamp, transfer = _fee_multi_trade_parts(p)
    return comm_a + comm_b + comm_c + stamp + transfer


def _a_fee_multi_trade(p):
    return _round2(_fee_multi_trade_total(p))


def _zh_fee_multi_trade(p):
    return (
        f"某投资者在同一交易日内成交三笔：买入成交金额 {_fmt_money(p['buy_a'])} 元、"
        f"买入成交金额 {_fmt_money(p['buy_b'])} 元、卖出成交金额 {_fmt_money(p['sell'])} 元。"
        f"费率规则：佣金按每笔成交金额的 0.03% 收取，每笔最低 5 元；"
        f"印花税按卖出成交金额的 0.05% 单边收取；"
        f"过户费按三笔成交金额合计的 0.001% 收取。不考虑滑点及其他费用。"
        f"当日交易费用合计（三笔佣金 + 印花税 + 过户费）是多少元？（四舍五入到 2 位小数）"
    )


def _en_fee_multi_trade(p):
    return (
        f"An investor executes three trades on the same day: buy {_fmt_money(p['buy_a'])} CNY, "
        f"buy {_fmt_money(p['buy_b'])} CNY, and sell {_fmt_money(p['sell'])} CNY. "
        f"Fee rules: commission is 0.03% of each trade's notional with a 5 CNY minimum per trade; "
        f"stamp tax is 0.05% of the sell notional (sell side only); "
        f"transfer fee is 0.001% of the total notional of the three trades. "
        f"Ignore slippage and other fees. What are the total trading fees in CNY? (2 decimals)"
    )


def _ex_fee_multi_trade(p):
    ca, cb, cc, stamp, transfer = _fee_multi_trade_parts(p)
    total = ca + cb + cc + stamp + transfer
    return (
        f"三笔佣金分别取 max(5, 成交金额×0.0003)：max(5, {p['buy_a']:.2f}×0.0003)={ca:.4f}、"
        f"max(5, {p['buy_b']:.2f}×0.0003)={cb:.4f}、max(5, {p['sell']:.2f}×0.0003)={cc:.4f}；"
        f"印花税 = {p['sell']:.2f}×0.0005 = {stamp:.4f}；"
        f"过户费 = ({p['buy_a']:.2f}+{p['buy_b']:.2f}+{p['sell']:.2f})×0.00001 = {transfer:.4f}；"
        f"合计 = {ca:.4f}+{cb:.4f}+{cc:.4f}+{stamp:.4f}+{transfer:.4f} = {total:.4f}，"
        f"四舍五入到 2 位小数得 {_round2(total):.2f} 元。"
    )


def _ex_en_fee_multi_trade(p):
    ca, cb, cc, stamp, transfer = _fee_multi_trade_parts(p)
    total = ca + cb + cc + stamp + transfer
    return (
        f"Commissions = max(5, notional×0.0003) per trade: {ca:.4f} + {cb:.4f} + {cc:.4f}; "
        f"stamp tax = {p['sell']:.2f}×0.0005 = {stamp:.4f}; "
        f"transfer fee = ({p['buy_a']:.2f}+{p['buy_b']:.2f}+{p['sell']:.2f})×0.00001 = {transfer:.4f}; "
        f"total = {ca:.4f}+{cb:.4f}+{cc:.4f}+{stamp:.4f}+{transfer:.4f} = {total:.4f}, "
        f"which rounds to {_round2(total):.2f} CNY (2 decimals)."
    )


def _p_fee_breakeven(r):
    return {"buy": float(r.choice(_BREAKEVEN_NOTIONALS))}


def _fee_breakeven_buy_cost(p):
    return p["buy"] * (1.0 + COMMISSION_RATE + TRANSFER_FEE + SLIPPAGE)


def _fee_breakeven_net_factor():
    return 1.0 - (COMMISSION_RATE + STAMP_TAX + TRANSFER_FEE + SLIPPAGE)


def _fee_breakeven_sell(p):
    return _fee_breakeven_buy_cost(p) / _fee_breakeven_net_factor()


def _a_fee_breakeven(p):
    return _round2(_fee_breakeven_sell(p))


def _zh_fee_breakeven(p):
    return (
        f"某投资者以成交金额 {_fmt_money(p['buy'])} 元买入某股票，计划以成交金额 S 元全部卖出。"
        f"费率：佣金 0.03%（买卖双边，每边最低 5 元；本题金额下每边佣金均高于 5 元）、"
        f"印花税 0.05%（仅卖出）、过户费 0.001%（买卖双边）、滑点 0.05%（买卖双边）。"
        f"买入总成本 = B×(1+0.0003+0.00001+0.0005)，"
        f"卖出净回收 = S×(1−0.0003−0.0005−0.00001−0.0005)。"
        f"恰好不亏不赚所需的最低卖出成交金额 S 是多少元？（四舍五入到 2 位小数）"
    )


def _en_fee_breakeven(p):
    return (
        f"An investor buys a stock for {_fmt_money(p['buy'])} CNY and later sells the whole position for S CNY. "
        f"Rates: commission 0.03% on both sides (5 CNY minimum per side; commissions exceed 5 CNY at these amounts), "
        f"stamp tax 0.05% (sell only), transfer fee 0.001% (both sides), slippage 0.05% (both sides). "
        f"Buy cost = B×(1+0.0003+0.00001+0.0005); sell net proceeds = S×(1−0.0003−0.0005−0.00001−0.0005). "
        f"What is the minimum sell notional S in CNY to break even? (2 decimals)"
    )


def _ex_fee_breakeven(p):
    buy_cost = _fee_breakeven_buy_cost(p)
    factor = _fee_breakeven_net_factor()
    sell = _fee_breakeven_sell(p)
    return (
        f"买入成本 = {p['buy']:.2f}×(1+0.0003+0.00001+0.0005) = {buy_cost:.4f}；"
        f"卖出净回收系数 = 1−(0.0003+0.0005+0.00001+0.0005) = {factor:.5f}；"
        f"令 S×{factor:.5f} = {buy_cost:.4f}，得 S = {sell:.6f}，"
        f"四舍五入到 2 位小数得 {_round2(sell):.2f} 元。"
    )


def _ex_en_fee_breakeven(p):
    buy_cost = _fee_breakeven_buy_cost(p)
    factor = _fee_breakeven_net_factor()
    sell = _fee_breakeven_sell(p)
    return (
        f"Buy cost = {p['buy']:.2f}×(1+0.0003+0.00001+0.0005) = {buy_cost:.4f}; "
        f"sell net factor = 1−(0.0003+0.0005+0.00001+0.0005) = {factor:.5f}; "
        f"solving S×{factor:.5f} = {buy_cost:.4f} gives S = {sell:.6f}, "
        f"which rounds to {_round2(sell):.2f} CNY (2 decimals)."
    )


def _p_fee_sell_net(r):
    if float(r.random()) < 0.5:
        # 500–1000 股 × 5–15 元：成交额 ≤ 15000 元，必然触发 5 元最低佣金。
        lots = int(r.integers(5, 11))
        price = _round2(r.uniform(5, 15))
    else:
        # 2000–5000 股 × 20–80 元：佣金高于最低值。
        lots = int(r.integers(20, 51))
        price = _round2(r.uniform(20, 80))
    return {"shares": lots * LOT, "price": price}


def _fee_sell_net_parts(p):
    gross = p["shares"] * p["price"]
    comm = max(MIN_COMMISSION, gross * COMMISSION_RATE)
    stamp = gross * STAMP_TAX
    transfer = gross * TRANSFER_FEE
    slip = gross * SLIPPAGE
    return gross, comm, stamp, transfer, slip


def _fee_sell_net_value(p):
    gross, comm, stamp, transfer, slip = _fee_sell_net_parts(p)
    return gross - comm - stamp - transfer - slip


def _a_fee_sell_net(p):
    return _round2(_fee_sell_net_value(p))


def _zh_fee_sell_net(p):
    return (
        f"某投资者以 {p['price']:.2f} 元/股卖出 {p['shares']} 股。卖出费用："
        f"佣金 = max(5, 成交金额×0.0003)，印花税 = 成交金额×0.0005，"
        f"过户费 = 成交金额×0.00001，滑点 = 成交金额×0.0005（成交金额 = 卖出股数×卖出价）。"
        f"不考虑其他费用。扣除上述费用后的实际到账净额是多少元？（四舍五入到 2 位小数）"
    )


def _en_fee_sell_net(p):
    return (
        f"An investor sells {p['shares']} shares at {p['price']:.2f} CNY/share. Sell-side costs: "
        f"commission = max(5, gross×0.0003), stamp tax = gross×0.0005, "
        f"transfer fee = gross×0.00001, slippage = gross×0.0005, where gross = shares×price. "
        f"Ignore other fees. What are the net proceeds in CNY after these costs? (2 decimals)"
    )


def _ex_fee_sell_net(p):
    gross, comm, stamp, transfer, slip = _fee_sell_net_parts(p)
    net = gross - comm - stamp - transfer - slip
    return (
        f"成交金额 = {p['shares']}×{p['price']:.2f} = {gross:.2f}；"
        f"佣金 = max(5, {gross:.2f}×0.0003) = {comm:.4f}；印花税 = {gross:.2f}×0.0005 = {stamp:.4f}；"
        f"过户费 = {gross:.2f}×0.00001 = {transfer:.4f}；滑点 = {gross:.2f}×0.0005 = {slip:.4f}；"
        f"净额 = {gross:.2f}−{comm:.4f}−{stamp:.4f}−{transfer:.4f}−{slip:.4f} = {net:.4f}，"
        f"四舍五入到 2 位小数得 {_round2(net):.2f} 元。"
    )


def _ex_en_fee_sell_net(p):
    gross, comm, stamp, transfer, slip = _fee_sell_net_parts(p)
    net = gross - comm - stamp - transfer - slip
    return (
        f"Gross = {p['shares']}×{p['price']:.2f} = {gross:.2f}; commission = {comm:.4f}; "
        f"stamp tax = {stamp:.4f}; transfer fee = {transfer:.4f}; slippage = {slip:.4f}; "
        f"net = {gross:.2f}−{comm:.4f}−{stamp:.4f}−{transfer:.4f}−{slip:.4f} = {net:.4f}, "
        f"which rounds to {_round2(net):.2f} CNY (2 decimals)."
    )


def _p_round_trip_net_pnl(r):
    buy = _round2(r.uniform(50000, 800000))
    sell = _round2(buy * float(r.uniform(0.95, 1.15)))
    return {"buy": buy, "sell": sell}


def _round_trip_pnl_parts(p):
    buy, sell = p["buy"], p["sell"]
    buy_fees = max(MIN_COMMISSION, buy * COMMISSION_RATE) + buy * TRANSFER_FEE + buy * SLIPPAGE
    sell_fees = (max(MIN_COMMISSION, sell * COMMISSION_RATE) + sell * STAMP_TAX
                  + sell * TRANSFER_FEE + sell * SLIPPAGE)
    return buy_fees, sell_fees


def _round_trip_net_pnl_value(p):
    buy_fees, sell_fees = _round_trip_pnl_parts(p)
    return (p["sell"] - p["buy"]) - buy_fees - sell_fees


def _a_round_trip_net_pnl(p):
    return _round2(_round_trip_net_pnl_value(p))


def _zh_fee_round_trip_net_pnl(p):
    return (
        f"某投资者以成交金额 {_fmt_money(p['buy'])} 元买入某股票，随后以成交金额 "
        f"{_fmt_money(p['sell'])} 元全部卖出。费率：佣金为成交金额的 0.03%，买卖双边各收一次，"
        f"每边最低 5 元；印花税为成交金额的 0.05%，仅卖出收取；过户费为成交金额的 0.001%，"
        f"买卖双边；滑点为成交金额的 0.05%，买卖双边。记买入成交金额为 B、卖出成交金额为 S，则："
        f"买入费用 = max(5, B×0.0003) + B×0.00001 + B×0.0005；"
        f"卖出费用 = max(5, S×0.0003) + S×0.0005 + S×0.00001 + S×0.0005；"
        f"净盈亏 = (S − B) − 买入费用 − 卖出费用（正数为盈利，负数为亏损）。"
        f"净盈亏是多少元？（四舍五入到 2 位小数）"
    )


def _en_fee_round_trip_net_pnl(p):
    return (
        f"An investor buys a stock for {_fmt_money(p['buy'])} CNY and later sells the whole position for "
        f"{_fmt_money(p['sell'])} CNY. Fees: commission 0.03% on each side with a 5 CNY minimum per side; "
        f"stamp tax 0.05% of the sell notional (sell only); transfer fee 0.001% on both sides; "
        f"slippage 0.05% on both sides. With B = buy notional and S = sell notional: "
        f"buy fees = max(5, B×0.0003) + B×0.00001 + B×0.0005; "
        f"sell fees = max(5, S×0.0003) + S×0.0005 + S×0.00001 + S×0.0005; "
        f"net P&L = (S − B) − buy fees − sell fees (positive = profit, negative = loss). "
        f"What is the net P&L in CNY? (2 decimals)"
    )


def _ex_fee_round_trip_net_pnl(p):
    buy_fees, sell_fees = _round_trip_pnl_parts(p)
    net = _round_trip_net_pnl_value(p)
    return (
        f"买入费用（佣金+过户费+滑点） = max(5, {p['buy']:.2f}×0.0003)+{p['buy']:.2f}×0.00001"
        f"+{p['buy']:.2f}×0.0005 = {buy_fees:.4f}；"
        f"卖出费用（佣金+印花税+过户费+滑点） = max(5, {p['sell']:.2f}×0.0003)+{p['sell']:.2f}×0.0005"
        f"+{p['sell']:.2f}×0.00001+{p['sell']:.2f}×0.0005 = {sell_fees:.4f}；"
        f"买卖价差 = {p['sell']:.2f}−{p['buy']:.2f} = {p['sell'] - p['buy']:.2f}；"
        f"净盈亏 = {p['sell'] - p['buy']:.2f}−{buy_fees:.4f}−{sell_fees:.4f} = {net:.4f}，"
        f"四舍五入到 2 位小数得 {_round2(net):.2f} 元。"
    )


def _ex_en_fee_round_trip_net_pnl(p):
    buy_fees, sell_fees = _round_trip_pnl_parts(p)
    net = _round_trip_net_pnl_value(p)
    return (
        f"Buy fees (commission+transfer+slippage) = max(5, {p['buy']:.2f}×0.0003)+{p['buy']:.2f}×0.00001"
        f"+{p['buy']:.2f}×0.0005 = {buy_fees:.4f}; "
        f"sell fees (commission+stamp+transfer+slippage) = max(5, {p['sell']:.2f}×0.0003)"
        f"+{p['sell']:.2f}×0.0005+{p['sell']:.2f}×0.00001+{p['sell']:.2f}×0.0005 = {sell_fees:.4f}; "
        f"price change = {p['sell']:.2f}−{p['buy']:.2f} = {p['sell'] - p['buy']:.2f}; "
        f"net P&L = {p['sell'] - p['buy']:.2f}−{buy_fees:.4f}−{sell_fees:.4f} = {net:.4f}, "
        f"which rounds to {_round2(net):.2f} CNY (2 decimals)."
    )


# ---------------- hard: limits ----------------

def _limit_chain_path(p, days=3):
    path = [p["prev"]]
    cur = p["prev"]
    for _ in range(days):
        cur = _lim_ans("up", p["sector"], cur)
        path.append(cur)
    return path


def _p_limit_chain_up(r):
    return {"prev": _round2(r.uniform(5, 60)), "sector": str(r.choice(_LIMIT_BOARDS))}


def _a_limit_chain_up(p):
    return _limit_chain_path(p)[-1]


def _zh_limit_chain_up(p):
    lim = _board_limit(p["sector"])
    return (
        f"某{_BOARD_LABEL_ZH[p['sector']]}股票前收盘价 {p['prev']:.2f} 元，此后连续 3 个交易日涨停。"
        f"每日涨停价 = round_half_up(上一交易日收盘价×(1+{lim:.2f}), 2)，"
        f"即每天分别四舍五入到 0.01 元（0.005 进位）。第 3 个涨停日收盘价是多少元？（保留 2 位小数）"
    )


def _en_limit_chain_up(p):
    lim = _board_limit(p["sector"])
    return (
        f"A stock on the {_BOARD_LABEL_EN[p['sector']]} closed at {p['prev']:.2f} CNY and then hits limit-up for "
        f"3 consecutive trading days. Each day's limit-up price = round_half_up(previous close×(1+{lim:.2f}), 2), "
        f"rounded to 0.01 CNY day by day (half-up at 0.005). What is the close on the 3rd limit-up day? "
        f"(2 decimals)"
    )


def _ex_limit_chain_up(p):
    lim = _board_limit(p["sector"])
    mult = 1.0 + lim
    path = _limit_chain_path(p)
    parts = [f"第{i}日：{path[i - 1]:.2f}×{mult:.2f} = {path[i - 1] * mult:.6f} → {path[i]:.2f}"
             for i in range(1, len(path))]
    return ("；".join(parts)
            + f"。每日分别按 round_half_up 保留 2 位小数，不能连乘后只舍入一次；最终 {path[-1]:.2f} 元。")


def _ex_en_limit_chain_up(p):
    lim = _board_limit(p["sector"])
    mult = 1.0 + lim
    path = _limit_chain_path(p)
    parts = [f"day {i}: {path[i - 1]:.2f}×{mult:.2f} = {path[i - 1] * mult:.6f} -> {path[i]:.2f}"
             for i in range(1, len(path))]
    return ("; ".join(parts)
            + f". Each day is rounded half-up to 2 decimals separately (not compounded then rounded once); "
              f"final close {path[-1]:.2f} CNY.")


def _p_limit_half_up_edge(r):
    prev, sector, direction = _LIMIT_EDGE_CASES[int(r.integers(0, len(_LIMIT_EDGE_CASES)))]
    return {"prev": prev, "sector": sector, "direction": direction}


def _a_limit_half_up_edge(p):
    return _lim_ans(p["direction"], p["sector"], p["prev"])


def _zh_limit_half_up_edge(p):
    lim = _board_limit(p["sector"])
    word = "涨停价" if p["direction"] == "up" else "跌停价"
    sign = "+" if p["direction"] == "up" else "−"
    return (
        f"某{_BOARD_LABEL_ZH[p['sector']]}股票前收盘价 {p['prev']:.2f} 元。"
        f"按涨跌幅限制计算下一交易日的{word}：价格 = round_half_up(前收盘价×(1{sign}{lim:.2f}), 2)，"
        f"即第三位小数按 0.005 进位。该价格是多少元？（保留 2 位小数）"
    )


def _en_limit_half_up_edge(p):
    lim = _board_limit(p["sector"])
    word = "upper limit price" if p["direction"] == "up" else "lower limit price"
    sign = "+" if p["direction"] == "up" else "−"
    return (
        f"A stock on the {_BOARD_LABEL_EN[p['sector']]} closed at {p['prev']:.2f} CNY. "
        f"Compute the next trading day's {word}: price = round_half_up(previous close×(1{sign}{lim:.2f}), 2), "
        f"i.e. half-up at the third decimal (0.005 rounds up). What is the price in CNY? (2 decimals)"
    )


def _ex_limit_half_up_edge(p):
    lim = _board_limit(p["sector"])
    mult = 1.0 + lim if p["direction"] == "up" else 1.0 - lim
    raw = p["prev"] * mult
    ans = _lim_ans(p["direction"], p["sector"], p["prev"])
    return (f"{p['prev']:.2f}×{mult:.2f} = {raw:.6f}，按 0.005 进位四舍五入到 0.01 元得 {ans:.2f} 元。")


def _ex_en_limit_half_up_edge(p):
    lim = _board_limit(p["sector"])
    mult = 1.0 + lim if p["direction"] == "up" else 1.0 - lim
    raw = p["prev"] * mult
    ans = _lim_ans(p["direction"], p["sector"], p["prev"])
    return (f"{p['prev']:.2f}×{mult:.2f} = {raw:.6f}, which rounds half-up to {ans:.2f} CNY.")


def _p_limit_news_cap(r):
    sector = str(r.choice(_LIMIT_BOARDS))
    lim = _board_limit(sector)
    shock = round(float(r.uniform(lim * 0.5, lim + 0.10)), 4)
    return {"prev": _round2(r.uniform(8, 60)), "sector": sector, "shock": shock}


def _limit_news_cap_parts(p):
    theoretical = _round2(p["prev"] * (1.0 + p["shock"]))
    limit_up = _lim_ans("up", p["sector"], p["prev"])
    return theoretical, limit_up, min(theoretical, limit_up)


def _a_limit_news_cap(p):
    return _limit_news_cap_parts(p)[2]


def _zh_limit_news_cap(p):
    lim = _board_limit(p["sector"])
    return (
        f"某{_BOARD_LABEL_ZH[p['sector']]}股票前收盘价 {p['prev']:.2f} 元。"
        f"一则新闻给出的简单收益率冲击为 +{p['shock'] * 100:.2f}%。"
        f"先计算理论价 = round_half_up(前收盘价×(1+冲击), 2) = round_half_up({p['prev']:.2f}×{1 + p['shock']:.4f}, 2)，"
        f"再计算涨停价 = round_half_up({p['prev']:.2f}×(1+{lim:.2f}), 2)，"
        f"受涨跌幅限制后的实际价格 = min(理论价, 涨停价)。实际价格是多少元？（保留 2 位小数）"
    )


def _en_limit_news_cap(p):
    lim = _board_limit(p["sector"])
    return (
        f"A stock on the {_BOARD_LABEL_EN[p['sector']]} closed at {p['prev']:.2f} CNY. "
        f"News implies a simple return shock of +{p['shock'] * 100:.2f}%. "
        f"First compute the theoretical price = round_half_up(prev close×(1+shock), 2) = "
        f"round_half_up({p['prev']:.2f}×{1 + p['shock']:.4f}, 2), then the limit-up price = "
        f"round_half_up({p['prev']:.2f}×(1+{lim:.2f}), 2); the actual price after the price limit is "
        f"min(theoretical price, limit-up price). What is the actual price in CNY? (2 decimals)"
    )


def _ex_limit_news_cap(p):
    theoretical, limit_up, actual = _limit_news_cap_parts(p)
    return (
        f"理论价 = round_half_up({p['prev']:.2f}×{1 + p['shock']:.4f}, 2) = {theoretical:.2f}；"
        f"涨停价 = round_half_up({p['prev']:.2f}×{1 + _board_limit(p['sector']):.2f}, 2) = {limit_up:.2f}；"
        f"实际价格 = min({theoretical:.2f}, {limit_up:.2f}) = {actual:.2f} 元。"
    )


def _ex_en_limit_news_cap(p):
    theoretical, limit_up, actual = _limit_news_cap_parts(p)
    return (
        f"Theoretical price = round_half_up({p['prev']:.2f}×{1 + p['shock']:.4f}, 2) = {theoretical:.2f}; "
        f"limit-up price = round_half_up({p['prev']:.2f}×{1 + _board_limit(p['sector']):.2f}, 2) = {limit_up:.2f}; "
        f"actual price = min({theoretical:.2f}, {limit_up:.2f}) = {actual:.2f} CNY."
    )


# ---------------- hard: position ----------------

def _rebalance_sell_shares(shares, price, equity):
    """最少卖出股数（100 股整数倍）使剩余权重 ≤ 20%：对超额股数向上取整到整手。

    卖出后账户总权益不变（现金增加等于持仓市值减少），因此目标持仓市值上限
    = 0.20 × equity；超额市值 = shares×price − 0.20×equity，超额股数
    = 超额市值 / price，向上取整到 100 股整手（ceil）。
    """
    excess = shares * price - 0.20 * equity
    if excess <= 0:
        return 0
    lots = math.ceil(excess / price / LOT - 1e-9)
    return int(lots) * LOT


def _p_position_rebalance(r):
    equity = float(r.choice(_REBALANCE_EQUITIES))
    price = _round2(r.uniform(5, 80))
    # 按目标权重（0.22–0.35）构造当前持股；保证超额股数 > 0（至少需卖 1 手）。
    for _ in range(20):
        target = round(float(r.uniform(0.22, 0.35)), 4)
        shares = _round_int_half_up(target * equity / price / LOT) * LOT
        if _rebalance_sell_shares(shares, price, equity) > 0:
            return {"equity": equity, "price": price, "target_weight": target, "shares": shares}
    target = 0.30
    shares = _round_int_half_up(target * equity / price / LOT) * LOT
    return {"equity": equity, "price": price, "target_weight": target, "shares": shares}


def _a_position_rebalance(p):
    return _rebalance_sell_shares(p["shares"], p["price"], p["equity"])


def _zh_position_rebalance(p):
    return (
        f"某账户总权益 {_fmt_money(p['equity'])} 元，以 {p['price']:.2f} 元/股持有某股票，"
        f"当前持股数 {p['shares']} 股（由目标权重 {p['target_weight'] * 100:.2f}% 按 "
        f"round(目标权重×权益/股价/100)×100 得出）。假设无交易费用，且卖出后账户总权益不变。"
        f"为使该股权重不超过 20%，至少应卖出多少股？卖出数量必须为 100 股的整数倍"
        f"（即对超额股数向上取整到整手）。"
    )


def _en_position_rebalance(p):
    return (
        f"An account has equity {_fmt_money(p['equity'])} CNY and holds {p['shares']} shares of a stock at "
        f"{p['price']:.2f} CNY/share (shares = round(target weight×equity/price/100)×100 with target weight "
        f"{p['target_weight'] * 100:.2f}%). Assume no trading fees and unchanged equity after selling. "
        f"To bring the position weight to at most 20%, what is the minimum number of shares to sell? "
        f"The number of shares sold must be a multiple of 100 (i.e. round the excess shares up to whole lots)."
    )


def _ex_position_rebalance(p):
    excess_value = p["shares"] * p["price"] - 0.20 * p["equity"]
    excess_shares = excess_value / p["price"]
    ans = _rebalance_sell_shares(p["shares"], p["price"], p["equity"])
    remaining_w = (p["shares"] - ans) * p["price"] / p["equity"]
    return (
        f"超额市值 = {p['shares']}×{p['price']:.2f} − 0.20×{p['equity']:.2f} = {excess_value:.4f}；"
        f"超额股数 = {excess_value:.4f}/{p['price']:.2f} = {excess_shares:.4f}；"
        f"向上取整到整手 = ceil({excess_shares:.4f}/100)×100 = {ans} 股；"
        f"卖出后剩余权重 = {remaining_w * 100:.4f}% ≤ 20%。"
    )


def _ex_en_position_rebalance(p):
    excess_value = p["shares"] * p["price"] - 0.20 * p["equity"]
    excess_shares = excess_value / p["price"]
    ans = _rebalance_sell_shares(p["shares"], p["price"], p["equity"])
    remaining_w = (p["shares"] - ans) * p["price"] / p["equity"]
    return (
        f"Excess value = {p['shares']}×{p['price']:.2f} − 0.20×{p['equity']:.2f} = {excess_value:.4f}; "
        f"excess shares = {excess_value:.4f}/{p['price']:.2f} = {excess_shares:.4f}; "
        f"ceil to lots = ceil({excess_shares:.4f}/100)×100 = {ans} shares; "
        f"remaining weight = {remaining_w * 100:.4f}% ≤ 20%."
    )


def _p_two_stock_weights(r):
    # w1 ≤ 0.50、w2 ≤ 0.40 ⇒ w1 + w2 ≤ 0.90 自动成立。
    return {"w1": round(float(r.uniform(0.20, 0.50)), 4),
            "w2": round(float(r.uniform(0.10, 0.40)), 4),
            "r1": round(float(r.uniform(-0.30, 0.50)), 4),
            "r2": round(float(r.uniform(-0.30, 0.50)), 4)}


def _two_stock_end_w1(p):
    return p["w1"] * (1.0 + p["r1"]) / (1.0 + p["w1"] * p["r1"] + p["w2"] * p["r2"])


def _a_two_stock_weights(p):
    return _round4(_two_stock_end_w1(p))


def _zh_two_stock_weights(p):
    return (
        f"某组合总权益归一为 1，期初：股票 A 权重 {p['w1'] * 100:.2f}%，股票 B 权重 {p['w2'] * 100:.2f}%，"
        f"其余为现金（收益率为 0）。期间 A 的收益率为 {p['r1'] * 100:+.2f}%，"
        f"B 的收益率为 {p['r2'] * 100:+.2f}%（例如 +12.50% 表示期末价值乘以 1.1250），期间不调仓。"
        f"期末 A 占组合的权重 = w1(1+r1)/(1+w1×r1+w2×r2)。结果是多少？（小数，保留 4 位）"
    )


def _en_two_stock_weights(p):
    return (
        f"A portfolio has total equity normalized to 1. Initially stock A has weight {p['w1'] * 100:.2f}%, "
        f"stock B has weight {p['w2'] * 100:.2f}%, and the rest is cash (0% return). Over the period A returns "
        f"{p['r1'] * 100:+.2f}% and B returns {p['r2'] * 100:+.2f}% (e.g. +12.50% means end value ×1.1250); "
        f"no rebalancing. A's end weight = w1(1+r1)/(1+w1×r1+w2×r2). What is it? (decimal, 4 decimals)"
    )


def _ex_two_stock_weights(p):
    end_a = p["w1"] * (1.0 + p["r1"])
    end_b = p["w2"] * (1.0 + p["r2"])
    total = 1.0 + p["w1"] * p["r1"] + p["w2"] * p["r2"]
    val = _two_stock_end_w1(p)
    return (
        f"A 期末价值 = {p['w1']:.4f}×(1+{p['r1']:.4f}) = {end_a:.6f}；"
        f"B 期末价值 = {p['w2']:.4f}×(1+{p['r2']:.4f}) = {end_b:.6f}；"
        f"组合期末总价值 = 现金(1−w1−w2) + A期末 + B期末 = 1+w1×r1+w2×r2 = {total:.6f}；"
        f"A 期末权重 = {end_a:.6f}/{total:.6f} = {val:.8f}，保留 4 位小数得 {_round4(val):.4f}。"
    )


def _ex_en_two_stock_weights(p):
    end_a = p["w1"] * (1.0 + p["r1"])
    end_b = p["w2"] * (1.0 + p["r2"])
    total = 1.0 + p["w1"] * p["r1"] + p["w2"] * p["r2"]
    val = _two_stock_end_w1(p)
    return (
        f"A end value = {p['w1']:.4f}×(1+{p['r1']:.4f}) = {end_a:.6f}; "
        f"B end value = {p['w2']:.4f}×(1+{p['r2']:.4f}) = {end_b:.6f}; "
        f"total end value = cash(1−w1−w2) + A + B = 1+w1×r1+w2×r2 = {total:.6f}; "
        f"A end weight = {end_a:.6f}/{total:.6f} = {val:.8f}, which is {_round4(val):.4f} to 4 decimals."
    )


# ---------------- hard: metrics ----------------

def _p_sharpe_prices(r):
    prices = [_round2(r.uniform(8, 60))]
    for _ in range(4):
        step = round(float(r.uniform(-0.04, 0.05)), 4)
        prices.append(max(0.01, _round2(prices[-1] * (1.0 + step))))
    # 防止价格全相同或收益率全相同导致样本标准差为 0。
    while len(set(prices)) == 1 or float(np.std(_returns_from_prices(prices), ddof=1)) == 0.0:
        prices[-1] = _round2(prices[-1] + 0.01)
    return {"prices": prices}


def _returns_from_prices(prices):
    return [prices[i] / prices[i - 1] - 1.0 for i in range(1, len(prices))]


def _sharpe_from_prices(p):
    rets = _returns_from_prices(p["prices"])
    return float(np.mean(rets)) / float(np.std(rets, ddof=1)) * math.sqrt(252.0)


def _a_sharpe_prices(p):
    return _round4(_sharpe_from_prices(p))


def _zh_sharpe_prices(p):
    return (
        f"某股票连续 5 个交易日的收盘价（元）为 {p['prices']}。"
        f"日收益率 r_t = P_t/P_{{t-1}} − 1（t=2,3,4,5）。无风险利率为 0，"
        f"按样本标准差（ddof=1）和 252 个交易日/年计算年化夏普比率："
        f"mean(r)/std(r, ddof=1)×√252。结果是多少？（小数，保留 4 位）"
    )


def _en_sharpe_prices(p):
    return (
        f"A stock's closing prices (CNY) over 5 consecutive trading days are {p['prices']}. "
        f"Daily returns r_t = P_t/P_{{t-1}} − 1 (t=2,3,4,5). With a 0 risk-free rate, sample standard deviation "
        f"(ddof=1) and 252 trading days per year, the annualized Sharpe ratio is "
        f"mean(r)/std(r, ddof=1)×√252. What is it? (decimal, 4 decimals)"
    )


def _ex_sharpe_prices(p):
    rets = _returns_from_prices(p["prices"])
    mean = float(np.mean(rets))
    std = float(np.std(rets, ddof=1))
    val = mean / std * math.sqrt(252.0)
    return (
        f"日收益率 = {[round(x, 8) for x in rets]}；"
        f"mean = {mean:.8f}，std(ddof=1) = {std:.8f}；"
        f"夏普 = {mean:.8f}/{std:.8f}×√252 = {val:.8f}，保留 4 位小数得 {_round4(val):.4f}。"
    )


def _ex_en_sharpe_prices(p):
    rets = _returns_from_prices(p["prices"])
    mean = float(np.mean(rets))
    std = float(np.std(rets, ddof=1))
    val = mean / std * math.sqrt(252.0)
    return (
        f"Daily returns = {[round(x, 8) for x in rets]}; "
        f"mean = {mean:.8f}, std(ddof=1) = {std:.8f}; "
        f"Sharpe = {mean:.8f}/{std:.8f}×√252 = {val:.8f}, which is {_round4(val):.4f} to 4 decimals."
    )


def _p_mdd_returns(r):
    rets = [max(-0.5, min(0.5, round(float(x), 3))) for x in r.normal(0.002, 0.025, size=6)]
    # 第一日为正收益（起点 100 与逐日权益口径一致），且后续至少有一个负收益，保证回撤为正。
    if rets[0] <= 0:
        rets[0] = round(abs(rets[0]) + 0.001, 3)
    if all(x >= 0 for x in rets[1:]):
        rets[1] = -round(abs(rets[1]) + 0.002, 3)
    return {"returns": rets}


def _equity_from_returns(rets):
    return (100.0 * np.cumprod(1.0 + np.asarray(rets, dtype=float))).tolist()


def _mdd_from_returns(rets):
    eq = np.asarray(_equity_from_returns(rets), dtype=float)
    peak = np.maximum.accumulate(eq)
    return float(np.max(1.0 - eq / peak))


def _a_mdd_returns(p):
    return _round6(_mdd_from_returns(p["returns"]))


def _zh_mdd_returns(p):
    return (
        f"某组合从 100 出发，连续 6 个交易日的日收益率（小数）为 {p['returns']}。"
        f"逐日权益 eq_t = 100×∏_{{i=1..t}}(1+r_i)。"
        f"最大回撤 = max_t (1 − eq_t / 截至 t 的历史最高权益)，取正数。"
        f"最大回撤是多少？（保留 6 位小数）"
    )


def _en_mdd_returns(p):
    return (
        f"A portfolio starts at 100 and has daily returns (decimal) {p['returns']} over 6 trading days. "
        f"Equity each day: eq_t = 100×∏_{{i=1..t}}(1+r_i). Maximum drawdown = "
        f"max_t (1 − eq_t / running peak of equity up to t), reported as a positive number. "
        f"What is the maximum drawdown? (6 decimals)"
    )


def _ex_mdd_returns(p):
    eq = np.asarray(_equity_from_returns(p["returns"]), dtype=float)
    peak = np.maximum.accumulate(eq)
    dd = 1.0 - eq / peak
    return (
        f"逐日权益（6 位小数）= {[round(float(x), 6) for x in eq]}；"
        f"截至各日的峰值 = {[round(float(x), 6) for x in peak]}；"
        f"各日回撤 1−eq/峰值 = {[round(float(x), 6) for x in dd]}；"
        f"最大回撤 = {float(np.max(dd)):.6f}，保留 6 位小数得 {_round6(float(np.max(dd))):.6f}。"
    )


def _ex_en_mdd_returns(p):
    eq = np.asarray(_equity_from_returns(p["returns"]), dtype=float)
    peak = np.maximum.accumulate(eq)
    dd = 1.0 - eq / peak
    return (
        f"Daily equity = {[round(float(x), 6) for x in eq]}; "
        f"running peak = {[round(float(x), 6) for x in peak]}; "
        f"drawdowns 1−eq/peak = {[round(float(x), 6) for x in dd]}; "
        f"maximum drawdown = {float(np.max(dd)):.6f} -> {_round6(float(np.max(dd))):.6f} (6 decimals)."
    )


def _p_ann_daily(r):
    return {"returns": [max(-0.5, min(0.5, round(float(x), 3)))
                         for x in r.normal(0.002, 0.02, size=5)]}


def _ann_daily_product(p):
    prod = 1.0
    for x in p["returns"]:
        prod *= (1.0 + x)
    return prod


def _ann_daily_total(p):
    return _ann_daily_product(p) - 1.0


def _ann_daily_value(p):
    return (1.0 + _ann_daily_total(p)) ** (252.0 / 5.0) - 1.0


def _a_ann_daily(p):
    return _round4(_ann_daily_value(p))


def _zh_ann_daily(p):
    return (
        f"某策略连续 5 个交易日的日收益率（小数）为 {p['returns']}。"
        f"区间累计收益 total = ∏(1+r_i) − 1；按 252 个交易日/年折算，"
        f"年化收益率 = (1+total)^(252/5) − 1。年化收益率是多少？（小数，保留 4 位）"
    )


def _en_ann_daily(p):
    return (
        f"A strategy has daily returns (decimal) {p['returns']} over 5 trading days. "
        f"Total return = ∏(1+r_i) − 1; annualized (252 trading days per year) = (1+total)^(252/5) − 1. "
        f"What is the annualized return? (decimal, 4 decimals)"
    )


def _ex_ann_daily(p):
    prod = _ann_daily_product(p)
    total = prod - 1.0
    val = (1.0 + total) ** (252.0 / 5.0) - 1.0
    return (
        f"∏(1+r_i) = {prod:.8f}，total = {prod:.8f}−1 = {total:.8f}；"
        f"年化 = (1{total:+.8f})^(252/5)−1 = {val:.8f}，保留 4 位小数得 {_round4(val):.4f}。"
    )


def _ex_en_ann_daily(p):
    prod = _ann_daily_product(p)
    total = prod - 1.0
    val = (1.0 + total) ** (252.0 / 5.0) - 1.0
    return (
        f"∏(1+r_i) = {prod:.8f}, total = {prod:.8f}−1 = {total:.8f}; "
        f"annualized = (1{total:+.8f})^(252/5)−1 = {val:.8f}, which is {_round4(val):.4f} to 4 decimals."
    )


# ---------------- hard: news ----------------

def _p_news_decay_price(r):
    return {"price": _round2(r.uniform(10, 80)),
            "mag": round(float(r.uniform(0.02, 0.08)), 4),
            "decay": float(r.choice([0.4, 0.5, 0.6])),
            "days": int(r.choice([2, 3, 4, 5]))}


def _news_decay_sum(p):
    return sum(p["decay"] ** k for k in range(p["days"]))


def _news_decay_price_value(p):
    return p["price"] * math.exp(p["mag"] * _news_decay_sum(p))


def _a_news_decay_price(p):
    return _round2(_news_decay_price_value(p))


def _zh_news_decay_price(p):
    return (
        f"某股票前收盘价 {p['price']:.2f} 元。一则新闻带来第 0 日的对数收益冲击 "
        f"+{p['mag'] * 100:.2f}%，之后每日按 {p['decay']:.1f} 的系数衰减，"
        f"即第 k 日的对数收益冲击 = m×d^k（m={p['mag']:.4f}，d={p['decay']:.1f}，k=0,1,…）。"
        f"未来 {p['days']} 个交易日（k=0 到 {p['days'] - 1}）的累计对数冲击 = m×Σ_{{k=0}}^{{{p['days'] - 1}}} d^k；"
        f"价格按对数收益复利计算：价格 = 前收盘价 × exp(累计对数冲击)。"
        f"{p['days']} 日后的价格是多少元？（四舍五入到 0.01 元）"
    )


def _en_news_decay_price(p):
    return (
        f"A stock's previous close is {p['price']:.2f} CNY. A news item delivers a day-0 log-return shock of "
        f"+{p['mag'] * 100:.2f}% that decays by a factor of {p['decay']:.1f} per day, i.e. the log-return shock on "
        f"day k is m×d^k (m={p['mag']:.4f}, d={p['decay']:.1f}, k=0,1,...). The cumulative log-return shock over "
        f"the next {p['days']} trading days (k=0 to {p['days'] - 1}) is m×Σ_{{k=0}}^{{{p['days'] - 1}}} d^k. "
        f"Prices compound by log return: price = previous close × exp(cumulative log-return shock). "
        f"What is the price after {p['days']} days? (2 decimals)"
    )


def _ex_news_decay_price(p):
    s = _news_decay_sum(p)
    cum = p["mag"] * s
    exp_val = math.exp(cum)
    raw = p["price"] * exp_val
    return (
        f"Σ_{{k=0}}^{{{p['days'] - 1}}} {p['decay']:.1f}^k = {s:.6f}；"
        f"累计对数冲击 = {p['mag']:.4f}×{s:.6f} = {cum:.6f}；"
        f"exp(累计对数冲击) = {exp_val:.6f}；"
        f"价格 = {p['price']:.2f}×{exp_val:.6f} = {raw:.6f}，四舍五入到 2 位小数得 {_round2(raw):.2f} 元。"
    )


def _ex_en_news_decay_price(p):
    s = _news_decay_sum(p)
    cum = p["mag"] * s
    exp_val = math.exp(cum)
    raw = p["price"] * exp_val
    return (
        f"Σ_{{k=0}}^{{{p['days'] - 1}}} {p['decay']:.1f}^k = {s:.6f}; "
        f"cumulative log shock = {p['mag']:.4f}×{s:.6f} = {cum:.6f}; "
        f"exp(cumulative log shock) = {exp_val:.6f}; "
        f"price = {p['price']:.2f}×{exp_val:.6f} = {raw:.6f}, which rounds to {_round2(raw):.2f} CNY (2 decimals)."
    )


HARD_TEMPLATES: List[Template] = [
    Template(
        "fee_multi_trade_commission", "fees", "numeric", 0.01,
        _p_fee_multi_trade, _a_fee_multi_trade, _zh_fee_multi_trade, _en_fee_multi_trade,
        _ex_fee_multi_trade, _ex_en_fee_multi_trade,
        difficulty="hard",
    ),
    Template(
        "fee_breakeven_notional", "fees", "numeric", 0.01,
        _p_fee_breakeven, _a_fee_breakeven, _zh_fee_breakeven, _en_fee_breakeven,
        _ex_fee_breakeven, _ex_en_fee_breakeven,
        difficulty="hard",
    ),
    Template(
        "fee_sell_net_proceeds", "fees", "numeric", 0.01,
        _p_fee_sell_net, _a_fee_sell_net, _zh_fee_sell_net, _en_fee_sell_net,
        _ex_fee_sell_net, _ex_en_fee_sell_net,
        difficulty="hard",
    ),
    Template(
        "limit_chain_up", "limits", "numeric", 0.01,
        _p_limit_chain_up, _a_limit_chain_up, _zh_limit_chain_up, _en_limit_chain_up,
        _ex_limit_chain_up, _ex_en_limit_chain_up,
        difficulty="hard",
    ),
    Template(
        "limit_half_up_edge", "limits", "numeric", 0.01,
        _p_limit_half_up_edge, _a_limit_half_up_edge, _zh_limit_half_up_edge, _en_limit_half_up_edge,
        _ex_limit_half_up_edge, _ex_en_limit_half_up_edge,
        difficulty="hard",
    ),
    Template(
        "limit_news_cap", "limits", "numeric", 0.01,
        _p_limit_news_cap, _a_limit_news_cap, _zh_limit_news_cap, _en_limit_news_cap,
        _ex_limit_news_cap, _ex_en_limit_news_cap,
        difficulty="hard",
    ),
    Template(
        "position_rebalance_cap", "position", "numeric", 0.0,
        _p_position_rebalance, _a_position_rebalance, _zh_position_rebalance, _en_position_rebalance,
        _ex_position_rebalance, _ex_en_position_rebalance,
        difficulty="hard",
    ),
    Template(
        "position_two_stock_weights", "position", "numeric", 0.0005,
        _p_two_stock_weights, _a_two_stock_weights, _zh_two_stock_weights, _en_two_stock_weights,
        _ex_two_stock_weights, _ex_en_two_stock_weights,
        difficulty="hard",
    ),
    Template(
        "metric_sharpe_from_prices", "metrics", "numeric", 0.01,
        _p_sharpe_prices, _a_sharpe_prices, _zh_sharpe_prices, _en_sharpe_prices,
        _ex_sharpe_prices, _ex_en_sharpe_prices,
        difficulty="hard",
    ),
    Template(
        "metric_mdd_from_returns", "metrics", "numeric", 0.0005,
        _p_mdd_returns, _a_mdd_returns, _zh_mdd_returns, _en_mdd_returns,
        _ex_mdd_returns, _ex_en_mdd_returns,
        difficulty="hard",
    ),
    Template(
        "metric_annualized_from_daily", "metrics", "numeric", 0.0005,
        _p_ann_daily, _a_ann_daily, _zh_ann_daily, _en_ann_daily,
        _ex_ann_daily, _ex_en_ann_daily,
        difficulty="hard",
    ),
    Template(
        "news_decay_price_compound", "news", "numeric", 0.01,
        _p_news_decay_price, _a_news_decay_price, _zh_news_decay_price, _en_news_decay_price,
        _ex_news_decay_price, _ex_en_news_decay_price,
        difficulty="hard",
    ),
    Template(
        "fee_round_trip_net_pnl", "fees", "numeric", 0.01,
        _p_round_trip_net_pnl, _a_round_trip_net_pnl, _zh_fee_round_trip_net_pnl,
        _en_fee_round_trip_net_pnl, _ex_fee_round_trip_net_pnl, _ex_en_fee_round_trip_net_pnl,
        difficulty="hard",
    ),
]

# ============================================================
# 专家模板（expert：跨规则串联 + 约束求极值 / 逐日迭代）
# ============================================================
# difficulty="expert" 的模板在 generate_items 的采样池中占 3 份（权重 3）。
# 与 hard 的区别：需要先判定约束/极值或逐日迭代，再汇总费用或指标，
# 中间结果的舍入与约束边界都会影响最终答案。

_EXPERT_EQUITY_MULTIPLIERS = [1, 3, 5, 8, 10, 15]
_EXPERT_CAPS = [0.10, 0.20]
_EXPERT_REBALANCE_EQUITIES = [500000.0, 1000000.0, 1500000.0, 2000000.0]
_DIVIDEND_PER_10 = [1.5, 2.0, 2.5, 3.0, 5.0]
_RISK_FREE_RATES = [0.015, 0.02, 0.025, 0.03]
_NET_CASH_AMOUNTS = [2000.0, 6000.0, 15000.0, 50000.0, 120000.0]
_LIMIT_MIXED_DIRECTIONS = ("up", "up", "down", "up")


def _round1(x: float) -> float:
    return round_half_up(float(x), 1)


# ---------------- expert: fees & position sizing ----------------

def _buy_fee_total(notional: float) -> float:
    """买入全部费用（佣金 max(5, 0.03%) + 过户费 0.001% + 滑点 0.05%）。"""
    return (max(MIN_COMMISSION, notional * COMMISSION_RATE)
            + notional * TRANSFER_FEE + notional * SLIPPAGE)


def _fee_aware_max_shares(cash: float, equity: float, price: float, cap: float) -> int:
    """同时满足 成交金额+全部费用≤cash 且 成交金额≤cap×equity 的最大 100 股整数倍。

    用 Decimal 精确判断约束边界，再对整手数做确定性二分查找。
    """
    d_cash = Decimal(str(cash))
    d_equity = Decimal(str(equity))
    d_price = Decimal(str(price))
    d_cap = Decimal(str(cap))
    d_lot = Decimal(LOT)
    d_cr = Decimal(str(COMMISSION_RATE))
    d_min = Decimal(str(MIN_COMMISSION))
    d_tf = Decimal(str(TRANSFER_FEE))
    d_sl = Decimal(str(SLIPPAGE))

    def feasible(lots: int) -> bool:
        notional = Decimal(lots) * d_lot * d_price
        fee = max(d_min, notional * d_cr) + notional * d_tf + notional * d_sl
        return notional + fee <= d_cash and notional <= d_cap * d_equity

    upper = int((min(d_cash, d_cap * d_equity) / (d_price * d_lot))
                .to_integral_value(rounding=ROUND_FLOOR)) + 1
    lo, hi = 0, upper
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if feasible(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo * LOT


def _p_fee_aware_max_shares(r):
    cash = float(r.choice([300000.0, 500000.0, 800000.0]))
    equity = cash * float(r.choice(_EXPERT_EQUITY_MULTIPLIERS))
    price = _round2(r.uniform(8, 60))
    cap = float(r.choice(_EXPERT_CAPS))
    return {"cash": cash, "equity": equity, "price": price, "cap": cap}


def _fee_aware_parts(p):
    shares = _fee_aware_max_shares(p["cash"], p["equity"], p["price"], p["cap"])
    notional = shares * p["price"]
    comm = max(MIN_COMMISSION, notional * COMMISSION_RATE)
    transfer = notional * TRANSFER_FEE
    slip = notional * SLIPPAGE
    fees = comm + transfer + slip
    return shares, notional, comm, transfer, slip, fees


def _a_fee_aware_max_shares(p):
    return _fee_aware_max_shares(p["cash"], p["equity"], p["price"], p["cap"])


def _zh_fee_aware_max_shares(p):
    return (
        f"某账户初始总权益 E = {_fmt_money(p['equity'])} 元，其中可用资金 C = {_fmt_money(p['cash'])} 元。"
        f"现以 {p['price']:.2f} 元/股买入某股票，单票权重上限 cap = {p['cap'] * 100:.0f}%"
        f"（即要求 成交金额/初始权益 ≤ cap）。买入费用均按成交金额计（不含印花税）："
        f"佣金 = max(5, 成交金额×0.0003)，过户费 = 成交金额×0.00001，滑点 = 成交金额×0.0005，"
        f"全部费用 = 佣金 + 过户费 + 滑点。最多可买多少股（必须为 100 股的整数倍），"
        f"使得同时满足：① 成交金额 + 全部费用 ≤ C；② 成交金额/初始权益 ≤ cap？"
    )


def _en_fee_aware_max_shares(p):
    return (
        f"An account has initial total equity E = {_fmt_money(p['equity'])} CNY, of which C = "
        f"{_fmt_money(p['cash'])} CNY is available cash. It buys a stock at {p['price']:.2f} CNY/share, "
        f"with a single-name weight cap cap = {p['cap'] * 100:.0f}% (so notional/initial equity ≤ cap). "
        f"Buying costs, all based on notional (no stamp tax): commission = max(5, notional×0.0003), "
        f"transfer fee = notional×0.00001, slippage = notional×0.0005; total fees = commission + "
        f"transfer fee + slippage. What is the maximum number of shares (a multiple of 100) such that "
        f"both (1) notional + total fees ≤ C and (2) notional/initial equity ≤ cap hold?"
    )


def _ex_fee_aware_max_shares(p):
    shares, notional, comm, transfer, slip, fees = _fee_aware_parts(p)
    nxt = shares + LOT
    nxt_notional = nxt * p["price"]
    nxt_fees = _buy_fee_total(nxt_notional)
    nxt_cash_ok = nxt_notional + nxt_fees <= p["cash"] + 1e-9
    nxt_cap_ok = nxt_notional <= p["cap"] * p["equity"] + 1e-9
    return (
        f"对 100 股整数倍做确定性二分查找（同时检查资金约束与权重约束）。"
        f"最大可行股数 = {shares} 股：成交金额 = {shares}×{p['price']:.2f} = {notional:.2f}；"
        f"佣金 = max(5, {notional:.2f}×0.0003) = {comm:.4f}，过户费 = {transfer:.4f}，"
        f"滑点 = {slip:.4f}，全部费用 = {fees:.4f}；"
        f"成交金额+全部费用 = {notional + fees:.4f} ≤ C = {p['cash']:.2f}，"
        f"成交金额/初始权益 = {notional / p['equity']:.6f} ≤ cap = {p['cap']:.2f}。"
        f"若再多买 100 股（{nxt} 股）：成交金额 = {nxt_notional:.2f}，全部费用 = {nxt_fees:.4f}，"
        f"成交金额+全部费用 = {nxt_notional + nxt_fees:.4f}，"
        f"资金约束{'满足' if nxt_cash_ok else '不满足'}、"
        f"权重约束{'满足' if nxt_cap_ok else '不满足'}，故不可行。"
        f"因此最多买入 {shares} 股。"
    )


def _ex_en_fee_aware_max_shares(p):
    shares, notional, comm, transfer, slip, fees = _fee_aware_parts(p)
    nxt = shares + LOT
    nxt_notional = nxt * p["price"]
    nxt_fees = _buy_fee_total(nxt_notional)
    nxt_cash_ok = nxt_notional + nxt_fees <= p["cash"] + 1e-9
    nxt_cap_ok = nxt_notional <= p["cap"] * p["equity"] + 1e-9
    return (
        f"Deterministic binary search over 100-share lots subject to both constraints. "
        f"Max feasible size = {shares} shares: notional = {shares}×{p['price']:.2f} = {notional:.2f}; "
        f"commission = max(5, {notional:.2f}×0.0003) = {comm:.4f}, transfer = {transfer:.4f}, "
        f"slippage = {slip:.4f}, total fees = {fees:.4f}; "
        f"notional+fees = {notional + fees:.4f} <= C = {p['cash']:.2f}; "
        f"notional/equity = {notional / p['equity']:.6f} <= cap = {p['cap']:.2f}. "
        f"One more lot ({nxt} shares): notional = {nxt_notional:.2f}, fees = {nxt_fees:.4f}, "
        f"notional+fees = {nxt_notional + nxt_fees:.4f}; "
        f"cash constraint {'holds' if nxt_cash_ok else 'fails'}, "
        f"weight constraint {'holds' if nxt_cap_ok else 'fails'}, so it is infeasible. "
        f"Maximum shares = {shares}."
    )


def _min_sell_shares(shares: int, price: float, equity: float, cap: float = 0.20) -> int:
    """最少卖出多少股（100 股整数倍）使剩余权重 (shares−sell)×price/equity ≤ cap。

    用整数分（cents）精确比较，避免浮点误差；按税前权益近似（卖出后权益不变）。
    """
    price_cents = int(round(price * 100))
    equity_cents = int(round(equity * 100))
    cap_pct = int(round(cap * 100))  # 20 表示 20%
    # (shares − sell) × price_cents × 100 ≤ cap_pct × equity_cents
    max_remaining = (cap_pct * equity_cents) // (100 * price_cents)
    need = shares - max_remaining
    if need <= 0:
        return 0
    lots = (need + LOT - 1) // LOT
    return lots * LOT


def _p_fee_sell_rebalance(r):
    equity = float(r.choice(_EXPERT_REBALANCE_EQUITIES))
    price = _round2(r.uniform(5, 80))
    for _ in range(20):
        weight = round(float(r.uniform(0.26, 0.34)), 4)
        shares = _round_int_half_up(weight * equity / price / LOT) * LOT
        actual = shares * price / equity
        if 0.25 <= actual <= 0.35 and _min_sell_shares(shares, price, equity) > 0:
            return {"equity": equity, "price": price, "shares": shares}
    weight = 0.30
    shares = _round_int_half_up(weight * equity / price / LOT) * LOT
    return {"equity": equity, "price": price, "shares": shares}


def _sell_rebalance_parts(p):
    sell_shares = _min_sell_shares(p["shares"], p["price"], p["equity"])
    gross = sell_shares * p["price"]
    comm = max(MIN_COMMISSION, gross * COMMISSION_RATE)
    stamp = gross * STAMP_TAX
    transfer = gross * TRANSFER_FEE
    slip = gross * SLIPPAGE
    fees = comm + stamp + transfer + slip
    return sell_shares, gross, comm, stamp, transfer, slip, fees


def _a_fee_sell_rebalance(p):
    sell_shares, gross, comm, stamp, transfer, slip, fees = _sell_rebalance_parts(p)
    return _round2(gross - fees)


def _zh_fee_sell_rebalance(p):
    weight = p["shares"] * p["price"] / p["equity"]
    return (
        f"某账户总权益 E = {_fmt_money(p['equity'])} 元，持有某股票 {p['shares']} 股，"
        f"现价 {p['price']:.2f} 元/股（当前权重 = {p['shares']}×{p['price']:.2f}/E = {weight * 100:.2f}%）。"
        f"现卖出该股票（无其他交易；按税前权益近似，卖出后总权益仍视为 E 元），"
        f"要求卖出后该股权重不超过 20%，且卖出股数必须为 100 股的整数倍、取满足条件的最小股数。"
        f"卖出成交金额 = 卖出股数×现价；卖出手续费 = max(5, 卖出金额×0.0003) + 卖出金额×0.0005 "
        f"+ 卖出金额×0.00001 + 卖出金额×0.0005（依次为佣金/印花税/过户费/滑点）；"
        f"净回款 = 卖出金额 − 卖出手续费。卖出后的净回款是多少元？（四舍五入到 2 位小数）"
    )


def _en_fee_sell_rebalance(p):
    weight = p["shares"] * p["price"] / p["equity"]
    return (
        f"An account has total equity E = {_fmt_money(p['equity'])} CNY and holds {p['shares']} shares of a "
        f"stock at {p['price']:.2f} CNY/share (current weight = {p['shares']}×{p['price']:.2f}/E = "
        f"{weight * 100:.2f}%). The account sells some shares (no other trades; using the pre-tax equity "
        f"approximation, equity stays E after selling) so that the remaining weight is at most 20%. "
        f"The number of shares sold must be a multiple of 100 and as small as possible. Sell notional = "
        f"shares sold×price; sell fees = max(5, sell notional×0.0003) + sell notional×0.0005 + "
        f"sell notional×0.00001 + sell notional×0.0005 (commission/stamp tax/transfer fee/slippage); "
        f"net proceeds = sell notional − sell fees. What are the net proceeds in CNY after selling? "
        f"(2 decimals)"
    )


def _ex_fee_sell_rebalance(p):
    weight = p["shares"] * p["price"] / p["equity"]
    sell_shares, gross, comm, stamp, transfer, slip, fees = _sell_rebalance_parts(p)
    remaining = p["shares"] - sell_shares
    return (
        f"当前权重 = {p['shares']}×{p['price']:.2f}/{p['equity']:.2f} = {weight * 100:.2f}%；"
        f"要求剩余权重 ≤ 20%：剩余市值 ≤ 0.20×E，即剩余股数 ≤ floor(0.20×{p['equity']:.2f}/"
        f"{p['price']:.2f})；最少卖出 {sell_shares} 股（{sell_shares // LOT} 手），"
        f"剩余 {remaining} 股，剩余权重 = {remaining * p['price'] / p['equity'] * 100:.4f}% ≤ 20%。"
        f"卖出成交金额 = {sell_shares}×{p['price']:.2f} = {gross:.2f}；"
        f"佣金 = max(5, {gross:.2f}×0.0003) = {comm:.4f}，印花税 = {stamp:.4f}，"
        f"过户费 = {transfer:.4f}，滑点 = {slip:.4f}，手续费合计 = {fees:.4f}；"
        f"净回款 = {gross:.2f}−{fees:.4f} = {gross - fees:.4f}，四舍五入到 2 位小数得 "
        f"{_round2(gross - fees):.2f} 元。"
    )


def _ex_en_fee_sell_rebalance(p):
    weight = p["shares"] * p["price"] / p["equity"]
    sell_shares, gross, comm, stamp, transfer, slip, fees = _sell_rebalance_parts(p)
    remaining = p["shares"] - sell_shares
    return (
        f"Current weight = {p['shares']}×{p['price']:.2f}/{p['equity']:.2f} = {weight * 100:.2f}%; "
        f"remaining weight <= 20% means remaining value <= 0.20×E, i.e. remaining shares <= "
        f"floor(0.20×{p['equity']:.2f}/{p['price']:.2f}); the minimum sale is {sell_shares} shares "
        f"({sell_shares // LOT} lots), leaving {remaining} shares with weight "
        f"{remaining * p['price'] / p['equity'] * 100:.4f}% <= 20%. "
        f"Sell notional = {sell_shares}×{p['price']:.2f} = {gross:.2f}; commission = {comm:.4f}, "
        f"stamp tax = {stamp:.4f}, transfer = {transfer:.4f}, slippage = {slip:.4f}, total fees = "
        f"{fees:.4f}; net proceeds = {gross:.2f}−{fees:.4f} = {gross - fees:.4f}, which rounds to "
        f"{_round2(gross - fees):.2f} CNY (2 decimals)."
    )


# ---------------- expert: dividends ----------------

def _dividend_tax_rate(days: int) -> float:
    """差别化红利税：持股 ≤30 天 20%，31–365 天 10%，>365 天 0%。"""
    if days <= 30:
        return 0.20
    if days <= 365:
        return 0.10
    return 0.0


def _p_dividend_tax(r):
    shares = int(r.integers(10, 201)) * LOT          # 1000–20000 股
    per_10 = float(r.choice(_DIVIDEND_PER_10))
    bracket = int(r.integers(0, 3))                 # 三档均匀覆盖
    if bracket == 0:
        days = int(r.integers(10, 31))               # 20% 档：10–30 天
    elif bracket == 1:
        days = int(r.integers(31, 366))              # 10% 档：31–365 天
    else:
        days = int(r.integers(366, 901))             # 0% 档：366–900 天
    return {"shares": shares, "dividend_per_10": per_10, "days": days}


def _dividend_net_value(p):
    pre_tax = p["shares"] / 10.0 * p["dividend_per_10"]
    return pre_tax * (1.0 - _dividend_tax_rate(p["days"]))


def _a_dividend_tax(p):
    return _round2(_dividend_net_value(p))


def _zh_dividend_tax(p):
    return (
        f"某投资者持有某股票 {p['shares']} 股，持股天数 {p['days']} 天。公司分红方案为每 10 股"
        f"派发现金红利 {p['dividend_per_10']:.2f} 元（税前）。差别化红利税税率：持股期限 ≤ 30 天，"
        f"税率 20%；持股期限 31–365 天（含 31 天和 365 天），税率 10%；持股期限 > 365 天，税率 0%。"
        f"税前红利 = (持股数/10)×每 10 股红利，税后净红利 = 税前红利×(1−税率)。"
        f"税后净红利是多少元？（四舍五入到 2 位小数）"
    )


def _en_dividend_tax(p):
    return (
        f"An investor holds {p['shares']} shares of a stock and has held them for {p['days']} days. "
        f"The dividend is {p['dividend_per_10']:.2f} CNY per 10 shares (pre-tax). Differentiated "
        f"dividend tax rates: holding period <= 30 days: 20%; 31–365 days (inclusive): 10%; "
        f"> 365 days: 0%. Pre-tax dividend = (shares/10)×dividend per 10 shares; net dividend = "
        f"pre-tax dividend×(1−tax rate). What is the after-tax net dividend in CNY? (2 decimals)"
    )


def _ex_dividend_tax(p):
    pre_tax = p["shares"] / 10.0 * p["dividend_per_10"]
    rate = _dividend_tax_rate(p["days"])
    tax = pre_tax * rate
    net = pre_tax - tax
    return (
        f"税前红利 = ({p['shares']}/10)×{p['dividend_per_10']:.2f} = {pre_tax:.4f}；"
        f"持股 {p['days']} 天，适用税率 {rate * 100:.0f}%；红利税 = {pre_tax:.4f}×{rate:.2f} = {tax:.4f}；"
        f"税后净红利 = {pre_tax:.4f}−{tax:.4f} = {net:.4f}，四舍五入到 2 位小数得 {_round2(net):.2f} 元。"
    )


def _ex_en_dividend_tax(p):
    pre_tax = p["shares"] / 10.0 * p["dividend_per_10"]
    rate = _dividend_tax_rate(p["days"])
    tax = pre_tax * rate
    net = pre_tax - tax
    return (
        f"Pre-tax dividend = ({p['shares']}/10)×{p['dividend_per_10']:.2f} = {pre_tax:.4f}; "
        f"holding period {p['days']} days -> tax rate {rate * 100:.0f}%; tax = {pre_tax:.4f}×{rate:.2f} = "
        f"{tax:.4f}; net dividend = {pre_tax:.4f}−{tax:.4f} = {net:.4f}, which rounds to "
        f"{_round2(net):.2f} CNY (2 decimals)."
    )


# ---------------- expert: limits & news ----------------

def _p_limit_mixed_chain(r):
    return {"prev": _round2(r.uniform(8, 60)), "sector": str(r.choice(_LIMIT_BOARDS))}


def _limit_mixed_path(p):
    path = [p["prev"]]
    cur = p["prev"]
    for direction in _LIMIT_MIXED_DIRECTIONS:
        cur = _lim_ans(direction, p["sector"], cur)
        path.append(cur)
    return path


def _a_limit_mixed_chain(p):
    return _limit_mixed_path(p)[-1]


def _zh_limit_mixed_chain(p):
    lim = _board_limit(p["sector"])
    return (
        f"某{_BOARD_LABEL_ZH[p['sector']]}股票前收盘价 {p['prev']:.2f} 元。随后 4 个交易日的"
        f"涨跌停方向依次为：涨停、涨停、跌停、涨停。每日价格按 round_half_up(上一交易日收盘价×"
        f"(1±{lim:.2f}), 2) 计算（涨停取 +，跌停取 −；每日分别四舍五入到 0.01 元，0.005 进位）。"
        f"第 4 个交易日收盘价是多少元？（保留 2 位小数）"
    )


def _en_limit_mixed_chain(p):
    lim = _board_limit(p["sector"])
    return (
        f"A stock on the {_BOARD_LABEL_EN[p['sector']]} closed at {p['prev']:.2f} CNY. Over the next "
        f"4 trading days the limit directions are: limit-up, limit-up, limit-down, limit-up. Each day's "
        f"price = round_half_up(previous close×(1±{lim:.2f}), 2) (plus for limit-up, minus for limit-down; "
        f"rounded to 0.01 CNY each day, half-up at 0.005). What is the close on the 4th trading day? "
        f"(2 decimals)"
    )


def _ex_limit_mixed_chain(p):
    lim = _board_limit(p["sector"])
    path = _limit_mixed_path(p)
    parts = []
    for i, direction in enumerate(_LIMIT_MIXED_DIRECTIONS, start=1):
        mult = 1.0 + lim if direction == "up" else 1.0 - lim
        parts.append(f"第{i}日({'涨停' if direction == 'up' else '跌停'})：{path[i - 1]:.2f}×{mult:.2f} "
                     f"= {path[i - 1] * mult:.6f} → {path[i]:.2f}")
    return ("；".join(parts) + f"。每日分别四舍五入到 0.01 元（0.005 进位），第 4 日收盘价 {path[-1]:.2f} 元。")


def _ex_en_limit_mixed_chain(p):
    lim = _board_limit(p["sector"])
    path = _limit_mixed_path(p)
    parts = []
    for i, direction in enumerate(_LIMIT_MIXED_DIRECTIONS, start=1):
        mult = 1.0 + lim if direction == "up" else 1.0 - lim
        parts.append(f"day {i} ({'limit-up' if direction == 'up' else 'limit-down'}): "
                     f"{path[i - 1]:.2f}×{mult:.2f} = {path[i - 1] * mult:.6f} -> {path[i]:.2f}")
    return ("; ".join(parts) + f". Each day is rounded half-up to 0.01 CNY separately; day-4 close "
            f"{path[-1]:.2f} CNY.")


def _p_news_decay_limit(r):
    return {"prev": _round2(r.uniform(10, 80)),
            "sector": str(r.choice(_LIMIT_BOARDS)),
            "mag": round(float(r.uniform(0.03, 0.10)), 4),
            "decay": float(r.choice([0.5, 0.6]))}


def _news_decay_limit_path(p):
    rows = []
    cur = p["prev"]
    for t in range(4):
        shock = p["mag"] * (p["decay"] ** t)
        theoretical = _round2(cur * math.exp(shock))
        limit_up = _lim_ans("up", p["sector"], cur)
        close = min(theoretical, limit_up)
        rows.append({"day": t + 1, "prev": cur, "shock": shock,
                      "theoretical": theoretical, "limit_up": limit_up, "close": close})
        cur = close
    return rows


def _a_news_decay_limit(p):
    return _news_decay_limit_path(p)[-1]["close"]


def _zh_news_decay_limit(p):
    lim = _board_limit(p["sector"])
    return (
        f"某{_BOARD_LABEL_ZH[p['sector']]}股票前收盘价 {p['prev']:.2f} 元。一则新闻带来第 0 日的"
        f"对数收益冲击 m = {p['mag']:.4f}（即 {p['mag'] * 100:.2f}%），之后每日按 d = {p['decay']:.1f} "
        f"衰减：第 k 日（k=0,1,2,3）的对数冲击 = m×d^k。逐日计算 4 个交易日："
        f"理论价 = round_half_up(上一日收盘价×exp(m×d^k), 2)；"
        f"涨停价 = round_half_up(上一日收盘价×(1+{lim:.2f}), 2)；"
        f"当日收盘价 = min(理论价, 涨停价)。第 4 日收盘价是多少元？（保留 2 位小数）"
    )


def _en_news_decay_limit(p):
    lim = _board_limit(p["sector"])
    return (
        f"A stock on the {_BOARD_LABEL_EN[p['sector']]} closed at {p['prev']:.2f} CNY. A news item "
        f"delivers a day-0 log-return shock m = {p['mag']:.4f} ({p['mag'] * 100:.2f}%), decaying by "
        f"d = {p['decay']:.1f} per day: the log-return shock on day k (k=0,1,2,3) is m×d^k. For each of "
        f"the 4 trading days: theoretical price = round_half_up(previous close×exp(m×d^k), 2); "
        f"limit-up price = round_half_up(previous close×(1+{lim:.2f}), 2); close = "
        f"min(theoretical price, limit-up price). What is the close on day 4? (2 decimals)"
    )


def _ex_news_decay_limit(p):
    rows = _news_decay_limit_path(p)
    parts = [f"第{r['day']}日：冲击={r['shock']:.6f}，理论价=round_half_up({r['prev']:.2f}×"
             f"exp({r['shock']:.6f}),2)={r['theoretical']:.2f}，涨停价={r['limit_up']:.2f}，"
             f"收盘价=min({r['theoretical']:.2f},{r['limit_up']:.2f})={r['close']:.2f}"
             for r in rows]
    return ("；".join(parts) + f"。逐日以前一日收盘价为基准迭代，第 4 日收盘价 {rows[-1]['close']:.2f} 元。")


def _ex_en_news_decay_limit(p):
    rows = _news_decay_limit_path(p)
    parts = [f"day {r['day']}: shock={r['shock']:.6f}, theoretical=round_half_up({r['prev']:.2f}×"
             f"exp({r['shock']:.6f}),2)={r['theoretical']:.2f}, limit-up={r['limit_up']:.2f}, "
             f"close=min({r['theoretical']:.2f},{r['limit_up']:.2f})={r['close']:.2f}"
             for r in rows]
    return ("; ".join(parts) + f". Each day uses the prior day's close; day-4 close is "
            f"{rows[-1]['close']:.2f} CNY.")


# ---------------- expert: metrics & risk ----------------

def _p_calmar_prices(r):
    while True:
        steps = [round(float(r.uniform(-0.03, 0.03)), 4) for _ in range(5)]
        prices = [_round2(r.uniform(8, 60))]
        for step in steps:
            prices.append(max(0.01, _round2(prices[-1] * (1.0 + step))))
        rets = _returns_from_prices(prices)
        if rets[0] <= 0 or min(rets) >= 0:
            continue
        # 剔除回撤过小/年化过极端的样本：最大回撤 ≥ 1%，|total| ≤ 6%，
        # 这样 Calmar 保持有限且量级合理（首日正收益也保证峰值口径无歧义）。
        if min(rets) > -0.01:
            continue
        arr = 100.0 * np.cumprod(1.0 + np.asarray(rets, dtype=float))
        total = arr[-1] / 100.0 - 1.0
        if abs(total) > 0.06:
            continue
        return {"prices": prices}


def _calmar_from_prices(p):
    rets = _returns_from_prices(p["prices"])
    eq = (100.0 * np.cumprod(1.0 + np.asarray(rets, dtype=float))).tolist()
    total = eq[-1] / 100.0 - 1.0
    annualized = (1.0 + total) ** (252.0 / 5.0) - 1.0
    arr = np.asarray(eq, dtype=float)
    peak = np.maximum.accumulate(arr)
    mdd = float(np.max(1.0 - arr / peak))
    return annualized / mdd


def _a_calmar_prices(p):
    return _round4(_calmar_from_prices(p))


def _zh_calmar_prices(p):
    return (
        f"某股票连续 6 个交易日收盘价（元）为 {p['prices']}。先算 5 个日收益率 "
        f"r_t = P_t/P_{{t-1}} − 1（t=2..6），逐日权益 eq_t = 100×∏_{{i=1..t}}(1+r_i)。"
        f"区间总收益 total = eq_5/100 − 1；年化收益 = (1+total)^(252/5) − 1；"
        f"最大回撤 = max_t(1 − eq_t / 截至 t 的历史最高权益)（正数）；"
        f"Calmar 比率 = 年化收益 / 最大回撤。Calmar 比率是多少？（小数，保留 4 位）"
    )


def _en_calmar_prices(p):
    return (
        f"A stock's closing prices (CNY) over 6 consecutive trading days are {p['prices']}. "
        f"First compute the 5 daily returns r_t = P_t/P_{{t-1}} − 1 (t=2..6), then daily equity "
        f"eq_t = 100×∏_{{i=1..t}}(1+r_i). Total return = eq_5/100 − 1; annualized return = "
        f"(1+total)^(252/5) − 1; max drawdown = max_t(1 − eq_t / running peak of equity up to t) "
        f"(positive); Calmar ratio = annualized return / max drawdown. What is the Calmar ratio? "
        f"(decimal, 4 decimals)"
    )


def _ex_calmar_prices(p):
    rets = _returns_from_prices(p["prices"])
    eq = (100.0 * np.cumprod(1.0 + np.asarray(rets, dtype=float))).tolist()
    total = eq[-1] / 100.0 - 1.0
    annualized = (1.0 + total) ** (252.0 / 5.0) - 1.0
    arr = np.asarray(eq, dtype=float)
    peak = np.maximum.accumulate(arr)
    mdd = float(np.max(1.0 - arr / peak))
    calmar = annualized / mdd
    return (
        f"日收益率 = {[round(x, 8) for x in rets]}；"
        f"逐日权益（6 位小数）= {[round(float(x), 6) for x in eq]}；"
        f"total = {eq[-1] / 100.0:.8f}−1 = {total:.8f}；"
        f"年化收益 = (1{total:+.8f})^(252/5)−1 = {annualized:.8f}；"
        f"最大回撤 = {mdd:.8f}；Calmar = {annualized:.8f}/{mdd:.8f} = {calmar:.8f}，"
        f"保留 4 位小数得 {_round4(calmar):.4f}。"
    )


def _ex_en_calmar_prices(p):
    rets = _returns_from_prices(p["prices"])
    eq = (100.0 * np.cumprod(1.0 + np.asarray(rets, dtype=float))).tolist()
    total = eq[-1] / 100.0 - 1.0
    annualized = (1.0 + total) ** (252.0 / 5.0) - 1.0
    arr = np.asarray(eq, dtype=float)
    peak = np.maximum.accumulate(arr)
    mdd = float(np.max(1.0 - arr / peak))
    calmar = annualized / mdd
    return (
        f"Daily returns = {[round(x, 8) for x in rets]}; "
        f"daily equity = {[round(float(x), 6) for x in eq]}; "
        f"total = {eq[-1] / 100.0:.8f}−1 = {total:.8f}; "
        f"annualized = (1{total:+.8f})^(252/5)−1 = {annualized:.8f}; "
        f"max drawdown = {mdd:.8f}; Calmar = {annualized:.8f}/{mdd:.8f} = {calmar:.8f}, which is "
        f"{_round4(calmar):.4f} to 4 decimals."
    )


def _p_sharpe_rf(r):
    rets = [max(-0.5, min(0.5, round(float(x), 3))) for x in r.normal(0.002, 0.02, size=6)]
    while float(np.std(rets, ddof=1)) == 0.0:
        rets[-1] = round(rets[-1] + 0.005, 3)
    return {"returns": rets, "rf": float(r.choice(_RISK_FREE_RATES))}


def _sharpe_with_rf_value(p):
    mean = float(np.mean(p["returns"]))
    std = float(np.std(p["returns"], ddof=1))
    return (mean * 252.0 - p["rf"]) / (std * math.sqrt(252.0))


def _a_sharpe_rf(p):
    return _round4(_sharpe_with_rf_value(p))


def _zh_sharpe_rf(p):
    return (
        f"给定 6 个交易日收益率（小数）为 {p['returns']}，年化无风险利率 rf = {p['rf'] * 100:.1f}%。"
        f"年化超额夏普比率 = (mean(r)×252 − rf) / (std(r, ddof=1)×√252)。"
        f"结果是多少？（小数，保留 4 位）"
    )


def _en_sharpe_rf(p):
    return (
        f"Six daily returns (decimal) are {p['returns']}, and the annualized risk-free rate is "
        f"rf = {p['rf'] * 100:.1f}%. Annualized excess Sharpe ratio = "
        f"(mean(r)×252 − rf) / (std(r, ddof=1)×√252). What is it? (decimal, 4 decimals)"
    )


def _ex_sharpe_rf(p):
    rets = p["returns"]
    mean = float(np.mean(rets))
    std = float(np.std(rets, ddof=1))
    ann_excess = mean * 252.0 - p["rf"]
    ann_vol = std * math.sqrt(252.0)
    val = ann_excess / ann_vol
    return (
        f"mean(r) = {mean:.8f}，std(r, ddof=1) = {std:.8f}；"
        f"年化超额收益 = {mean:.8f}×252 − {p['rf']:.3f} = {ann_excess:.8f}；"
        f"年化波动 = {std:.8f}×√252 = {ann_vol:.8f}；"
        f"年化超额夏普 = {ann_excess:.8f}/{ann_vol:.8f} = {val:.8f}，"
        f"保留 4 位小数得 {_round4(val):.4f}。"
    )


def _ex_en_sharpe_rf(p):
    rets = p["returns"]
    mean = float(np.mean(rets))
    std = float(np.std(rets, ddof=1))
    ann_excess = mean * 252.0 - p["rf"]
    ann_vol = std * math.sqrt(252.0)
    val = ann_excess / ann_vol
    return (
        f"mean(r) = {mean:.8f}, std(r, ddof=1) = {std:.8f}; "
        f"annualized excess return = {mean:.8f}×252 − {p['rf']:.3f} = {ann_excess:.8f}; "
        f"annualized volatility = {std:.8f}×√252 = {ann_vol:.8f}; "
        f"annualized excess Sharpe = {ann_excess:.8f}/{ann_vol:.8f} = {val:.8f}, "
        f"which is {_round4(val):.4f} to 4 decimals."
    )


def _p_loss_weight(r):
    w1 = round(float(r.uniform(0.30, 0.60)), 4)
    w2 = round(float(r.uniform(0.10, min(0.30, 0.85 - w1))), 4)
    w2 = min(w2, round(0.85 - w1, 4))
    r1 = -round(float(r.uniform(0.15, 0.40)), 4)
    r2 = round(float(r.uniform(0.05, 0.30)), 4)
    return {"w1": w1, "w2": w2, "r1": r1, "r2": r2}


def _loss_weight_end_w1(p):
    return p["w1"] * (1.0 + p["r1"]) / (1.0 + p["w1"] * p["r1"] + p["w2"] * p["r2"])


def _a_loss_weight(p):
    return _round4(_loss_weight_end_w1(p))


def _zh_loss_weight(p):
    return (
        f"某组合总权益归一为 1。期初：股票 A 权重 {p['w1'] * 100:.2f}%，股票 B 权重 "
        f"{p['w2'] * 100:.2f}%，其余为现金（收益率为 0）。期间 A 下跌，收益率 r1 = "
        f"{p['r1'] * 100:+.2f}%（r1 为负），B 上涨，收益率 r2 = {p['r2'] * 100:+.2f}%，期间不调仓。"
        f"期末 A 的权重 = w1(1+r1)/(1+w1×r1+w2×r2)。结果是多少？（小数，保留 4 位）"
    )


def _en_loss_weight(p):
    return (
        f"A portfolio has total equity normalized to 1. Initially stock A has weight "
        f"{p['w1'] * 100:.2f}%, stock B has weight {p['w2'] * 100:.2f}%, and the rest is cash "
        f"(0% return). Over the period A falls by r1 = {p['r1'] * 100:+.2f}% (r1 is negative) and B "
        f"rises by r2 = {p['r2'] * 100:+.2f}%; no rebalancing. A's end weight = "
        f"w1(1+r1)/(1+w1×r1+w2×r2). What is it? (decimal, 4 decimals)"
    )


def _ex_loss_weight(p):
    end_a = p["w1"] * (1.0 + p["r1"])
    end_b = p["w2"] * (1.0 + p["r2"])
    total = 1.0 + p["w1"] * p["r1"] + p["w2"] * p["r2"]
    val = _loss_weight_end_w1(p)
    return (
        f"A 期末价值 = {p['w1']:.4f}×(1{p['r1']:+.4f}) = {end_a:.6f}；"
        f"B 期末价值 = {p['w2']:.4f}×(1{p['r2']:+.4f}) = {end_b:.6f}；"
        f"组合期末总价值 = 现金(1−w1−w2) + A期末 + B期末 = 1+w1×r1+w2×r2 = {total:.6f}；"
        f"A 期末权重 = {end_a:.6f}/{total:.6f} = {val:.8f}，保留 4 位小数得 {_round4(val):.4f}。"
    )


def _ex_en_loss_weight(p):
    end_a = p["w1"] * (1.0 + p["r1"])
    end_b = p["w2"] * (1.0 + p["r2"])
    total = 1.0 + p["w1"] * p["r1"] + p["w2"] * p["r2"]
    val = _loss_weight_end_w1(p)
    return (
        f"A end value = {p['w1']:.4f}×(1{p['r1']:+.4f}) = {end_a:.6f}; "
        f"B end value = {p['w2']:.4f}×(1{p['r2']:+.4f}) = {end_b:.6f}; "
        f"total end value = cash(1−w1−w2) + A + B = 1+w1×r1+w2×r2 = {total:.6f}; "
        f"A end weight = {end_a:.6f}/{total:.6f} = {val:.8f}, which is {_round4(val):.4f} to 4 decimals."
    )


def _max_drawdown_pair(prices):
    """返回最大回撤对应的 (峰值价, 谷底价, 回撤幅度)；峰值取截至谷底日的历史最高价。"""
    peak = prices[0]
    best_dd = 0.0
    best_peak = prices[0]
    best_trough = prices[0]
    for price in prices[1:]:
        if price > peak:
            peak = price
        dd = 1.0 - price / peak
        if dd > best_dd:
            best_dd, best_peak, best_trough = dd, peak, price
    return best_peak, best_trough, best_dd


def _p_mdd_recovery_prices(r):
    prices = [_round2(r.uniform(8, 60))]
    for _ in range(5):
        step = round(float(r.uniform(-0.06, 0.05)), 4)
        prices.append(max(0.01, _round2(prices[-1] * (1.0 + step))))
    # 保证最大回撤至少约 1%，避免出现“几乎无回撤、恢复 0.x 天”的退化题。
    if _max_drawdown_pair(prices)[2] < 0.01:
        prices[-1] = max(0.01, _round2(prices[-2] * 0.98))
        if _max_drawdown_pair(prices)[2] < 0.01:
            prices[-1] = max(0.01, _round2(prices[-2] * 0.95))
    return {"prices": prices}


def _recovery_days_from_prices(p):
    peak, trough, _ = _max_drawdown_pair(p["prices"])
    return math.log(peak / trough) / math.log(1.005)


def _a_mdd_recovery(p):
    return _round1(_recovery_days_from_prices(p))


def _zh_mdd_recovery(p):
    return (
        f"某股票连续 6 个交易日收盘价（元）为 {p['prices']}。先找出最大回撤对应的峰值价 peak 与"
        f"谷底价 trough：对每个交易日，取截至当日的历史最高收盘价 peak_t 与当日收盘价 price_t，"
        f"使 1 − price_t/peak_t 最大的那一对（峰值在前，谷底在后）。随后从谷底价按每日 +0.5% 的"
        f"固定涨幅恢复，回到峰值价所需交易日数 = ln(peak/trough)/ln(1.005)。"
        f"需要多少个交易日？（保留 1 位小数）"
    )


def _en_mdd_recovery(p):
    return (
        f"A stock's closing prices (CNY) over 6 consecutive trading days are {p['prices']}. First find the "
        f"peak price and trough price of the maximum drawdown: for each trading day take the running highest "
        f"close peak_t up to that day and the day's price_t, and choose the pair maximizing "
        f"1 − price_t/peak_t (peak first, trough later). Then recover from the trough at a fixed +0.5% per "
        f"day; the number of trading days to regain the peak is ln(peak/trough)/ln(1.005). "
        f"How many trading days are needed? (1 decimal)"
    )


def _ex_mdd_recovery(p):
    peak, trough, dd = _max_drawdown_pair(p["prices"])
    days = math.log(peak / trough) / math.log(1.005)
    return (
        f"最大回撤对应峰值价 peak = {peak:.2f}、谷底价 trough = {trough:.2f}"
        f"（回撤 {dd * 100:.4f}%）；"
        f"恢复交易日数 = ln({peak:.2f}/{trough:.2f})/ln(1.005) = "
        f"{math.log(peak / trough):.8f}/{math.log(1.005):.8f} = {days:.8f}，"
        f"保留 1 位小数得 {_round1(days):.1f}。"
    )


def _ex_en_mdd_recovery(p):
    peak, trough, dd = _max_drawdown_pair(p["prices"])
    days = math.log(peak / trough) / math.log(1.005)
    return (
        f"Maximum drawdown pair: peak = {peak:.2f}, trough = {trough:.2f} "
        f"(drawdown {dd * 100:.4f}%); "
        f"recovery days = ln({peak:.2f}/{trough:.2f})/ln(1.005) = "
        f"{math.log(peak / trough):.8f}/{math.log(1.005):.8f} = {days:.8f}, which is "
        f"{_round1(days):.1f} to 1 decimal."
    )


def _p_multi_trade_net_cash(r):
    vals = [float(x) for x in r.choice(_NET_CASH_AMOUNTS, size=4, replace=False)]
    return {"buys": vals[:2], "sells": vals[2:]}


def _multi_trade_net_cash_parts(p):
    buys, sells = p["buys"], p["sells"]
    buy_comm = sum(max(MIN_COMMISSION, x * COMMISSION_RATE) for x in buys)
    sell_comm = sum(max(MIN_COMMISSION, x * COMMISSION_RATE) for x in sells)
    stamp = sum(x * STAMP_TAX for x in sells)
    transfer = sum(x * TRANSFER_FEE for x in buys + sells)
    slippage = sum(x * SLIPPAGE for x in buys + sells)
    fees = buy_comm + sell_comm + stamp + transfer + slippage
    net = sum(sells) - sum(buys) - fees
    return buy_comm, sell_comm, stamp, transfer, slippage, fees, net


def _a_multi_trade_net_cash(p):
    return _round2(_multi_trade_net_cash_parts(p)[-1])


def _zh_multi_trade_net_cash(p):
    b1, b2 = p["buys"]
    s1, s2 = p["sells"]
    return (
        f"某投资者同一交易日内成交 4 笔（2 笔买入、2 笔卖出）：买入成交金额分别为 "
        f"{_fmt_money(b1)} 元、{_fmt_money(b2)} 元；卖出成交金额分别为 {_fmt_money(s1)} 元、"
        f"{_fmt_money(s2)} 元。费用规则：每笔买入与卖出的佣金均为 max(5, 该笔成交金额×0.0003)；"
        f"印花税为卖出成交金额×0.0005（仅卖出收取）；全部 4 笔成交均计过户费 = 成交金额×0.00001、"
        f"滑点 = 成交金额×0.0005。合计净现金流 = 卖出成交金额合计 − 买入成交金额合计 − "
        f"全部费用（佣金 + 印花税 + 过户费 + 滑点）。合计净现金流是多少元？（四舍五入到 2 位小数）"
    )


def _en_multi_trade_net_cash(p):
    b1, b2 = p["buys"]
    s1, s2 = p["sells"]
    return (
        f"An investor executes 4 trades on the same day (2 buys, 2 sells): buy notionals "
        f"{_fmt_money(b1)} CNY and {_fmt_money(b2)} CNY; sell notionals {_fmt_money(s1)} CNY and "
        f"{_fmt_money(s2)} CNY. Fee rules: commission on every buy and every sell is "
        f"max(5, that trade's notional×0.0003); stamp tax is sell notional×0.0005 (sells only); "
        f"all 4 trades pay transfer fee = notional×0.00001 and slippage = notional×0.0005. "
        f"Total net cash flow = sum(sell notionals) − sum(buy notionals) − total fees "
        f"(commission + stamp tax + transfer fee + slippage). What is the total net cash flow in CNY? "
        f"(2 decimals)"
    )


def _ex_multi_trade_net_cash(p):
    buy_comm, sell_comm, stamp, transfer, slippage, fees, net = _multi_trade_net_cash_parts(p)
    return (
        f"买入佣金合计 = Σ max(5, 买入成交金额×0.0003) = {buy_comm:.4f}；"
        f"卖出佣金合计 = Σ max(5, 卖出成交金额×0.0003) = {sell_comm:.4f}；"
        f"印花税（卖出）= {stamp:.4f}；过户费（全部 4 笔）= {transfer:.4f}；"
        f"滑点（全部 4 笔）= {slippage:.4f}；全部费用合计 = {fees:.4f}；"
        f"卖出合计 = {sum(p['sells']):.2f}，买入合计 = {sum(p['buys']):.2f}；"
        f"净现金流 = {sum(p['sells']):.2f}−{sum(p['buys']):.2f}−{fees:.4f} = {net:.4f}，"
        f"四舍五入到 2 位小数得 {_round2(net):.2f} 元。"
    )


def _ex_en_multi_trade_net_cash(p):
    buy_comm, sell_comm, stamp, transfer, slippage, fees, net = _multi_trade_net_cash_parts(p)
    return (
        f"Buy commissions = Σ max(5, buy notional×0.0003) = {buy_comm:.4f}; "
        f"sell commissions = Σ max(5, sell notional×0.0003) = {sell_comm:.4f}; "
        f"stamp tax (sells) = {stamp:.4f}; transfer fee (all 4 trades) = {transfer:.4f}; "
        f"slippage (all 4 trades) = {slippage:.4f}; total fees = {fees:.4f}; "
        f"sell total = {sum(p['sells']):.2f}, buy total = {sum(p['buys']):.2f}; "
        f"net cash flow = {sum(p['sells']):.2f}−{sum(p['buys']):.2f}−{fees:.4f} = {net:.4f}, "
        f"which rounds to {_round2(net):.2f} CNY (2 decimals)."
    )


EXPERT_TEMPLATES: List[Template] = [
    Template(
        "fee_aware_max_shares", "position", "numeric", 0.0,
        _p_fee_aware_max_shares, _a_fee_aware_max_shares, _zh_fee_aware_max_shares,
        _en_fee_aware_max_shares, _ex_fee_aware_max_shares, _ex_en_fee_aware_max_shares,
        difficulty="expert",
    ),
    Template(
        "fee_sell_rebalance_proceeds", "fees", "numeric", 0.01,
        _p_fee_sell_rebalance, _a_fee_sell_rebalance, _zh_fee_sell_rebalance,
        _en_fee_sell_rebalance, _ex_fee_sell_rebalance, _ex_en_fee_sell_rebalance,
        difficulty="expert",
    ),
    Template(
        "dividend_tax_net", "fees", "numeric", 0.01,
        _p_dividend_tax, _a_dividend_tax, _zh_dividend_tax, _en_dividend_tax,
        _ex_dividend_tax, _ex_en_dividend_tax,
        difficulty="expert",
    ),
    Template(
        "limit_mixed_chain", "limits", "numeric", 0.01,
        _p_limit_mixed_chain, _a_limit_mixed_chain, _zh_limit_mixed_chain,
        _en_limit_mixed_chain, _ex_limit_mixed_chain, _ex_en_limit_mixed_chain,
        difficulty="expert",
    ),
    Template(
        "news_decay_limit_cap", "news", "numeric", 0.01,
        _p_news_decay_limit, _a_news_decay_limit, _zh_news_decay_limit,
        _en_news_decay_limit, _ex_news_decay_limit, _ex_en_news_decay_limit,
        difficulty="expert",
    ),
    Template(
        "metric_calmar_from_prices", "metrics", "numeric", 0.01,
        _p_calmar_prices, _a_calmar_prices, _zh_calmar_prices, _en_calmar_prices,
        _ex_calmar_prices, _ex_en_calmar_prices,
        difficulty="expert",
    ),
    Template(
        "metric_sharpe_with_rf", "metrics", "numeric", 0.01,
        _p_sharpe_rf, _a_sharpe_rf, _zh_sharpe_rf, _en_sharpe_rf,
        _ex_sharpe_rf, _ex_en_sharpe_rf,
        difficulty="expert",
    ),
    Template(
        "position_loss_and_weight", "position", "numeric", 0.0005,
        _p_loss_weight, _a_loss_weight, _zh_loss_weight, _en_loss_weight,
        _ex_loss_weight, _ex_en_loss_weight,
        difficulty="expert",
    ),
    Template(
        "metric_mdd_recovery_days_from_prices", "risk", "numeric", 0.05,
        _p_mdd_recovery_prices, _a_mdd_recovery, _zh_mdd_recovery, _en_mdd_recovery,
        _ex_mdd_recovery, _ex_en_mdd_recovery,
        difficulty="expert",
    ),
    Template(
        "fee_multi_trade_net_cash", "fees", "numeric", 0.01,
        _p_multi_trade_net_cash, _a_multi_trade_net_cash, _zh_multi_trade_net_cash,
        _en_multi_trade_net_cash, _ex_multi_trade_net_cash, _ex_en_multi_trade_net_cash,
        difficulty="expert",
    ),
]

TEMPLATES += HARD_TEMPLATES
TEMPLATES += EXPERT_TEMPLATES

TEMPLATES_BY_ID = {t.id: t for t in TEMPLATES}
HARD_TEMPLATE_IDS = tuple(t.id for t in HARD_TEMPLATES)
EXPERT_TEMPLATE_IDS = tuple(t.id for t in EXPERT_TEMPLATES)


# ============================================================
# 生成 / 判分
# ============================================================

def _category_of(t: Template) -> str:
    return t.category


_DIFFICULTY_WEIGHTS = {"standard": 1, "hard": 2, "expert": 3}


def _smooth_interleave(groups: List[List[Template]]) -> List[Template]:
    """按各组长度比例平滑穿插（smooth weighted round-robin）。

    与「整组先放完再放下一组」不同，这里每一步都选当前配额最富余的组，
    因此任意前缀的组占比都贴近整轮比例；对主池而言 expert/hard 会在前半轮均匀出现。
    """
    total = sum(len(g) for g in groups)
    if total == 0:
        return []
    idx = [0] * len(groups)
    current = [0] * len(groups)
    out: List[Template] = []
    for _ in range(total):
        for j, g in enumerate(groups):
            if idx[j] < len(g):
                current[j] += len(g)
        best = None
        for j, g in enumerate(groups):
            if idx[j] >= len(g):
                continue
            if best is None or current[j] > current[best]:
                best = j
        out.append(groups[best][idx[best]])
        current[best] -= total
        idx[best] += 1
    return out


def _sampling_cycle(pool: List[Template], rng: np.random.Generator) -> List[Template]:
    """构造一轮采样序列：standard 1 份、hard 2 份、expert 3 份。

    每种难度先按份数生成（每份都独立洗牌，所以第一份就覆盖该难度的全部模板），
    再用平滑加权轮转穿插三组，使任意前缀的占比接近 1:2:3 的权重比例；
    因为第一份含全部 hard/expert，整轮的前半段即可覆盖全部 hard 与 expert。
    对给定 seed 完全确定。
    """
    groups: List[List[Template]] = []
    for difficulty in ("standard", "hard", "expert"):
        templates = [t for t in pool if t.difficulty == difficulty]
        weight = _DIFFICULTY_WEIGHTS[difficulty]
        group: List[Template] = []
        for _ in range(weight):
            copy = list(templates)
            rng.shuffle(copy)
            group.extend(copy)
        if group:
            groups.append(group)
    known = set(_DIFFICULTY_WEIGHTS)
    others = [t for t in pool if t.difficulty not in known]
    if others:
        rng.shuffle(others)
        groups.append(others)
    return _smooth_interleave(groups)


def generate_items(n: int = 20, seed: int = 20261225, lang: str = "zh",
                   categories: Optional[List[str]] = None) -> List[dict]:
    """生成 n 道题（可复现）。同一 seed/参数下逐字节稳定。

    采样权重：standard 1 份、hard 2 份、expert 3 份；categories 过滤同样生效。
    """
    rng = np.random.default_rng(seed)
    pool = [t for t in TEMPLATES if categories is None or t.category in categories]
    if not pool:
        raise ValueError("no templates for requested categories")
    cycle: List[Template] = []
    items: List[dict] = []
    for i in range(n):
        if not cycle or i % len(cycle) == 0:
            cycle = _sampling_cycle(pool, rng)
        t = cycle[i % len(cycle)]
        params = t.make(rng)
        ans = t.answer(params)
        q = t.zh(params) if lang == "zh" else t.en(params)
        ex = t.explain(params) if lang == "zh" else t.explain_en(params)
        choices = []
        if t.kind == "choice":
            # 选项从题干中的 A./B./C./D. 提取；answer 是字母。
            choices = _extract_choices(q)
        items.append({
            "id": f"T1-{i+1:03d}",
            "category": t.category,
            "template": t.id,
            "difficulty": t.difficulty,
            "kind": t.kind,
            "question": q,
            "answer": ans,
            "tolerance": t.tol,
            "choices": choices,
            "explanation": ex,
            "params": params,
            "language": lang,
        })
    return items


def _extract_choices(question: str) -> List[str]:
    parts = re.split(r"\s+(?=[A-D]\.\s)", question)
    out = []
    for p in parts:
        m = re.match(r"([A-D])\.\s*(.+)$", p.strip())
        if m:
            out.append(f"{m.group(1)}. {m.group(2).strip()}")
    return out


def render_prompt(item: dict) -> str:
    q = item["question"]
    if item["kind"] == "choice" and item.get("choices"):
        # 题干已带选项；仍规范成一行一个，便于解析。
        if "\n" not in q:
            head = q.split(" A.")[0]
            opts = item["choices"]
            if head and all(o in q for o in opts):
                q = head + "\n" + "\n".join(opts)
    fmt = ("请只输出答案本身：数值题给小数（不要加 % 或单位），选择题给选项字母。"
           if item.get("language", "zh") == "zh" else
           "Answer only: a decimal for numeric items, or a letter for multiple-choice items.")
    return f"{q}\n\n{fmt}"


def _parse_number(response: str) -> Optional[float]:
    if response is None:
        return None
    s = str(response).strip().replace(",", "").replace("，", "")
    s = s.replace("￥", "").replace("¥", "").replace("元", "").replace("股", "")
    s = s.replace("％", "%")
    m = re.search(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", s)
    if not m:
        return None
    try:
        v = float(m.group(0))
    except ValueError:
        return None
    # 只把「紧跟在首个数字后的 %」当作百分数。旧实现检查整段回复里是否含 %，
    # 导致模型在解释中写「（即 9.64%）」时把首个数字（0.0964）误除以 100。
    tail = s[m.end():].lstrip()
    if tail.startswith("%"):
        v = v / 100.0
    return v


def _parse_choice(response: str, choices: List[str]) -> Optional[str]:
    if response is None:
        return None
    s = str(response).strip()
    # 容忍 Markdown 强调/代码标记与常见前缀（如 "**B**"、"答案：B"）。
    cleaned = re.sub(r"[*`_]+", "", s).strip()
    m = re.match(r"^(?:答案|选择|选项|Answer|Choice)?\s*[:：]?\s*([A-Da-d])(?![A-Za-z])",
                 cleaned)
    if m:
        return m.group(1).upper()
    for c in choices:
        letter = c.split(".")[0].strip()
        text = c.split(".", 1)[1].strip() if "." in c else c
        if cleaned == text or cleaned.startswith(text):
            return letter
        if text and text in cleaned:
            return letter
    return None


def solve(item: dict) -> str:
    a = item["answer"]
    if item["kind"] == "choice":
        return str(a)
    return f"{float(a):.10g}"


def grade_item(item: dict, response: Any) -> dict:
    """判分：返回 {correct, score(0/1), parsed, expected, detail}。"""
    expected = item["answer"]
    if item["kind"] == "choice":
        parsed = _parse_choice(response, item.get("choices", []))
        correct = parsed == str(expected).upper()
        return {"correct": correct, "score": 1.0 if correct else 0.0,
                "parsed": parsed, "expected": expected,
                "detail": "choice exact match"}
    got = _parse_number(response)
    exp = float(expected)
    tol = float(item.get("tolerance", 0.0))
    if got is None or not math.isfinite(got):
        return {"correct": False, "score": 0.0, "parsed": None,
                "expected": exp, "detail": "unparseable"}
    allowed = max(tol, 1e-4 * abs(exp))
    correct = abs(got - exp) <= allowed
    return {"correct": correct, "score": 1.0 if correct else 0.0,
            "parsed": got, "expected": exp,
            "detail": f"|got-exp|={abs(got-exp):.6g} <= {allowed:.6g}"}


def evaluate_t1(items: List[dict], responses: List[Any]) -> dict:
    """responses[i] 可为字符串，或 {"response": ...}；缺答按空串。"""
    if len(responses) < len(items):
        responses = list(responses) + [""] * (len(items) - len(responses))
    rows = []
    by_cat: Dict[str, List[bool]] = {}
    for it, resp in zip(items, responses):
        if isinstance(resp, dict):
            resp = resp.get("response", resp.get("answer", ""))
        g = grade_item(it, resp)
        row = {"id": it["id"], "category": it["category"], "template": it["template"],
               "correct": g["correct"], "response": resp,
               "expected": g["expected"], "parsed": g["parsed"]}
        rows.append(row)
        by_cat.setdefault(it["category"], []).append(g["correct"])
    n = len(items)
    acc = sum(r["correct"] for r in rows) / n if n else 0.0
    return {
        "task": "T1",
        "n": n,
        "accuracy": acc,
        "score": round(100.0 * acc, 2),
        "by_category": {k: {"n": len(v), "accuracy": sum(v) / len(v)} for k, v in by_cat.items()},
        "rows": rows,
    }


# ============================================================
# CLI
# ============================================================

def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="rfb.tasks.t1_knowledge")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--lang", choices=["zh", "en"], default="zh")
    ap.add_argument("--demo", action="store_true", help="用参考解自测（应得 100）")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    items = generate_items(args.n, args.seed, args.lang)
    if args.demo:
        # 参考解 100%，空答 0%，错答（故意改一位）应显著低于 100%。
        res = evaluate_t1(items, [solve(it) for it in items])
        res_empty = evaluate_t1(items, [""] * len(items))
        print(f"T1 solver: {res['score']:.1f} ({res['n']} items), empty: {res_empty['score']:.1f}")
        for it in items[: min(5, len(items))]:
            print(f"\n[{it['id']} / {it['template']}] {it['question']}")
            print(f"  answer: {it['answer']}  ({it['explanation']})")
        return 0
    if args.json:
        print(json.dumps(items, ensure_ascii=False, indent=2))
    else:
        for it in items:
            print(f"[{it['id']} / {it['template']}] {it['question']}")
            print(f"  answer: {it['answer']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
