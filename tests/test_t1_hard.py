# -*- coding: utf-8 -*-
"""T1 硬题 / 专家题（多步计算模板）测试：stdlib unittest，无需 pytest。

覆盖：
- 13 个 hard + 10 个 expert 模板的元数据（id / category / tol / difficulty / 导出常量）；
- 对每个非标准模板多次随机抽样，用**独立直接算术**重算期望答案并与模板答案比对
  （不调用模板的 answer 回调；约束类题目在测试里用穷举验证二分/取整结果）；
- 涨跌停 half-up 边界值（_lim_ans）、红利税边界、约束类题目可行性；
- 生成确定性、双语题干/解释、render_prompt 不泄露答案；
- n=60 / seed=20261225 的硬题+专家题占比与覆盖、参考解 100% / 空答 0%；
- seeds 0..30 压力测试：答案有限、prompt 无 NaN/inf、判分器接受参考解。
"""
from __future__ import annotations

import inspect
import json
import math
import re
import sys
import unittest
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rfb.tasks import t1_knowledge as t1

HARD_IDS = [
    "fee_multi_trade_commission",
    "fee_breakeven_notional",
    "fee_sell_net_proceeds",
    "limit_chain_up",
    "limit_half_up_edge",
    "limit_news_cap",
    "position_rebalance_cap",
    "position_two_stock_weights",
    "metric_sharpe_from_prices",
    "metric_mdd_from_returns",
    "metric_annualized_from_daily",
    "news_decay_price_compound",
    "fee_round_trip_net_pnl",
]

EXPERT_IDS = [
    "fee_aware_max_shares",
    "fee_sell_rebalance_proceeds",
    "dividend_tax_net",
    "limit_mixed_chain",
    "news_decay_limit_cap",
    "metric_calmar_from_prices",
    "metric_sharpe_with_rf",
    "position_loss_and_weight",
    "metric_mdd_recovery_days_from_prices",
    "fee_multi_trade_net_cash",
]

NON_STANDARD_IDS = HARD_IDS + EXPERT_IDS

# id -> (category, tolerance, difficulty)
EXPECTED_META = {
    "fee_multi_trade_commission": ("fees", 0.01, "hard"),
    "fee_breakeven_notional": ("fees", 0.01, "hard"),
    "fee_sell_net_proceeds": ("fees", 0.01, "hard"),
    "limit_chain_up": ("limits", 0.01, "hard"),
    "limit_half_up_edge": ("limits", 0.01, "hard"),
    "limit_news_cap": ("limits", 0.01, "hard"),
    "position_rebalance_cap": ("position", 0.0, "hard"),
    "position_two_stock_weights": ("position", 0.0005, "hard"),
    "metric_sharpe_from_prices": ("metrics", 0.01, "hard"),
    "metric_mdd_from_returns": ("metrics", 0.0005, "hard"),
    "metric_annualized_from_daily": ("metrics", 0.0005, "hard"),
    "news_decay_price_compound": ("news", 0.01, "hard"),
    "fee_round_trip_net_pnl": ("fees", 0.01, "hard"),
    "fee_aware_max_shares": ("position", 0.0, "expert"),
    "fee_sell_rebalance_proceeds": ("fees", 0.01, "expert"),
    "dividend_tax_net": ("fees", 0.01, "expert"),
    "limit_mixed_chain": ("limits", 0.01, "expert"),
    "news_decay_limit_cap": ("news", 0.01, "expert"),
    "metric_calmar_from_prices": ("metrics", 0.01, "expert"),
    "metric_sharpe_with_rf": ("metrics", 0.01, "expert"),
    "position_loss_and_weight": ("position", 0.0005, "expert"),
    "metric_mdd_recovery_days_from_prices": ("risk", 0.05, "expert"),
    "fee_multi_trade_net_cash": ("fees", 0.01, "expert"),
}

BOARD_LIMIT = {"主板": 0.10, "创业板": 0.20, "科创板": 0.20, "ST": 0.05}

# 涨跌停 half-up 边界用例：(direction, board, prev_close, expected)
LIMIT_EDGE_EXPECTED = [
    ("up", "主板", 10.05, 11.06),
    ("down", "主板", 10.05, 9.05),
    ("up", "创业板", 8.33, 10.00),
    ("up", "ST", 10.10, 10.61),
    ("up", "主板", 20.15, 22.17),
    ("down", "主板", 15.15, 13.64),
    ("down", "创业板", 7.05, 5.64),
    ("down", "ST", 6.05, 5.75),
    ("down", "主板", 5.55, 5.00),
    ("up", "主板", 11.11, 12.22),
]

# 题干必须出现的费率/公式关键词（zh / en 均检查），确保题目自洽、无歧义。
REQUIRED_IN_PROMPT = {
    "fee_multi_trade_commission": ["0.03%", "5", "0.05%", "0.001%"],
    "fee_breakeven_notional": ["0.0003", "0.00001", "0.0005", "0.0003"],
    "fee_sell_net_proceeds": ["max(5,", "0.0003", "0.0005", "0.00001"],
    "limit_chain_up": ["round_half_up", "3"],
    "limit_half_up_edge": ["round_half_up", "0.005"],
    "limit_news_cap": ["round_half_up", "min("],
    "position_rebalance_cap": ["round(", "20%", "100"],
    "position_two_stock_weights": ["w1(1+r1)/(1+w1×r1+w2×r2)"],
    "metric_sharpe_from_prices": ["ddof=1", "252", "√252"],
    "metric_mdd_from_returns": ["100", "max_t"],
    "metric_annualized_from_daily": ["∏", "252/5"],
    "news_decay_price_compound": ["exp(", "d^k", "Σ"],
    "fee_round_trip_net_pnl": ["max(5,", "0.0003", "0.0005", "0.00001"],
    "fee_aware_max_shares": ["max(5,", "0.0003", "0.00001", "0.0005", "cap", "100"],
    "fee_sell_rebalance_proceeds": ["max(5,", "0.0003", "0.0005", "0.00001", "20%", "100"],
    "dividend_tax_net": ["20%", "10%", "0%", "30", "365"],
    "limit_mixed_chain": ["round_half_up", "0.005"],
    "news_decay_limit_cap": ["exp(", "d^k", "round_half_up", "min("],
    "metric_calmar_from_prices": ["252/5", "Calmar", "100"],
    "metric_sharpe_with_rf": ["ddof=1", "252", "√252", "rf"],
    "position_loss_and_weight": ["w1(1+r1)/(1+w1×r1+w2×r2)"],
    "metric_mdd_recovery_days_from_prices": ["ln(peak/trough)/ln(1.005)", "0.5%"],
    "fee_multi_trade_net_cash": ["max(5,", "0.0003", "0.0005", "0.00001"],
}


# ------------------------------------------------------------
# 独立实现：测试内部自己算期望值，不调用模板的 answer 回调
# ------------------------------------------------------------

def _half_up(x: float, ndigits: int) -> float:
    q = Decimal(1).scaleb(-ndigits)
    return float(Decimal(str(x)).quantize(q, rounding=ROUND_HALF_UP))


def r2(x: float) -> float:
    return _half_up(x, 2)


def r4(x: float) -> float:
    return _half_up(x, 4)


def r6(x: float) -> float:
    return _half_up(x, 6)


def expected_answer(tid: str, p: dict):
    """按题目定义用直接算术独立重算答案（不使用 t1 的任何 helper）。"""
    # ---------------- hard ----------------
    if tid == "fee_multi_trade_commission":
        a, b, c = p["buy_a"], p["buy_b"], p["sell"]
        comm = max(5.0, a * 0.0003) + max(5.0, b * 0.0003) + max(5.0, c * 0.0003)
        return r2(comm + c * 0.0005 + (a + b + c) * 0.00001)
    if tid == "fee_breakeven_notional":
        b = p["buy"]
        buy_cost = b * (1 + 0.0003 + 0.00001 + 0.0005)
        net_factor = 1 - (0.0003 + 0.0005 + 0.00001 + 0.0005)
        return r2(buy_cost / net_factor)
    if tid == "fee_sell_net_proceeds":
        gross = p["shares"] * p["price"]
        return r2(gross - max(5.0, gross * 0.0003) - gross * 0.0005
                   - gross * 0.00001 - gross * 0.0005)
    if tid == "limit_chain_up":
        lim = BOARD_LIMIT[p["sector"]]
        cur = p["prev"]
        for _ in range(3):
            cur = r2(cur * (1 + lim))
        return cur
    if tid == "limit_half_up_edge":
        lim = BOARD_LIMIT[p["sector"]]
        mult = 1 + lim if p["direction"] == "up" else 1 - lim
        return r2(p["prev"] * mult)
    if tid == "limit_news_cap":
        lim = BOARD_LIMIT[p["sector"]]
        theoretical = r2(p["prev"] * (1 + p["shock"]))
        limit_up = r2(p["prev"] * (1 + lim))
        return min(theoretical, limit_up)
    if tid == "position_rebalance_cap":
        excess = p["shares"] * p["price"] - 0.20 * p["equity"]
        # 最少卖出股数（100 股整数倍）使剩余权重 ≤ 20%：超额股数向上取整到整手。
        return int(math.ceil(excess / p["price"] / 100.0 - 1e-9)) * 100
    if tid == "position_two_stock_weights":
        w1, w2, r1, r1b = p["w1"], p["w2"], p["r1"], p["r2"]
        return r4(w1 * (1 + r1) / (1 + w1 * r1 + w2 * r1b))
    if tid == "metric_sharpe_from_prices":
        prices = p["prices"]
        rets = [prices[i] / prices[i - 1] - 1.0 for i in range(1, len(prices))]
        mean = sum(rets) / len(rets)
        std = math.sqrt(sum((x - mean) ** 2 for x in rets) / (len(rets) - 1))
        return r4(mean / std * math.sqrt(252.0))
    if tid == "metric_mdd_from_returns":
        eq = []
        value = 100.0
        for x in p["returns"]:
            value *= (1.0 + x)
            eq.append(value)
        peak = eq[0]
        mdd = 0.0
        for value in eq:
            peak = max(peak, value)
            mdd = max(mdd, 1.0 - value / peak)
        return r6(mdd)
    if tid == "metric_annualized_from_daily":
        prod = 1.0
        for x in p["returns"]:
            prod *= (1.0 + x)
        total = prod - 1.0
        return r4((1.0 + total) ** (252.0 / 5.0) - 1.0)
    if tid == "news_decay_price_compound":
        cum = p["mag"] * sum(p["decay"] ** k for k in range(p["days"]))
        return r2(p["price"] * math.exp(cum))
    if tid == "fee_round_trip_net_pnl":
        b, s = p["buy"], p["sell"]
        buy_fees = max(5.0, b * 0.0003) + b * 0.00001 + b * 0.0005
        sell_fees = max(5.0, s * 0.0003) + s * 0.0005 + s * 0.00001 + s * 0.0005
        return r2((s - b) - buy_fees - sell_fees)
    # ---------------- expert ----------------
    if tid == "fee_aware_max_shares":
        # brute-force enumeration over 100-share lots, exact Decimal arithmetic
        cash = Decimal(str(p["cash"]))
        equity = Decimal(str(p["equity"]))
        price = Decimal(str(p["price"]))
        cap = Decimal(str(p["cap"]))
        best = 0
        upper = int(min(cash, cap * equity) / (price * 100)) + 2
        for lots in range(upper + 1):
            notional = Decimal(lots) * 100 * price
            fee = (max(Decimal("5"), notional * Decimal("0.0003"))
                   + notional * Decimal("0.00001") + notional * Decimal("0.0005"))
            if notional + fee <= cash and notional <= cap * equity:
                best = lots * 100
        return best
    if tid == "fee_sell_rebalance_proceeds":
        E, P, shares = p["equity"], p["price"], p["shares"]
        price_cents = int(round(P * 100))
        equity_cents = int(round(E * 100))
        sell = 0
        for s in range(0, shares + 1, 100):
            if 100 * (shares - s) * price_cents <= 20 * equity_cents:
                sell = s
                break
        gross = sell * P
        fees = (max(5.0, gross * 0.0003) + gross * 0.0005
                + gross * 0.00001 + gross * 0.0005)
        return r2(gross - fees)
    if tid == "dividend_tax_net":
        pre = p["shares"] / 10.0 * p["dividend_per_10"]
        days = p["days"]
        rate = 0.20 if days <= 30 else (0.10 if days <= 365 else 0.0)
        return r2(pre * (1 - rate))
    if tid == "limit_mixed_chain":
        lim = BOARD_LIMIT[p["sector"]]
        cur = p["prev"]
        for mult in (1 + lim, 1 + lim, 1 - lim, 1 + lim):
            cur = r2(cur * mult)
        return cur
    if tid == "news_decay_limit_cap":
        lim = BOARD_LIMIT[p["sector"]]
        cur = p["prev"]
        for k in range(4):
            theo = r2(cur * math.exp(p["mag"] * (p["decay"] ** k)))
            cap = r2(cur * (1 + lim))
            cur = min(theo, cap)
        return cur
    if tid == "metric_calmar_from_prices":
        prices = p["prices"]
        eq = []
        value = 100.0
        for i in range(1, len(prices)):
            value *= prices[i] / prices[i - 1]
            eq.append(value)
        total = eq[-1] / 100.0 - 1.0
        annualized = (1 + total) ** (252.0 / 5.0) - 1.0
        peak = eq[0]
        mdd = 0.0
        for value in eq:
            peak = max(peak, value)
            mdd = max(mdd, 1.0 - value / peak)
        return r4(annualized / mdd)
    if tid == "metric_sharpe_with_rf":
        rets = p["returns"]
        mean = sum(rets) / len(rets)
        std = math.sqrt(sum((x - mean) ** 2 for x in rets) / (len(rets) - 1))
        return r4((mean * 252.0 - p["rf"]) / (std * math.sqrt(252.0)))
    if tid == "position_loss_and_weight":
        w1, w2, r1, r1b = p["w1"], p["w2"], p["r1"], p["r2"]
        return r4(w1 * (1 + r1) / (1 + w1 * r1 + w2 * r1b))
    if tid == "metric_mdd_recovery_days_from_prices":
        prices = p["prices"]
        peak = prices[0]
        best_dd = 0.0
        best_peak = prices[0]
        best_trough = prices[0]
        for price in prices[1:]:
            peak = max(peak, price)
            dd = 1 - price / peak
            if dd > best_dd:
                best_dd, best_peak, best_trough = dd, peak, price
        return _half_up(math.log(best_peak / best_trough) / math.log(1.005), 1)
    if tid == "fee_multi_trade_net_cash":
        buys, sells = p["buys"], p["sells"]
        comm = sum(max(5.0, x * 0.0003) for x in buys + sells)
        stamp = sum(x * 0.0005 for x in sells)
        transfer = sum(x * 0.00001 for x in buys + sells)
        slip = sum(x * 0.0005 for x in buys + sells)
        return r2(sum(sells) - sum(buys) - comm - stamp - transfer - slip)
    raise AssertionError(f"unknown template: {tid}")


# ------------------------------------------------------------
# 元数据
# ------------------------------------------------------------

class TestHardTemplateMetadata(unittest.TestCase):
    def test_exported_constants(self):
        self.assertEqual(len(HARD_IDS), 13)
        self.assertEqual(len(EXPERT_IDS), 10)
        self.assertEqual(len(t1.HARD_TEMPLATES), 13)
        self.assertEqual(len(t1.HARD_TEMPLATE_IDS), 13)
        self.assertEqual(len(t1.EXPERT_TEMPLATES), 10)
        self.assertEqual(len(t1.EXPERT_TEMPLATE_IDS), 10)
        self.assertEqual(set(t1.HARD_TEMPLATE_IDS), set(HARD_IDS))
        self.assertEqual(set(t1.EXPERT_TEMPLATE_IDS), set(EXPERT_IDS))
        self.assertIsInstance(t1.HARD_TEMPLATES, list)
        self.assertIsInstance(t1.EXPERT_TEMPLATES, list)
        self.assertIsInstance(t1.HARD_TEMPLATE_IDS, (set, tuple, frozenset))
        self.assertIsInstance(t1.EXPERT_TEMPLATE_IDS, (set, tuple, frozenset))
        for t in t1.HARD_TEMPLATES:
            self.assertIsInstance(t, t1.Template)
            self.assertEqual(t.difficulty, "hard")
        for t in t1.EXPERT_TEMPLATES:
            self.assertIsInstance(t, t1.Template)
            self.assertEqual(t.difficulty, "expert")

    def test_registered_with_difficulty_category_and_tolerance(self):
        templ_by_id = {t.id: t for t in t1.TEMPLATES}
        self.assertEqual(len(t1.TEMPLATES), 61)
        for tid, (cat, tol, diff) in EXPECTED_META.items():
            with self.subTest(template=tid):
                self.assertIn(tid, t1.TEMPLATES_BY_ID)
                self.assertIn(tid, templ_by_id)
                t = t1.TEMPLATES_BY_ID[tid]
                self.assertIs(t, templ_by_id[tid])
                self.assertEqual(t.difficulty, diff)
                self.assertEqual(t.category, cat)
                self.assertEqual(t.kind, "numeric")
                self.assertEqual(t.tol, tol)
                if diff == "hard":
                    self.assertIn(t, t1.HARD_TEMPLATES)
                else:
                    self.assertIn(t, t1.EXPERT_TEMPLATES)

    def test_difficulty_counts(self):
        counts = {"standard": 0, "hard": 0, "expert": 0}
        for t in t1.TEMPLATES:
            counts[t.difficulty] += 1
        self.assertEqual(counts, {"standard": 38, "hard": 13, "expert": 10})
        self.assertEqual(len(t1.TEMPLATES_BY_ID), 61)

    def test_template_difficulty_default_keeps_positional_construction(self):
        base = t1.Template(
            "dummy_standard", "fees", "numeric", 0.01,
            lambda r: {"x": 1.0}, lambda p: p["x"],
            lambda p: "?", lambda p: "?",
            lambda p: "", lambda p: "",
        )
        self.assertEqual(base.difficulty, "standard")
        hard = t1.Template(
            "dummy_hard", "fees", "numeric", 0.01,
            lambda r: {"x": 1.0}, lambda p: p["x"],
            lambda p: "?", lambda p: "?",
            lambda p: "", lambda p: "", "hard",
        )
        self.assertEqual(hard.difficulty, "hard")
        expert = t1.Template(
            "dummy_expert", "fees", "numeric", 0.01,
            lambda r: {"x": 1.0}, lambda p: p["x"],
            lambda p: "?", lambda p: "?",
            lambda p: "", lambda p: "", "expert",
        )
        self.assertEqual(expert.difficulty, "expert")


# ------------------------------------------------------------
# 答案独立重算
# ------------------------------------------------------------

class TestHardAnswers(unittest.TestCase):
    draws_per_template = 30

    def test_independent_recomputation(self):
        for tid in NON_STANDARD_IDS:
            tmpl = t1.TEMPLATES_BY_ID[tid]
            for seed in range(self.draws_per_template):
                rng = np.random.default_rng(1000 + seed)
                p = tmpl.make(rng)
                exp = expected_answer(tid, p)
                got = tmpl.answer(p)
                with self.subTest(template=tid, seed=seed):
                    self.assertIsInstance(got, (int, float))
                    self.assertTrue(math.isfinite(float(got)))
                    self.assertEqual(float(got), float(exp))
                    self.assertLessEqual(abs(float(got) - float(exp)), 1e-9)

    def test_params_domains(self):
        for seed in range(60):
            rng = np.random.default_rng(4000 + seed)
            # 1. fee_multi_trade_commission
            p = t1.TEMPLATES_BY_ID["fee_multi_trade_commission"].make(rng)
            vals = {p["buy_a"], p["buy_b"], p["sell"]}
            self.assertTrue(vals <= {3000.0, 8000.0, 15000.0, 40000.0, 120000.0})
            self.assertEqual(len(vals), 3)
            # 2. fee_breakeven_notional
            p = t1.TEMPLATES_BY_ID["fee_breakeven_notional"].make(rng)
            self.assertIn(p["buy"], {200000.0, 500000.0, 800000.0, 1200000.0})
            # 3. fee_sell_net_proceeds
            p = t1.TEMPLATES_BY_ID["fee_sell_net_proceeds"].make(rng)
            self.assertEqual(p["shares"] % 100, 0)
            self.assertGreaterEqual(p["shares"], 500)
            self.assertLessEqual(p["shares"], 5000)
            self.assertGreaterEqual(p["price"], 5.0)
            self.assertLessEqual(p["price"], 80.0)
            self.assertEqual(p["price"], r2(p["price"]))
            # 4. limit_chain_up
            p = t1.TEMPLATES_BY_ID["limit_chain_up"].make(rng)
            self.assertIn(p["sector"], BOARD_LIMIT)
            self.assertGreaterEqual(p["prev"], 5.0)
            self.assertLessEqual(p["prev"], 60.0)
            self.assertEqual(p["prev"], r2(p["prev"]))
            # 5. limit_half_up_edge
            p = t1.TEMPLATES_BY_ID["limit_half_up_edge"].make(rng)
            self.assertTrue(any(
                p["prev"] == prev and p["sector"] == board and p["direction"] == direction
                for direction, board, prev, _ in LIMIT_EDGE_EXPECTED
            ))
            # 6. limit_news_cap
            p = t1.TEMPLATES_BY_ID["limit_news_cap"].make(rng)
            self.assertIn(p["sector"], BOARD_LIMIT)
            self.assertGreaterEqual(p["prev"], 8.0)
            self.assertLessEqual(p["prev"], 60.0)
            lim = BOARD_LIMIT[p["sector"]]
            self.assertGreaterEqual(p["shock"], lim * 0.5 - 1e-12)
            self.assertLessEqual(p["shock"], lim + 0.10 + 1e-12)
            # 7. position_rebalance_cap
            p = t1.TEMPLATES_BY_ID["position_rebalance_cap"].make(rng)
            self.assertIn(p["equity"], {500000.0, 1000000.0, 1500000.0, 2000000.0})
            self.assertGreaterEqual(p["price"], 5.0)
            self.assertLessEqual(p["price"], 80.0)
            self.assertGreater(p["target_weight"], 0.22)
            self.assertLess(p["target_weight"], 0.35)
            self.assertEqual(p["shares"] % 100, 0)
            self.assertGreater(t1.TEMPLATES_BY_ID["position_rebalance_cap"].answer(p), 0)
            self.assertEqual(t1.TEMPLATES_BY_ID["position_rebalance_cap"].answer(p) % 100, 0)
            # 8. position_two_stock_weights
            p = t1.TEMPLATES_BY_ID["position_two_stock_weights"].make(rng)
            self.assertGreaterEqual(p["w1"], 0.20)
            self.assertLessEqual(p["w1"], 0.50)
            self.assertGreaterEqual(p["w2"], 0.10)
            self.assertLessEqual(p["w2"], 0.40)
            self.assertLessEqual(p["w1"] + p["w2"], 0.90 + 1e-12)
            for key in ("r1", "r2"):
                self.assertGreaterEqual(p[key], -0.30)
                self.assertLessEqual(p[key], 0.50)
                self.assertEqual(p[key], round(p[key], 4))
            # 9. metric_sharpe_from_prices
            p = t1.TEMPLATES_BY_ID["metric_sharpe_from_prices"].make(rng)
            self.assertEqual(len(p["prices"]), 5)
            self.assertTrue(all(x > 0 for x in p["prices"]))
            self.assertTrue(all(x == r2(x) for x in p["prices"]))
            self.assertGreater(len(set(p["prices"])), 1)
            # 10. metric_mdd_from_returns
            p = t1.TEMPLATES_BY_ID["metric_mdd_from_returns"].make(rng)
            self.assertEqual(len(p["returns"]), 6)
            self.assertTrue(all(-0.5 <= x <= 0.5 for x in p["returns"]))
            self.assertTrue(all(x == round(x, 3) for x in p["returns"]))
            self.assertGreater(t1.TEMPLATES_BY_ID["metric_mdd_from_returns"].answer(p), 0)
            # 11. metric_annualized_from_daily
            p = t1.TEMPLATES_BY_ID["metric_annualized_from_daily"].make(rng)
            self.assertEqual(len(p["returns"]), 5)
            self.assertTrue(all(-0.5 <= x <= 0.5 for x in p["returns"]))
            self.assertTrue(all(x == round(x, 3) for x in p["returns"]))
            # 12. news_decay_price_compound
            p = t1.TEMPLATES_BY_ID["news_decay_price_compound"].make(rng)
            self.assertGreaterEqual(p["price"], 10.0)
            self.assertLessEqual(p["price"], 80.0)
            self.assertGreaterEqual(p["mag"], 0.02)
            self.assertLessEqual(p["mag"], 0.08)
            self.assertIn(p["decay"], {0.4, 0.5, 0.6})
            self.assertIn(p["days"], {2, 3, 4, 5})
            # 13. fee_round_trip_net_pnl
            p = t1.TEMPLATES_BY_ID["fee_round_trip_net_pnl"].make(rng)
            self.assertGreaterEqual(p["buy"], 50000.0)
            self.assertLessEqual(p["buy"], 800000.0)
            self.assertGreaterEqual(p["sell"], p["buy"] * 0.95 - 0.01)
            self.assertLessEqual(p["sell"], p["buy"] * 1.15 + 0.01)
            self.assertEqual(p["buy"], r2(p["buy"]))
            self.assertEqual(p["sell"], r2(p["sell"]))
            # E1. fee_aware_max_shares
            p = t1.TEMPLATES_BY_ID["fee_aware_max_shares"].make(rng)
            self.assertIn(p["cash"], {300000.0, 500000.0, 800000.0})
            self.assertIn(p["cap"], {0.10, 0.20})
            self.assertGreaterEqual(p["equity"], p["cash"])
            self.assertGreaterEqual(p["price"], 8.0)
            self.assertLessEqual(p["price"], 60.0)
            self.assertEqual(p["price"], r2(p["price"]))
            self.assertEqual(p["equity"], round(p["equity"], 2))
            # E2. fee_sell_rebalance_proceeds
            p = t1.TEMPLATES_BY_ID["fee_sell_rebalance_proceeds"].make(rng)
            self.assertIn(p["equity"], {500000.0, 1000000.0, 1500000.0, 2000000.0})
            self.assertGreaterEqual(p["price"], 5.0)
            self.assertLessEqual(p["price"], 80.0)
            self.assertEqual(p["shares"] % 100, 0)
            weight = p["shares"] * p["price"] / p["equity"]
            self.assertGreaterEqual(weight, 0.25)
            self.assertLessEqual(weight, 0.35)
            # E3. dividend_tax_net
            p = t1.TEMPLATES_BY_ID["dividend_tax_net"].make(rng)
            self.assertEqual(p["shares"] % 100, 0)
            self.assertGreaterEqual(p["shares"], 1000)
            self.assertEqual(p["shares"] % 10, 0)
            self.assertIn(p["dividend_per_10"], {1.5, 2.0, 2.5, 3.0, 5.0})
            self.assertGreaterEqual(p["days"], 10)
            self.assertLessEqual(p["days"], 900)
            # E4. limit_mixed_chain
            p = t1.TEMPLATES_BY_ID["limit_mixed_chain"].make(rng)
            self.assertIn(p["sector"], BOARD_LIMIT)
            self.assertGreaterEqual(p["prev"], 8.0)
            self.assertLessEqual(p["prev"], 60.0)
            self.assertEqual(p["prev"], r2(p["prev"]))
            # E5. news_decay_limit_cap
            p = t1.TEMPLATES_BY_ID["news_decay_limit_cap"].make(rng)
            self.assertIn(p["sector"], BOARD_LIMIT)
            self.assertGreaterEqual(p["prev"], 10.0)
            self.assertLessEqual(p["prev"], 80.0)
            self.assertGreaterEqual(p["mag"], 0.03)
            self.assertLessEqual(p["mag"], 0.10)
            self.assertIn(p["decay"], {0.5, 0.6})
            # E6. metric_calmar_from_prices
            p = t1.TEMPLATES_BY_ID["metric_calmar_from_prices"].make(rng)
            self.assertEqual(len(p["prices"]), 6)
            self.assertTrue(all(x > 0 for x in p["prices"]))
            self.assertTrue(all(x == r2(x) for x in p["prices"]))
            self.assertGreater(p["prices"][1], p["prices"][0])
            self.assertLessEqual(abs(max(p["prices"]) - min(p["prices"])) / max(p["prices"]), 1.0)
            self.assertGreater(t1.TEMPLATES_BY_ID["metric_calmar_from_prices"].answer(p), -1000.0)
            # E7. metric_sharpe_with_rf
            p = t1.TEMPLATES_BY_ID["metric_sharpe_with_rf"].make(rng)
            self.assertEqual(len(p["returns"]), 6)
            self.assertTrue(all(-0.5 <= x <= 0.5 for x in p["returns"]))
            self.assertTrue(all(x == round(x, 3) for x in p["returns"]))
            self.assertIn(p["rf"], {0.015, 0.02, 0.025, 0.03})
            # E8. position_loss_and_weight
            p = t1.TEMPLATES_BY_ID["position_loss_and_weight"].make(rng)
            self.assertGreaterEqual(p["w1"], 0.30)
            self.assertLessEqual(p["w1"], 0.60)
            self.assertGreaterEqual(p["w2"], 0.10)
            self.assertLessEqual(p["w2"], 0.30)
            self.assertLessEqual(p["w1"] + p["w2"], 0.85 + 1e-12)
            self.assertGreaterEqual(p["r1"], -0.40)
            self.assertLessEqual(p["r1"], -0.15)
            self.assertGreaterEqual(p["r2"], 0.05)
            self.assertLessEqual(p["r2"], 0.30)
            # E9. metric_mdd_recovery_days_from_prices
            p = t1.TEMPLATES_BY_ID["metric_mdd_recovery_days_from_prices"].make(rng)
            self.assertEqual(len(p["prices"]), 6)
            self.assertTrue(all(x > 0 for x in p["prices"]))
            self.assertTrue(all(x == r2(x) for x in p["prices"]))
            self.assertGreaterEqual(t1.TEMPLATES_BY_ID["metric_mdd_recovery_days_from_prices"].answer(p), 1.0)
            # E10. fee_multi_trade_net_cash
            p = t1.TEMPLATES_BY_ID["fee_multi_trade_net_cash"].make(rng)
            self.assertEqual(len(p["buys"]), 2)
            self.assertEqual(len(p["sells"]), 2)
            amounts = p["buys"] + p["sells"]
            self.assertEqual(len(set(amounts)), 4)
            self.assertTrue(set(amounts) <= {2000.0, 6000.0, 15000.0, 50000.0, 120000.0})

    def test_fee_aware_max_shares_constraints_and_binding(self):
        tmpl = t1.TEMPLATES_BY_ID["fee_aware_max_shares"]
        # 显式手算样例：现金约束生效且费用使答案从 37500 股降到 37400 股。
        # cash=300000, equity=3000000, cap=20% ⇒ 权重上限金额 600000 > 300000，现金约束主导。
        p_cash = {"cash": 300000.0, "equity": 3000000.0, "price": 8.0, "cap": 0.20}
        self.assertEqual(tmpl.answer(p_cash), 37400)
        # 37400×8=299200，费用 89.76+2.992+149.6=242.352，合计 299442.352 ≤ 300000。
        self.assertLessEqual(299200 + 89.76 + 2.992 + 149.6, 300000.0)
        # 37500×8=300000，费用 90+3+150=243，合计 300243 > 300000（不可行）。
        self.assertGreater(300000 + 90 + 3 + 150, 300000.0)
        # 显式样例：权重约束生效（cash=800000, equity=2400000, cap=10%, price=24.47）。
        # 9800×24.47=239806 ≤ 240000；9900×24.47=242253 > 240000。
        p_cap = {"cash": 800000.0, "equity": 2400000.0, "price": 24.47, "cap": 0.10}
        self.assertEqual(tmpl.answer(p_cap), 9800)
        self.assertLessEqual(9800 * 24.47, 0.10 * 2400000.0)
        self.assertGreater(9900 * 24.47, 0.10 * 2400000.0)

        rng = np.random.default_rng(20261225)
        cash_bound = cap_bound = fee_matters = 0
        for _ in range(200):
            p = tmpl.make(rng)
            C, E, P, cap = p["cash"], p["equity"], p["price"], p["cap"]
            ans = tmpl.answer(p)
            # 可行性和极大性：ans 可行，ans+100 不可行
            for shares, feasible in ((ans, True), (ans + 100, False)):
                notional = shares * P
                fee = (max(5.0, notional * 0.0003) + notional * 0.00001
                       + notional * 0.0005)
                ok = (notional + fee <= C + 1e-9) and (notional <= cap * E + 1e-9)
                self.assertEqual(ok, feasible, (p, shares))
                if shares == ans + 100:
                    cash_ok = notional + fee <= C + 1e-9
                    cap_ok = notional <= cap * E + 1e-9
                    if not cash_ok and cap_ok:
                        cash_bound += 1
                    if not cap_ok and cash_ok:
                        cap_bound += 1
            no_fee = int(min(C, cap * E) // (P * 100)) * 100
            if no_fee > ans:
                fee_matters += 1
        self.assertGreater(cash_bound, 20)
        self.assertGreater(cap_bound, 20)
        self.assertGreater(fee_matters, 5)

    def test_fee_sell_rebalance_proceeds_minimum(self):
        tmpl = t1.TEMPLATES_BY_ID["fee_sell_rebalance_proceeds"]
        rng = np.random.default_rng(31415)
        for _ in range(100):
            p = tmpl.make(rng)
            E, P, shares = p["equity"], p["price"], p["shares"]
            weight = shares * P / E
            self.assertGreaterEqual(weight, 0.25)
            self.assertLessEqual(weight, 0.35)
            price_cents = int(round(P * 100))
            equity_cents = int(round(E * 100))
            # 穷举最小卖出股数（100 股整数倍）
            sell = next(s for s in range(0, shares + 1, 100)
                         if 100 * (shares - s) * price_cents <= 20 * equity_cents)
            self.assertGreater(sell, 0)
            # 再少卖 100 股就会使权重 > 20%
            if sell >= 100:
                self.assertGreater(
                    100 * (shares - (sell - 100)) * price_cents, 20 * equity_cents)
            gross = sell * P
            fees = (max(5.0, gross * 0.0003) + gross * 0.0005
                    + gross * 0.00001 + gross * 0.0005)
            self.assertEqual(tmpl.answer(p), r2(gross - fees))

    def test_dividend_tax_brackets(self):
        self.assertEqual(t1._dividend_tax_rate(10), 0.20)
        self.assertEqual(t1._dividend_tax_rate(30), 0.20)
        self.assertEqual(t1._dividend_tax_rate(31), 0.10)
        self.assertEqual(t1._dividend_tax_rate(365), 0.10)
        self.assertEqual(t1._dividend_tax_rate(366), 0.0)
        self.assertEqual(t1._dividend_tax_rate(900), 0.0)
        tmpl = t1.TEMPLATES_BY_ID["dividend_tax_net"]
        for days, rate in ((10, 0.20), (30, 0.20), (31, 0.10), (365, 0.10),
                            (366, 0.0), (900, 0.0)):
            p = {"shares": 10000, "dividend_per_10": 2.5, "days": days}
            pre = 10000 / 10 * 2.5
            self.assertEqual(tmpl.answer(p), r2(pre * (1 - rate)))
        # 生成分布应覆盖全部三个税率档
        rng = np.random.default_rng(5)
        seen = set()
        for _ in range(300):
            p = tmpl.make(rng)
            seen.add(t1._dividend_tax_rate(p["days"]))
        self.assertEqual(seen, {0.20, 0.10, 0.0})

    def test_limit_mixed_chain_direction(self):
        tmpl = t1.TEMPLATES_BY_ID["limit_mixed_chain"]
        for board in BOARD_LIMIT:
            prev = 20.00
            lim = BOARD_LIMIT[board]
            cur = prev
            for mult in (1 + lim, 1 + lim, 1 - lim, 1 + lim):
                cur = r2(cur * mult)
            p = {"prev": prev, "sector": board}
            self.assertEqual(tmpl.answer(p), cur)

    def test_news_decay_limit_cap_binds_sometimes(self):
        tmpl = t1.TEMPLATES_BY_ID["news_decay_limit_cap"]
        rng = np.random.default_rng(99)
        capped = uncapped = 0
        for _ in range(300):
            p = tmpl.make(rng)
            rows = t1._news_decay_limit_path(p)
            self.assertEqual(len(rows), 4)
            cur = p["prev"]
            lim = BOARD_LIMIT[p["sector"]]
            for k, row in enumerate(rows):
                theo = r2(cur * math.exp(p["mag"] * (p["decay"] ** k)))
                cap = r2(cur * (1 + lim))
                self.assertEqual(row["theoretical"], theo)
                self.assertEqual(row["limit_up"], cap)
                expected_close = min(theo, cap)
                self.assertEqual(row["close"], expected_close)
                if theo > cap:
                    capped += 1
                elif theo < cap:
                    uncapped += 1
                cur = expected_close
            self.assertEqual(tmpl.answer(p), rows[-1]["close"])
        self.assertGreater(capped, 10)
        self.assertGreater(uncapped, 100)

    def test_metric_mdd_recovery_days_value(self):
        tmpl = t1.TEMPLATES_BY_ID["metric_mdd_recovery_days_from_prices"]
        rng = np.random.default_rng(2718)
        for _ in range(100):
            p = tmpl.make(rng)
            prices = p["prices"]
            peak = prices[0]
            best_peak, best_trough, best_dd = prices[0], prices[0], 0.0
            for price in prices[1:]:
                peak = max(peak, price)
                dd = 1 - price / peak
                if dd > best_dd:
                    best_peak, best_trough, best_dd = peak, price, dd
            self.assertGreater(best_dd, 0.0)
            expected = _half_up(math.log(best_peak / best_trough) / math.log(1.005), 1)
            self.assertEqual(tmpl.answer(p), expected)

    def test_min_commission_floor_is_exercised(self):
        tmpl = t1.TEMPLATES_BY_ID["fee_sell_net_proceeds"]
        rng = np.random.default_rng(20261225)
        saw_floor = saw_no_floor = 0
        for _ in range(200):
            p = tmpl.make(rng)
            gross = p["shares"] * p["price"]
            if gross * 0.0003 < 5.0:
                saw_floor += 1
                self.assertEqual(max(5.0, gross * 0.0003), 5.0)
            else:
                saw_no_floor += 1
        self.assertGreater(saw_floor, 50)
        self.assertGreater(saw_no_floor, 50)

    def test_limit_news_cap_binds_sometimes(self):
        tmpl = t1.TEMPLATES_BY_ID["limit_news_cap"]
        rng = np.random.default_rng(77)
        saw_capped = saw_uncapped = 0
        for _ in range(300):
            p = tmpl.make(rng)
            lim = BOARD_LIMIT[p["sector"]]
            theoretical = r2(p["prev"] * (1 + p["shock"]))
            limit_up = r2(p["prev"] * (1 + lim))
            ans = tmpl.answer(p)
            if theoretical > limit_up:
                saw_capped += 1
                self.assertEqual(ans, limit_up)
            else:
                saw_uncapped += 1
                self.assertEqual(ans, min(theoretical, limit_up))
        self.assertGreater(saw_capped, 30)
        self.assertGreater(saw_uncapped, 30)

    def test_lim_ans_edge_cases(self):
        for direction, board, prev, expected in LIMIT_EDGE_EXPECTED:
            with self.subTest(direction=direction, board=board, prev=prev):
                got = t1._lim_ans(direction, board, prev)
                self.assertEqual(got, expected)
                mult = 1 + BOARD_LIMIT[board] if direction == "up" else 1 - BOARD_LIMIT[board]
                self.assertEqual(got, r2(prev * mult))
                # half-up：第三位小数为 5 时进位
                self.assertEqual(got, float(
                    Decimal(str(prev * mult)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                ))

    def test_limit_half_up_edge_template_covers_all_cases(self):
        tmpl = t1.TEMPLATES_BY_ID["limit_half_up_edge"]
        rng = np.random.default_rng(123)
        seen = {}
        for _ in range(400):
            p = tmpl.make(rng)
            key = (p["direction"], p["sector"], p["prev"])
            seen[key] = tmpl.answer(p)
        expected_map = {(d, b, prev): exp for d, b, prev, exp in LIMIT_EDGE_EXPECTED}
        self.assertEqual(set(seen), set(expected_map))
        self.assertEqual(seen, expected_map)


# ------------------------------------------------------------
# 采样 / 确定性 / 双语 / prompt
# ------------------------------------------------------------

class TestGenerationAndSampling(unittest.TestCase):
    def test_seed_20261225_n60_hard_expert_ratio_and_coverage(self):
        for lang in ("zh", "en"):
            with self.subTest(lang=lang):
                items = t1.generate_items(60, seed=20261225, lang=lang)
                self.assertEqual(len(items), 60)
                diffs = {}
                for it in items:
                    diffs[it["difficulty"]] = diffs.get(it["difficulty"], 0) + 1
                self.assertEqual(diffs, {"standard": 24, "hard": 17, "expert": 19})
                expert = [it for it in items if it["difficulty"] == "expert"]
                hard = [it for it in items if it["difficulty"] == "hard"]
                # expert 占比 ≥ 25%，hard+expert 占比 ≥ 55%
                self.assertGreaterEqual(len(expert) / len(items), 0.25)
                self.assertGreaterEqual(len(expert), 15)
                self.assertGreaterEqual((len(hard) + len(expert)) / len(items), 0.55)
                self.assertGreaterEqual(len(hard) + len(expert), 33)
                # 所有 hard + expert 模板至少出现一次
                self.assertEqual({it["template"] for it in hard}, set(HARD_IDS))
                self.assertEqual({it["template"] for it in expert}, set(EXPERT_IDS))
                # 独立模板数：24 标准 + 13 hard + 10 expert = 47
                self.assertEqual(len({it["template"] for it in items}), 47)
                # 所有 item 都带 difficulty，且与模板一致；既有字段一个不少。
                for it in items:
                    self.assertIn("difficulty", it)
                    self.assertEqual(it["difficulty"], t1.TEMPLATES_BY_ID[it["template"]].difficulty)
                    for key in ("id", "category", "template", "kind", "question", "answer",
                                "tolerance", "choices", "explanation", "params", "language"):
                        self.assertIn(key, it)
                    self.assertEqual(it["language"], lang)

    def test_seed_20261225_n50_covers_hard_and_expert(self):
        for lang in ("zh", "en"):
            with self.subTest(lang=lang):
                items = t1.generate_items(50, seed=20261225, lang=lang)
                self.assertEqual(len(items), 50)
                hard = [it for it in items if it["difficulty"] == "hard"]
                expert = [it for it in items if it["difficulty"] == "expert"]
                self.assertEqual(len(hard), 14)
                self.assertEqual(len(expert), 16)
                self.assertGreaterEqual(len(expert) / len(items), 0.25)
                self.assertGreaterEqual((len(hard) + len(expert)) / len(items), 0.55)
                self.assertEqual({it["template"] for it in hard}, set(HARD_IDS))
                self.assertEqual({it["template"] for it in expert}, set(EXPERT_IDS))
                self.assertEqual(len({it["template"] for it in items}), 43)

    def test_default_arguments_unchanged(self):
        sig = inspect.signature(t1.generate_items)
        self.assertEqual(sig.parameters["n"].default, 20)
        self.assertEqual(sig.parameters["seed"].default, 20261225)
        self.assertEqual(sig.parameters["lang"].default, "zh")
        self.assertIsNone(sig.parameters["categories"].default)
        items = t1.generate_items()
        self.assertEqual(len(items), 20)
        diffs = {}
        for it in items:
            diffs[it["difficulty"]] = diffs.get(it["difficulty"], 0) + 1
        self.assertEqual(diffs, {"standard": 8, "hard": 6, "expert": 6})

    def test_weighted_sampling_full_cycles(self):
        # 一轮 94 个槽位 = 38 标准×1 + 13 hard×2 + 10 expert×3；2 轮 = 188 题。
        items = t1.generate_items(188, seed=20261225, lang="zh")
        counts = {}
        for it in items:
            counts[it["template"]] = counts.get(it["template"], 0) + 1
        self.assertEqual(len(counts), 61)
        for tmpl in t1.TEMPLATES:
            if tmpl.difficulty == "expert":
                expected = 6
            elif tmpl.difficulty == "hard":
                expected = 4
            else:
                expected = 2
            self.assertEqual(counts.get(tmpl.id, 0), expected, tmpl.id)

    def test_categories_filter_keeps_weights(self):
        expected_hard = {
            "fees": {"fee_multi_trade_commission", "fee_breakeven_notional",
                     "fee_sell_net_proceeds", "fee_round_trip_net_pnl"},
            "limits": {"limit_chain_up", "limit_half_up_edge", "limit_news_cap"},
            "position": {"position_rebalance_cap", "position_two_stock_weights"},
            "metrics": {"metric_sharpe_from_prices", "metric_mdd_from_returns",
                         "metric_annualized_from_daily"},
            "news": {"news_decay_price_compound"},
            "rules": set(),
            "risk": set(),
        }
        expected_expert = {
            "fees": {"fee_sell_rebalance_proceeds", "dividend_tax_net",
                     "fee_multi_trade_net_cash"},
            "limits": {"limit_mixed_chain"},
            "position": {"fee_aware_max_shares", "position_loss_and_weight"},
            "metrics": {"metric_calmar_from_prices", "metric_sharpe_with_rf"},
            "news": {"news_decay_limit_cap"},
            "rules": set(),
            "risk": {"metric_mdd_recovery_days_from_prices"},
        }
        for cat in expected_hard:
            with self.subTest(category=cat):
                items = t1.generate_items(40, seed=20261225, lang="zh", categories=[cat])
                self.assertEqual(len(items), 40)
                self.assertTrue(all(it["category"] == cat for it in items))
                hard_ids = {it["template"] for it in items if it["difficulty"] == "hard"}
                expert_ids = {it["template"] for it in items if it["difficulty"] == "expert"}
                self.assertEqual(hard_ids, expected_hard[cat])
                self.assertEqual(expert_ids, expected_expert[cat])
                self.assertTrue(all(it["difficulty"] in ("standard", "hard", "expert")
                                    for it in items))

    def test_determinism(self):
        for lang in ("zh", "en"):
            with self.subTest(lang=lang):
                a = t1.generate_items(60, seed=20261225, lang=lang)
                b = t1.generate_items(60, seed=20261225, lang=lang)
                ja = json.dumps(a, sort_keys=True, ensure_ascii=False)
                jb = json.dumps(b, sort_keys=True, ensure_ascii=False)
                self.assertEqual(ja, jb)
                self.assertEqual(ja.encode("utf-8"), jb.encode("utf-8"))
                c = t1.generate_items(60, seed=20261226, lang=lang)
                jc = json.dumps(c, sort_keys=True, ensure_ascii=False)
                self.assertNotEqual(ja, jc)
        a = t1.generate_items(30, seed=7, lang="zh", categories=["fees", "limits"])
        b = t1.generate_items(30, seed=7, lang="zh", categories=["fees", "limits"])
        self.assertEqual(json.dumps(a, sort_keys=True, ensure_ascii=False),
                         json.dumps(b, sort_keys=True, ensure_ascii=False))

    def test_bilingual_questions_and_explanations(self):
        for tid in NON_STANDARD_IDS:
            tmpl = t1.TEMPLATES_BY_ID[tid]
            for seed in range(8):
                p = tmpl.make(np.random.default_rng(7000 + seed))
                q_zh, q_en = tmpl.zh(p), tmpl.en(p)
                e_zh, e_en = tmpl.explain(p), tmpl.explain_en(p)
                with self.subTest(template=tid, seed=seed):
                    self.assertTrue(q_zh.strip())
                    self.assertTrue(q_en.strip())
                    self.assertTrue(e_zh.strip())
                    self.assertTrue(e_en.strip())
                    self.assertNotEqual(q_zh, q_en)
                    self.assertIn("？", q_zh)
                    self.assertIn("?", q_en)
                    # 英文题干/解释不含中文；中文题干以中文句号收尾。
                    self.assertIsNone(re.search(r"[\u4e00-\u9fff]", q_en))
                    self.assertIsNone(re.search(r"[\u4e00-\u9fff]", e_en))
                    self.assertIn("。", q_zh)
                    # 题干里明确写出关键费率/公式。
                    for token in REQUIRED_IN_PROMPT[tid]:
                        self.assertIn(token, q_zh, (tid, token, q_zh))
                        self.assertIn(token, q_en, (tid, token, q_en))

    def test_render_prompt_does_not_leak_answer(self):
        num_re = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
        for lang in ("zh", "en"):
            for it in t1.generate_items(60, seed=20261225, lang=lang):
                prompt = t1.render_prompt(it)
                with self.subTest(lang=lang, id=it["id"], template=it["template"]):
                    self.assertTrue(prompt.strip())
                    self.assertNotIn("answer:", prompt.lower())
                    self.assertNotIn("答案：", prompt)
                    self.assertNotIn("答案:", prompt)
                    self.assertNotIn(it["explanation"], prompt)
                    if it["kind"] == "numeric":
                        ans = float(it["answer"])
                        toks = [float(x.replace(",", "")) for x in num_re.findall(prompt)]
                        self.assertNotIn(ans, toks)
                    else:
                        self.assertTrue(it["choices"])


# ------------------------------------------------------------
# 求解器 / 判分
# ------------------------------------------------------------

class TestSolverAndGrading(unittest.TestCase):
    def test_solver_perfect_and_empty_zero(self):
        for lang in ("zh", "en"):
            with self.subTest(lang=lang):
                items = t1.generate_items(60, seed=20261225, lang=lang)
                perfect = t1.evaluate_t1(items, [t1.solve(it) for it in items])
                empty = t1.evaluate_t1(items, [""] * len(items))
                self.assertEqual(perfect["accuracy"], 1.0)
                self.assertEqual(perfect["score"], 100.0)
                self.assertEqual(empty["accuracy"], 0.0)
                self.assertEqual(empty["score"], 0.0)
                self.assertEqual(perfect["n"], 60)
                self.assertEqual(len(perfect["rows"]), 60)

    def test_hard_and_expert_items_grading(self):
        items = t1.generate_items(60, seed=20261225, lang="zh")
        hard = [it for it in items if it["difficulty"] == "hard"]
        expert = [it for it in items if it["difficulty"] == "expert"]
        self.assertEqual(len(hard), 17)
        self.assertEqual(len(expert), 19)
        for it in hard + expert:
            with self.subTest(template=it["template"], id=it["id"]):
                g = t1.grade_item(it, t1.solve(it))
                self.assertTrue(g["correct"])
                self.assertEqual(g["score"], 1.0)
                self.assertFalse(t1.grade_item(it, "")["correct"])
                wrong = str(float(it["answer"]) + 10000.0)
                self.assertFalse(t1.grade_item(it, wrong)["correct"])


# ------------------------------------------------------------
# 压力测试
# ------------------------------------------------------------

class TestStress(unittest.TestCase):
    def test_seeds_0_to_30_n50(self):
        bad_tokens = re.compile(r"\b(?:nan|inf|infinity)\b", re.IGNORECASE)
        seeds = range(0, 31)
        for seed in seeds:
            for lang in ("zh", "en"):
                items = t1.generate_items(50, seed=seed, lang=lang)
                self.assertEqual(len(items), 50, (seed, lang))
                for it in items:
                    self.assertIn(it["difficulty"], ("standard", "hard", "expert"))
                    for key in ("question", "explanation"):
                        txt = it[key]
                        self.assertIsInstance(txt, str)
                        self.assertTrue(txt.strip(), (seed, lang, it["id"], key))
                        self.assertIsNone(bad_tokens.search(txt),
                                          (seed, lang, it["id"], key, txt))
                    ans = it["answer"]
                    if it["kind"] == "numeric":
                        self.assertTrue(math.isfinite(float(ans)),
                                        (seed, lang, it["id"], it["template"], ans))
                    else:
                        self.assertIsInstance(ans, str)
                    g = t1.grade_item(it, t1.solve(it))
                    self.assertTrue(g["correct"],
                                    (seed, lang, it["id"], it["template"], g))
                perfect = t1.evaluate_t1(items, [t1.solve(it) for it in items])
                empty = t1.evaluate_t1(items, [""] * len(items))
                self.assertEqual(perfect["accuracy"], 1.0, (seed, lang))
                self.assertEqual(empty["accuracy"], 0.0, (seed, lang))
                hard = [it for it in items if it["difficulty"] == "hard"]
                expert = [it for it in items if it["difficulty"] == "expert"]
                self.assertEqual({it["template"] for it in hard}, set(HARD_IDS))
                self.assertEqual({it["template"] for it in expert}, set(EXPERT_IDS))
                self.assertGreaterEqual(len(expert) / len(items), 0.25, (seed, lang))
                self.assertGreaterEqual((len(hard) + len(expert)) / len(items), 0.55, (seed, lang))

    def test_seeds_0_to_30_n60(self):
        bad_tokens = re.compile(r"\b(?:nan|inf|infinity)\b", re.IGNORECASE)
        for seed in range(0, 31):
            for lang in ("zh", "en"):
                items = t1.generate_items(60, seed=seed, lang=lang)
                self.assertEqual(len(items), 60, (seed, lang))
                diffs = {}
                for it in items:
                    diffs[it["difficulty"]] = diffs.get(it["difficulty"], 0) + 1
                    for key in ("question", "explanation"):
                        txt = it[key]
                        self.assertTrue(txt.strip(), (seed, lang, it["id"], key))
                        self.assertIsNone(bad_tokens.search(txt),
                                          (seed, lang, it["id"], key, txt))
                    if it["kind"] == "numeric":
                        self.assertTrue(math.isfinite(float(it["answer"])),
                                        (seed, lang, it["id"], it["template"], it["answer"]))
                    g = t1.grade_item(it, t1.solve(it))
                    self.assertTrue(g["correct"], (seed, lang, it["id"], it["template"], g))
                self.assertEqual(diffs, {"standard": 24, "hard": 17, "expert": 19},
                                 (seed, lang))
                self.assertGreaterEqual(len([it for it in items
                                              if it["difficulty"] == "expert"]) / 60, 0.25)
                self.assertGreaterEqual(len([it for it in items
                                              if it["difficulty"] != "standard"]) / 60, 0.55)
                self.assertEqual({it["template"] for it in items
                                  if it["difficulty"] == "hard"}, set(HARD_IDS))
                self.assertEqual({it["template"] for it in items
                                  if it["difficulty"] == "expert"}, set(EXPERT_IDS))
                perfect = t1.evaluate_t1(items, [t1.solve(it) for it in items])
                empty = t1.evaluate_t1(items, [""] * len(items))
                self.assertEqual(perfect["accuracy"], 1.0, (seed, lang))
                self.assertEqual(empty["accuracy"], 0.0, (seed, lang))


if __name__ == "__main__":
    unittest.main()
