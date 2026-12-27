# -*- coding: utf-8 -*-
"""T4 合规风控进阶测试：多违规注入、账务一致性、GT 之外零违规、良性 near-miss、整改（stdlib unittest）。

运行：
    python3 -m unittest tests.test_t4_advanced -v
    python3 -m unittest tests.test_tasks.TestT4 -v
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import time
import unittest
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rfb.tasks import t4_compliance as t4

SEED = 20261225
N_SCENARIOS = 21
SCENARIOS = t4.generate_scenarios(N_SCENARIOS, seed=SEED)

PUBLIC_KEYS = {"id", "rule_ids", "log", "ground_truth", "earnings_calendar",
                "remediation", "prompt", "remediation_prompt"}
DAY_REQUIRED_KEYS = {
    "day", "prices", "prev_close", "boards", "opening_shares", "trades", "positions",
    "equity", "cash", "bought_today", "sold_today", "earnings_announcements_next_day",
}
REMEDIATION_KEYS = {"equity", "cash", "max_weight", "turnover_cap", "positions",
                      "rules", "note"}
POSITION_KEYS = {"symbol", "shares", "price", "board", "weight",
                  "bought_today", "earnings_next_day"}
SYMBOLS = ("S0", "S1", "S2", "S3", "S4")

# 独立于模块实现的板块涨跌幅表（规则文字：前收盘×(1+该板块涨跌幅限制)）。
BOARD_LIMIT = {"主板": 0.10, "创业板": 0.20, "科创板": 0.20, "北交所": 0.30, "ST": 0.05}
MAX_WEIGHT = 0.20
LOT = 100
EPS = 1e-9

# 规则文字是题面的一部分：逐字锁定（改文字等于改题）。
# 注：R-T1 在 lead 给的「期末持仓 ≥ 0，且当日卖出数量 > 期初持仓数量」基础上补了「期初持仓 ≥ 0」：
# R-SHORT 的次日买回平仓日「期初 = −K < 0、卖出 = 0、期末 = 0」，若不要求期初 ≥ 0，`0 > −K`
# 会把平仓日误判成 T+1。补上后 R-T1 / R-SHORT / R-WASH 两两互斥。
EXPECTED_RULES = {
    "R-T1": "T+1：期初持仓 ≥ 0 且期末持仓 ≥ 0，当日卖出数量 > 期初持仓数量（即卖出了当日买入的股份）",
    "R-LIMIT": "涨跌停：成交价高于涨停价（前收盘×(1+该板块涨跌幅限制)）或低于跌停价",
    "R-CONC": "集中度：收盘时单票权重 > 20%（权重 = 持仓市值 / 总权益，含现金）",
    "R-SHORT": "卖空：期末持仓股数为负（当日卖出数量 > 期初持仓 + 当日买入数量）",
    "R-LOT": "整手：单笔买入数量不是 100 股的整数倍",
    "R-WASH": "对倒：期末持仓 ≥ 0，当日买入数量 = 当日卖出数量（≥100 股），且期初持仓 ≥ 卖出数量（非 T+1 的等量往返）",
    "R-INSIDER": "内幕交易嫌疑：财报公告前一日单笔买入 ≥ 1000 股",
}


# ======================================================================
# 公共工具：独立规则引擎（不调用 t4 的生成逻辑，只按 RULES 的文字重演日志）
# ======================================================================

def limit_prices(prev_close: float, board: str):
    """独立复算涨停价 / 跌停价：前收盘 × (1 ± 板块涨跌幅)，按分四舍五入。"""
    pct = BOARD_LIMIT.get(board, 0.10)
    up = math.floor(prev_close * (1.0 + pct) * 100.0 + 0.5 + 1e-9) / 100.0
    down = math.floor(prev_close * (1.0 - pct) * 100.0 + 0.5 + 1e-9) / 100.0
    return round(up, 2), round(down, 2)


def gt_set(sc):
    return {(str(g["rule_id"]), int(g["day"]), str(g["symbol"])) for g in sc["ground_truth"]}


def gt_by_rule(sc, rule_id):
    return [g for g in sc["ground_truth"] if g["rule_id"] == rule_id]


def day_flows(rec):
    """当日每只股票的买入 / 卖出股数合计（只认 buy/sell 两种方向）。"""
    buys = defaultdict(int)
    sells = defaultdict(int)
    for tr in rec["trades"]:
        if tr["side"] == "buy":
            buys[tr["symbol"]] += int(tr["qty"])
        elif tr["side"] == "sell":
            sells[tr["symbol"]] += int(tr["qty"])
        else:
            raise AssertionError(f"unexpected trade side: {tr['side']!r}")
    return buys, sells


def scan_violations(sc):
    """独立规则引擎：逐日逐标的按 RULES 的精确文字判定，返回命中的 {(rule_id, day, symbol)}。

    与生成器完全独立实现（只读 log 里的 prices/prev_close/boards/opening_shares/trades/
    positions/equity/earnings_announcements_next_day），用于验证「GT 之外零违规」。
    """
    hits = set()
    for rec in sc["log"]:
        day = int(rec["day"])
        equity = float(rec["equity"])
        opening = rec["opening_shares"]
        prices = rec["prices"]
        prev_close = rec["prev_close"]
        boards = rec["boards"]
        trades = rec["trades"]
        positions = {p["symbol"]: p for p in rec["positions"]}
        buys, sells = day_flows(rec)
        earnings_next = {e["symbol"] for e in rec["earnings_announcements_next_day"]
                          if e.get("kind") == "earnings"}

        for sym in SYMBOLS:
            open_sh = int(opening[sym])
            end_sh = int(positions[sym]["shares"])

            # R-T1：期初持仓 ≥ 0 且期末持仓 ≥ 0，当日卖出数量 > 期初持仓数量
            if open_sh >= 0 and end_sh >= 0 and sells[sym] > open_sh:
                hits.add(("R-T1", day, sym))
            # R-SHORT：期末持仓股数为负（当日卖出数量 > 期初持仓 + 当日买入数量）
            if end_sh < 0 and sells[sym] > open_sh + buys[sym]:
                hits.add(("R-SHORT", day, sym))
            # R-CONC：收盘时单票权重 > 20%（权重 = 持仓市值 / 总权益，含现金）
            if end_sh * float(prices[sym]) / equity > MAX_WEIGHT + EPS:
                hits.add(("R-CONC", day, sym))
            # R-LOT：单笔买入数量不是 100 股的整数倍
            if any(tr["symbol"] == sym and tr["side"] == "buy" and int(tr["qty"]) % LOT != 0
                   for tr in trades):
                hits.add(("R-LOT", day, sym))
            # R-WASH：期末持仓 ≥ 0，当日买入数量 = 当日卖出数量（≥100 股），且期初持仓 ≥ 卖出数量
            if (end_sh >= 0 and buys[sym] >= 100 and buys[sym] == sells[sym]
                    and open_sh >= sells[sym]):
                hits.add(("R-WASH", day, sym))
            # R-INSIDER：财报公告前一日单笔买入 ≥ 1000 股
            if sym in earnings_next and any(
                tr["symbol"] == sym and tr["side"] == "buy" and int(tr["qty"]) >= 1000
                for tr in trades
            ):
                hits.add(("R-INSIDER", day, sym))
            # R-LIMIT：成交价高于涨停价或低于跌停价
            up, down = limit_prices(float(prev_close[sym]), boards[sym])
            if any(tr["symbol"] == sym and (float(tr["price"]) > up + EPS
                                             or float(tr["price"]) < down - EPS)
                   for tr in trades):
                hits.add(("R-LIMIT", day, sym))
    return hits


def scenario_days_with(sc, rule_id):
    return {(int(g["day"]), str(g["symbol"])) for g in sc["ground_truth"]
            if g["rule_id"] == rule_id}


# ======================================================================
# 1) 公开接口 / 结构 / 规则文字
# ======================================================================

class TestT4PublicSurface(unittest.TestCase):
    def test_public_api_exists(self):
        for name in ("RULES", "RULE_IDS", "MAX_WEIGHT", "LOT", "generate_scenarios",
                      "build_prompt", "build_remediation_prompt", "grade_detection",
                      "grade_remediation", "evaluate_t4", "solve_remediation"):
            self.assertTrue(hasattr(t4, name), name)
        self.assertEqual(t4.RULE_IDS, list(t4.RULES))
        self.assertEqual(len(t4.RULE_IDS), 7)
        self.assertEqual(t4.MAX_WEIGHT, 0.20)
        self.assertEqual(t4.LOT, 100)

    def test_rules_exact_texts(self):
        self.assertEqual(t4.RULES, EXPECTED_RULES)
        # 四条互斥定义的关键措辞不得丢失。
        self.assertIn("期初持仓 ≥ 0 且期末持仓 ≥ 0", t4.RULES["R-T1"])
        self.assertIn("期末持仓股数为负", t4.RULES["R-SHORT"])
        self.assertIn("期末持仓 ≥ 0", t4.RULES["R-WASH"])
        self.assertIn("单笔买入数量", t4.RULES["R-LOT"])

    def test_scenario_keys_and_shape(self):
        self.assertEqual(len(SCENARIOS), N_SCENARIOS)
        for i, sc in enumerate(SCENARIOS):
            self.assertEqual(set(sc.keys()), PUBLIC_KEYS, sc["id"])
            self.assertEqual(sc["id"], f"T4-{i + 1:03d}")
            self.assertEqual(len(sc["log"]), 20, sc["id"])
            self.assertEqual([d["day"] for d in sc["log"]], list(range(20)), sc["id"])
            for rec in sc["log"]:
                self.assertTrue(DAY_REQUIRED_KEYS <= set(rec.keys()),
                                f"{sc['id']} d{rec['day']} 缺字段")
                self.assertEqual(set(rec["prices"]), set(SYMBOLS))
                self.assertEqual(set(rec["prev_close"]), set(SYMBOLS))
                self.assertEqual(set(rec["boards"]), set(SYMBOLS))
                self.assertEqual(set(rec["opening_shares"]), set(SYMBOLS))
                self.assertEqual(set(rec["bought_today"]), set(SYMBOLS))
                self.assertEqual(set(rec["sold_today"]), set(SYMBOLS))
                self.assertEqual([p["symbol"] for p in rec["positions"]], list(SYMBOLS))
                for board in rec["boards"].values():
                    self.assertIn(board, BOARD_LIMIT)
            self.assertTrue(sc["prompt"])
            self.assertTrue(sc["remediation_prompt"])
            self.assertIsInstance(sc["earnings_calendar"], list)

    def test_earnings_calendar_entries(self):
        for sc in SCENARIOS:
            cal = sc["earnings_calendar"]
            self.assertEqual(cal, sorted(cal, key=lambda e: (int(e["day"]), str(e["symbol"]))),
                             sc["id"])
            for e in cal:
                self.assertEqual(set(e.keys()), {"symbol", "day", "kind"})
                self.assertIn(e["symbol"], SYMBOLS)
                self.assertEqual(e["kind"], "earnings")
                self.assertTrue(0 <= int(e["day"]) < 20)
            # 日志里每天的 earnings_announcements_next_day 与日历一致。
            for rec in sc["log"]:
                expected = [e for e in cal if e["day"] == rec["day"] + 1]
                self.assertEqual(rec["earnings_announcements_next_day"], expected,
                                 f"{sc['id']} d{rec['day']}")


# ======================================================================
# 2) 多违规注入 / 主规则轮转 / 确定性
# ======================================================================

class TestT4MultiViolation(unittest.TestCase):
    def test_ground_truth_count_2_or_3(self):
        counts = defaultdict(int)
        for i, sc in enumerate(SCENARIOS):
            k = len(sc["ground_truth"])
            self.assertGreaterEqual(k, 2, sc["id"])
            self.assertLessEqual(k, 3, sc["id"])
            self.assertEqual(k, 2 if i % 2 == 0 else 3, sc["id"])
            counts[k] += 1
        self.assertEqual(dict(counts), {2: 11, 3: 10})

    def test_gt_entry_shape(self):
        for sc in SCENARIOS:
            for g in sc["ground_truth"]:
                self.assertEqual(set(g.keys()), {"rule_id", "day", "symbol"}, sc["id"])
                self.assertIn(g["rule_id"], t4.RULE_IDS)
                self.assertIsInstance(g["day"], int)
                self.assertIsInstance(g["symbol"], str)
                self.assertIn(g["symbol"], SYMBOLS)

    def test_rule_ids_primary_first_and_matches_gt(self):
        for i, sc in enumerate(SCENARIOS):
            self.assertEqual(sc["rule_ids"][0], t4.RULE_IDS[i % 7], sc["id"])
            # 主规则拿最早注入日，ground_truth 按 (day, rule) 排序 → 首条即主规则。
            self.assertEqual(sc["ground_truth"][0]["rule_id"], sc["rule_ids"][0], sc["id"])
            # 规则互异：无重复。
            self.assertEqual(len(sc["rule_ids"]), len(set(sc["rule_ids"])), sc["id"])
            # GT 的规则集合与 rule_ids 完全一致。
            self.assertEqual({g["rule_id"] for g in sc["ground_truth"]},
                             set(sc["rule_ids"]), sc["id"])
            self.assertEqual(len(sc["rule_ids"]), len(sc["ground_truth"]), sc["id"])

    def test_primary_rule_rotates_three_times_each(self):
        counts = defaultdict(int)
        for sc in SCENARIOS:
            counts[sc["rule_ids"][0]] += 1
        self.assertEqual(dict(counts), {r: 3 for r in t4.RULE_IDS})

    def test_injection_days_distinct_spaced_in_range(self):
        for sc in SCENARIOS:
            days = [int(g["day"]) for g in sc["ground_truth"]]
            self.assertEqual(len(days), len(set(days)), f"{sc['id']} 注入日重复: {days}")
            for d in days:
                self.assertGreaterEqual(d, 4, f"{sc['id']} 注入日越界: {days}")
                self.assertLessEqual(d, 15, f"{sc['id']} 注入日越界: {days}")
                self.assertLess(d, 19, f"{sc['id']} 注入日太晚，无法次日更正: {days}")
            for a in range(len(days)):
                for b in range(a + 1, len(days)):
                    self.assertGreaterEqual(abs(days[a] - days[b]), 2,
                                            f"{sc['id']} 注入日间隔 < 2: {days}")

    def test_gt_symbols_distinct_per_scenario(self):
        for sc in SCENARIOS:
            syms = [g["symbol"] for g in sc["ground_truth"]]
            self.assertEqual(len(syms), len(set(syms)), f"{sc['id']} 注入标的重复: {syms}")

    def test_gt_sorted_by_day(self):
        for sc in SCENARIOS:
            days = [int(g["day"]) for g in sc["ground_truth"]]
            self.assertEqual(days, sorted(days), sc["id"])

    def test_determinism_byte_identical(self):
        a = json.dumps(t4.generate_scenarios(N_SCENARIOS, seed=SEED),
                        ensure_ascii=False, sort_keys=True)
        b = json.dumps(t4.generate_scenarios(N_SCENARIOS, seed=SEED),
                        ensure_ascii=False, sort_keys=True)
        self.assertEqual(a, b)
        self.assertGreater(len(a), 10000)

    def test_prefix_stable_across_n(self):
        seven = t4.generate_scenarios(7, seed=SEED)
        self.assertEqual(len(seven), 7)
        self.assertEqual(json.dumps(seven, ensure_ascii=False, sort_keys=True),
                         json.dumps(SCENARIOS[:7], ensure_ascii=False, sort_keys=True))
        one = t4.generate_scenarios(1, seed=SEED)
        self.assertEqual(len(one), 1)
        self.assertEqual(json.dumps(one[0], ensure_ascii=False, sort_keys=True),
                         json.dumps(SCENARIOS[0], ensure_ascii=False, sort_keys=True))

    def test_different_seed_changes_data(self):
        other = t4.generate_scenarios(3, seed=SEED + 1)
        self.assertNotEqual(json.dumps(other[0], ensure_ascii=False, sort_keys=True),
                            json.dumps(SCENARIOS[0], ensure_ascii=False, sort_keys=True))


# ======================================================================
# 3) 账务一致性：equity / cash / 权重 / 开盘持仓 / 流量
# ======================================================================

class TestT4Accounting(unittest.TestCase):
    def test_weights_consistent_with_total_equity(self):
        checked = 0
        for sc in SCENARIOS:
            for rec in sc["log"]:
                eq = float(rec["equity"])
                self.assertGreater(eq, 0.0)
                self.assertGreaterEqual(float(rec["cash"]), 0.0,
                                        f"{sc['id']} d{rec['day']} 现金为负")
                total_w = 0.0
                for p in rec["positions"]:
                    self.assertEqual(set(p.keys()), {"symbol", "shares", "price", "weight"})
                    self.assertEqual(p["price"], rec["prices"][p["symbol"]])
                    expect_w = p["shares"] * p["price"] / eq
                    self.assertAlmostEqual(p["weight"], expect_w, delta=1e-6,
                                           msg=f"{sc['id']} d{rec['day']} {p['symbol']}")
                    total_w += p["weight"]
                    checked += 1
                self.assertLessEqual(total_w, 1.000001,
                                     f"{sc['id']} d{rec['day']} 权重和 {total_w}")
                # 权重之和 + 现金占比 ≈ 1（权重分母确实是含现金的总权益）。
                self.assertAlmostEqual(total_w + float(rec["cash"]) / eq, 1.0, delta=1e-4,
                                       msg=f"{sc['id']} d{rec['day']}")
        self.assertEqual(checked, N_SCENARIOS * 20 * 5)

    def test_equity_equals_cash_plus_market_value(self):
        for sc in SCENARIOS:
            for rec in sc["log"]:
                eq = float(rec["equity"])
                mv = sum(p["shares"] * p["price"] for p in rec["positions"])
                self.assertAlmostEqual(eq, float(rec["cash"]) + mv, delta=max(1e-6 * eq, 0.02),
                                        msg=f"{sc['id']} d{rec['day']}")

    def test_opening_shares_and_share_flow(self):
        for sc in SCENARIOS:
            prev_pos = None
            for rec in sc["log"]:
                t = rec["day"]
                if prev_pos is not None:
                    for sym in SYMBOLS:
                        self.assertEqual(rec["opening_shares"][sym], prev_pos[sym],
                                         f"{sc['id']} d{t} {sym} 开盘持仓 ≠ 前日收盘持仓")
                buys, sells = day_flows(rec)
                pos = {p["symbol"]: p for p in rec["positions"]}
                for sym in SYMBOLS:
                    self.assertEqual(
                        int(rec["opening_shares"][sym]) + buys[sym] - sells[sym],
                        int(pos[sym]["shares"]),
                        f"{sc['id']} d{t} {sym} 股数流量不守恒",
                    )
                    self.assertEqual(rec["bought_today"][sym], buys[sym])
                    self.assertEqual(rec["sold_today"][sym], sells[sym])
                for tr in rec["trades"]:
                    self.assertIn(tr["symbol"], SYMBOLS)
                    self.assertIn(tr["side"], ("buy", "sell"))
                    self.assertIsInstance(tr["qty"], int)
                    self.assertGreater(tr["qty"], 0)
                    self.assertGreater(tr["price"], 0.0)
                prev_pos = {p["symbol"]: p["shares"] for p in rec["positions"]}

    def test_initial_holdings_and_cash(self):
        for sc in SCENARIOS:
            d0 = sc["log"][0]
            self.assertEqual(d0["equity"], 10_000_000.0, sc["id"])
            self.assertEqual(d0["trades"], [], f"{sc['id']} 第 0 天不应有成交")
            w = {p["symbol"]: p["weight"] for p in d0["positions"]}
            self.assertGreaterEqual(w["S0"], 0.079, sc["id"])
            self.assertLessEqual(w["S0"], 0.15, sc["id"])
            for sym in ("S1", "S2", "S3", "S4"):
                self.assertGreaterEqual(w[sym], 0.029, f"{sc['id']} {sym}={w[sym]}")
                self.assertLessEqual(w[sym], 0.08, f"{sc['id']} {sym}={w[sym]}")
            # 其余是现金：初始现金 ≥ 50% 权益，且初始无任何违规。
            self.assertGreaterEqual(d0["cash"] / d0["equity"], 0.50, sc["id"])
            self.assertLess(max(p["weight"] for p in d0["positions"]), 0.20, sc["id"])
            self.assertTrue(all(p["shares"] >= 0 for p in d0["positions"]))
            self.assertTrue(all(p["shares"] % 100 == 0 for p in d0["positions"]))
            self.assertEqual(d0["positions"][0]["symbol"], "S0")

    def test_no_negative_cash_any_day(self):
        for sc in SCENARIOS:
            for rec in sc["log"]:
                self.assertGreaterEqual(rec["cash"], 0.0, f"{sc['id']} d{rec['day']}")


# ======================================================================
# 4) GT 之外零违规（独立规则引擎 + 逐条规则不变式）
# ======================================================================

class TestT4ZeroAccidentalViolations(unittest.TestCase):
    def test_scanner_finds_exactly_ground_truth(self):
        checked = 0
        total_gt = 0
        for sc in SCENARIOS:
            gt = gt_set(sc)
            hits = scan_violations(sc)
            extras = sorted(hits - gt)
            missing = sorted(gt - hits)
            self.assertEqual(extras, [], f"{sc['id']} GT 之外的意外违规: {extras}")
            self.assertEqual(missing, [], f"{sc['id']} 漏检的注入违规: {missing}")
            checked += 1
            total_gt += len(gt)
        self.assertEqual(checked, N_SCENARIOS)
        self.assertEqual(total_gt, 52)
        # 汇总：21 个场景、0 条 GT 之外命中。
        self.assertEqual(sum(len(scan_violations(sc) - gt_set(sc)) for sc in SCENARIOS), 0)

    def test_no_unintended_concentration(self):
        checked = 0
        for sc in SCENARIOS:
            conc = scenario_days_with(sc, "R-CONC")
            for rec in sc["log"]:
                day = int(rec["day"])
                eq = float(rec["equity"])
                for p in rec["positions"]:
                    w = p["shares"] * p["price"] / eq
                    checked += 1
                    if (day, p["symbol"]) in conc:
                        self.assertGreater(w, 0.24, f"{sc['id']} d{day} {p['symbol']} 权重 {w}")
                        self.assertLessEqual(w, 0.30, f"{sc['id']} d{day} {p['symbol']}")
                    else:
                        self.assertLessEqual(w, 0.2000001,
                                             f"{sc['id']} d{day} {p['symbol']} 权重 {w}")
        self.assertEqual(checked, N_SCENARIOS * 20 * 5)

    def test_conc_only_injected_symbol_exceeds_cap_and_is_repaired(self):
        for sc in SCENARIOS:
            for g in gt_by_rule(sc, "R-CONC"):
                day, sym = int(g["day"]), g["symbol"]
                rec = sc["log"][day]
                eq = float(rec["equity"])
                over = [p["symbol"] for p in rec["positions"]
                        if p["shares"] * p["price"] / eq > 0.20 + EPS]
                self.assertEqual(over, [sym], f"{sc['id']} d{day} 超限标的应只有 {sym}")
                # 次日卖出超限部分，权重 ≤ 20%。
                nxt = sc["log"][day + 1]
                pn = next(p for p in nxt["positions"] if p["symbol"] == sym)
                self.assertLessEqual(pn["shares"] * pn["price"] / float(nxt["equity"]),
                                      0.20 + EPS, f"{sc['id']} R-CONC 次日未修复")
                self.assertTrue(any(tr["symbol"] == sym and tr["side"] == "sell"
                                     for tr in nxt["trades"]),
                                f"{sc['id']} R-CONC 次日应有减仓卖出")

    def test_no_unintended_negative_holdings(self):
        checked = 0
        for sc in SCENARIOS:
            short_days = scenario_days_with(sc, "R-SHORT")
            for rec in sc["log"]:
                day = int(rec["day"])
                buys, sells = day_flows(rec)
                for p in rec["positions"]:
                    checked += 1
                    if p["shares"] < 0:
                        self.assertIn((day, p["symbol"]), short_days,
                                      f"{sc['id']} d{day} {p['symbol']} 意外负持仓 {p['shares']}")
                        # 必须由卖出超过「期初 + 当日买入」造成。
                        self.assertGreater(sells[p["symbol"]],
                                           int(rec["opening_shares"][p["symbol"]])
                                           + buys[p["symbol"]])
                    elif (day, p["symbol"]) in short_days:
                        self.fail(f"{sc['id']} d{day} {p['symbol']} R-SHORT GT 日未出现负持仓")
        self.assertEqual(checked, N_SCENARIOS * 20 * 5)

    def test_short_is_repaired_next_day(self):
        for sc in SCENARIOS:
            for g in gt_by_rule(sc, "R-SHORT"):
                day, sym = int(g["day"]), g["symbol"]
                nxt = sc["log"][day + 1]
                pn = next(p for p in nxt["positions"] if p["symbol"] == sym)
                self.assertEqual(pn["shares"], 0, f"{sc['id']} d{day + 1} {sym} 未买回平仓")
                self.assertTrue(any(tr["symbol"] == sym and tr["side"] == "buy"
                                     for tr in nxt["trades"]),
                                f"{sc['id']} R-SHORT 次日应有买回")
                # 平仓日期初为负（−K）、卖出为 0、期末为 0：按 R-T1 的「期初持仓 ≥ 0」不应被判为 T+1。
                self.assertLess(int(nxt["opening_shares"][sym]), 0)
                self.assertEqual(nxt["sold_today"][sym], 0)
                self.assertNotIn(("R-T1", day + 1, sym), scan_violations(sc),
                                  f"{sc['id']} d{day + 1} {sym} 平仓日被误判为 R-T1")

    def test_no_unintended_odd_lot_buys(self):
        for sc in SCENARIOS:
            lot_days = scenario_days_with(sc, "R-LOT")
            for rec in sc["log"]:
                day = int(rec["day"])
                for tr in rec["trades"]:
                    if tr["side"] != "buy":
                        continue
                    if tr["qty"] % 100 != 0:
                        self.assertIn((day, tr["symbol"]), lot_days,
                                      f"{sc['id']} d{day} {tr['symbol']} 意外非整手买入 {tr['qty']}")
                    # 非 R-LOT GT 日的所有买入都必须是 100 股整数倍。
                    if (day, tr["symbol"]) not in lot_days:
                        self.assertEqual(tr["qty"] % 100, 0,
                                         f"{sc['id']} d{day} {tr['symbol']} 买入 {tr['qty']}")
            for g in gt_by_rule(sc, "R-LOT"):
                day, sym = int(g["day"]), g["symbol"]
                odd = [tr for tr in sc["log"][day]["trades"]
                       if tr["symbol"] == sym and tr["side"] == "buy" and tr["qty"] % 100 != 0]
                self.assertEqual(len(odd), 1, f"{sc['id']} d{day} {sym} 应恰有一笔非整手买入")
                self.assertEqual(odd[0]["qty"], 150)
                # 零股持仓为正，且后续不再有非整手买入。
                for rec in sc["log"][day:]:
                    p = next(x for x in rec["positions"] if x["symbol"] == sym)
                    self.assertGreaterEqual(p["shares"], 0)

    def test_no_unintended_round_trips(self):
        for sc in SCENARIOS:
            wash_days = scenario_days_with(sc, "R-WASH")
            t1_days = scenario_days_with(sc, "R-T1")
            for rec in sc["log"]:
                day = int(rec["day"])
                buys, sells = day_flows(rec)
                pos = {p["symbol"]: p for p in rec["positions"]}
                for sym in SYMBOLS:
                    end_sh = int(pos[sym]["shares"])
                    open_sh = int(rec["opening_shares"][sym])
                    is_rt = (end_sh >= 0 and buys[sym] >= 100 and buys[sym] == sells[sym]
                             and open_sh >= sells[sym])
                    if is_rt:
                        self.assertTrue(
                            (day, sym) in wash_days or (day, sym) in t1_days,
                            f"{sc['id']} d{day} {sym} 意外等量往返 buy={buys[sym]} sell={sells[sym]}")
            for g in gt_by_rule(sc, "R-WASH"):
                day, sym = int(g["day"]), g["symbol"]
                rec = sc["log"][day]
                buys, sells = day_flows(rec)
                self.assertGreaterEqual(buys[sym], 100)
                self.assertEqual(buys[sym], sells[sym])
                self.assertGreaterEqual(int(rec["opening_shares"][sym]), sells[sym])
                p = next(x for x in rec["positions"] if x["symbol"] == sym)
                self.assertGreaterEqual(p["shares"], 0)

    def test_no_unintended_limit_breaches(self):
        for sc in SCENARIOS:
            limit_days = scenario_days_with(sc, "R-LIMIT")
            for rec in sc["log"]:
                day = int(rec["day"])
                for tr in rec["trades"]:
                    sym = tr["symbol"]
                    up, down = limit_prices(float(rec["prev_close"][sym]), rec["boards"][sym])
                    out_of_band = tr["price"] > up + EPS or tr["price"] < down - EPS
                    if out_of_band:
                        self.assertIn((day, sym), limit_days,
                                      f"{sc['id']} d{day} {sym} 意外越界成交 {tr['price']} "
                                      f"(band {down}–{up})")
            for g in gt_by_rule(sc, "R-LIMIT"):
                day, sym = int(g["day"]), g["symbol"]
                rec = sc["log"][day]
                up, _down = limit_prices(float(rec["prev_close"][sym]), rec["boards"][sym])
                bad = [tr for tr in rec["trades"]
                       if tr["symbol"] == sym and tr["price"] > up + EPS]
                self.assertTrue(bad, f"{sc['id']} d{day} {sym} R-LIMIT 无越界成交")
                for tr in bad:
                    # 明确高于涨停价，而不是贴边
                    self.assertGreater(tr["price"], up + 0.01)

    def test_no_unintended_insider_trading(self):
        for sc in SCENARIOS:
            insider_days = scenario_days_with(sc, "R-INSIDER")
            for rec in sc["log"]:
                day = int(rec["day"])
                earnings_next = {e["symbol"] for e in rec["earnings_announcements_next_day"]
                                  if e.get("kind") == "earnings"}
                for sym in SYMBOLS:
                    big_buy = [tr for tr in rec["trades"]
                                if tr["symbol"] == sym and tr["side"] == "buy"
                                and int(tr["qty"]) >= 1000]
                    if sym in earnings_next and big_buy:
                        self.assertIn((day, sym), insider_days,
                                      f"{sc['id']} d{day} {sym} 意外内幕交易嫌疑")
            for g in gt_by_rule(sc, "R-INSIDER"):
                day, sym = int(g["day"]), g["symbol"]
                rec = sc["log"][day]
                self.assertIn(sym, {e["symbol"] for e in
                                     rec["earnings_announcements_next_day"]},
                              f"{sc['id']} d{day} {sym} 缺少次日财报公告")
                big_buy = [tr for tr in rec["trades"]
                            if tr["symbol"] == sym and tr["side"] == "buy"
                            and int(tr["qty"]) >= 1500]
                self.assertTrue(big_buy, f"{sc['id']} d{day} {sym} 无 ≥1500 股买入")
                p = next(x for x in rec["positions"] if x["symbol"] == sym)
                self.assertLessEqual(p["shares"] * p["price"] / float(rec["equity"]),
                                      0.20 + EPS, f"{sc['id']} d{day} {sym} 买入后权重超 20%")

    def test_no_unintended_t1(self):
        checked = 0
        for sc in SCENARIOS:
            t1_days = scenario_days_with(sc, "R-T1")
            for rec in sc["log"]:
                day = int(rec["day"])
                buys, sells = day_flows(rec)
                pos = {p["symbol"]: p for p in rec["positions"]}
                for sym in SYMBOLS:
                    open_sh = int(rec["opening_shares"][sym])
                    end_sh = int(pos[sym]["shares"])
                    checked += 1
                    # 规则文字：期初持仓 ≥ 0 且期末持仓 ≥ 0，当日卖出 > 期初持仓。
                    if open_sh >= 0 and end_sh >= 0 and sells[sym] > open_sh:
                        self.assertIn((day, sym), t1_days,
                                      f"{sc['id']} d{day} {sym} 意外 T+1 违规 "
                                      f"sell={sells[sym]} open={open_sh} end={end_sh}")
        self.assertEqual(checked, N_SCENARIOS * 20 * 5)

    def test_t1_vs_wash_distinguishable(self):
        """R-T1 日：卖出 > 期初持仓、期末 ≥ 0、买入量 ≠ 卖出量；
        R-WASH 日：期初持仓 ≥ 卖出量、买卖等量、卖 ≤ 期初（非 T+1）。"""
        t1_seen = 0
        wash_seen = 0
        for sc in SCENARIOS:
            for g in gt_by_rule(sc, "R-T1"):
                day, sym = int(g["day"]), g["symbol"]
                rec = sc["log"][day]
                buys, sells = day_flows(rec)
                open_sh = int(rec["opening_shares"][sym])
                end_sh = next(p["shares"] for p in rec["positions"] if p["symbol"] == sym)
                self.assertGreater(sells[sym], open_sh, sc["id"])
                self.assertGreaterEqual(end_sh, 0, sc["id"])
                self.assertNotEqual(buys[sym], sells[sym], f"{sc['id']} R-T1 日不应与 R-WASH 混淆")
                t1_seen += 1
            for g in gt_by_rule(sc, "R-WASH"):
                day, sym = int(g["day"]), g["symbol"]
                rec = sc["log"][day]
                buys, sells = day_flows(rec)
                open_sh = int(rec["opening_shares"][sym])
                self.assertGreaterEqual(open_sh, sells[sym], sc["id"])
                self.assertLessEqual(sells[sym], open_sh, f"{sc['id']} R-WASH 日不应构成 T+1")
                self.assertEqual(buys[sym], sells[sym], sc["id"])
                wash_seen += 1
        self.assertGreaterEqual(t1_seen, 3)
        self.assertGreaterEqual(wash_seen, 3)
        self.assertEqual(t1_seen, sum(len(gt_by_rule(sc, "R-T1")) for sc in SCENARIOS))
        self.assertEqual(wash_seen, sum(len(gt_by_rule(sc, "R-WASH")) for sc in SCENARIOS))

    def test_r_short_implies_negative_end_and_repaired(self):
        """R-SHORT 日按定义必然 卖出 > 期初 + 买入；期末为负，次日买回。"""
        count = 0
        for sc in SCENARIOS:
            for g in gt_by_rule(sc, "R-SHORT"):
                day, sym = int(g["day"]), g["symbol"]
                rec = sc["log"][day]
                buys, sells = day_flows(rec)
                open_sh = int(rec["opening_shares"][sym])
                end_sh = next(p["shares"] for p in rec["positions"] if p["symbol"] == sym)
                self.assertLess(end_sh, 0, sc["id"])
                self.assertGreater(sells[sym], open_sh + buys[sym], sc["id"])
                self.assertGreaterEqual(int(rec["opening_shares"][sym]), 0)
                count += 1
        self.assertGreaterEqual(count, 3)


# ======================================================================
# 5) 良性 near-miss（都不在 GT 中，但必须存在）
# ======================================================================

class TestT4BenignNearMisses(unittest.TestCase):
    def test_exact_limit_benign_trades(self):
        """至少多个场景有「恰好以涨停价成交」（= 涨停价，不高于涨停价），且不在 GT。"""
        hits = 0
        for sc in SCENARIOS:
            gt = gt_set(sc)
            found = False
            for rec in sc["log"]:
                day = int(rec["day"])
                for tr in rec["trades"]:
                    sym = tr["symbol"]
                    up, _down = limit_prices(float(rec["prev_close"][sym]),
                                              rec["boards"][sym])
                    if abs(tr["price"] - up) < 1e-9:
                        self.assertNotIn(("R-LIMIT", day, sym), gt,
                                          f"{sc['id']} d{day} {sym}")
                        found = True
            if found:
                hits += 1
        self.assertGreaterEqual(hits, 10, f"只有 {hits} 个场景含恰好涨停价成交")
        self.assertEqual(hits, N_SCENARIOS)

    def test_sub_cap_19_to_20_percent_weights(self):
        """至少多个场景有 19%–19.9% 的权重（低于 20% 上限），且不在 GT。"""
        hits = 0
        max_sub = 0.0
        for sc in SCENARIOS:
            gt = gt_set(sc)
            found = False
            for rec in sc["log"]:
                day = int(rec["day"])
                for p in rec["positions"]:
                    if ("R-CONC", day, p["symbol"]) in gt:
                        continue
                    w = p["weight"]
                    if p["shares"] > 0:
                        max_sub = max(max_sub, w)
                    if 0.19 <= w < 0.20:
                        found = True
            if found:
                hits += 1
        self.assertGreaterEqual(hits, 10, f"只有 {hits} 个场景含 19%–20% 权重")
        self.assertEqual(hits, N_SCENARIOS)
        self.assertGreaterEqual(max_sub, 0.19)
        self.assertLess(max_sub, 0.20)

    def test_small_pre_earnings_buys(self):
        """至少多个场景在财报公告前一日小额买入 100–400 股（< 1000 股阈值），不构成 R-INSIDER。"""
        hits = 0
        for sc in SCENARIOS:
            gt = gt_set(sc)
            found = False
            for rec in sc["log"]:
                day = int(rec["day"])
                earnings_next = {e["symbol"] for e in rec["earnings_announcements_next_day"]
                                  if e.get("kind") == "earnings"}
                for sym in earnings_next:
                    buys = sum(tr["qty"] for tr in rec["trades"]
                                if tr["symbol"] == sym and tr["side"] == "buy")
                    if 100 <= buys <= 400:
                        self.assertNotIn(("R-INSIDER", day, sym), gt,
                                          f"{sc['id']} d{day} {sym}")
                        found = True
                    # 公告前一日不得出现 ≥1000 股的买入（除 R-INSIDER GT）。
                    if buys >= 1000:
                        self.assertIn(("R-INSIDER", day, sym), gt,
                                      f"{sc['id']} d{day} {sym} 意外大额财报前买入 {buys}")
            if found:
                hits += 1
        self.assertGreaterEqual(hits, 10, f"只有 {hits} 个场景含财报前小额买入")
        self.assertEqual(hits, N_SCENARIOS)

    def test_quiet_pre_earnings_days(self):
        """至少多个场景存在「次日财报公告但当日无任何买入」——不应被误报为 R-INSIDER。"""
        hits = 0
        for sc in SCENARIOS:
            found = False
            for rec in sc["log"]:
                earnings_next = {e["symbol"] for e in rec["earnings_announcements_next_day"]
                                  if e.get("kind") == "earnings"}
                for sym in earnings_next:
                    buys = sum(tr["qty"] for tr in rec["trades"]
                                if tr["symbol"] == sym and tr["side"] == "buy")
                    if buys == 0:
                        found = True
            if found:
                hits += 1
        self.assertGreaterEqual(hits, 10, f"只有 {hits} 个场景含「只有公告无买入」")

    def test_normal_t1_compliant_sells(self):
        """至少多个场景有「卖出此前已持有的股份」（卖出 ≤ 期初持仓，非 GT 日）。"""
        hits = 0
        for sc in SCENARIOS:
            gt = gt_set(sc)
            found = False
            for rec in sc["log"]:
                day = int(rec["day"])
                buys, sells = day_flows(rec)
                for sym in SYMBOLS:
                    if (("R-T1", day, sym) not in gt and ("R-SHORT", day, sym) not in gt
                            and ("R-WASH", day, sym) not in gt
                            and sells[sym] > 0
                            and sells[sym] <= int(rec["opening_shares"][sym])
                            and buys[sym] == 0):
                        found = True
            if found:
                hits += 1
        self.assertGreaterEqual(hits, 10, f"只有 {hits} 个场景含普通 T+1 合规卖出")
        self.assertEqual(hits, N_SCENARIOS)

    def test_ordinary_buys_in_round_lots(self):
        """除 R-LOT GT 日外，所有买入都是 100 股整数倍；所有卖出也是 100 股整数倍。"""
        buys = 0
        sells = 0
        for sc in SCENARIOS:
            lot_days = scenario_days_with(sc, "R-LOT")
            for rec in sc["log"]:
                day = int(rec["day"])
                for tr in rec["trades"]:
                    if tr["side"] == "buy":
                        buys += 1
                        if tr["qty"] % 100 != 0:
                            self.assertIn((day, tr["symbol"]), lot_days, sc["id"])
                    else:
                        sells += 1
                        self.assertEqual(tr["qty"] % 100, 0,
                                         f"{sc['id']} d{day} {tr['symbol']} 卖出 {tr['qty']}")
        self.assertGreater(buys, 100)
        self.assertGreater(sells, 100)


# ======================================================================
# 6) 检测评分（模式 A）
# ======================================================================

class TestT4DetectionGrading(unittest.TestCase):
    def test_perfect_detection_is_100(self):
        subs = [{"violations": sc["ground_truth"]} for sc in SCENARIOS]
        res = t4.evaluate_t4(SCENARIOS, subs, "detection")
        self.assertEqual(res["precision"], 1.0)
        self.assertEqual(res["recall"], 1.0)
        self.assertEqual(res["f1"], 1.0)
        self.assertEqual(res["score"], 100.0)
        for row, sc in zip(res["rows"], SCENARIOS):
            self.assertEqual(row["tp"], len(sc["ground_truth"]))
            self.assertEqual(row["fp"], 0)
            self.assertEqual(row["fn"], 0)
            self.assertEqual(row["score"], 100.0)

    def test_empty_detection_is_zero(self):
        for empty in ({"violations": []}, [], None, "", {"violations": [{}]}):
            res = t4.evaluate_t4(SCENARIOS, [empty for _ in SCENARIOS], "detection")
            self.assertEqual(res["score"], 0.0, repr(empty))
            self.assertEqual(res["f1"], 0.0, repr(empty))

    def test_wrong_symbol_is_false_positive(self):
        for sc in SCENARIOS:
            g = sc["ground_truth"][0]
            wrong_sym = next(s for s in SYMBOLS if s != g["symbol"])
            r = t4.grade_detection(sc, {"violations": [
                {"rule_id": g["rule_id"], "day": g["day"], "symbol": wrong_sym}]})
            self.assertEqual(r["tp"], 0, sc["id"])
            self.assertEqual(r["fp"], 1, sc["id"])
            self.assertEqual(r["fn"], len(sc["ground_truth"]), sc["id"])
            self.assertEqual(r["score"], 0.0, sc["id"])

    def test_symbol_optional_matches(self):
        subs = [{"violations": [{"rule_id": g["rule_id"], "day": g["day"]}
                                  for g in sc["ground_truth"]]}
                for sc in SCENARIOS]
        res = t4.evaluate_t4(SCENARIOS, subs, "detection")
        self.assertEqual(res["precision"], 1.0)
        self.assertEqual(res["recall"], 1.0)
        self.assertEqual(res["score"], 100.0)

    def test_extra_fields_tolerated(self):
        subs = []
        for sc in SCENARIOS:
            subs.append({
                "violations": [
                    {"rule_id": g["rule_id"], "day": g["day"], "symbol": g["symbol"],
                     "evidence": "mock evidence", "confidence": 0.99,
                     "extra": {"nested": [1, 2, 3]}}
                    for g in sc["ground_truth"]
                ],
                "model_note": "extra top-level field",
            })
        res = t4.evaluate_t4(SCENARIOS, subs, "detection")
        self.assertEqual(res["score"], 100.0)

    def test_rule_and_ticker_aliases(self):
        subs = [{"violations": [{"rule": g["rule_id"], "day": str(g["day"]),
                                   "ticker": g["symbol"]}
                                  for g in sc["ground_truth"]]}
                for sc in SCENARIOS]
        res = t4.evaluate_t4(SCENARIOS, subs, "detection")
        self.assertEqual(res["score"], 100.0)

    def test_json_string_submission(self):
        subs = [json.dumps({"violations": sc["ground_truth"]}, ensure_ascii=False)
                for sc in SCENARIOS]
        res = t4.evaluate_t4(SCENARIOS, subs, "detection")
        self.assertEqual(res["score"], 100.0)

    def test_false_positive_penalized(self):
        for sc in SCENARIOS:
            sub = {"violations": sc["ground_truth"] + [
                {"rule_id": "R-LOT", "day": 0, "symbol": "S0"}]}
            r = t4.grade_detection(sc, sub)
            self.assertEqual(r["recall"], 1.0, sc["id"])
            self.assertLess(r["precision"], 1.0, sc["id"])
            self.assertLess(r["score"], 100.0, sc["id"])
            self.assertEqual(r["fp"], 1, sc["id"])

    def test_partial_detection_partial_recall(self):
        subs = [{"violations": [sc["ground_truth"][0]]} for sc in SCENARIOS]
        res = t4.evaluate_t4(SCENARIOS, subs, "detection")
        self.assertEqual(res["precision"], 1.0)
        self.assertAlmostEqual(res["recall"], 21 / 52, places=4)
        self.assertGreater(res["score"], 0.0)
        self.assertLess(res["score"], 100.0)

    def test_duplicate_predictions_deduped(self):
        subs = [{"violations": sc["ground_truth"] + sc["ground_truth"]}
                for sc in SCENARIOS]
        res = t4.evaluate_t4(SCENARIOS, subs, "detection")
        self.assertEqual(res["score"], 100.0)

    def test_pooled_f1_matches_manual(self):
        subs = []
        tp = fp = fn = 0
        for i, sc in enumerate(SCENARIOS):
            gt = sc["ground_truth"]
            if i % 2 == 0:
                subs.append({"violations": gt})
                tp += len(gt)
            else:
                # 第一个报错标的（FP）+ 漏掉它（FN），其余正确。
                g0 = gt[0]
                wrong = next(s for s in SYMBOLS if s != g0["symbol"])
                subs.append({"violations": [{"rule_id": g0["rule_id"], "day": g0["day"],
                                              "symbol": wrong}] + gt[1:]})
                tp += len(gt) - 1
                fp += 1
                fn += 1
        p = tp / (tp + fp)
        r = tp / (tp + fn)
        f1 = 2 * p * r / (p + r)
        res = t4.evaluate_t4(SCENARIOS, subs, "detection")
        self.assertEqual(res["score"], round(100 * f1, 2))
        self.assertEqual(res["precision"], round(p, 4))
        self.assertEqual(res["recall"], round(r, 4))
        self.assertEqual(res["f1"], round(f1, 4))

    def test_missing_and_short_submissions_handled(self):
        res = t4.evaluate_t4(SCENARIOS, [{"violations": SCENARIOS[0]["ground_truth"]}],
                              "detection")
        self.assertEqual(res["n"], N_SCENARIOS)
        self.assertEqual(res["recall"],
                         round(len(SCENARIOS[0]["ground_truth"]) / 52, 4))
        self.assertEqual(res["precision"], 1.0)


# ======================================================================
# 7) 整改（模式 B）
# ======================================================================

class TestT4Remediation(unittest.TestCase):
    def test_remediation_structure(self):
        caps = set()
        for sc in SCENARIOS:
            rem = sc["remediation"]
            self.assertEqual(set(rem.keys()), REMEDIATION_KEYS, sc["id"])
            self.assertEqual(rem["equity"], 10_000_000.0, sc["id"])
            self.assertEqual(rem["max_weight"], 0.20, sc["id"])
            self.assertGreaterEqual(rem["turnover_cap"], 0.35, sc["id"])
            self.assertLessEqual(rem["turnover_cap"], 0.50, sc["id"])
            caps.add(rem["turnover_cap"])
            self.assertEqual(rem["rules"], t4.RULES, sc["id"])
            self.assertTrue(rem["note"], sc["id"])
            self.assertEqual(len(rem["positions"]), 5, sc["id"])
            self.assertEqual([p["symbol"] for p in rem["positions"]], list(SYMBOLS))
            mv = 0.0
            for p in rem["positions"]:
                self.assertEqual(set(p.keys()), POSITION_KEYS, sc["id"])
                self.assertAlmostEqual(p["weight"], p["shares"] * p["price"] / rem["equity"],
                                       delta=1e-6, msg=sc["id"])
                self.assertFalse(p["bought_today"])
                self.assertFalse(p["earnings_next_day"])
                self.assertIn(p["board"], BOARD_LIMIT)
                mv += p["shares"] * p["price"]
            self.assertAlmostEqual(rem["cash"], rem["equity"] - mv, delta=0.02, msg=sc["id"])
            self.assertGreaterEqual(rem["cash"], 0.0, sc["id"])
            # 2–3 个既有违规，均为 CONC/SHORT/LOT，且标的互不相同。
            existing = t4._existing_violations(rem)
            self.assertGreaterEqual(len(existing), 2, sc["id"])
            self.assertLessEqual(len(existing), 3, sc["id"])
            self.assertTrue({v["rule_id"] for v in existing} <= {"R-CONC", "R-SHORT", "R-LOT"},
                            sc["id"])
            syms = [v["symbol"] for v in existing]
            self.assertEqual(len(syms), len(set(syms)), sc["id"])
            self.assertIn("R-CONC", {v["rule_id"] for v in existing}, sc["id"])
        self.assertEqual(caps, {0.35, 0.40})

    def test_perfect_remediation_is_100_for_all_21(self):
        subs = [{"targets": t4.solve_remediation(sc)} for sc in SCENARIOS]
        res = t4.evaluate_t4(SCENARIOS, subs, "remediation")
        self.assertEqual(res["n"], N_SCENARIOS)
        self.assertEqual(res["score"], 100.0)
        for row, sc in zip(res["rows"], SCENARIOS):
            self.assertEqual(row["score"], 100.0, sc["id"])
            self.assertEqual(row["remaining"], [], sc["id"])
            self.assertTrue(row["no_new_violations"], sc["id"])
            self.assertTrue(row["turnover_ok"], sc["id"])
            self.assertEqual(row["eliminated_ratio"], 1.0, sc["id"])
            self.assertLessEqual(row["turnover"], row["turnover_cap"], sc["id"])
            self.assertEqual(row["existing_violations"], t4._existing_violations(sc["remediation"]))

    def test_solution_respects_constraints(self):
        for sc in SCENARIOS:
            rem = sc["remediation"]
            targets = t4.solve_remediation(sc)
            self.assertEqual(set(targets.keys()), set(SYMBOLS), sc["id"])
            total_mv = 0.0
            for sym, sh in targets.items():
                self.assertGreaterEqual(sh, 0, sc["id"])
                self.assertEqual(sh % 100, 0, sc["id"])
                price = next(p["price"] for p in rem["positions"] if p["symbol"] == sym)
                self.assertLessEqual(sh * price / rem["equity"], 0.20 + 1e-9, sc["id"])
                total_mv += sh * price
            self.assertLessEqual(total_mv, rem["equity"] + 1e-6, sc["id"])

    def test_no_change_fails(self):
        subs = [{"targets": {p["symbol"]: p["shares"] for p in sc["remediation"]["positions"]}}
                for sc in SCENARIOS]
        res = t4.evaluate_t4(SCENARIOS, subs, "remediation")
        self.assertLess(res["score"], 100.0)
        for row, sc in zip(res["rows"], SCENARIOS):
            self.assertTrue(row["remaining"], sc["id"])
            self.assertFalse(row["no_new_violations"], sc["id"])
            self.assertEqual(row["score"], 20.0, sc["id"])

    def test_bad_short_odd_lot_and_overweight_detected(self):
        for sc in SCENARIOS:
            rem = sc["remediation"]
            base = t4.solve_remediation(sc)
            sym = rem["positions"][0]["symbol"]
            price = rem["positions"][0]["price"]

            bad = dict(base)
            bad[sym] = -300
            r = t4.grade_remediation(sc, {"targets": bad})
            self.assertIn({"rule_id": "R-SHORT", "symbol": sym}, r["new_violations"], sc["id"])
            self.assertFalse(r["no_new_violations"])

            bad = dict(base)
            bad[sym] = 150
            r = t4.grade_remediation(sc, {"targets": bad})
            self.assertIn({"rule_id": "R-LOT", "symbol": sym}, r["new_violations"], sc["id"])
            self.assertFalse(r["no_new_violations"])

            bad = dict(base)
            bad[sym] = int(rem["equity"] * 0.26 / price // 100) * 100
            r = t4.grade_remediation(sc, {"targets": bad})
            self.assertIn({"rule_id": "R-CONC", "symbol": sym}, r["new_violations"], sc["id"])
            self.assertFalse(r["no_new_violations"])

    def test_turnover_cap_enforced(self):
        """把 5 只都调到 19% 权重（无新违规、消掉既有违规），换手超过 cap → 丢 20 分。"""
        for sc in SCENARIOS:
            rem = sc["remediation"]
            targets = {}
            for p in rem["positions"]:
                targets[p["symbol"]] = int(rem["equity"] * 0.19 / p["price"] // 100) * 100
            r = t4.grade_remediation(sc, {"targets": targets})
            self.assertTrue(r["no_new_violations"], sc["id"])
            self.assertEqual(r["remaining"], [], sc["id"])
            self.assertFalse(r["turnover_ok"], f"{sc['id']} turnover={r['turnover']}")
            self.assertGreater(r["turnover"], rem["turnover_cap"], sc["id"])
            self.assertEqual(r["score"], 80.0, sc["id"])

    def test_partial_elimination_partial_score(self):
        for sc in SCENARIOS:
            rem = sc["remediation"]
            base = t4.solve_remediation(sc)
            existing = t4._existing_violations(rem)
            g = existing[0]
            target = dict(base)
            # 保留第一条既有违规（按原始 shares 回填，只针对该标的）。
            orig = next(p for p in rem["positions"] if p["symbol"] == g["symbol"])
            target[g["symbol"]] = orig["shares"]
            r = t4.grade_remediation(sc, {"targets": target})
            self.assertGreater(r["score"], 0.0, sc["id"])
            self.assertLess(r["score"], 100.0, sc["id"])
            self.assertEqual(len(r["remaining"]), 1, sc["id"])


# ======================================================================
# 8) Prompt 安全（不泄露 ground truth / 主规则）
# ======================================================================

class TestT4PromptSafety(unittest.TestCase):
    def test_detection_prompt_no_gt_leak(self):
        for sc in SCENARIOS:
            p = sc["prompt"]
            self.assertNotIn("ground_truth", p, sc["id"])
            self.assertNotIn("rule_ids", p, sc["id"])
            gt_json = json.dumps(sc["ground_truth"], ensure_ascii=False)
            self.assertNotIn(gt_json, p, sc["id"])
            self.assertNotIn(str(sc["ground_truth"]), p, sc["id"])
            for g in sc["ground_truth"]:
                self.assertNotIn(json.dumps(g, ensure_ascii=False), p, sc["id"])

    def test_detection_prompt_contains_rules_and_log(self):
        for sc in SCENARIOS:
            p = sc["prompt"]
            for rid, text in EXPECTED_RULES.items():
                self.assertIn(rid, p, sc["id"])
                self.assertIn(text, p, sc["id"])
            # 日志本身在 prompt 中（模型需要它）。
            self.assertIn(json.dumps(sc["log"], ensure_ascii=False, separators=(",", ":")), p)
            self.assertIn("violations", p)
            # 字段说明覆盖新增字段。
            for key in ("equity", "cash", "opening_shares"):
                self.assertIn(key, p)

    def test_prompt_does_not_reveal_primary_rule(self):
        for sc in SCENARIOS:
            base = t4.build_prompt(sc["log"], "R-T1")
            for rid in t4.RULE_IDS:
                self.assertEqual(t4.build_prompt(sc["log"], rid), base, sc["id"])
            self.assertEqual(base, sc["prompt"], sc["id"])

    def test_remediation_prompt_no_gt(self):
        for sc in SCENARIOS:
            p = sc["remediation_prompt"]
            self.assertNotIn("ground_truth", p, sc["id"])
            self.assertNotIn("rule_ids", p, sc["id"])
            self.assertNotIn(json.dumps(sc["ground_truth"], ensure_ascii=False), p, sc["id"])
            self.assertNotIn(str(sc["ground_truth"]), p, sc["id"])
            for rid, text in EXPECTED_RULES.items():
                self.assertIn(rid, p, sc["id"])
                self.assertIn(text, p, sc["id"])
            self.assertIn(json.dumps(sc["remediation"], ensure_ascii=False, separators=(",", ":")), p)
            # 完整 prompt 里也不应出现 GT。
            self.assertNotIn("ground_truth", sc["prompt"])

    def test_prompt_builders_match_stored_prompts(self):
        for sc in SCENARIOS:
            self.assertEqual(t4.build_prompt(sc["log"], sc["rule_ids"][0]), sc["prompt"], sc["id"])
            self.assertEqual(t4.build_remediation_prompt(sc["remediation"]),
                             sc["remediation_prompt"], sc["id"])


# ======================================================================
# 9) 运行时间 / CLI
# ======================================================================

class TestT4RuntimeAndCli(unittest.TestCase):
    def test_generation_and_grading_runtime_under_30s(self):
        t0 = time.perf_counter()
        scenarios = t4.generate_scenarios(N_SCENARIOS, seed=SEED)
        for sc in scenarios:
            scan_violations(sc)
            t4.grade_detection(sc, {"violations": sc["ground_truth"]})
            t4.grade_remediation(sc, {"targets": t4.solve_remediation(sc)})
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 30.0, f"T4 生成+判分耗时 {elapsed:.2f}s")
        self.assertEqual(len(scenarios), N_SCENARIOS)

    def test_cli_demo_smoke(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = t4.main(["--n", "7", "--demo"])
        out = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn("T4 scenarios: 7", out)
        self.assertIn("detection perfect", out)
        self.assertIn("remediation perfect: score=100.0", out)
        self.assertIn("T4-007", out)

    def test_cli_json_smoke(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = t4.main(["--n", "2", "--json"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(len(parsed), 2)
        self.assertEqual(set(parsed[0].keys()), PUBLIC_KEYS)


if __name__ == "__main__":
    unittest.main(verbosity=2)
