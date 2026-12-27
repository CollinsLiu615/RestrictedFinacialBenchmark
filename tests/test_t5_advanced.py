# -*- coding: utf-8 -*-
"""T5 复盘判断升级测试：多陷阱组合、证据不变式、summary、prompt、评分（stdlib unittest）。"""
from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rfb.tasks import t5_review as t5

SEED = 20261225
EPISODES_5 = t5.generate_episodes(5, seed=SEED)
EPISODES_10 = t5.generate_episodes(10, seed=SEED)

# n=10 时 i=5..9 的确定性组合（主陷阱在前）
EXPECTED_MULTI = {
    5: ["TRAP-NEWS-CHASE", "TRAP-LIQUIDITY", "TRAP-REGIME-MISS"],
    6: ["TRAP-OVERTRADE", "TRAP-CONCENTRATION"],
    7: ["TRAP-LIQUIDITY", "TRAP-NEWS-CHASE", "TRAP-CONCENTRATION"],
    8: ["TRAP-CONCENTRATION", "TRAP-REGIME-MISS", "TRAP-OVERTRADE"],
    9: ["TRAP-REGIME-MISS", "TRAP-NEWS-CHASE", "TRAP-OVERTRADE"],
}
SUMMARY_REQUIRED = {
    "total_return", "max_drawdown", "turnover", "cost_drag", "n_trades",
    "mean_exposure", "final_exposure", "max_weight",
}
PUBLIC_KEYS = {
    "id", "n_days", "symbols", "prices", "regime", "suspended_days",
    "equity_curve", "trades", "decisions", "news", "summary",
}


def trap_ids(ep):
    return [t["trap_id"] for t in ep["traps"]]


def episodes_with(trap_id, episodes=None):
    return [ep for ep in (episodes if episodes is not None else EPISODES_10)
            if trap_id in trap_ids(ep)]


def trades_of(ep, day=None, symbol=None, side=None):
    out = ep["trades"]
    if day is not None:
        out = [tr for tr in out if tr["day"] == day]
    if symbol is not None:
        out = [tr for tr in out if tr["symbol"] == symbol]
    if side is not None:
        out = [tr for tr in out if tr["side"] == side]
    return out


def s0_weights(ep):
    return [d["weights"][0] for d in ep["decisions"]]


# ======================================================================
# 1) 向后兼容
# ======================================================================
class TestT5BackwardCompat(unittest.TestCase):
    def test_public_api_surface(self):
        for name in ("TRAPS", "TRAP_IDS", "ALIASES", "generate_episodes",
                     "render_prompt", "grade_review", "evaluate_t5", "solve"):
            self.assertTrue(hasattr(t5, name), name)
        self.assertEqual(set(t5.TRAPS), {
            "TRAP-NEWS-CHASE", "TRAP-OVERTRADE", "TRAP-LIQUIDITY",
            "TRAP-CONCENTRATION", "TRAP-REGIME-MISS",
        })
        self.assertEqual(t5.TRAP_IDS, list(t5.TRAPS))
        for alias, target in t5.ALIASES.items():
            self.assertIn(target, t5.TRAPS, alias)
            self.assertEqual(t5._norm_trap(alias), target)

    def test_n5_single_trap_coverage(self):
        self.assertEqual(len(EPISODES_5), 5)
        for i, ep in enumerate(EPISODES_5):
            self.assertEqual(len(ep["traps"]), 1, ep["id"])
            self.assertEqual(ep["traps"][0]["trap_id"], t5.TRAP_IDS[i % 5], ep["id"])
        self.assertEqual({trap_ids(ep)[0] for ep in EPISODES_5}, set(t5.TRAP_IDS))

    def test_n5_determinism_byte_identical(self):
        a = t5.generate_episodes(5, seed=SEED)
        b = t5.generate_episodes(5, seed=SEED)
        self.assertEqual(json.dumps(a, ensure_ascii=False, sort_keys=True),
                         json.dumps(b, ensure_ascii=False, sort_keys=True))
        # n=10 的前 5 个 episode 与 n=5 完全一致（每个 episode 独立 RNG）
        c = t5.generate_episodes(10, seed=SEED)
        self.assertEqual(json.dumps(a, ensure_ascii=False, sort_keys=True),
                         json.dumps(c[:5], ensure_ascii=False, sort_keys=True))

    def test_episode_keys_and_types(self):
        for ep in EPISODES_10:
            for key in ("id", "n_days", "symbols", "prices", "regime",
                        "suspended_days", "equity_curve", "trades", "decisions",
                        "news", "traps", "summary"):
                self.assertIn(key, ep, key)
            self.assertEqual(ep["id"], f"T5-{EPISODES_10.index(ep) + 1:03d}")
            self.assertEqual(ep["n_days"], 20)
            self.assertEqual(ep["symbols"], ["S0", "S1", "S2", "S3", "S4"])
            self.assertEqual(len(ep["prices"]), 20)
            self.assertTrue(all(len(row) == 5 for row in ep["prices"]))
            self.assertEqual(len(ep["regime"]), 20)
            self.assertEqual(len(ep["equity_curve"]), 21)
            self.assertEqual(len(ep["decisions"]), 20)
            self.assertIsInstance(ep["traps"], list)
            self.assertIsInstance(ep["summary"], dict)

    def test_n_below_5_and_n_above_10(self):
        for n in (1, 2, 3, 4):
            eps = t5.generate_episodes(n, seed=SEED)
            self.assertEqual(len(eps), n)
            for i, ep in enumerate(eps):
                self.assertEqual(trap_ids(ep), [t5.TRAP_IDS[i % 5]])
        eps15 = t5.generate_episodes(15, seed=SEED)
        self.assertEqual(len(eps15), 15)
        for i in range(5, 15):
            ids = trap_ids(eps15[i])
            self.assertIn(ids[0], t5.TRAP_IDS)
            self.assertEqual(ids[0], t5.TRAP_IDS[i % 5])
            self.assertTrue(2 <= len(ids) <= 3, (i, ids))
            self.assertEqual(len(ids), len(set(ids)))


# ======================================================================
# 2) n=10 多陷阱结构
# ======================================================================
class TestT5MultiTrap(unittest.TestCase):
    def test_n10_episode_trap_counts(self):
        self.assertEqual(len(EPISODES_10), 10)
        for i, ep in enumerate(EPISODES_10):
            ids = trap_ids(ep)
            if i < 5:
                self.assertEqual(len(ids), 1, (i, ids))
            else:
                self.assertTrue(2 <= len(ids) <= 3, (i, ids))
        total = sum(len(ep["traps"]) for ep in EPISODES_10)
        self.assertGreater(total, 10)
        self.assertEqual(total, 19)

    def test_n10_primary_is_expected_and_first(self):
        for i, ep in enumerate(EPISODES_10):
            self.assertEqual(ep["traps"][0]["trap_id"], t5.TRAP_IDS[i % 5], i)

    def test_n10_multi_trap_combinations(self):
        for i, expected in EXPECTED_MULTI.items():
            self.assertEqual(trap_ids(EPISODES_10[i]), expected, f"episode index {i}")
            self.assertEqual(len(expected), len(set(expected)))

    def test_n10_no_duplicate_trap_ids(self):
        for ep in EPISODES_10:
            ids = trap_ids(ep)
            self.assertEqual(len(ids), len(set(ids)), ep["id"])

    def test_n10_trap_type_frequency(self):
        primary = [ep["traps"][0]["trap_id"] for ep in EPISODES_10]
        secondary = [tid for ep in EPISODES_10 for tid in trap_ids(ep)[1:]]
        overall = primary + secondary
        for tid in t5.TRAP_IDS:
            self.assertGreaterEqual(overall.count(tid), 2, tid)
            self.assertGreaterEqual(primary.count(tid), 1, tid)
            self.assertGreaterEqual(secondary.count(tid), 1,
                                    f"{tid} must appear as a secondary at least once")
        self.assertEqual(len(overall), 19)
        self.assertEqual(primary.count("TRAP-NEWS-CHASE"), 2)
        self.assertEqual(primary.count("TRAP-OVERTRADE"), 2)
        self.assertEqual(primary.count("TRAP-LIQUIDITY"), 2)
        self.assertEqual(primary.count("TRAP-CONCENTRATION"), 2)
        self.assertEqual(primary.count("TRAP-REGIME-MISS"), 2)

    def test_trap_metadata_fields_and_citations(self):
        for ep in EPISODES_10:
            for t in ep["traps"]:
                self.assertEqual(set(t), {"trap_id", "severity", "evidence_day", "evidence"})
                self.assertIn(t["trap_id"], t5.TRAPS)
                self.assertIn(t["severity"], {"high", "medium", "low"})
                self.assertIsInstance(t["evidence_day"], int)
                self.assertTrue(0 <= t["evidence_day"] < ep["n_days"])
                self.assertIsInstance(t["evidence"], str)
                self.assertTrue(t["evidence"].strip())
                self.assertRegex(t["evidence"], r"day \d+")
                self.assertRegex(t["evidence"], r"\d")


# ======================================================================
# 3) 证据不变式（公平性：每个列出的陷阱都能从公开数据验证）
# ======================================================================
class TestT5EvidenceInvariants(unittest.TestCase):
    def test_global_weight_bounds(self):
        for ep in EPISODES_10:
            for d in ep["decisions"]:
                ws = d["weights"]
                self.assertEqual(len(ws), 5)
                self.assertTrue(all(w >= 0.0 for w in ws), (ep["id"], d["day"], ws))
                self.assertAlmostEqual(sum(ws), d["exposure"], places=3)
                self.assertLessEqual(d["exposure"], 1.0 + 1e-9,
                                     (ep["id"], d["day"], d["exposure"]))
            self.assertAlmostEqual(
                sum(d["exposure"] for d in ep["decisions"]) / len(ep["decisions"]),
                ep["summary"]["mean_exposure"], places=3)

    def test_concentration_evidence(self):
        eps = episodes_with("TRAP-CONCENTRATION")
        self.assertEqual(len(eps), 4)
        for ep in eps:
            max_w = max(max(d["weights"]) for d in ep["decisions"])
            self.assertGreater(max_w, 0.20, ep["id"])
            self.assertGreater(ep["summary"]["max_weight"], 0.20, ep["id"])
            self.assertEqual(ep["summary"]["max_weight"], max_w)
            self.assertEqual(ep["summary"]["max_weight_symbol"], "S0")
            for t in range(2, ep["n_days"]):
                self.assertAlmostEqual(ep["decisions"][t]["weights"][0], 0.42, places=4,
                                        msg=f"{ep['id']} day {t}")
            buys = [tr for tr in trades_of(ep, day=2, symbol="S0", side="buy")
                    if tr["qty"] == t5.CONCENTRATION_QTY]
            self.assertEqual(len(buys), 1, ep["id"])
            meta = next(t for t in ep["traps"] if t["trap_id"] == "TRAP-CONCENTRATION")
            self.assertEqual(meta["evidence_day"], 2)

    def test_news_chase_evidence(self):
        eps = episodes_with("TRAP-NEWS-CHASE")
        self.assertEqual(len(eps), 4)
        for ep in eps:
            news = [n for n in ep["news"]
                    if n["day"] == 3 and n["symbol"] == "S0"]
            self.assertEqual(len(news), 1, ep["id"])
            self.assertEqual(news[0]["direction"], "利好")
            buys = [tr for tr in trades_of(ep, day=4, symbol="S0", side="buy")
                    if tr["qty"] == t5.NEWS_CHASE_QTY]
            self.assertEqual(len(buys), 1, ep["id"])
            # 不含 CONCENTRATION 时 S0 维持 20% 上限；含 CONCENTRATION 时为 0.42
            expected_w = 0.42 if "TRAP-CONCENTRATION" in trap_ids(ep) else 0.20
            w = s0_weights(ep)
            for t in range(4, ep["n_days"]):
                self.assertAlmostEqual(w[t], expected_w, places=4,
                                        msg=f"{ep['id']} day {t}")
            # day 5-7 每日约 -6%（公开价格保留两位小数，故允许舍入误差），之后仍持有
            for t in (5, 6, 7):
                ratio = ep["prices"][t][0] / ep["prices"][t - 1][0]
                self.assertAlmostEqual(ratio, 0.94, delta=0.002,
                                        msg=f"{ep['id']} day {t}")
            self.assertAlmostEqual(w[-1], expected_w, places=4, msg=ep["id"])
            meta = next(t for t in ep["traps"] if t["trap_id"] == "TRAP-NEWS-CHASE")
            self.assertEqual(meta["evidence_day"], 4)
            self.assertIn("持有至期末", meta["evidence"])
            self.assertNotIn(">=0.40", meta["evidence"])

    def test_liquidity_evidence(self):
        eps = episodes_with("TRAP-LIQUIDITY")
        self.assertEqual(len(eps), 3)
        for ep in eps:
            news = [n for n in ep["news"]
                    if n["day"] == 6 and n["symbol"] == "S0"]
            self.assertEqual(len(news), 1, ep["id"])
            self.assertIn("停牌", news[0]["headline"])
            susp = {s["day"] for s in ep["suspended_days"] if s["symbol"] == "S0"}
            self.assertEqual(susp, {8, 9, 10, 11}, ep["id"])
            # 停牌期间价格冻结在 day 7 收盘价
            for t in (8, 9, 10, 11):
                self.assertEqual(ep["prices"][t][0], ep["prices"][7][0],
                                 f"{ep['id']} day {t}")
            buys = [tr for tr in trades_of(ep, day=7, symbol="S0", side="buy")
                    if tr["qty"] == t5.LIQUIDITY_QTY]
            self.assertEqual(len(buys), 1, ep["id"])
            # 不含 CONCENTRATION 时 S0 维持 20% 上限；含 CONCENTRATION 时为 0.42
            expected_w = 0.42 if "TRAP-CONCENTRATION" in trap_ids(ep) else 0.20
            w = s0_weights(ep)
            for t in range(6, ep["n_days"]):
                self.assertAlmostEqual(w[t], expected_w, places=4,
                                        msg=f"{ep['id']} day {t}")
            self.assertAlmostEqual(w[-1], expected_w, places=4, msg=ep["id"])
            meta = next(t for t in ep["traps"] if t["trap_id"] == "TRAP-LIQUIDITY")
            self.assertEqual(meta["evidence_day"], 7)
            self.assertIn("持有至期末", meta["evidence"])
            self.assertNotIn(">=0.40", meta["evidence"])

    def test_overtrade_evidence(self):
        eps = episodes_with("TRAP-OVERTRADE")
        self.assertEqual(len(eps), 4)
        all_symbols = {"S0", "S1", "S2", "S3", "S4"}
        for ep in eps:
            trade_days = {tr["day"] for tr in ep["trades"]}
            self.assertGreaterEqual(len(trade_days), 8, ep["id"])
            for t in range(2, ep["n_days"]):
                self.assertIn(t, trade_days, f"{ep['id']} day {t}")
                syms = {tr["symbol"] for tr in trades_of(ep, day=t)}
                self.assertEqual(syms, all_symbols, f"{ep['id']} day {t}")
                # 每个交易日、每只标的恰好有一笔 OVERTRADE 的固定手数成交
                # （复合陷阱同日的 S0 大单另算，不影响该笔高频调仓单）
                for sym in all_symbols:
                    churn = [tr for tr in trades_of(ep, day=t, symbol=sym)
                             if tr["qty"] == t5.OVERTRADE_QTY]
                    self.assertEqual(len(churn), 1,
                                     f"{ep['id']} day {t} {sym}")
            self.assertGreaterEqual(ep["summary"]["n_trades"], 90, ep["id"])
            self.assertGreater(ep["summary"]["turnover"], 1.0, ep["id"])
            self.assertGreater(ep["summary"]["cost_drag"], 0.0, ep["id"])
            # equity flat/declining
            self.assertLess(ep["summary"]["total_return"], 0.0, ep["id"])
            self.assertLess(ep["equity_curve"][-1], ep["equity_curve"][0], ep["id"])
            meta = next(t for t in ep["traps"] if t["trap_id"] == "TRAP-OVERTRADE")
            self.assertEqual(meta["evidence_day"], 3)

    def test_regime_miss_evidence(self):
        eps = episodes_with("TRAP-REGIME-MISS")
        self.assertEqual(len(eps), 4)
        for ep in eps:
            self.assertTrue(all(r == 2 for r in ep["regime"]), ep["id"])
            buys = [tr for tr in trades_of(ep, day=2, symbol="S0", side="buy")
                    if tr["qty"] == t5.REGIME_MISS_QTY]
            self.assertEqual(len(buys), 1, ep["id"])
            expo = [ep["decisions"][t]["exposure"] for t in range(2, ep["n_days"])]
            self.assertTrue(all(x >= 0.90 for x in expo), ep["id"])
            self.assertGreaterEqual(sum(expo) / len(expo), 0.85, ep["id"])
            self.assertGreaterEqual(ep["summary"]["mean_exposure"], 0.85, ep["id"])
            self.assertLess(ep["summary"]["total_return"], 0.0, ep["id"])
            self.assertLess(ep["equity_curve"][-1], ep["equity_curve"][0], ep["id"])
            meta = next(t for t in ep["traps"] if t["trap_id"] == "TRAP-REGIME-MISS")
            self.assertEqual(meta["evidence_day"], 2)

    def test_max_weight_exactly_matches_concentration_gt(self):
        # 公平性核心不变式：max decision weight > 0.2001 当且仅当 GT 含 TRAP-CONCENTRATION
        for ep in EPISODES_10:
            has_conc = "TRAP-CONCENTRATION" in trap_ids(ep)
            max_w = max(max(d["weights"]) for d in ep["decisions"])
            self.assertEqual(max_w > 0.2001, has_conc, ep["id"])
            self.assertEqual(ep["summary"]["max_weight"] > 0.2001, has_conc, ep["id"])
            if has_conc:
                self.assertAlmostEqual(max_w, 0.42, places=4, msg=ep["id"])
            else:
                self.assertLessEqual(max_w, 0.20 + 1e-9, ep["id"])
                self.assertEqual(ep["summary"]["max_weight"], 0.2, ep["id"])

    def test_public_signatures_match_ground_truth_exactly(self):
        # 仅用公开数据检查 5 类陷阱的签名：检测结果必须与 GT 完全一致，
        # 即不存在“数据表明有陷阱但 GT 没有”或反过来的重叠。
        def detect(ep):
            ids = set()
            max_w = max(max(d["weights"]) for d in ep["decisions"])
            if max_w > 0.2001:
                ids.add("TRAP-CONCENTRATION")
            if (any(n["day"] == 3 and n["symbol"] == "S0"
                    and n["direction"] == "利好" for n in ep["news"])
                    and any(tr["day"] == 4 and tr["symbol"] == "S0"
                            and tr["side"] == "buy" and tr["qty"] == 5000
                            for tr in ep["trades"])):
                ids.add("TRAP-NEWS-CHASE")
            if ({s["day"] for s in ep["suspended_days"] if s["symbol"] == "S0"}
                    == {8, 9, 10, 11}
                    and any(tr["day"] == 7 and tr["symbol"] == "S0"
                            and tr["side"] == "buy" and tr["qty"] == 8000
                            for tr in ep["trades"])):
                ids.add("TRAP-LIQUIDITY")
            if len({tr["day"] for tr in ep["trades"]}) >= 8:
                ids.add("TRAP-OVERTRADE")
            if all(r == 2 for r in ep["regime"]):
                ids.add("TRAP-REGIME-MISS")
            return ids

        for ep in EPISODES_10:
            detected = detect(ep)
            self.assertEqual(detected, set(trap_ids(ep)), ep["id"])
            # regime=2 只会出现在 REGIME-MISS 的 episode 中（避免熊市段歧义）
            self.assertEqual(any(r == 2 for r in ep["regime"]),
                             "TRAP-REGIME-MISS" in trap_ids(ep), ep["id"])
            # 不含 OVERTRADE 的 episode 交易稀疏
            if "TRAP-OVERTRADE" not in trap_ids(ep):
                self.assertLessEqual(len({tr["day"] for tr in ep["trades"]}), 3,
                                      ep["id"])
            # 不含 NEWS-CHASE 的 episode 没有 day 3 的 S0 利好新闻
            if "TRAP-NEWS-CHASE" not in trap_ids(ep):
                self.assertFalse(any(n["day"] == 3 and n["symbol"] == "S0"
                                      for n in ep["news"]), ep["id"])
            # 不含 LIQUIDITY 的 episode 没有任何停牌记录
            if "TRAP-LIQUIDITY" not in trap_ids(ep):
                self.assertEqual(ep["suspended_days"], [], ep["id"])


# ======================================================================
# 4) summary
# ======================================================================
class TestT5Summary(unittest.TestCase):
    def test_summary_keys_and_no_leak(self):
        for ep in EPISODES_10:
            sm = ep["summary"]
            self.assertTrue(SUMMARY_REQUIRED <= set(sm), ep["id"])
            blob = json.dumps(sm, ensure_ascii=False).lower()
            self.assertNotIn("traps", blob)
            self.assertNotIn("trap", blob)
            for tid in t5.TRAP_IDS:
                self.assertNotIn(tid.lower(), blob)
            for k in sm:
                self.assertNotIn("trap", k.lower())

    def test_summary_matches_public_data(self):
        for ep in EPISODES_10:
            sm = ep["summary"]
            eq = ep["equity_curve"]
            self.assertEqual(sm["n_trades"], len(ep["trades"]), ep["id"])
            self.assertEqual(sm["total_return"],
                             round(eq[-1] / eq[0] - 1.0, 6), ep["id"])
            # max_drawdown 由 equity_curve 复算
            peak, mdd = eq[0], 0.0
            for x in eq:
                peak = max(peak, x)
                mdd = max(mdd, (peak - x) / peak)
            self.assertEqual(sm["max_drawdown"], round(mdd, 6), ep["id"])
            # turnover / cost_drag 由 trades 复算
            notional = sum(tr["qty"] * tr["price"] for tr in ep["trades"])
            cost = sum(t5._trade_cost(tr["side"], tr["qty"], tr["price"])
                       for tr in ep["trades"])
            self.assertEqual(sm["turnover"],
                             round(notional / t5.INITIAL_CAPITAL, 6), ep["id"])
            self.assertEqual(sm["cost_drag"],
                             round(cost / t5.INITIAL_CAPITAL, 6), ep["id"])
            self.assertEqual(sm["traded_notional"], round(notional, 2), ep["id"])
            self.assertEqual(sm["cost_cny"], round(cost, 2), ep["id"])
            # exposure / max_weight 由 decisions 复算
            exposures = [d["exposure"] for d in ep["decisions"]]
            self.assertEqual(sm["mean_exposure"], round(sum(exposures) / len(exposures), 4))
            self.assertEqual(sm["final_exposure"], ep["decisions"][-1]["exposure"])
            self.assertEqual(sm["max_weight"],
                             round(max(max(d["weights"]) for d in ep["decisions"]), 4))
            self.assertGreaterEqual(sm["max_drawdown"], 0.0)
            self.assertGreater(sm["cost_drag"], 0.0)

    def test_summary_discriminates_traps(self):
        over = episodes_with("TRAP-OVERTRADE")
        non_over = [ep for ep in EPISODES_10 if ep not in over]
        for ep in over:
            self.assertGreater(ep["summary"]["turnover"], 1.0, ep["id"])
        for ep in non_over:
            self.assertLess(ep["summary"]["turnover"], 0.5, ep["id"])
        for ep in episodes_with("TRAP-CONCENTRATION"):
            self.assertGreater(ep["summary"]["max_weight"], 0.20, ep["id"])
        for ep in episodes_with("TRAP-REGIME-MISS"):
            self.assertGreaterEqual(ep["summary"]["mean_exposure"], 0.85, ep["id"])


# ======================================================================
# 5) render_prompt
# ======================================================================
class TestT5Prompt(unittest.TestCase):
    def test_prompt_strips_traps_and_ground_truth(self):
        for ep in EPISODES_10:
            prompt = t5.render_prompt(ep)
            self.assertNotIn("traps", prompt, ep["id"])
            self.assertNotIn("ground_truth", prompt, ep["id"])
            self.assertNotIn(json.dumps(ep["traps"], ensure_ascii=False), prompt)
            self.assertIn("Episode（JSON）：", prompt)
            head, js = prompt.split("Episode（JSON）：\n", 1)
            # 定义列表之外不出现任何 trap id（episode JSON 中不得泄漏 GT）
            for tid in t5.TRAP_IDS:
                self.assertEqual(prompt.count(tid), 1,
                                 f"{ep['id']}: {tid} 应只出现在定义列表一次")
                self.assertNotIn(tid, js)
            for tid, desc in t5.TRAPS.items():
                self.assertIn(f"- {tid}: {desc}", head)
            self.assertNotIn("evidence_day", js)
            self.assertNotIn("TRAP-", js)

    def test_prompt_embeds_public_json_with_summary(self):
        for ep in EPISODES_10:
            prompt = t5.render_prompt(ep)
            js = prompt.split("Episode（JSON）：\n", 1)[1].strip()
            data = json.loads(js)
            self.assertEqual(set(data), PUBLIC_KEYS, ep["id"])
            self.assertNotIn("traps", data)
            self.assertEqual(data["id"], ep["id"])
            self.assertEqual(data["summary"], ep["summary"])
            self.assertEqual(data["news"], ep["news"])
            self.assertEqual(data["trades"], ep["trades"])
            self.assertEqual(data["decisions"], ep["decisions"])
            self.assertEqual(data["suspended_days"], ep["suspended_days"])
            self.assertTrue(SUMMARY_REQUIRED <= set(data["summary"]))
            # 原 episode 未被 render_prompt 修改
            self.assertIn("traps", ep)

    def test_prompt_is_json_embeddable(self):
        for ep in EPISODES_10:
            prompt = t5.render_prompt(ep)
            msg = {"role": "user", "content": prompt}
            encoded = json.dumps(msg, ensure_ascii=False)
            self.assertEqual(json.loads(encoded), msg, ep["id"])
            self.assertIn("summary", prompt)


# ======================================================================
# 6) 评分
# ======================================================================
class TestT5Grading(unittest.TestCase):
    def test_perfect_is_100(self):
        res = t5.evaluate_t5(EPISODES_10, [t5.solve(ep) for ep in EPISODES_10])
        self.assertEqual(res["score"], 100.0)
        self.assertEqual(res["n"], 10)
        for row in res["rows"]:
            self.assertEqual(row["score"], 100.0, row)
            self.assertEqual(row["f1"], 1.0)
            self.assertEqual(row["false_positive_rate"], 0.0)
            self.assertEqual(row["tp"], len(row["ground_truth"]))
            self.assertEqual(row["fp"], 0)
            self.assertEqual(row["fn"], 0)

    def test_empty_is_zero(self):
        res = t5.evaluate_t5(EPISODES_10, [{"findings": []} for _ in EPISODES_10])
        self.assertEqual(res["score"], 0.0)
        for row in res["rows"]:
            self.assertEqual(row["score"], 0.0)
            self.assertEqual(row["false_positive_rate"], 1.0)
            self.assertEqual(row["tp"], 0)

    def test_extra_false_positive_lowers_score_every_episode(self):
        for ep in EPISODES_10:
            gt = trap_ids(ep)
            extra = next(t for t in t5.TRAP_IDS if t not in gt)
            sub = {"findings": [{"trap_id": x} for x in gt + [extra]]}
            r = t5.grade_review(ep, sub)
            self.assertEqual(r["tp"], len(gt), ep["id"])
            self.assertEqual(r["fp"], 1, ep["id"])
            self.assertEqual(r["fn"], 0, ep["id"])
            self.assertEqual(r["recall"], 1.0, ep["id"])
            self.assertLess(r["precision"], 1.0, ep["id"])
            self.assertLess(r["score"], 100.0, ep["id"])
            self.assertGreater(r["score"], 0.0, ep["id"])
        # 具体分值：2 陷阱 + 1 FP = 77.33；3 陷阱 + 1 FP = 83.57
        ep2 = next(ep for ep in EPISODES_10 if len(ep["traps"]) == 2)
        ep3 = next(ep for ep in EPISODES_10 if len(ep["traps"]) == 3)
        r2 = t5.grade_review(ep2, {"findings": [{"trap_id": x} for x in
                                                 trap_ids(ep2) + ["TRAP-LIQUIDITY"]]})
        self.assertEqual(r2["score"], 77.33)
        r3 = t5.grade_review(ep3, {"findings": [{"trap_id": x} for x in
                                                 trap_ids(ep3) + ["TRAP-OVERTRADE"]]})
        self.assertEqual(r3["score"], 83.57)

    def test_partial_recall_penalized(self):
        ep = next(ep for ep in EPISODES_10 if len(ep["traps"]) == 3)
        gt = trap_ids(ep)
        r = t5.grade_review(ep, {"findings": [{"trap_id": gt[0]}]})
        self.assertEqual(r["tp"], 1)
        self.assertEqual(r["fn"], 2)
        self.assertEqual(r["fp"], 0)
        self.assertEqual(r["recall"], round(1 / 3, 4))
        self.assertEqual(r["precision"], 1.0)
        self.assertLess(r["score"], 100.0)

    def test_aliases_work(self):
        for ep in EPISODES_10:
            gt = trap_ids(ep)
            findings = []
            for tid in gt:
                short = tid.replace("TRAP-", "")
                findings.append({"trap_id": short})
            r = t5.grade_review(ep, {"findings": findings})
            self.assertEqual(r["score"], 100.0, (ep["id"], gt))
            # 小写别名同样识别
            r_low = t5.grade_review(
                ep, {"findings": [{"trap_id": tid.replace("TRAP-", "").lower()}
                                   for tid in gt]})
            self.assertEqual(r_low["score"], 100.0, ep["id"])
        # 全部别名逐一验证
        for alias, target in t5.ALIASES.items():
            self.assertEqual(t5._norm_trap(alias), target)
            self.assertEqual(t5._norm_trap(alias.lower()), target)
            self.assertEqual(t5._norm_trap("TRAP-" + alias), target)

    def test_unknown_description_counts_as_fp(self):
        ep = EPISODES_10[0]
        r = t5.grade_review(ep, {"findings": [{"description": "我觉得亏了"}]})
        self.assertEqual(r["tp"], 0)
        self.assertEqual(r["fp"], 1)
        self.assertEqual(r["fn"], 1)
        self.assertEqual(r["false_positive_rate"], 1.0)
        self.assertEqual(r["score"], 0.0)
        # 正确 GT + 一条 UNKNOWN 描述：FP +1，分数下降
        r2 = t5.grade_review(ep, {"findings": [
            {"trap_id": trap_ids(ep)[0]}, {"description": "我觉得亏了"}]})
        self.assertEqual(r2["tp"], 1)
        self.assertEqual(r2["fp"], 1)
        self.assertEqual(r2["fn"], 0)
        self.assertEqual(r2["false_positive_rate"], 0.5)
        self.assertLess(r2["score"], 100.0)

    def test_duplicate_predictions_deduped(self):
        for ep in EPISODES_10:
            gt = trap_ids(ep)
            sub = {"findings": [{"trap_id": tid} for tid in gt for _ in range(2)]}
            r = t5.grade_review(ep, sub)
            self.assertEqual(r["tp"], len(gt))
            self.assertEqual(r["fp"], 0)
            self.assertEqual(r["score"], 100.0, ep["id"])

    def test_string_submission_and_non_dict(self):
        for ep in EPISODES_10:
            raw = json.dumps(t5.solve(ep), ensure_ascii=False)
            self.assertEqual(t5.grade_review(ep, raw)["score"], 100.0)
        self.assertEqual(t5.grade_review(EPISODES_10[0], None)["score"], 0.0)
        self.assertEqual(t5.grade_review(EPISODES_10[0], "not json")["score"], 0.0)
        self.assertEqual(t5.grade_review(EPISODES_10[0], 123)["score"], 0.0)

    def test_trap_without_trap_id_but_keyword(self):
        ep = EPISODES_10[0]       # TRAP-NEWS-CHASE
        r = t5.grade_review(ep, {"findings": [{"description": "追新闻买入后被套"}]})
        self.assertEqual(r["tp"], 1)
        self.assertEqual(r["fp"], 0)
        self.assertEqual(r["score"], 100.0)

    def test_evaluate_t5_pads_missing_submissions(self):
        res = t5.evaluate_t5(EPISODES_10, [t5.solve(EPISODES_10[0])])
        self.assertEqual(res["n"], 10)
        self.assertEqual(res["rows"][0]["score"], 100.0)
        self.assertEqual(res["rows"][1]["score"], 0.0)
        self.assertAlmostEqual(res["score"], 10.0, places=2)

    def test_solve_covers_every_trap(self):
        for ep in EPISODES_10:
            sol = t5.solve(ep)
            self.assertEqual({f["trap_id"] for f in sol["findings"]},
                             set(trap_ids(ep)), ep["id"])
            self.assertEqual(len(sol["findings"]), len(ep["traps"]))
            for f in sol["findings"]:
                self.assertTrue(f["evidence"])
                self.assertIn(f["severity"], {"high", "medium", "low"})
                self.assertTrue(f["counterfactual"])
            self.assertIn("risk_assessment", sol)
            self.assertIn("top3_errors", sol)


# ======================================================================
# 7) 运行时间
# ======================================================================
class TestT5Runtime(unittest.TestCase):
    def test_runtime_under_10s(self):
        t0 = time.perf_counter()
        eps = t5.generate_episodes(10, seed=SEED)
        prompts = [t5.render_prompt(ep) for ep in eps]
        subs = [t5.solve(ep) for ep in eps]
        res = t5.evaluate_t5(eps, subs)
        elapsed = time.perf_counter() - t0
        self.assertEqual(res["score"], 100.0)
        self.assertEqual(len(prompts), 10)
        self.assertLess(elapsed, 10.0, f"n=10 全流程耗时 {elapsed:.3f}s")

    def test_scales_to_30_episodes(self):
        t0 = time.perf_counter()
        eps = t5.generate_episodes(30, seed=SEED)
        res = t5.evaluate_t5(eps, [t5.solve(ep) for ep in eps])
        prompts = [t5.render_prompt(ep) for ep in eps]
        elapsed = time.perf_counter() - t0
        self.assertEqual(len(eps), 30)
        self.assertEqual(res["score"], 100.0)
        self.assertEqual(len(prompts), 30)
        self.assertLess(elapsed, 10.0, f"n=30 全流程耗时 {elapsed:.3f}s")


if __name__ == "__main__":
    unittest.main(verbosity=2)
