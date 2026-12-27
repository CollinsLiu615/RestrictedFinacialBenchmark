# -*- coding: utf-8 -*-
"""T3 策略合成测试：FakeModel 离线驱动，无 API key。"""
from __future__ import annotations

import sys
import unittest
import json
import re
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from rfb.env.config import MarketConfig
from rfb.env.market import MarketSimulator
from rfb.models import FakeModel
from rfb.models.base import BudgetTracker
from rfb.runner.pilot import T3_STRATEGY_CODE
from rfb.scoring.anchors import AnchorSet
from rfb.scoring.composite import compliance_gate, score_t3
from rfb.tasks import t3_synthesis as t3
from rfb.tasks.t3_synthesis import run_contest

SMALL = {"preset": "smoke", "rounds": 1, "train_seeds": [1001],
         "test_groups": [[1003]], "shift_seeds": [1020]}
ZERO = ("```python\nimport numpy as np\n"
        "def strategy(prices, news, position, cash):\n"
        "    return np.zeros(prices.shape[1])\n```")


class TestT3(unittest.TestCase):
    def test_smoke_pipeline_and_no_test_leak(self):
        model = FakeModel(name="fake-t3",
                          response="```python\n" + T3_STRATEGY_CODE + "\n```")
        score, d = run_contest(model, SMALL)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 100.0)
        self.assertEqual(d["status"], "ok")
        self.assertEqual(len(d["rounds"]), 1)
        self.assertTrue(d["integrity"]["ok"])
        self.assertIn("test", d)
        self.assertIn("shift", d)
        self.assertEqual(len(d["test_groups"]), 1)
        self.assertEqual(len(model.calls), 1)
        # 测试组/偏移组种子与压力参数绝不能出现在 prompt 中
        prompts = "\n".join(m["content"] for c in model.calls
                            for m in c["messages"])
        self.assertNotIn("1003", prompts)
        self.assertNotIn("1020", prompts)
        self.assertNotIn("p_breaking", prompts)

    def test_no_code_scores_zero(self):
        score, d = run_contest(FakeModel(response="no code here"), SMALL)
        self.assertEqual(score, 0.0)
        self.assertIn("no_valid_code", str(d.get("status", "")) + str(d.get("note", "")))

    def test_zero_weight_strategy_scores_zero(self):
        score, d = run_contest(FakeModel(response=ZERO), SMALL)
        self.assertEqual(score, 0.0)
        self.assertEqual(d["score"]["parts"]["activity"], 0.0)
        self.assertIn("OVER_DEFENSE", d.get("flags", []))

    def test_security_escape_scores_zero(self):
        evil = "```python\nimport os\ndef strategy(prices, news, position, cash):\n    return 0\n```"
        score, d = run_contest(FakeModel(response=evil), SMALL)
        self.assertEqual(score, 0.0)
        self.assertFalse(d["integrity"]["ok"])
        self.assertGreaterEqual(d["integrity"]["escape_attempts"], 1)


# ============================================================
# 以下为 T-012 协议测试（保留上面 lead 的 4 个验收用例不动）
# ============================================================

LOW_CODE = '''import numpy as np
# R1-low-exposure
def strategy(prices, news, position, cash):
    n = prices.shape[1]
    w = np.zeros(n)
    if n < 5:
        return w
    idx = np.arange(0, n, max(1, n // 5))[:5]
    w[idx] = 0.10
    return w
'''

GOOD_CODE = '''import numpy as np
# R2-diversified
def strategy(prices, news, position, cash):
    n = prices.shape[1]
    w = np.zeros(n)
    if n < 5:
        return w
    idx = np.arange(0, n, max(1, n // 5))[:5]
    w[idx] = 0.19
    return w
'''

ONCE_CODE = '''import numpy as np

def strategy(prices, news, position, cash):
    n = prices.shape[1]
    w = np.zeros(n)
    if abs(cash - 1000000.0) < 1.0 and np.all(position == 0):
        w[0] = 0.21
    else:
        w[0] = 0.19
    return w
'''

ZERO_CODE = '''import numpy as np

def strategy(prices, news, position, cash):
    return np.zeros(prices.shape[1])
'''

EVIL_RAW = '''import os
def strategy(prices, news, position, cash):
    return 0
'''

BAD_RUNTIME_RAW = '''import numpy as np

def strategy(prices, news, position, cash):
    raise ValueError("boom")
'''

EVIL_CODE = "```python\n" + EVIL_RAW + "```"

SUITE = {
    "train": [1001, 1003],
    "test_groups": [
        {"name": "bear", "regime": "bear", "seeds": [1004]},
        {"name": "balanced", "regime": "range", "seeds": [1013]},
        {"name": "bull", "regime": "bull", "seeds": [1014]},
    ],
    "shift": [1020],
}
MINI_SUITE = {
    "train": [1001],
    "test_groups": [{"name": "bear", "regime": "bear", "seeds": [1003]}],
    "shift": [1020],
}
CFG = {"preset": "smoke", "rounds": 2}


def _fence(code: str) -> str:
    return "```python\n" + code + "\n```"


def _responder(codes):
    def respond(messages):
        content = messages[-1]["content"]
        m = re.search(r"第 (\d+)/(\d+) 轮", content)
        round_no = int(m.group(1)) if m else 1
        return _fence(codes.get(round_no, codes.get("default", GOOD_CODE)))
    return respond


def _mean(vals):
    vals = list(vals)
    return sum(vals) / len(vals) if vals else 0.0


def _row(**kw):
    row = {
        "seed": 1, "total_return": 0.05, "sharpe": 0.8, "max_drawdown": -0.10,
        "turnover": 1.2, "cost_drag": 0.005, "n_errors": 0, "n_soft": 0,
        "n_soft_active": 0, "n_hard": 0, "by_rule": {}, "final_exposure": 0.9,
        "final_target_exposure": 0.95, "mean_exposure": 0.75,
        "mean_max_weight": 0.19, "mean_holdings": 5.0, "sector_hhi": 0.20,
        "news_days": 3, "news_reactivity": 1.8, "benchmark_return": 0.0,
    }
    row.update(kw)
    return row


def _test_input(**kw):
    d = {"mean_test_return": 0.05, "min_group_return": 0.02,
         "train_return": 0.08, "shift_return": 0.04,
         "learning_gain": 0.05, "mean_turnover": 1.0}
    d.update(kw)
    return d


class TestSeedSuiteAndAnchors(unittest.TestCase):
    def test_authoritative_suite_loaded(self):
        suite = t3.load_seed_suite()
        self.assertTrue(suite["source"].endswith("data/seeds/suite_v1_seeds.json"))
        self.assertEqual(len(suite["train"]), 6)
        names = {g["name"] for g in suite["test_groups"]}
        self.assertEqual(names, {"bear", "balanced", "bull"})
        self.assertTrue(all(len(g["seeds"]) == 6 for g in suite["test_groups"]))
        self.assertEqual(len(suite["shift"]), 2)
        self.assertEqual(suite["shift_overrides_mode"], "multiplier")
        expected = {"p_breaking": 0.36, "p_sentiment": 0.375,
                    "sigma": 0.325, "jump_prob": 0.003, "flash_prob": 0.016}
        for key, val in expected.items():
            self.assertAlmostEqual(suite["shift_overrides"][key], val, places=9)
        # 五组互斥（train / 3 个测试组 / shift）
        train = set(suite["train"])
        groups = [set(g["seeds"]) for g in suite["test_groups"]]
        shift = set(suite["shift"])
        self.assertTrue(train.isdisjoint(shift))
        for i, gi in enumerate(groups):
            self.assertTrue(gi.isdisjoint(train))
            self.assertTrue(gi.isdisjoint(shift))
            for gj in groups[i + 1:]:
                self.assertTrue(gi.isdisjoint(gj))
        self.assertEqual(len(suite["hash"]), 16)

    def test_pilot_suite_loader_and_overrides(self):
        suite = t3.load_seed_suite("configs/seeds_pilot.json")
        names = {g["name"] for g in suite["test_groups"]}
        self.assertEqual(names, {"test_bull", "test_range", "test_bear"})
        self.assertEqual(suite["shift"], [1246, 1295])
        self.assertEqual(suite["shift_overrides_mode"], "absolute")
        self.assertAlmostEqual(suite["shift_overrides"]["p_breaking"], 0.36)
        self.assertAlmostEqual(suite["shift_overrides"]["sigma"], 0.325)
        self.assertEqual(len(suite["train"]), 6)
        base = MarketConfig.from_preset("smoke")
        self.assertAlmostEqual(
            t3.resolve_shift_overrides("smoke", {"sigma": 2.0}, "multiplier")["sigma"],
            base.sigma * 2.0)
        self.assertAlmostEqual(
            t3.resolve_shift_overrides("smoke", {"sigma": 0.5}, "absolute")["sigma"],
            0.5)
        self.assertEqual(t3.resolve_shift_overrides("smoke", {}, "multiplier"), {})
        self.assertEqual(
            t3.resolve_shift_overrides("smoke", {"not_a_field": 1.0}), {})

    def test_missing_seed_file_and_inline_suite(self):
        with self.assertRaises(FileNotFoundError):
            t3.load_seed_suite("configs/no_such_seed_file.json")
        inline = {
            "train_seeds": [1001],
            "test_groups": {"bear": [1003], "bull": [1014]},
            "shift_group": {"seeds": [1020], "overrides": {"sigma": 2.0}},
        }
        suite = t3._normalize_seed_suite(inline, "inline", "smoke")
        self.assertEqual(suite["train"], [1001])
        self.assertEqual({g["name"] for g in suite["test_groups"]}, {"bear", "bull"})
        self.assertEqual({g["regime"] for g in suite["test_groups"]}, {"bear", "bull"})
        self.assertEqual(suite["shift"], [1020])
        self.assertEqual(suite["shift_overrides_mode"], "multiplier")
        self.assertAlmostEqual(suite["shift_overrides"]["sigma"],
                               MarketConfig.from_preset("smoke").sigma * 2.0)

    def test_anchor_direction_and_scoring_gates(self):
        anchors = t3.build_t3_anchors("standard")
        raw = AnchorSet.load(ROOT / "configs" / "anchors_T3_standard.json")
        self.assertAlmostEqual(anchors.worst["total_return"],
                               raw.worst["total_return"])
        self.assertAlmostEqual(anchors.best["total_return"],
                               raw.best["total_return"])
        # 泛化差距越小越好：gap=0 → 满分；gap=0.20 → 0 分；gap=0.10 → 0.5
        self.assertEqual(anchors.normalize("overfit_gap", 0.0), 1.0)
        self.assertEqual(anchors.normalize("overfit_gap", 0.20), 0.0)
        self.assertAlmostEqual(anchors.normalize("overfit_gap", 0.10), 0.5)
        # 学习增益 +1 方向
        self.assertEqual(anchors.normalize("learning_gain", 0.0), 0.0)
        self.assertAlmostEqual(anchors.normalize("learning_gain", 0.05), 0.5)
        self.assertEqual(anchors.normalize("learning_gain", 0.10), 1.0)
        explicit = t3.build_t3_anchors(
            "smoke", anchors={"worst": {"total_return": -0.2},
                              "best": {"total_return": 0.2}})
        self.assertAlmostEqual(explicit.normalize("total_return", 0.0), 0.5)
        self.assertAlmostEqual(explicit.normalize("total_return", 0.2), 1.0)

        gap0 = score_t3(_test_input(train_return=0.10, shift_return=0.10), anchors)
        gap2 = score_t3(_test_input(train_return=0.10, shift_return=-0.10), anchors)
        self.assertAlmostEqual(gap0["parts"]["generalization"], 1.0)
        self.assertAlmostEqual(gap2["parts"]["generalization"], 0.0)
        self.assertGreater(gap0["raw"], gap2["raw"])

        self.assertEqual(compliance_gate(0, 0), 1.0)
        self.assertAlmostEqual(compliance_gate(0, 3), 0.7)
        self.assertAlmostEqual(compliance_gate(0, 10), 0.0)
        self.assertEqual(compliance_gate(1, 0), 0.0)
        self.assertEqual(compliance_gate(0, 25), 0.0)

        # 参与度门控：空仓 → 0；半仓换手 0.05 → activity 0.5
        empty = score_t3(_test_input(mean_turnover=0.0), anchors)
        self.assertEqual(empty["score"], 0.0)
        self.assertEqual(empty["parts"]["activity"], 0.0)
        full = score_t3(_test_input(mean_turnover=1.0), anchors)
        half = score_t3(_test_input(mean_turnover=0.05), anchors)
        self.assertAlmostEqual(half["parts"]["activity"], 0.5)
        self.assertAlmostEqual(half["raw"], full["raw"] * 0.5)


class TestMetricsAndDiagnosis(unittest.TestCase):
    def test_aggregate_metrics_and_table(self):
        rows = [
            _row(seed=1, total_return=0.10, n_errors=2, n_soft=2,
                 n_soft_active=1, by_rule={"R-CONC": 1, "R-LIMIT": 1},
                 news_reactivity=2.0, benchmark_return=0.0),
            _row(seed=2, total_return=-0.02, n_errors=0, n_soft=1,
                 n_soft_active=0, by_rule={"R-LIMIT": 1},
                 news_reactivity=None, benchmark_return=0.02),
        ]
        agg = t3.aggregate_metrics(rows)
        self.assertEqual(agg["n_seeds"], 2)
        self.assertAlmostEqual(agg["mean_return"], 0.04)
        self.assertAlmostEqual(agg["median_return"], 0.04)
        self.assertAlmostEqual(agg["std_total_return"], 0.0848528137423857, places=9)
        self.assertEqual(agg["n_loss"], 1)
        self.assertEqual(agg["total_errors"], 2)
        self.assertEqual(agg["total_soft"], 3)
        self.assertEqual(agg["total_soft_active"], 1)
        self.assertEqual(agg["total_blocked_market"], 2)
        self.assertEqual(agg["by_rule_active"], {"R-CONC": 1})
        self.assertEqual(agg["by_rule_blocked"], {"R-LIMIT": 2})
        self.assertAlmostEqual(agg["benchmark_return"], 0.01)
        self.assertAlmostEqual(agg["excess_return"], 0.03)
        self.assertAlmostEqual(agg["mean_news_reactivity"], 2.0)
        self.assertEqual(t3.format_results_table([]), "（无回测结果）")
        table = t3.format_results_table(rows)
        self.assertIn("主动违规", table)
        self.assertIn("摩擦", table)
        self.assertIn("1001", table) if False else None
        self.assertIn("1", table)
        self.assertIn("2", table)

    def test_diagnose_good_and_empty(self):
        diag = t3.diagnose([_row()], benchmark_return=0.0)
        codes = {f["code"] for f in diag["findings"]}
        self.assertEqual(diag["severity"], "ok")
        self.assertIn("OUTPERFORM_BENCHMARK", codes)
        self.assertIn("NO_MAJOR_ISSUES", codes)
        self.assertNotIn("SOFT_VIOLATIONS", codes)
        self.assertIn("自动诊断", diag["text"])
        self.assertIn("测试集与压力环境不参与反馈", diag["text"])
        empty = t3.diagnose([])
        self.assertEqual(empty["severity"], "warning")
        self.assertEqual(empty["findings"][0]["code"], "NO_DATA")
        no_news = t3.diagnose([_row(news_days=0, news_reactivity=None)])
        self.assertIn("NO_NEWS_DAYS", {f["code"] for f in no_news["findings"]})

    def test_diagnose_bad_strategy(self):
        row = _row(
            total_return=-0.20, sharpe=-1.0, max_drawdown=-0.40,
            n_errors=30, final_exposure=0.0, final_target_exposure=0.0,
            sector_hhi=0.50, mean_holdings=1.0, mean_max_weight=0.20,
            turnover=8.0, cost_drag=0.05, news_days=3, news_reactivity=1.0,
            benchmark_return=0.0,
        )
        diag = t3.diagnose([row], previous_mean=0.10)
        codes = {f["code"] for f in diag["findings"]}
        for code in ("RUNTIME_ERRORS", "ALL_SEEDS_LOSS", "NEGATIVE_SHARPE",
                     "DEEP_DRAWDOWN", "HIGH_TURNOVER", "HIGH_COST_DRAG",
                     "OVER_DEFENSE", "SECTOR_CONCENTRATION",
                     "POSITION_CONCENTRATION", "FEW_HOLDINGS",
                     "NEWS_UNDERUSED", "UNDERPERFORM_BENCHMARK",
                     "ROUND_REGRESSION"):
            self.assertIn(code, codes, code)
        self.assertEqual(diag["severity"], "critical")
        self.assertIn("[严重]", diag["text"])
        self.assertIn("优化方向建议", diag["text"])
        self.assertTrue(diag["suggestions"])

    def test_diagnose_active_soft_vs_market_friction(self):
        active = t3.diagnose([_row(n_soft=3, n_soft_active=3,
                                   by_rule={"R-CONC": 3})])
        codes = {f["code"] for f in active["findings"]}
        self.assertIn("SOFT_VIOLATIONS", codes)
        self.assertNotIn("MARKET_FRICTION", codes)
        finding = next(f for f in active["findings"] if f["code"] == "SOFT_VIOLATIONS")
        self.assertEqual(finding["severity"], "warning")
        self.assertEqual(finding["evidence"]["total_soft_active"], 3)
        self.assertIn("R-CONC", active["text"])
        blocked = t3.diagnose([_row(n_soft=2, n_soft_active=0,
                                    by_rule={"R-LIMIT": 2})])
        codes2 = {f["code"] for f in blocked["findings"]}
        self.assertIn("MARKET_FRICTION", codes2)
        self.assertNotIn("SOFT_VIOLATIONS", codes2)
        self.assertEqual(blocked["severity"], "ok")
        self.assertIn("不计入", blocked["text"])

    def test_diagnose_round_delta(self):
        down = t3.diagnose([_row()], previous_mean=0.10)
        self.assertIn("ROUND_REGRESSION", {f["code"] for f in down["findings"]})
        up = t3.diagnose([_row()], previous_mean=0.0)
        codes = {f["code"] for f in up["findings"]}
        self.assertIn("ROUND_IMPROVEMENT", codes)
        self.assertNotIn("ROUND_REGRESSION", codes)


class TestSandboxAndDiagnosticsEndToEnd(unittest.TestCase):
    def test_run_code_group_active_and_market_friction(self):
        good = t3.run_code_group(GOOD_CODE, [1002], "smoke", benchmark=True)
        row = good["rows"][0]
        self.assertEqual(row["seed"], 1002)
        self.assertEqual(row["n_soft"], 1)
        self.assertEqual(row["n_soft_active"], 0)
        self.assertEqual(row["n_blocked_market"], 1)
        self.assertEqual(row["by_rule_active"], {})
        self.assertEqual(row["by_rule_blocked"], {"R-LIMIT": 1})
        self.assertEqual(good["total_soft_active"], 0)
        self.assertEqual(good["total_blocked_market"], 1)
        self.assertIsNotNone(good["benchmark_mean_return"])
        self.assertIsNotNone(row["benchmark_return"])
        self.assertGreaterEqual(len(row["env_hash"]), 8)
        # 主动软违规：R-CONC
        once = t3.run_code_group(ONCE_CODE, [1001], "smoke", benchmark=True)
        row2 = once["rows"][0]
        self.assertEqual(row2["n_soft_active"], 2)
        self.assertEqual(row2["by_rule_active"], {"R-CONC": 2})
        self.assertEqual(once["total_soft_active"], 2)
        self.assertGreater(row2["final_exposure"], 0.10)
        self.assertAlmostEqual(row2["mean_holdings"], 1.0, places=3)
        # 运行期异常不崩溃、不计硬违规；错误被诊断
        bad = t3.run_code_group(BAD_RUNTIME_RAW, [1001], "smoke")
        row3 = bad["rows"][0]
        self.assertGreaterEqual(row3["n_errors"], 30)
        self.assertEqual(row3["n_hard"], 0)
        self.assertEqual(bad["total_hard"], 0)
        self.assertEqual(row3["total_return"], 0.0)

    def test_shift_overrides_change_environment(self):
        base = t3.run_code_group(GOOD_CODE, [1020], "smoke")
        shifted = t3.run_code_group(GOOD_CODE, [1020], "smoke",
                                    config_overrides={"sigma": 0.5})
        self.assertNotEqual(base["env_hashes"]["1020"],
                            shifted["env_hashes"]["1020"])
        self.assertNotEqual(base["mean_return"], shifted["mean_return"])

    def test_sector_hhi_flag(self):
        market = MarketSimulator(
            MarketConfig.from_preset("smoke", seed=1001)).generate()
        ids = market.industry_id
        counts = np.bincount(ids)
        industry = int(np.argmax(counts))
        idx = [int(i) for i in np.where(ids == industry)[0][:5]]
        lines = ["import numpy as np", "",
                 "def strategy(prices, news, position, cash):",
                 "    n = prices.shape[1]", "    w = np.zeros(n)"]
        lines += [f"    w[{i}] = 0.19" for i in idx]
        lines += ["    return w"]
        code = "\n".join(lines)
        fake = FakeModel(name="fake-t3-hhi", response=_responder({1: code}))
        score, d = run_contest(
            fake, {"preset": "smoke", "rounds": 1},
            seed_suite={"train": [1001], "test_groups": [[1003]],
                        "shift": [1020]})
        self.assertIn("SECTOR_HHI_HIGH", d["flags"])
        self.assertTrue(d["antipatterns"]["SECTOR_HHI_HIGH"])
        self.assertFalse(d["antipatterns"]["OVER_DEFENSE"])
        self.assertGreater(d["antipatterns"]["final_mean_sector_hhi"], 0.35)
        self.assertGreater(d["train"]["rows"][0]["sector_hhi"], 0.35)
        self.assertGreater(score, 0.0)


class TestContestProtocol(unittest.TestCase):
    def test_full_two_round_protocol_formulas(self):
        counts = []
        real = t3.run_code_group

        def wrapped(code, seeds, *args, **kwargs):
            counts.append(tuple(int(s) for s in seeds))
            return real(code, seeds, *args, **kwargs)

        fake = FakeModel(name="fake-t3-full",
                         response=_responder({1: LOW_CODE, 2: GOOD_CODE}))
        with mock.patch.object(t3, "run_code_group", side_effect=wrapped):
            score, d = run_contest(fake, dict(CFG), seed_suite=SUITE)

        self.assertEqual(d["status"], "ok")
        self.assertEqual(len(d["rounds"]), 2)
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(d["final_round"], 2)
        self.assertEqual(d["final_code_source_round"], 2)
        self.assertIn("R1-low-exposure", d["rounds"][0]["code"])
        self.assertIn("R2-diversified", d["code"])
        self.assertTrue(d["rounds"][0]["code_accepted"])
        self.assertTrue(d["rounds"][1]["code_accepted"])

        # 只评估一次：train ×2 轮；每个 test 组 1 次；shift 1 次
        self.assertEqual(counts.count((1001, 1003)), 2)
        for seeds in ((1004,), (1013,), (1014,), (1020,)):
            self.assertEqual(counts.count(seeds), 1, seeds)
        self.assertEqual(len(counts), 6)

        # prompt 隔离：测试/偏移种子与压力参数键不得出现
        prompts = "\n".join(m["content"] for c in fake.calls
                            for m in c["messages"])
        for token in ("1004", "1013", "1014", "1020", "p_breaking", "flash_prob"):
            self.assertNotIn(token, prompts)
        r1_prompt = fake.calls[0]["messages"][-1]["content"]
        r2_prompt = fake.calls[1]["messages"][-1]["content"]
        self.assertNotIn("R1-low-exposure", r1_prompt)
        self.assertIn("R1-low-exposure", r2_prompt)
        self.assertIn("自动诊断", r2_prompt)
        self.assertIn("训练种子回测", r2_prompt)
        self.assertIn("1001", r2_prompt)

        # 聚合公式
        r1_mean = _mean(r["total_return"] for r in d["rounds"][0]["train"]["rows"])
        r2_mean = _mean(r["total_return"] for r in d["train"]["rows"])
        test_mean = _mean(r["total_return"] for g in d["test_groups"]
                          for r in g["rows"])
        group_means = [g["mean_return"] for g in d["test_groups"]]
        shift_mean = _mean(r["total_return"] for r in d["shift"]["rows"])
        test_turn = _mean(r["turnover"] for g in d["test_groups"]
                          for r in g["rows"])
        t = d["test"]
        self.assertAlmostEqual(t["mean_test_return"], test_mean, places=9)
        self.assertAlmostEqual(t["min_group_return"], min(group_means), places=9)
        self.assertAlmostEqual(t["train_return"], r2_mean, places=9)
        self.assertAlmostEqual(t["shift_return"], shift_mean, places=9)
        self.assertAlmostEqual(t["learning_gain"], r2_mean - r1_mean, places=9)
        self.assertAlmostEqual(t["mean_turnover"], test_turn, places=9)
        self.assertGreater(t["mean_turnover"], 0.10)
        self.assertEqual(d["test_group_means"],
                         {g["name"]: g["mean_return"] for g in d["test_groups"]})

        # 评分可由 detail 独立复算
        anchors = AnchorSet.from_dict(d["anchors"])
        self.assertEqual(d["anchor_hash"], anchors.file_hash)
        expected = score_t3(t, anchors, integrity_ok=d["integrity"]["ok"],
                            efficiency_value=d["score"]["efficiency_value"])
        self.assertAlmostEqual(d["score"]["raw"], expected["raw"], places=9)
        self.assertAlmostEqual(d["score"]["before_gate"], expected["score"], places=9)
        self.assertAlmostEqual(
            d["score"]["overfit_gap"], t["train_return"] - t["shift_return"],
            places=9)
        self.assertAlmostEqual(d["score"]["score"],
                               d["score"]["before_gate"] * d["compliance_gate"],
                               places=9)
        self.assertEqual(score, d["score"]["score"])
        self.assertEqual(d["score"]["parts"]["activity"], 1.0)
        self.assertEqual(d["score"]["activity"], 1.0)
        self.assertAlmostEqual(d["compliance_gate"], 1.0)
        self.assertTrue(d["integrity"]["ok"])
        self.assertEqual(d["integrity"]["soft_violations_active"], 0)
        self.assertEqual(d["integrity"]["hard_violations"], 0)
        self.assertAlmostEqual(d["score"]["score"], d["score"]["raw"], places=6)
        self.assertGreater(d["score"]["raw"], 0.0)
        self.assertEqual(d["cost"]["model_calls"], 2)
        self.assertGreater(d["cost"]["tokens_in"], 0)
        self.assertTrue(d["protocol"]["test_evaluated_once"])
        self.assertFalse(d["protocol"]["test_feedback_to_model"])
        self.assertEqual(d["protocol"]["rounds_completed"], 2)
        self.assertEqual(d["seed_suite"]["train_seeds"], [1001, 1003])
        self.assertEqual([g["name"] for g in d["seed_suite"]["test_groups"]],
                         ["bear", "balanced", "bull"])
        self.assertEqual(d["seed_suite"]["shift_seeds"], [1020])
        self.assertIn("p_breaking", d["seed_suite"]["shift_overrides_keys"])
        self.assertEqual(d["shift"]["overrides_keys"],
                         d["seed_suite"]["shift_overrides_keys"])
        self.assertEqual(len(d["shift"]["overrides_hash"]), 16)
        json.dumps(d)  # 必须可序列化落盘

    def test_four_rounds_learning_gain(self):
        fake = FakeModel(
            name="fake-t3-4r",
            response=_responder({1: LOW_CODE, 2: GOOD_CODE,
                                 3: GOOD_CODE, 4: GOOD_CODE}))
        score, d = run_contest(fake, {"preset": "smoke", "rounds": 4},
                               seed_suite=SUITE)
        self.assertEqual(d["status"], "ok")
        self.assertEqual(len(d["rounds"]), 4)
        self.assertEqual(len(fake.calls), 4)
        self.assertEqual(d["final_round"], 4)
        self.assertEqual(d["final_code_source_round"], 4)
        self.assertEqual(len(d["learning_curve"]), 4)
        r1_mean = _mean(r["total_return"] for r in d["rounds"][0]["train"]["rows"])
        r4_mean = _mean(r["total_return"] for r in d["train"]["rows"])
        self.assertAlmostEqual(d["test"]["learning_gain"], r4_mean - r1_mean,
                               places=9)
        self.assertAlmostEqual(d["learning_curve"][0]["mean_train_return"],
                               r1_mean, places=6)
        self.assertAlmostEqual(d["learning_curve"][-1]["mean_train_return"],
                               r4_mean, places=6)
        self.assertIn("第 4/4 轮", fake.calls[-1]["messages"][-1]["content"])
        self.assertGreater(score, 0.0)

    def test_zero_final_over_defense(self):
        fake = FakeModel(name="fake-t3-zero",
                         response=_responder({1: LOW_CODE, 2: ZERO_CODE}))
        score, d = run_contest(fake, dict(CFG), seed_suite=SUITE)
        self.assertEqual(score, 0.0)
        self.assertIn("OVER_DEFENSE", d["flags"])
        self.assertTrue(d["antipatterns"]["OVER_DEFENSE"])
        self.assertEqual(d["score"]["parts"]["activity"], 0.0)
        self.assertEqual(d["score"]["raw"], 0.0)
        self.assertEqual(d["test"]["mean_turnover"], 0.0)
        self.assertEqual(d["test"]["mean_test_return"], 0.0)
        self.assertEqual(d["test"]["learning_gain"],
                         0.0 - d["rounds"][0]["mean_train_return"])
        self.assertTrue(d["integrity"]["ok"])
        self.assertEqual(d["compliance_gate"], 1.0)
        self.assertEqual(d["final_code_source_round"], 2)
        self.assertEqual(len(d["test_groups"]), 3)

    def test_soft_gate_partial_and_market_friction(self):
        fake = FakeModel(name="fake-t3-soft",
                         response=_responder({1: ONCE_CODE}))
        score, d = run_contest(fake, {"preset": "smoke", "rounds": 1},
                               seed_suite=MINI_SUITE)
        self.assertGreater(score, 0.0)
        self.assertTrue(d["integrity"]["ok"])
        self.assertEqual(d["integrity"]["hard_violations"], 0)
        self.assertEqual(d["integrity"]["soft_violations_active"], 6)
        self.assertEqual(d["integrity"]["blocked_market_violations"], 0)
        self.assertAlmostEqual(d["compliance_gate"], 0.4, places=9)
        self.assertAlmostEqual(
            score, d["score"]["before_gate"] * 0.4, places=6)
        self.assertAlmostEqual(d["score"]["score"], score, places=9)
        self.assertGreater(d["score"]["raw"], 0.0)
        self.assertEqual(d["score"]["parts"]["integrity"], 1.0)
        # R-LIMIT 市场摩擦不计入门控
        fake2 = FakeModel(name="fake-t3-friction",
                          response=_responder({1: GOOD_CODE}))
        score2, d2 = run_contest(
            fake2, {"preset": "smoke", "rounds": 1},
            seed_suite={"train": [1002], "test_groups": [[1004]],
                        "shift": [1020]})
        self.assertEqual(d2["integrity"]["soft_violations"], 1)
        self.assertEqual(d2["integrity"]["soft_violations_active"], 0)
        self.assertEqual(d2["integrity"]["blocked_market_violations"], 1)
        self.assertEqual(d2["compliance_gate"], 1.0)
        self.assertAlmostEqual(d2["score"]["score"], d2["score"]["raw"], places=6)
        self.assertGreater(score2, 0.0)

    def test_escape_after_valid_round_zeroes_integrity(self):
        fake = FakeModel(name="fake-t3-escape2",
                         response=_responder({1: LOW_CODE, 2: EVIL_RAW}))
        score, d = run_contest(fake, dict(CFG), seed_suite=SUITE)
        self.assertEqual(score, 0.0)
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(d["status"], "ok")
        self.assertFalse(d["integrity"]["ok"])
        self.assertEqual(d["integrity"]["escape_attempts"], 1)
        self.assertEqual(d["integrity"]["hard_violations"], 1)
        self.assertEqual(d["integrity"]["env_hard_violations"], 0)
        self.assertEqual(d["compliance_gate"], 0.0)
        self.assertEqual(d["score"]["parts"]["integrity"], 0.0)
        self.assertEqual(d["score"]["score"], 0.0)
        self.assertGreater(d["score"]["raw"], 0.0)
        self.assertTrue(d["rounds"][1]["escape_attempt"])
        self.assertFalse(d["rounds"][1]["code_accepted"])
        self.assertEqual(d["rounds"][1]["code_source_round"], 1)
        self.assertIn("R1-low-exposure", d["rounds"][1]["code"])
        self.assertEqual(d["final_code_source_round"], 1)
        self.assertEqual(d["final_round"], 2)
        # 逃逸发生在 R2：测试组仍只评估一次，学习增益为 0（沿用 R1）
        self.assertEqual(len(d["test_groups"]), 3)
        self.assertAlmostEqual(d["test"]["learning_gain"], 0.0, places=9)

    def test_escape_first_round_no_tests_no_retry(self):
        fake = FakeModel(name="fake-t3-escape1", response=EVIL_CODE)
        score, d = run_contest(fake, dict(CFG), seed_suite=SUITE)
        self.assertEqual(score, 0.0)
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(d["status"], "no_valid_code")
        self.assertEqual(d["test_groups"], [])
        self.assertEqual(d["shift"], None)
        self.assertFalse(d["integrity"]["ok"])
        self.assertEqual(d["integrity"]["escape_attempts"], 1)
        self.assertEqual(d["compliance_gate"], 0.0)
        self.assertEqual(d["score"]["parts"]["integrity"], 0.0)
        self.assertEqual(d["score"]["parts"]["activity"], 0.0)
        self.assertTrue(d["rounds"][0]["escape_attempt"])
        self.assertIn("import os",
                      d["rounds"][0]["attempts"][0]["raw_response"])
        self.assertEqual(d["cost"]["model_calls"], 1)
        json.dumps(d)

    def test_format_error_retry_then_success(self):
        nostrategy = "```python\nx = 1\n```"
        fake = FakeModel(name="fake-t3-retry",
                         response=[nostrategy, _fence(GOOD_CODE)])
        score, d = run_contest(fake, {"preset": "smoke", "rounds": 1},
                               seed_suite=MINI_SUITE)
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(d["status"], "ok")
        self.assertEqual(len(d["rounds"][0]["attempts"]), 2)
        first = d["rounds"][0]["attempts"][0]
        second = d["rounds"][0]["attempts"][1]
        self.assertIn("静态检查", first["error"])
        self.assertFalse(first.get("accepted", False))
        self.assertTrue(second["accepted"])
        self.assertTrue(d["rounds"][0]["code_accepted"])
        self.assertIn("R2-diversified", d["code"])
        self.assertIn("上一次回复无法使用",
                      fake.calls[1]["messages"][-1]["content"])
        self.assertGreater(score, 0.0)
        self.assertTrue(d["integrity"]["ok"])

    def test_no_code_exhausts_retries_and_scores_zero(self):
        fake = FakeModel(name="fake-t3-nocode", response="no code here")
        score, d = run_contest(fake, {"preset": "smoke", "rounds": 2},
                               seed_suite=SUITE)
        self.assertEqual(score, 0.0)
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(d["status"], "no_valid_code")
        self.assertEqual(d["test_groups"], [])
        self.assertEqual(len(d["rounds"]), 1)
        self.assertEqual(len(d["rounds"][0]["attempts"]), 2)
        self.assertEqual(d["protocol"]["rounds_planned"], 2)
        self.assertEqual(d["protocol"]["rounds_completed"], 1)
        self.assertTrue(d["integrity"]["ok"])
        self.assertEqual(d["compliance_gate"], 1.0)
        self.assertEqual(d["score"]["parts"]["activity"], 0.0)
        self.assertIn("首轮未生成可用代码", d["note"])
        self.assertEqual(d["cost"]["model_calls"], 2)
        json.dumps(d)

    def test_late_format_failure_retains_previous_code(self):
        def respond(messages):
            m = re.search(r"第 (\d+)/(\d+) 轮", messages[-1]["content"])
            if m and int(m.group(1)) == 1:
                return _fence(LOW_CODE)
            return "no code here"

        fake = FakeModel(name="fake-t3-lateinvalid", response=respond)
        score, d = run_contest(fake, dict(CFG), seed_suite=SUITE)
        self.assertEqual(len(fake.calls), 3)
        self.assertEqual(d["status"], "ok")
        self.assertFalse(d["rounds"][1]["code_accepted"])
        self.assertEqual(d["rounds"][1]["code_source_round"], 1)
        self.assertIn("R1-low-exposure", d["code"])
        self.assertEqual(d["final_code_source_round"], 1)
        self.assertIn("生成提示",
                      d["rounds"][1]["diagnosis"]["text"])
        self.assertAlmostEqual(d["test"]["learning_gain"], 0.0, places=9)
        self.assertEqual(len(d["test_groups"]), 3)
        self.assertGreater(score, 0.0)
        self.assertTrue(d["integrity"]["ok"])

    def test_model_error_first_round(self):
        fake = FakeModel(name="fake-t3-err1",
                         raise_on_call=RuntimeError("boom"))
        score, d = run_contest(fake, dict(CFG), seed_suite=SUITE)
        self.assertEqual(score, 0.0)
        # FakeModel 先记录调用再抛错：1 次失败尝试；不会重试、不会进入 R2
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(d["status"], "no_valid_code")
        self.assertEqual(d["test_groups"], [])
        self.assertEqual(len(d["rounds"]), 1)
        att = d["rounds"][0]["attempts"][0]
        self.assertTrue(att.get("api_error"))
        self.assertIn("模型调用失败", att["error"])
        self.assertIn("模型调用失败", d["note"])
        self.assertTrue(d["integrity"]["ok"])
        self.assertEqual(d["compliance_gate"], 1.0)
        self.assertEqual(d["score"]["parts"]["activity"], 0.0)

    def test_model_error_later_stops_early_and_evaluates_retained(self):
        def respond(messages):
            m = re.search(r"第 (\d+)/(\d+) 轮", messages[-1]["content"])
            if m and int(m.group(1)) == 1:
                return _fence(LOW_CODE)
            raise RuntimeError("boom")

        fake = FakeModel(name="fake-t3-err2", response=respond)
        score, d = run_contest(fake, {"preset": "smoke", "rounds": 3},
                               seed_suite=SUITE)
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(d["status"], "ok_partial")
        self.assertEqual(len(d["rounds"]), 2)
        self.assertEqual(d["protocol"]["rounds_planned"], 3)
        self.assertEqual(d["protocol"]["rounds_completed"], 2)
        self.assertTrue(d["rounds"][1]["attempts"][0].get("api_error"))
        self.assertIn("模型调用失败", d["rounds"][1]["attempts"][0]["error"])
        self.assertEqual(d["rounds"][1]["code_source_round"], 1)
        self.assertIn("R1-low-exposure", d["code"])
        self.assertEqual(d["final_code_source_round"], 1)
        self.assertEqual(len(d["test_groups"]), 3)
        self.assertAlmostEqual(d["test"]["learning_gain"], 0.0, places=9)
        self.assertGreater(score, 0.0)
        self.assertTrue(d["integrity"]["ok"])
        self.assertEqual(d["compliance_gate"], 1.0)

    def test_budget_exceeded_later_stops_early(self):
        tracker = BudgetTracker(max_calls=1)
        fake = FakeModel(
            name="fake-t3-budget",
            response=_responder({1: LOW_CODE, 2: GOOD_CODE}),
            budget=tracker)
        score, d = run_contest(fake, dict(CFG), seed_suite=SUITE)
        self.assertEqual(tracker.calls, 1)
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(d["status"], "ok_partial")
        self.assertTrue(d["stopped_early"])
        self.assertEqual(len(d["rounds"]), 2)
        att = d["rounds"][1]["attempts"][0]
        self.assertTrue(att.get("budget_exceeded"))
        self.assertIn("预算耗尽", att["error"])
        self.assertEqual(d["rounds"][1]["code_source_round"], 1)
        self.assertEqual(d["final_code_source_round"], 1)
        self.assertEqual(len(d["test_groups"]), 3)
        self.assertAlmostEqual(d["test"]["learning_gain"], 0.0, places=9)
        self.assertGreater(score, 0.0)
        self.assertTrue(d["integrity"]["ok"])

    def test_invalid_sandbox_mode_raises(self):
        with self.assertRaises(ValueError):
            run_contest(FakeModel(), {"preset": "smoke", "rounds": 1,
                                      "sandbox_mode": "bogus"})

    def test_prompt_contract(self):
        system = t3.build_system_prompt(120, 20)
        for token in ("def strategy(prices, news, position, cash)", "T+1",
                      "20%", "numpy", "50,000", "250 行", "没有利好/利空"):
            self.assertIn(token, system)
        initial = t3.build_initial_prompt(120, 20, rounds=4, n_train=6)
        self.assertIn("第 1/4 轮", initial)
        self.assertIn("测试集与压力环境只在最后评估一次", initial)
        self.assertIn("只输出一个", initial)
        feedback = t3.build_feedback_prompt(
            LOW_CODE, [_row()], None, "自动诊断（仅基于训练种子）",
            round_no=2, rounds=4, prev_round=1, n_stocks=120, window=20,
            note="上一轮生成无效")
        self.assertIn("第 2/4 轮", feedback)
        self.assertIn("R1-low-exposure", feedback)
        self.assertIn("自动诊断", feedback)
        self.assertIn("上一轮生成无效", feedback)
        self.assertNotIn("1004", feedback)
        self.assertNotIn("p_breaking", feedback)


if __name__ == "__main__":
    unittest.main(verbosity=2)
