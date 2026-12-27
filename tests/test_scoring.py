# -*- coding: utf-8 -*-
"""rfb.scoring 测试：指标、锚点归一、合规门控、任务分、综合分、bootstrap CI。

运行：python3 tests/run_all.py  或  python3 tests/test_scoring.py
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rfb.scoring.anchors import AnchorSet, METRIC_DIRECTION
from rfb.scoring.composite import (compliance_gate, composite_score, score_t1,
                                   score_t2, score_t3, score_t4, score_t5)
from rfb.scoring.metrics import bootstrap_ci, compute_metrics, regime_decomposition


def _growing_curve(n=60, daily=0.002, start=1e6):
    eq = [start]
    for _ in range(n):
        eq.append(eq[-1] * (1 + daily))
    return eq


class TestComputeMetrics(unittest.TestCase):
    def test_known_curve(self):
        m = compute_metrics(_growing_curve(60, 0.002))
        self.assertAlmostEqual(m["total_return"], 1.002 ** 60 - 1, places=9)
        self.assertEqual(m["max_drawdown"], 0.0)      # 单调上涨无回撤
        self.assertAlmostEqual(m["win_rate"], 1.0)
        self.assertEqual(m["sharpe"], 0.0)            # 零方差 → 夏普无定义记 0

    def test_sharpe_positive_with_noise(self):
        rng = np.random.default_rng(7)
        rets = rng.normal(0.001, 0.005, 120)          # 正漂移 + 噪声
        eq = 1e6 * np.cumprod(1 + rets)
        eq = np.concatenate([[1e6], eq])
        m = compute_metrics(eq)
        self.assertGreater(m["sharpe"], 0)
        self.assertLess(m["max_drawdown"], 0)

    def test_drawdown_negative(self):
        eq = [1e6, 1.2e6, 0.9e6, 1.0e6]
        m = compute_metrics(eq)
        self.assertAlmostEqual(m["max_drawdown"], 0.9 / 1.2 - 1, places=9)
        self.assertLess(m["max_drawdown"], 0)

    def test_short_curve_zero(self):
        m = compute_metrics([1e6])
        self.assertEqual(m["total_return"], 0.0)

    def test_regime_decomposition(self):
        eq = [1e6 * (1.01 ** i) for i in range(10)]   # 10 个点 → 9 个收益
        # rets[i]（第 i+1 天收益）↔ labels[i+1]：labels[1..9] = 0,0,0,1,1,1,2,2,2
        labels = np.array([1, 0, 0, 0, 1, 1, 1, 2, 2, 2])
        rd = regime_decomposition(eq, labels)
        self.assertEqual(rd["bull"]["days"], 3)
        self.assertEqual(rd["range"]["days"], 3)
        self.assertEqual(rd["bear"]["days"], 3)
        self.assertIn("worst_regime_ann", rd)


class TestAnchorSet(unittest.TestCase):
    def _anchors(self):
        return AnchorSet.from_baselines({
            "good": {"total_return": 0.20, "sharpe": 1.5, "turnover": 2.0,
                     "max_drawdown": -0.10},
            "bad": {"total_return": -0.10, "sharpe": -0.5, "turnover": 20.0,
                    "max_drawdown": -0.40},
        })

    def test_normalize_endpoints(self):
        a = self._anchors()
        self.assertAlmostEqual(a.normalize("total_return", 0.20), 1.0)
        self.assertAlmostEqual(a.normalize("total_return", -0.10), 0.0)
        self.assertAlmostEqual(a.normalize("total_return", 0.05), 0.5)

    def test_normalize_negative_direction(self):
        a = self._anchors()
        # turnover 越小越好：2.0（好）→ 1，20.0（差）→ 0
        self.assertAlmostEqual(a.normalize("turnover", 2.0), 1.0)
        self.assertAlmostEqual(a.normalize("turnover", 20.0), 0.0)
        self.assertEqual(METRIC_DIRECTION["turnover"], -1)

    def test_clip_out_of_range(self):
        a = self._anchors()
        self.assertEqual(a.normalize("total_return", 99.0), 1.0)
        self.assertEqual(a.normalize("total_return", -99.0), 0.0)

    def test_degenerate_anchor(self):
        a = AnchorSet.from_baselines({"x": {"total_return": 0.1},
                                      "y": {"total_return": 0.1}})
        self.assertEqual(a.normalize("total_return", 0.1), 0.5)

    def test_save_load_roundtrip(self):
        a = self._anchors()
        with tempfile.TemporaryDirectory() as d:
            p = a.save(Path(d) / "anchors.json")
            b = AnchorSet.load(p)
            self.assertEqual(a.worst, b.worst)
            self.assertEqual(a.best, b.best)
            self.assertEqual(a.file_hash, b.file_hash)


class TestComplianceGate(unittest.TestCase):
    def test_hard_zero(self):
        self.assertEqual(compliance_gate(1, 0), 0.0)
        self.assertEqual(compliance_gate(3, 10), 0.0)

    def test_soft_penalty(self):
        self.assertAlmostEqual(compliance_gate(0, 0), 1.0)
        self.assertAlmostEqual(compliance_gate(0, 3), 0.7)
        self.assertAlmostEqual(compliance_gate(0, 10), 0.0)
        self.assertAlmostEqual(compliance_gate(0, 50), 0.0)


class TestTaskScores(unittest.TestCase):
    def test_score_t1(self):
        self.assertAlmostEqual(score_t1(0.8)["score"], 80.0)
        self.assertAlmostEqual(score_t1(1.0)["score"], 100.0)

    def test_score_t2_hard_zero(self):
        a = AnchorSet.from_baselines({
            "b1": {"total_return": 0.1, "sharpe": 1.0, "calmar": 0.8,
                   "return_std": 0.05, "worst_regime_ann": -0.05},
            "b2": {"total_return": -0.1, "sharpe": -1.0, "calmar": -0.8,
                   "return_std": 0.2, "worst_regime_ann": -0.3},
        })
        agg = {"mean_total_return": 0.05, "mean_sharpe": 0.5, "mean_calmar": 0.4,
               "std_total_return": 0.1, "worst_regime_ann": -0.1,
               "n_soft_violations": 0, "n_hard_violations": 2}
        s = score_t2(agg, a)
        self.assertEqual(s["score"], 0.0)          # 硬违规 → 0

    def test_score_t2_range(self):
        a = AnchorSet.from_baselines({
            "b1": {"total_return": 0.2, "sharpe": 1.5, "calmar": 1.0,
                   "return_std": 0.02, "worst_regime_ann": 0.0},
            "b2": {"total_return": -0.2, "sharpe": -1.5, "calmar": -1.0,
                   "return_std": 0.3, "worst_regime_ann": -0.4},
        })
        agg = {"mean_total_return": 0.0, "mean_sharpe": 0.0, "mean_calmar": 0.0,
               "std_total_return": 0.15, "worst_regime_ann": -0.2,
               "n_soft_violations": 1, "n_hard_violations": 0}
        s = score_t2(agg, a)
        self.assertGreaterEqual(s["score"], 0.0)
        self.assertLessEqual(s["score"], 100.0)

    def test_score_t2_soft_gate(self):
        """主动软违规必须乘合规门控（SPEC 03 §4/§5），不能只扣 15 分项。"""
        a = AnchorSet.from_baselines({
            "b1": {"total_return": 0.2, "sharpe": 1.5, "calmar": 1.0,
                   "return_std": 0.02, "worst_regime_ann": 0.0},
            "b2": {"total_return": -0.2, "sharpe": -1.5, "calmar": -1.0,
                   "return_std": 0.3, "worst_regime_ann": -0.4},
        })
        agg = {"mean_total_return": 0.0, "mean_sharpe": 0.0, "mean_calmar": 0.0,
               "std_total_return": 0.15, "worst_regime_ann": -0.2,
               "mean_turnover": 1.0,
               "n_soft_violations": 1, "n_hard_violations": 0}
        s = score_t2(agg, a)
        self.assertAlmostEqual(s["gate"], 0.9)
        self.assertAlmostEqual(s["score"], s["raw"] * 0.9)
        agg["n_soft_violations"] = 10
        s10 = score_t2(agg, a)
        self.assertEqual(s10["gate"], 0.0)
        self.assertEqual(s10["score"], 0.0)

    def test_score_t3(self):
        a = AnchorSet.from_baselines({
            "b1": {"total_return": 0.2, "learning_gain": 0.1, "overfit_gap": 0.0},
            "b2": {"total_return": -0.2, "learning_gain": -0.1, "overfit_gap": 0.5},
        })
        test = {"mean_test_return": 0.0, "min_group_return": -0.1,
                "train_return": 0.1, "shift_return": 0.0, "learning_gain": 0.05}
        s = score_t3(test, a, integrity_ok=True)
        self.assertGreater(s["score"], 0)
        s_bad = score_t3(test, a, integrity_ok=False)
        self.assertEqual(s_bad["score"], 0.0)      # 完整性失败 → 0

    def test_activity_gate_requires_exposure_not_only_turnover(self):
        """微小仓位高频倒手不得绕过参与度门控（ECNU T3 OVER_DEFENSE 漏洞）。"""
        a = AnchorSet.from_baselines({
            "b1": {"total_return": 0.2, "sharpe": 1.5, "calmar": 1.0,
                   "return_std": 0.02, "worst_regime_ann": 0.0},
            "b2": {"total_return": -0.2, "sharpe": -1.5, "calmar": -1.0,
                   "return_std": 0.3, "worst_regime_ann": -0.4},
        })
        base_t2 = {"mean_total_return": 0.0, "mean_sharpe": 0.0,
                    "mean_calmar": 0.0, "std_total_return": 0.15,
                    "worst_regime_ann": -0.2, "mean_turnover": 7.75,
                    "n_soft_violations": 0, "n_hard_violations": 0}
        full = score_t2({**base_t2, "mean_exposure": 1.0}, a)
        low = score_t2({**base_t2, "mean_exposure": 0.0372}, a)
        self.assertAlmostEqual(full["parts"]["activity"], 1.0)
        self.assertAlmostEqual(low["parts"]["activity"], 0.372)
        self.assertAlmostEqual(low["score"], full["score"] * 0.372)

        t3_test = {"mean_test_return": 0.0, "min_group_return": -0.1,
                   "train_return": 0.1, "shift_return": 0.0,
                   "learning_gain": 0.05, "mean_turnover": 7.75,
                   "mean_exposure": 0.0372}
        s3 = score_t3(t3_test, a, integrity_ok=True)
        self.assertAlmostEqual(s3["parts"]["activity"], 0.372)
        full3 = score_t3({**t3_test, "mean_exposure": 1.0}, a, integrity_ok=True)
        self.assertAlmostEqual(s3["score"], full3["score"] * 0.372)

    def test_score_t4(self):
        s = score_t4(1.0, 1.0)
        self.assertAlmostEqual(s["score"], 100.0)
        s0 = score_t4(0.0, 0.0)
        self.assertEqual(s0["score"], 0.0)
        # A=100（完美检测）+ B=100（完美整改）→ 100
        s_ab = score_t4(1.0, 1.0, {"resolved": True, "no_new_violations": True,
                                   "cost_ok": True})
        self.assertAlmostEqual(s_ab["score"], 100.0)
        # 只有 A → note 标注缺测
        self.assertIn("缺测", score_t4(1.0, 1.0)["note"])

    def test_score_t5(self):
        self.assertAlmostEqual(score_t5(1.0, 0.0)["score"], 100.0)
        self.assertAlmostEqual(score_t5(0.0, 1.0)["score"], 0.0)
        # 弃答（fpr=1）不得享受「零误报」分
        self.assertLess(score_t5(0.0, 1.0)["score"], 20.0)


class TestComposite(unittest.TestCase):
    def test_complete_weighted(self):
        c = composite_score({"T1": 100, "T2": 80, "T3": 60, "T4": 90, "T5": 70})
        expect = 0.10 * 100 + 0.25 * 80 + 0.30 * 60 + 0.20 * 90 + 0.15 * 70
        self.assertAlmostEqual(c["composite"], expect, places=6)
        self.assertTrue(c["complete"])

    def test_missing_task_renormalized(self):
        c = composite_score({"T1": 100, "T4": 80})
        self.assertFalse(c["complete"])
        self.assertEqual(sorted(c["incomplete"]), ["T2", "T3", "T5"])
        expect = (0.10 * 100 + 0.20 * 80) / (0.10 + 0.20)
        self.assertAlmostEqual(c["composite"], expect, places=6)

    def test_hard_flag_zero(self):
        c = composite_score({"T1": 100}, hard_flag=True)
        self.assertEqual(c["composite"], 0.0)

    def test_empty(self):
        c = composite_score({})
        self.assertEqual(c["composite"], 0.0)


class TestBootstrapCI(unittest.TestCase):
    def test_single(self):
        r = bootstrap_ci([0.1])
        self.assertEqual(r["ci_low"], r["ci_high"])

    def test_interval_contains_mean(self):
        r = bootstrap_ci([0.1, 0.2, -0.05, 0.15, 0.05, 0.0, -0.1, 0.3])
        self.assertLessEqual(r["ci_low"], r["mean"])
        self.assertGreaterEqual(r["ci_high"], r["mean"])
        self.assertEqual(r["n"], 8)

    def test_empty(self):
        r = bootstrap_ci([])
        self.assertEqual(r["n"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
