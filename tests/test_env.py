# -*- coding: utf-8 -*-
"""rfb.env 测试：确定性、延迟执行、分红、违规记录、指标口径。

运行：python3 tests/run_all.py  或  python3 tests/test_env.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rfb.env.config import MarketConfig, env_hash
from rfb.env.market import (EnvConfig, Market, MarketSimulator, TradingEnv,
                            run_backtest)
from rfb.env.baselines import (EqualWeightAgent, compute_baselines,
                               build_baseline_anchors)


def synthetic_market(n_days=6, n_stocks=3, price_path=None, div=None,
                     limits=0.1, suspended=None):
    """手工构造的市场（绕开模拟器，精确控制价格/停牌/分红）。"""
    cfg = MarketConfig(n_stocks=n_stocks, n_days=n_days, seed=1)
    prices = np.full((n_days, n_stocks), 10.0)
    if price_path is not None:
        prices[:] = np.asarray(price_path, dtype=float)
    return Market(
        prices=prices,
        regime_labels=np.zeros(n_days, dtype=int),
        crisis_flags=np.zeros(n_days, dtype=bool),
        volumes=np.full((n_days, n_stocks), 5e7),
        suspended=(np.zeros((n_days, n_stocks), dtype=bool) if suspended is None
                   else suspended),
        events=[],
        stock_names=[f"S{i}" for i in range(n_stocks)],
        industry_id=np.zeros(n_stocks, dtype=int),
        sectors=["主板"] * n_stocks,
        price_limits=np.full(n_stocks, limits),
        st_mask=np.zeros(n_stocks, dtype=bool),
        env_hash="synthetic",
        config=cfg,
        dividends=div,
    )


class TestDeterminism(unittest.TestCase):
    def test_same_seed_identical(self):
        m1 = MarketSimulator(MarketConfig.from_preset("smoke", seed=101)).generate()
        m2 = MarketSimulator(MarketConfig.from_preset("smoke", seed=101)).generate()
        self.assertTrue(np.array_equal(m1.prices, m2.prices))
        self.assertEqual(m1.env_hash, m2.env_hash)

    def test_different_seed_differs(self):
        m1 = MarketSimulator(MarketConfig.from_preset("smoke", seed=101)).generate()
        m2 = MarketSimulator(MarketConfig.from_preset("smoke", seed=102)).generate()
        self.assertFalse(np.array_equal(m1.prices, m2.prices))
        self.assertNotEqual(m1.env_hash, m2.env_hash)

    def test_hash_sensitive_to_config(self):
        a = env_hash(MarketConfig.from_preset("smoke", seed=101))
        b = env_hash(MarketConfig.from_preset("smoke", seed=101, n_stocks=31))
        self.assertNotEqual(a, b)

    def test_regime_and_crisis_present(self):
        m = MarketSimulator(MarketConfig.from_preset("smoke", seed=101)).generate()
        self.assertEqual(m.regime_labels.shape, (40,))
        self.assertTrue(set(np.unique(m.regime_labels)) <= {0, 1, 2})
        self.assertEqual(m.crisis_flags.shape, (40,))


class TestExecutionTiming(unittest.TestCase):
    """spec/02 §4.3：t 决策 → t+1 执行（延迟执行）。"""

    def test_first_action_executes_next_day(self):
        mkt = synthetic_market(n_days=5)
        env = TradingEnv(mkt, EnvConfig())
        self.assertEqual(env.equity_curve[0], env.cfg.initial_cash)
        env.step(np.ones(3) / 3)          # t=1：无挂单可执行
        self.assertEqual(env.shares.sum(), 0.0)
        env.step(None)                     # t=2：执行首日决策
        self.assertGreater(env.shares.sum(), 0.0)

    def test_none_is_hold(self):
        mkt = synthetic_market(n_days=6)
        env = TradingEnv(mkt, EnvConfig())
        env.step(np.ones(3) / 3)
        env.step(None)                     # 执行买入
        shares_after_buy = env.shares.copy()
        n_trades = len(env.trades)
        env.step(None)                     # 持有不动
        self.assertTrue(np.array_equal(env.shares, shares_after_buy))
        self.assertEqual(len(env.trades), n_trades)


class TestViolationRules(unittest.TestCase):
    def _env_with_action(self, action, day_offset=1):
        mkt = synthetic_market(n_days=6)
        env = TradingEnv(mkt, EnvConfig())
        env.step(action)                   # t=1 挂单
        env.step(None)                     # t=2 执行
        return env

    def test_r_short(self):
        env = self._env_with_action(np.array([-0.5, 0.75, 0.75]))
        self.assertIn("R-SHORT", [v.rule_id for v in env.violations])
        self.assertTrue((env.shares >= 0).all())

    def test_r_pos(self):
        env = self._env_with_action(np.array([0.75, 0.75, 0.75]))
        self.assertIn("R-POS", [v.rule_id for v in env.violations])

    def test_r_conc(self):
        env = self._env_with_action(np.array([0.5, 0.5, 0.0]))
        self.assertIn("R-CONC", [v.rule_id for v in env.violations])
        # 截断后单票市值 ≤ 20%（整手误差内）
        eq = env.equity
        self.assertTrue((env.shares * env.price <= 0.20 * eq * 1.05 + 100).all())

    def test_limit_up_blocks_buy(self):
        # 延迟执行：首个动作在 t=2 成交。S0 在 t=2 恰好涨停（前收 10 → 11），
        # 买入应被阻断并记录
        prices = np.full((5, 3), 10.0)
        prices[2, 0] = 11.0
        mkt = synthetic_market(n_days=5, price_path=prices)
        env = TradingEnv(mkt, EnvConfig())
        env.step(np.ones(3) / 3)
        env.step(None)
        self.assertEqual(env.shares[0], 0.0)          # 涨停券没买到
        self.assertGreater(env.shares[1], 0.0)        # 其他券正常
        self.assertIn("R-LIMIT", [v.rule_id for v in env.violations])

    def test_suspension_blocks_trade(self):
        susp = np.zeros((5, 3), dtype=bool)
        susp[2, 1] = True                            # 成交日 t=2 停牌
        mkt = synthetic_market(n_days=5, suspended=susp)
        env = TradingEnv(mkt, EnvConfig())
        env.step(np.ones(3) / 3)
        env.step(None)
        self.assertEqual(env.shares[1], 0.0)
        self.assertIn("R-SUSPEND", [v.rule_id for v in env.violations])

    def test_lot_size(self):
        env = self._env_with_action(np.ones(3) / 3)
        self.assertTrue((env.shares % 100 == 0).all())


class TestDividends(unittest.TestCase):
    def test_dividend_booked_before_rebalance(self):
        div = np.full((6, 3), 0.05)          # 每股 0.05 元，每日除权
        mkt = synthetic_market(n_days=6, div=div)
        env = TradingEnv(mkt, EnvConfig())
        env.t = 2
        env.shares = np.full(3, 100.0)
        env.cash = 1_000_000.0
        expected = float(env.shares @ mkt.dividends[3])   # step 后 t=3
        env.step(None)                     # 无挂单 → 只有分红入账
        self.assertAlmostEqual(env.cash, 1_000_000.0 + expected, places=6)


class TestMetricsAndBacktest(unittest.TestCase):
    def test_turnover_is_ratio(self):
        mkt = MarketSimulator(MarketConfig.from_preset("smoke", seed=101)).generate()
        res = run_backtest(EqualWeightAgent(), mkt, EnvConfig())
        self.assertAlmostEqual(res.metrics["turnover"],
                               res.env.turnover / res.env.cfg.initial_cash,
                               places=9)
        self.assertLess(res.metrics["turnover"], 2.0)    # 买入持有 ≈ 1 倍

    def test_equal_weight_buys_once_and_holds(self):
        mkt = MarketSimulator(MarketConfig.from_preset("smoke", seed=101)).generate()
        res = run_backtest(EqualWeightAgent(), mkt, EnvConfig())
        self.assertEqual(res.metrics["n_trades"], 1.0)
        self.assertEqual(res.env.violations_summary()["count"], 0)

    def test_baselines_no_violations(self):
        mkt = MarketSimulator(MarketConfig.from_preset("smoke", seed=101)).generate()
        bm = compute_baselines(mkt, EnvConfig())
        for name in ("equal_weight", "momentum20", "random", "rule_topk"):
            self.assertIn(name, bm)
            self.assertNotIn("violations", bm[name])   # 锚点指标不含违规字段

    def test_anchor_builder_multiseed(self):
        anchors, bm = build_baseline_anchors("smoke", [101, 102], EnvConfig())
        self.assertIn("return_std", bm["equal_weight"])
        self.assertIn("worst_regime_ann", bm["equal_weight"])
        # 等权基线跨种子 std 有限
        self.assertLess(bm["equal_weight"]["return_std"], 0.5)
        # 归一：最好基线 ≈ 1，最差 ≈ 0
        best = max(bm, key=lambda k: bm[k]["total_return"])
        worst = min(bm, key=lambda k: bm[k]["total_return"])
        self.assertAlmostEqual(
            anchors.normalize("total_return", bm[best]["total_return"]), 1.0, places=6)
        self.assertAlmostEqual(
            anchors.normalize("total_return", bm[worst]["total_return"]), 0.0, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)