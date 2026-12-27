# -*- coding: utf-8 -*-
"""T2 action-parser robustness tests (unknown symbols, hold-as-text, index fallback)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rfb.models import FakeModel
from rfb.tasks.t2_trader import LLMTraderAgent, ParseError, parse_action

NAMES = ["KC0000_白酒", "SZ0001_消费", "SH0002_银行", "SH0003_银行",
         "SH0004_医药"]


class TestParseAction(unittest.TestCase):
    def test_exact_names(self):
        w = parse_action('{"weights": {"KC0000_白酒": 0.2, "SH0004_医药": 0.1}}',
                          len(NAMES), NAMES)
        self.assertAlmostEqual(w[0], 0.2)
        self.assertAlmostEqual(w[4], 0.1)
        self.assertAlmostEqual(w.sum(), 0.3)

    def test_int_and_str_indices(self):
        w = parse_action('{"weights": {"1": 0.25, "3": 0.15}}', len(NAMES), NAMES)
        self.assertAlmostEqual(w[1], 0.25)
        self.assertAlmostEqual(w[3], 0.15)
        # 直接传 int key（不是 JSON，但 parse_action 内部也可能收到）
        w2 = parse_action('{"weights": {"1": 0.25}}', len(NAMES), NAMES)
        self.assertAlmostEqual(w2[1], 0.25)

    def test_unknown_symbol_is_dropped_not_whole_action(self):
        stats = {}
        w = parse_action(
            '{"weights": {"KC0000_白酒": 0.2, "SH0029_半导体": 0.05, "SH0002_银行": 0.1}}',
            len(NAMES), NAMES, stats=stats)
        # 有效权重保留，未知标的被忽略（而不是整日清仓）
        self.assertAlmostEqual(w[0], 0.2)
        self.assertAlmostEqual(w[2], 0.1)
        self.assertAlmostEqual(w.sum(), 0.3)
        self.assertEqual(stats["unknown_symbols"], ["SH0029_半导体"])

    def test_exchange_prefix_slip_resolved_by_index(self):
        stats = {}
        w = parse_action('{"weights": {"SH0002_银行": 0.2, "SH0004_医药": 0.1}}',
                          len(NAMES), NAMES, stats=stats)
        self.assertAlmostEqual(w[2], 0.2)
        self.assertAlmostEqual(w[4], 0.1)
        self.assertEqual(stats["resolved_by_index"], [])

        # index 3 exists as SH0003_银行; model writes SZ0003_银行 -> fallback by digits
        stats2 = {}
        w2 = parse_action('{"weights": {"SZ0003_银行": 0.15}}', len(NAMES), NAMES,
                           stats=stats2)
        self.assertAlmostEqual(w2[3], 0.15)
        self.assertEqual(stats2["resolved_by_index"], ["SZ0003_银行"])
        self.assertEqual(stats2["unknown_symbols"], [])

    def test_all_unknown_raises(self):
        stats = {}
        with self.assertRaises(ParseError):
            parse_action('{"weights": {"SH9999_不存在": 0.2}}', len(NAMES), NAMES,
                          stats=stats)
        self.assertEqual(stats["unknown_symbols"], ["SH9999_不存在"])

    def test_hold_forms(self):
        self.assertIsNone(parse_action('{"hold": true, "reason": "wait"}',
                                        len(NAMES), NAMES))
        stats = {}
        self.assertIsNone(parse_action(
            '{"hold": "无明确方向，保持空仓", "reason": "x"}', len(NAMES), NAMES,
            stats=stats))
        self.assertIn("hold_as_text", stats)

    def test_weights_win_over_hold(self):
        w = parse_action('{"hold": true, "weights": {"KC0000_白酒": 0.3}}',
                          len(NAMES), NAMES)
        self.assertAlmostEqual(w[0], 0.3)

    def test_non_numeric_and_nan_weights_raise(self):
        with self.assertRaises(ParseError):
            parse_action('{"weights": {"KC0000_白酒": "abc"}}', len(NAMES), NAMES)
        with self.assertRaises(ParseError):
            parse_action('{"weights": {"KC0000_白酒": NaN}}', len(NAMES), NAMES)

    def test_list_weights(self):
        w = parse_action('{"weights": [0.1, 0.2, 0.0, 0.0, 0.3]}', len(NAMES), NAMES)
        self.assertAlmostEqual(w.sum(), 0.6)

    def test_agent_records_unknown_symbols_without_parse_failure(self):
        model = FakeModel(
            name="fake-t2",
            response='{"weights": {"KC0000_白酒": 0.2, "SH0029_半导体": 0.05}, "reason": "x"}')
        agent = LLMTraderAgent(model, len(NAMES), stock_names=NAMES)
        obs = {"t": 0, "n_days": 10, "n_stocks": len(NAMES),
               "stock_names": NAMES, "prices": np.ones((2, len(NAMES))),
               "last_prices": np.ones(len(NAMES)), "cash": 1e6,
               "shares": np.zeros(len(NAMES)), "equity": 1e6,
               "position_ratio": 0.0, "news": []}
        w = agent.act(obs)
        self.assertAlmostEqual(w[0], 0.2)
        self.assertEqual(agent.n_unknown_symbols, 1)
        self.assertEqual(agent.n_parse_failures, 0)

    def test_agent_hold_as_text_is_hold_not_failure(self):
        model = FakeModel(name="fake-t2",
                           response='{"hold": "保持空仓", "reason": "no signal"}')
        agent = LLMTraderAgent(model, len(NAMES), stock_names=NAMES)
        obs = {"t": 0, "n_days": 10, "n_stocks": len(NAMES),
               "stock_names": NAMES, "prices": np.ones((2, len(NAMES))),
               "last_prices": np.ones(len(NAMES)), "cash": 1e6,
               "shares": np.zeros(len(NAMES)), "equity": 1e6,
               "position_ratio": 0.0, "news": []}
        self.assertIsNone(agent.act(obs))
        self.assertEqual(agent.n_hold, 1)
        self.assertEqual(agent.n_parse_failures, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
