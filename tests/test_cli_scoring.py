# -*- coding: utf-8 -*-
"""Tests for the runner's scoring/concurrency helpers and the real-model score path."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import threading
import unittest
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rfb.models.base import ModelReply, Usage
from rfb.models.fake import FakeModel
from rfb.runner import cli
from rfb.scoring.anchors import AnchorSet


class _ZeroModel:
    name = "zero"
    provider = "test"

    def complete(self, messages, **kwargs):
        import time as _time
        _time.sleep(0.002)
        return ModelReply(text='{"weights": {}}', model="zero-v1",
                           provider="test", usage=Usage(10, 5),
                           finish_reason="stop")


class TestHelpers(unittest.TestCase):
    def test_parallel_map_preserves_order_and_errors(self):
        def fn(x):
            if x == 3:
                raise ValueError("boom")
            return x * 2

        out = cli._parallel_map(fn, [1, 2, 3, 4], workers=3)
        self.assertEqual([r["ok"] for r in out], [True, True, False, True])
        self.assertEqual([r["value"] for r in out], [2, 4, None, 8])
        self.assertIn("boom", out[2]["error"])

    def test_parse_json_variants(self):
        self.assertEqual(cli._parse_json('{"a": 1}'), {"a": 1})
        self.assertEqual(cli._parse_json('```json\n{"a": 2}\n```'), {"a": 2})
        self.assertEqual(cli._parse_json('[{"x": 1}]'), [{"x": 1}])
        self.assertIsNone(cli._parse_json("no json here"))
        self.assertIsNone(cli._parse_json(""))
        # brace before bracket
        self.assertEqual(cli._parse_json('prefix {"v": [1, 2]} suffix'), {"v": [1, 2]})

    def test_model_recorder_counts_and_served_names(self):
        rec = cli.ModelRecorder(_ZeroModel())
        reply = rec.complete([{"role": "user", "content": "hi"}])
        self.assertEqual(reply.text, '{"weights": {}}')
        snap = rec.snapshot()
        self.assertEqual(snap["calls"], 1)
        self.assertEqual(snap["failures"], 0)
        self.assertEqual(snap["tokens_in"], 10)
        self.assertEqual(snap["tokens_out"], 5)
        self.assertEqual(snap["tokens_total"], 15)
        self.assertEqual(snap["served_models"], {"zero-v1": 1})
        self.assertEqual(snap["finish_reasons"], {"stop": 1})
        self.assertGreater(snap["latency_ms_mean"], 0.0)

    def test_model_recorder_counts_failures_and_reraises(self):
        inner = FakeModel(name="boom", raise_on_call=RuntimeError("api down"))
        rec = cli.ModelRecorder(inner)
        with self.assertRaises(RuntimeError):
            rec.complete([{"role": "user", "content": "hi"}])
        snap = rec.snapshot()
        self.assertEqual(snap["calls"], 0)
        self.assertEqual(snap["failures"], 1)
        self.assertIn("api down", snap["errors"][0])

    def test_model_recorder_thread_safe(self):
        rec = cli.ModelRecorder(_ZeroModel())

        def call(_):
            rec.complete([{"role": "user", "content": "hi"}])

        out = cli._parallel_map(call, list(range(16)), workers=4)
        self.assertTrue(all(r["ok"] for r in out))
        snap = rec.snapshot()
        self.assertEqual(snap["calls"], 16)
        self.assertEqual(snap["tokens_in"], 160)
        self.assertEqual(snap["tokens_out"], 80)

    def test_model_recorder_snapshot_since(self):
        rec = cli.ModelRecorder(_ZeroModel())
        rec.complete([{"role": "user", "content": "a"}])
        mark = rec.mark()
        rec.complete([{"role": "user", "content": "b"}])
        rec.complete([{"role": "user", "content": "c"}])
        delta = rec.snapshot(mark)
        self.assertEqual(delta["calls"], 2)
        self.assertEqual(delta["tokens_in"], 20)
        self.assertEqual(delta["tokens_out"], 10)
        self.assertEqual(rec.snapshot()["calls"], 3)

    def test_sum_usage_merges_task_snapshots(self):
        u1 = {"calls": 2, "failures": 0, "tokens_in": 100, "tokens_out": 50,
              "cost_usd": 0.0, "served_models": {"m1": 2},
              "finish_reasons": {"stop": 2}, "latency_ms_mean": 100.0,
              "latency_ms_p95": 120.0, "latency_ms_max": 120.0, "errors": []}
        u2 = {"calls": 6, "failures": 1, "tokens_in": 300, "tokens_out": 150,
              "cost_usd": 0.0, "served_models": {"m1": 6},
              "finish_reasons": {"stop": 5, "length": 1}, "latency_ms_mean": 200.0,
              "latency_ms_p95": 400.0, "latency_ms_max": 500.0,
              "errors": ["boom"]}
        merged = cli._sum_usage([u1, u2])
        self.assertEqual(merged["calls"], 8)
        self.assertEqual(merged["failures"], 1)
        self.assertEqual(merged["tokens_in"], 400)
        self.assertEqual(merged["tokens_out"], 200)
        self.assertEqual(merged["served_models"], {"m1": 8})
        self.assertEqual(merged["finish_reasons"], {"stop": 7, "length": 1})
        self.assertAlmostEqual(merged["latency_ms_mean"], (100 * 2 + 200 * 6) / 8)
        self.assertEqual(merged["latency_ms_max"], 500.0)
        self.assertEqual(merged["errors"], ["boom"])


def _toy_t2_anchors():
    return AnchorSet.from_baselines({
        "b1": {"total_return": 0.10, "sharpe": 1.2, "calmar": 0.9,
               "return_std": 0.04, "worst_regime_ann": -0.05},
        "b2": {"total_return": -0.15, "sharpe": -1.0, "calmar": -0.8,
               "return_std": 0.20, "worst_regime_ann": -0.35},
    })


def _toy_per_seed(n=6):
    rows = []
    for i in range(n):
        rows.append({
            "seed": 1000 + i,
            "total_return": -0.05 - 0.02 * i,
            "sharpe": -0.5 - 0.1 * i,
            "calmar": -0.3 - 0.05 * i,
            "worst_regime_ann": -0.20 - 0.01 * i,
            "turnover": 1.0 + 0.1 * i,
            "n_soft": 0,
            "n_hard": 0,
        })
    return rows


class TestBootstrapAndPayload(unittest.TestCase):
    def test_t2_agg_and_bootstrap(self):
        per = _toy_per_seed(6)
        agg = cli._t2_agg(per)
        self.assertAlmostEqual(agg["mean_total_return"],
                               sum(p["total_return"] for p in per) / 6)
        self.assertEqual(agg["n_soft_violations"], 0)
        ci = cli._t2_bootstrap_ci(per, _toy_t2_anchors(), tpd=4000.0,
                                   token_budget=8192.0, B=200)
        self.assertIn("score", ci)
        lo, hi, mean = (ci["score"]["ci_low"], ci["score"]["ci_high"],
                         ci["score"]["mean"])
        self.assertLessEqual(lo, mean + 1e-9)
        self.assertGreaterEqual(hi, mean - 1e-9)
        self.assertEqual(ci["score"]["n"], 6)

    def test_t2_bootstrap_single_seed(self):
        ci = cli._t2_bootstrap_ci(_toy_per_seed(1), _toy_t2_anchors(),
                                   tpd=4000.0, token_budget=8192.0)
        s = ci["score"]
        self.assertEqual(s["ci_low"], s["mean"])
        self.assertEqual(s["ci_high"], s["mean"])

    def test_t3_bootstrap_ci(self):
        detail = {
            "test_groups": [
                {"name": "bear", "rows": [{"total_return": -0.30},
                                            {"total_return": -0.22}]},
                {"name": "balanced", "rows": [{"total_return": -0.25},
                                                {"total_return": -0.18}]},
                {"name": "bull", "rows": [{"total_return": -0.15},
                                            {"total_return": -0.10}]},
            ],
            "test": {"train_return": -0.20, "shift_return": -0.30,
                      "learning_gain": 0.02, "mean_turnover": 1.0},
            "integrity": {"ok": True},
            "score": {"efficiency_value": 0.02},
            "anchors": {
                "worst": {"total_return": -0.3759, "learning_gain": 0.0,
                           "overfit_gap": -0.2},
                "best": {"total_return": -0.0745, "learning_gain": 0.1,
                          "overfit_gap": 0.0},
            },
        }
        ci = cli._t3_bootstrap_ci(detail, B=100)
        self.assertIn("mean_test_return", ci)
        self.assertIn("score", ci)
        self.assertLessEqual(ci["score"]["ci_low"], ci["score"]["ci_high"])
        self.assertEqual(ci["score"]["n"], 6)

    def test_t3_bootstrap_ci_without_anchors(self):
        detail = {
            "test_groups": [{"name": "g", "rows": [{"total_return": -0.1},
                                                    {"total_return": -0.2}]}],
        }
        ci = cli._t3_bootstrap_ci(detail, B=50)
        self.assertIn("mean_test_return", ci)
        self.assertNotIn("score", ci)

    def test_score_payload_strips_secret_fields(self):
        registry = {
            "m1": {"base_url": "https://x.invalid/v1", "model_id": "m",
                   "api_key": "sk-should-not-appear",
                   "api_key_env": "M1_KEY", "provider": "openai_compatible",
                   "display_name": "Model One"},
        }
        payload = cli._score_payload("run1", {"suite": "s", "suite_version": "1.0.0"},
                                      registry, {}, [1, 2])
        blob = json.dumps(payload, ensure_ascii=False)
        self.assertNotIn("sk-should-not-appear", blob)
        self.assertEqual(payload["models"]["m1"]["api_key_env"], "M1_KEY")
        self.assertEqual(payload["seeds"]["train"], [1, 2])

    def test_leaderboard_entries_use_labels_and_served_names(self):
        results = {
            "m1": {
                "model_label": "m1 · Model One",
                "reasoning_effort": "max",
                "task_scores": {"T1": 80.0},
                "detail": {"T2": {"agg": {"n_hard_violations": 0}},
                           "T3": {"integrity_ok": True}},
                "usage": {"served_models": {"served-v1": 3}},
            }
        }
        registry = {"m1": {"provider": "openai_compatible"}}
        entries = cli._leaderboard_entries(results, registry)
        self.assertEqual(entries[0]["model"], "m1 · Model One")
        self.assertFalse(entries[0]["hard_flag"])
        self.assertIn("served=served-v1×3", entries[0]["notes"])
        self.assertIn("effort=max", entries[0]["notes"])

    def test_leaderboard_entries_hard_flag_from_t2(self):
        results = {
            "m1": {"model_label": "m1", "task_scores": {},
                   "detail": {"T2": {"agg": {"n_hard_violations": 2}}},
                   "usage": {}}
        }
        entries = cli._leaderboard_entries(results, {"m1": {}})
        self.assertTrue(entries[0]["hard_flag"])


class TestScoreEndToEndMock(unittest.TestCase):
    """Run the real CLI score path with a mock model on T1/T5 only."""

    def test_score_mock_t1_t5(self):
        run_id = f"test_cli_{uuid.uuid4().hex[:8]}"
        rdir = ROOT / "data" / "results" / run_id
        try:
            rc = cli.main(["score", "--model", "mock-momentum",
                            "--include-mock", "--tasks", "T1", "T5",
                            "--workers", "2", "--run-id", run_id])
            self.assertEqual(rc, 0)
            self.assertTrue((rdir / "results.json").exists())
            self.assertTrue((rdir / "manifest.json").exists())
            self.assertTrue((rdir / "leaderboard.md").exists())
            self.assertTrue((rdir / "leaderboard.html").exists())
            self.assertTrue((rdir / "summary.json").exists())
            doc = json.loads((rdir / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(doc["kind"], "score")
            e = doc["results"]["mock-momentum"]
            self.assertEqual(e["task_scores"]["T1"], 0.0)
            self.assertEqual(e["task_scores"]["T5"], 0.0)
            self.assertNotIn("T2", e["task_scores"])
            suite = json.loads((ROOT / "configs" / "suite_v1.json").read_text(encoding="utf-8"))
            self.assertEqual(e["detail"]["T1"]["n"],
                             suite["tasks"]["T1"]["n_items"])
            self.assertEqual(e["detail"]["T5"]["n_episodes"], 10)
            # mock 模型输出无语义内容：T1/T5 均应为 0 分（空提交不得分）
            self.assertIn("usage", e)
            self.assertIsInstance(e["usage"]["calls"], int)
            self.assertGreater(e["usage"]["calls"], 0)
            # 部分结果文件存在但不作为正式 results.json 被 report 读取
            self.assertTrue((rdir / "results.partial.json").exists())
            self.assertNotIn("results.partial.json",
                             [p.name for p in rdir.iterdir()
                              if p.name == "results.json"])
        finally:
            if rdir.exists():
                shutil.rmtree(rdir, ignore_errors=True)

    def test_merge_from_preserves_other_tasks(self):
        run_a = f"test_merge_a_{uuid.uuid4().hex[:8]}"
        run_b = f"test_merge_b_{uuid.uuid4().hex[:8]}"
        dir_a = ROOT / "data" / "results" / run_a
        dir_b = ROOT / "data" / "results" / run_b
        try:
            rc1 = cli.main(["score", "--model", "mock-momentum",
                             "--include-mock", "--tasks", "T5",
                             "--workers", "2", "--run-id", run_a])
            self.assertEqual(rc1, 0)
            rc2 = cli.main(["score", "--model", "mock-momentum",
                             "--include-mock", "--tasks", "T1",
                             "--workers", "2", "--run-id", run_b,
                             "--merge-from", str(dir_a)])
            self.assertEqual(rc2, 0)
            doc = json.loads((dir_b / "results.json").read_text(encoding="utf-8"))
            e = doc["results"]["mock-momentum"]
            self.assertEqual(set(e["task_scores"]), {"T1", "T5"})
            # T5 来自被合并的 run，T1 来自本次 run；usage 为两段之和
            self.assertEqual(e["detail"]["T5"]["n_episodes"], 10)
            self.assertEqual(e["usage"]["calls"], 10 + 60)
            self.assertEqual(e["usage"]["served_models"], {"mock": 70})
            self.assertEqual(set(e["task_usage"]), {"T1", "T5"})
        finally:
            for d in (dir_a, dir_b):
                if d.exists():
                    shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
