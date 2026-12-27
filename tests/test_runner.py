# -*- coding: utf-8 -*-
"""runner 端到端测试（无网络/无 API key）。"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rfb.runner.pilot import run_pilot


class TestRunner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="rfb-runner-")
        cls.res = run_pilot(out_dir=cls.tmp.name, preset="smoke", seeds=[42, 43, 44],
                            t1_n=7, t4_n=7, t5_n=5, write=True)
        cls.out = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_artifacts(self):
        for name in ("manifest.json", "leaderboard.json", "leaderboard.md",
                     "leaderboard.html", "summary.json", "t2_episodes.json",
                     "t3_runs.json", "anchors_t2.json"):
            self.assertTrue((self.out / name).exists(), name)
        manifest = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(manifest["env_hash"], self.res["meta"]["env_hash"])
        self.assertEqual(len(manifest["baseline_names"]), 4)

    def test_reference_and_empty(self):
        self.assertEqual(self.res["t1"]["reference"]["score"], 100.0)
        self.assertEqual(self.res["t1"]["empty"]["score"], 0.0)
        self.assertEqual(self.res["t4"]["reference"]["score"], 100.0)
        self.assertEqual(self.res["t4"]["empty"]["score"], 0.0)
        self.assertEqual(self.res["t5"]["reference"]["score"], 100.0)
        self.assertEqual(self.res["t5"]["empty"]["score"], 0.0)

    def test_t2_scores_bounded(self):
        for name, sc in self.res["t2"]["scores"].items():
            self.assertGreaterEqual(sc["score"], 0.0, name)
            self.assertLessEqual(sc["score"], 100.0, name)
        self.assertEqual(set(self.res["t2"]["scores"]), {"equal_weight", "momentum20", "random", "rule_topk"})

    def test_t3_reference(self):
        t3 = self.res["t3"]
        self.assertTrue(t3["integrity_ok"])
        self.assertEqual(len(t3["test_groups"]), 3)
        self.assertEqual(t3["test"]["learning_gain"], 0.0)
        self.assertGreaterEqual(t3["score"]["score"], 0.0)
        self.assertLessEqual(t3["score"]["score"], 100.0)

    def test_leaderboard(self):
        rows = self.res["leaderboard"]
        ref = next(r for r in rows if r["model"].startswith("reference"))
        self.assertTrue(ref["complete"])
        self.assertEqual(ref["rank"], 1)
        self.assertEqual(ref["T1"], 100.0)
        empty = next(r for r in rows if r["model"].startswith("empty"))
        self.assertFalse(empty["complete"])
        self.assertEqual(empty["composite"], 0.0)
        # 不完整行不占完整排名
        for r in rows:
            if not r["complete"]:
                self.assertIsNone(r["rank"])
        self.assertIn("| rank | model |", (self.out / "leaderboard.md").read_text())


if __name__ == "__main__":
    unittest.main(verbosity=2)
