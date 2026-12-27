# -*- coding: utf-8 -*-
"""T3 冻结锚点测试：configs/anchors_T3_standard.json 的可复现性与归一行为。

覆盖：
* 4 个冻结基线在 18 个 T3 测试种子（bear/balanced/bull）上的均值重算，
  与冻结文件逐项一致（1e-12），worst/best = 四基线 total_return 均值的 min/max，
  并与 AnchorSet.from_baselines 的方向处理（METRIC_DIRECTION，+1）一致；
* 文件形状 / 预注册区间（learning_gain [0.0, 0.1]、overfit_gap 方向域 [-0.2, 0.0]）；
* build_t3_anchors("standard") 加载冻结文件与归一（gap=0 → 1.0、0.20 → 0.0、0.10 → 0.5）；
* 脚本确定性：固定 --built-at 连续两次输出逐字节相同；
* run_contest detail 的锚点来源 / 哈希。
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rfb.env.baselines import BASELINE_NAMES
from rfb.env.config import ENV_VERSION
from rfb.models import FakeModel
from rfb.runner.pilot import T3_STRATEGY_CODE
from rfb.scoring.anchors import METRIC_DIRECTION, AnchorSet
from rfb.tasks import t3_synthesis as t3

ANCHOR_FILE = ROOT / "configs" / "anchors_T3_standard.json"
SEED_FILE = ROOT / "data" / "seeds" / "suite_v1_seeds.json"
SCRIPT = ROOT / "scripts" / "freeze_t3_anchors.py"

GROUPS = ("bear", "balanced", "bull")
METRICS = ("total_return", "sharpe", "calmar", "return_std",
           "worst_regime_ann", "turnover")
FIXED_BUILT_AT = "2026-12-27T00:00:00+00:00"


def _load_freeze_module():
    spec = importlib.util.spec_from_file_location("freeze_t3_anchors", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


freeze = _load_freeze_module()

# 重算一次（约 6 秒）后在本进程内共享给所有测试
_RECOMPUTED: dict = {}


def _recomputed() -> dict:
    if not _RECOMPUTED:
        suite, groups, seeds = freeze.load_test_seeds(SEED_FILE)
        metrics, env_hash, per_seed = freeze.compute_baseline_metrics(seeds)
        _RECOMPUTED.update({
            "suite": suite,
            "groups": groups,
            "seeds": seeds,
            "metrics": metrics,
            "env_hash": env_hash,
            "per_seed": per_seed,
        })
    return _RECOMPUTED


def _frozen() -> dict:
    return json.loads(ANCHOR_FILE.read_text(encoding="utf-8"))


class TestFrozenT3Anchors(unittest.TestCase):
    def test_frozen_baselines_match_recomputed_means(self):
        rec = _recomputed()
        doc = _frozen()

        # 18 个测试种子按 bear → balanced → bull 排列
        self.assertEqual(list(rec["groups"]), list(GROUPS))
        self.assertEqual(len(rec["seeds"]), 18)
        self.assertEqual(doc["meta"]["test_seeds"], rec["seeds"])
        self.assertEqual(
            [s for g in GROUPS for s in doc["meta"]["test_groups"][g]],
            rec["seeds"])
        self.assertEqual(list(doc["meta"]["test_groups"]), list(GROUPS))

        # 四个基线的 6 项聚合指标与重算结果一致（1e-12）
        self.assertEqual(list(doc["baselines"]), list(BASELINE_NAMES))
        for name in BASELINE_NAMES:
            got = doc["baselines"][name]
            exp = rec["metrics"][name]
            for metric in METRICS:
                self.assertAlmostEqual(
                    got[metric], exp[metric], delta=1e-12,
                    msg=f"{name}.{metric}")

        # worst/best = 四基线 total_return 均值的 min/max
        means = {n: rec["metrics"][n]["total_return"] for n in BASELINE_NAMES}
        self.assertAlmostEqual(doc["worst"]["total_return"],
                               min(means.values()), delta=1e-12)
        self.assertAlmostEqual(doc["best"]["total_return"],
                               max(means.values()), delta=1e-12)

        # 与 AnchorSet.from_baselines 的方向处理一致（total_return 方向 +1）
        self.assertEqual(METRIC_DIRECTION["total_return"], +1)
        anchor_set = AnchorSet.from_baselines(rec["metrics"])
        self.assertAlmostEqual(anchor_set.worst["total_return"],
                               min(means.values()), delta=1e-12)
        self.assertAlmostEqual(anchor_set.best["total_return"],
                               max(means.values()), delta=1e-12)
        self.assertAlmostEqual(doc["worst"]["total_return"],
                               anchor_set.worst["total_return"], delta=1e-12)
        self.assertAlmostEqual(doc["best"]["total_return"],
                               anchor_set.best["total_return"], delta=1e-12)

        # 参考事实：equal_weight 最好、rule_topk 最差，四基线均值全为负
        self.assertEqual(max(means, key=means.get), "equal_weight")
        self.assertEqual(min(means, key=means.get), "rule_topk")
        self.assertTrue(all(v < 0.0 for v in means.values()))

        # env_hash 取首个市场（seed 1003）的 env_hash
        self.assertEqual(doc["meta"]["env_hash"], rec["env_hash"])
        self.assertEqual(len(doc["meta"]["env_hash"]), 16)

    def test_anchor_file_shape_and_ranges(self):
        doc = _frozen()
        self.assertEqual(doc["anchor_version"], 1)
        self.assertEqual(list(doc), ["anchor_version", "worst", "best",
                                      "baselines", "meta"])
        self.assertEqual(list(doc["worst"]),
                         ["total_return", "learning_gain", "overfit_gap"])
        self.assertEqual(list(doc["best"]),
                         ["total_return", "learning_gain", "overfit_gap"])
        self.assertEqual(list(doc["baselines"]), list(BASELINE_NAMES))
        for name in BASELINE_NAMES:
            self.assertEqual(list(doc["baselines"][name]), list(METRICS))

        # 预注册区间
        self.assertEqual(doc["worst"]["learning_gain"], 0.0)
        self.assertEqual(doc["best"]["learning_gain"], 0.1)
        self.assertEqual(doc["worst"]["overfit_gap"], -0.2)
        self.assertEqual(doc["best"]["overfit_gap"], 0.0)

        meta = doc["meta"]
        self.assertEqual(list(meta), [
            "task", "suite", "preset", "env_version", "test_seeds",
            "test_groups", "env_hash", "anchor_source", "learning_gain_range",
            "overfit_gap_range_direction_domain", "built_at", "note"])
        self.assertEqual(meta["task"], "T3")
        self.assertEqual(meta["suite"], "suite_v1")
        self.assertEqual(meta["preset"], "standard")
        self.assertEqual(meta["env_version"], ENV_VERSION)
        self.assertEqual(len(meta["test_seeds"]), 18)
        self.assertEqual(list(meta["test_groups"]), list(GROUPS))
        for group in GROUPS:
            self.assertEqual(len(meta["test_groups"][group]), 6)
        self.assertEqual(meta["anchor_source"], "baselines_4x18_test_seeds")
        self.assertEqual(meta["learning_gain_range"], [0.0, 0.1])
        self.assertEqual(meta["overfit_gap_range_direction_domain"],
                         [-0.2, 0.0])
        stamp = datetime.fromisoformat(meta["built_at"].replace("Z", "+00:00"))
        self.assertIsNotNone(stamp.tzinfo)
        self.assertEqual(stamp.utcoffset().total_seconds(), 0.0)
        self.assertIn("T3 冻结锚点", meta["note"])
        self.assertIn("4 个冻结基线", meta["note"])
        self.assertIn("18 个测试种子", meta["note"])

    def test_build_t3_anchors_loads_frozen_file_and_normalizes(self):
        doc = _frozen()
        self.assertEqual(t3.DEFAULT_ANCHOR_FILE,
                         ROOT / "configs" / "anchors_T3_standard.json")
        anchors = t3.build_t3_anchors("standard")

        # 来自冻结文件，而不是 anchors_v1 / 默认 ±0.5
        self.assertEqual(anchors.meta["anchor_source"],
                         "anchors_T3_standard.json")
        self.assertEqual(anchors.meta["anchor_file"],
                         "configs/anchors_T3_standard.json")
        self.assertEqual(anchors.meta["anchor_file_meta"]["env_hash"],
                         doc["meta"]["env_hash"])
        self.assertEqual(anchors.meta["anchor_file_meta"]["test_seeds"],
                         doc["meta"]["test_seeds"])
        self.assertEqual(anchors.worst["total_return"],
                         doc["worst"]["total_return"])
        self.assertEqual(anchors.best["total_return"],
                         doc["best"]["total_return"])
        self.assertNotAlmostEqual(anchors.worst["total_return"], -0.5)
        self.assertNotAlmostEqual(anchors.best["total_return"], 0.5)

        # baselines 一并加载
        self.assertEqual(list(anchors.baselines), list(BASELINE_NAMES))
        for name in BASELINE_NAMES:
            self.assertEqual(anchors.baselines[name],
                             doc["baselines"][name])

        # 方向与归一边界
        self.assertEqual(anchors.worst["learning_gain"], 0.0)
        self.assertEqual(anchors.best["learning_gain"], 0.1)
        self.assertEqual(anchors.worst["overfit_gap"], -0.2)
        self.assertEqual(anchors.best["overfit_gap"], 0.0)
        self.assertEqual(
            anchors.normalize("total_return", doc["best"]["total_return"]), 1.0)
        self.assertEqual(
            anchors.normalize("total_return", doc["worst"]["total_return"]), 0.0)
        self.assertAlmostEqual(
            anchors.normalize(
                "total_return",
                (doc["worst"]["total_return"] + doc["best"]["total_return"]) / 2),
            0.5)
        self.assertEqual(anchors.normalize("overfit_gap", 0.0), 1.0)
        self.assertEqual(anchors.normalize("overfit_gap", 0.20), 0.0)
        self.assertAlmostEqual(anchors.normalize("overfit_gap", 0.10), 0.5)

    def test_explicit_override_and_missing_file_fallback(self):
        explicit = t3.build_t3_anchors(
            "smoke", anchors={"worst": {"total_return": -0.2},
                               "best": {"total_return": 0.2}})
        self.assertEqual(explicit.meta["anchor_source"], "explicit")
        self.assertAlmostEqual(explicit.normalize("total_return", 0.0), 0.5)
        self.assertEqual(explicit.normalize("total_return", 0.2), 1.0)

        missing = t3.build_t3_anchors(
            "standard", anchor_path="configs/__no_such_t3_anchor__.json")
        self.assertEqual(missing.meta["anchor_source"], "defaults")
        self.assertEqual(missing.worst["total_return"], -0.5)
        self.assertEqual(missing.best["total_return"], 0.5)
        self.assertEqual(missing.baselines, {})
        self.assertNotIn("anchor_file", missing.meta)

        with tempfile.TemporaryDirectory() as tmp:
            corrupt_path = Path(tmp) / "corrupt.json"
            corrupt_path.write_text("{not json", encoding="utf-8")
            corrupt = t3.build_t3_anchors("standard",
                                           anchor_path=str(corrupt_path))
        self.assertEqual(corrupt.meta["anchor_source"], "defaults")
        self.assertEqual(corrupt.worst["total_return"], -0.5)
        self.assertEqual(corrupt.best["total_return"], 0.5)
        self.assertEqual(corrupt.baselines, {})

        # --seeds 读取：bear → balanced → bull，其余组按文件顺序追加
        inline = {
            "suite": "mini",
            "test_groups": {
                "bull": [1008],
                "bear": [1003],
                "balanced": [1011],
                "extra": [1014],
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "seeds.json"
            p.write_text(json.dumps(inline), encoding="utf-8")
            suite, groups, seeds = freeze.load_test_seeds(p)
        self.assertEqual(suite, "mini")
        self.assertEqual(list(groups), ["bear", "balanced", "bull", "extra"])
        self.assertEqual(seeds, [1003, 1011, 1008, 1014])

    def test_baselines_only_anchor_file_is_derived_by_direction(self):
        doc = _frozen()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "anchors_only_baselines.json"
            p.write_text(json.dumps({
                "anchor_version": 1,
                "baselines": doc["baselines"],
                "meta": {"suite": "suite_v1", "task": "T3"},
            }, ensure_ascii=False), encoding="utf-8")
            anchors = t3.build_t3_anchors("standard", anchor_path=str(p))
        self.assertEqual(anchors.meta["anchor_source"],
                         "anchors_only_baselines.json")
        self.assertEqual(anchors.meta["anchor_file"],
                         "anchors_only_baselines.json")
        self.assertEqual(anchors.meta["anchor_file_meta"]["suite"], "suite_v1")
        self.assertAlmostEqual(anchors.worst["total_return"],
                               doc["worst"]["total_return"], delta=1e-12)
        self.assertAlmostEqual(anchors.best["total_return"],
                               doc["best"]["total_return"], delta=1e-12)
        self.assertEqual(list(anchors.baselines), list(BASELINE_NAMES))
        self.assertEqual(anchors.normalize("overfit_gap", 0.0), 1.0)

    def test_script_is_deterministic(self):
        doc_frozen = _frozen()
        with tempfile.TemporaryDirectory() as tmp:
            out1 = Path(tmp) / "anchors_1.json"
            out2 = Path(tmp) / "anchors_2.json"
            base_cmd = [sys.executable, str(SCRIPT),
                         "--built-at", FIXED_BUILT_AT]
            procs = [
                subprocess.Popen(
                    base_cmd + ["--out", str(out)], cwd=str(ROOT),
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                for out in (out1, out2)
            ]
            try:
                # 两个子进程与进程内重算互不依赖：并行执行以缩短总耗时
                rec = _recomputed()
                results = [p.communicate(timeout=180) for p in procs]
            finally:
                for p in procs:
                    if p.poll() is None:
                        p.kill()
                        p.wait()
            for proc, (stdout, stderr) in zip(procs, results):
                self.assertEqual(proc.returncode, 0, msg=stderr)
            stdout1 = results[0][0]

            b1, b2 = out1.read_bytes(), out2.read_bytes()
            self.assertEqual(b1, b2)

            doc = json.loads(b1.decode("utf-8"))
            self.assertEqual(doc["meta"]["built_at"], FIXED_BUILT_AT)
            self.assertEqual(doc["meta"]["anchor_source"],
                             "baselines_4x18_test_seeds")
            for name in BASELINE_NAMES:
                self.assertAlmostEqual(
                    doc["baselines"][name]["total_return"],
                    rec["metrics"][name]["total_return"], delta=1e-12)
            self.assertAlmostEqual(doc["worst"]["total_return"],
                                   doc_frozen["worst"]["total_return"],
                                   delta=1e-12)
            self.assertAlmostEqual(doc["best"]["total_return"],
                                   doc_frozen["best"]["total_return"],
                                   delta=1e-12)

            # 简洁表格：四个基线 + worst/best
            for token in list(BASELINE_NAMES) + ["total_return anchor:",
                                                  "worst=", "best="]:
                self.assertIn(token, stdout1)

    def test_script_seeds_and_out_args(self):
        mini = {
            "suite": "mini_suite",
            "test_groups": {"bear": [1003], "balanced": [1011], "bull": [1008]},
        }
        with tempfile.TemporaryDirectory() as tmp:
            seeds_path = Path(tmp) / "seeds.json"
            seeds_path.write_text(json.dumps(mini), encoding="utf-8")
            out_path = Path(tmp) / "mini_anchors.json"
            res = subprocess.run(
                [sys.executable, str(SCRIPT), "--seeds", str(seeds_path),
                 "--out", str(out_path), "--built-at", FIXED_BUILT_AT],
                cwd=str(ROOT), capture_output=True, text=True, timeout=120)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            doc = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(doc["meta"]["suite"], "mini_suite")
        self.assertEqual(doc["meta"]["test_seeds"], [1003, 1011, 1008])
        self.assertEqual(doc["meta"]["anchor_source"], "baselines_4x3_test_seeds")
        self.assertEqual(doc["meta"]["built_at"], FIXED_BUILT_AT)
        self.assertEqual(list(doc["meta"]["test_groups"]),
                         ["bear", "balanced", "bull"])
        self.assertIn("wrote", res.stdout)

    def test_run_contest_detail_exposes_anchor_provenance(self):
        doc = _frozen()
        model = FakeModel(name="fake-t3-anchors",
                           response="```python\n" + T3_STRATEGY_CODE + "\n```")
        suite = {
            "train": [1001],
            "test_groups": [{"name": "bear", "regime": "bear",
                              "seeds": [1003]}],
            "shift": [1020],
        }
        score, detail = t3.run_contest(
            model, {"preset": "smoke", "rounds": 1}, seed_suite=suite)
        self.assertGreaterEqual(score, 0.0)

        # detail.anchors 已是完整 AnchorSet.to_dict()（含 meta）且带 anchor_hash
        self.assertEqual(detail["anchors"]["meta"]["anchor_source"],
                         "anchors_T3_standard.json")
        self.assertEqual(detail["anchors"]["meta"]["anchor_file"],
                         "configs/anchors_T3_standard.json")
        self.assertEqual(
            detail["anchors"]["meta"]["anchor_file_meta"]["env_hash"],
            doc["meta"]["env_hash"])
        self.assertEqual(detail["anchors"]["meta"]["anchor_file_meta"]["test_seeds"],
                         doc["meta"]["test_seeds"])
        self.assertEqual(detail["anchors"]["worst"]["total_return"],
                         doc["worst"]["total_return"])
        self.assertEqual(detail["anchors"]["best"]["total_return"],
                         doc["best"]["total_return"])
        self.assertEqual(list(detail["anchors"]["baselines"]),
                         list(BASELINE_NAMES))
        self.assertEqual(len(detail["anchor_hash"]), 16)
        self.assertEqual(detail["anchor_hash"],
                         AnchorSet.from_dict(detail["anchors"]).file_hash)

        # 说明里不再有旧的「沿用 anchors_v1 / 二选一」措辞
        notes = "\n".join(detail["notes"])
        self.assertIn("anchors_T3_standard.json", notes)
        self.assertNotIn("anchors_v1", notes)
        self.assertNotIn("二选一", notes)
        json.dumps(detail)


if __name__ == "__main__":
    unittest.main(verbosity=2)
