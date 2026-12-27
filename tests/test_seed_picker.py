# -*- coding: utf-8 -*-
"""Tests for the deterministic seed picker (T-010)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import seed_picker  # noqa: E402

from rfb.env import MarketConfig, MarketSimulator  # noqa: E402


def _fake_candidates(n_per_regime: int = 16) -> list[dict]:
    rows = []
    seed = 1000
    for regime in seed_picker.REGIMES:
        for i in range(n_per_regime):
            rows.append(
                {
                    "seed": seed,
                    "dominant_regime": regime,
                    "dominant_purity": round(0.95 - 0.01 * i, 6),
                    "crisis_days": i % 3,
                    "env_hash": f"h{seed}",
                    # Deliberately extreme returns must not influence selection.
                    "total_return": (-1) ** i * (1000 + i),
                }
            )
            seed += 1
    return rows


class TestSelectionLogic(unittest.TestCase):
    def test_allocation_and_disjointness(self):
        rows = _fake_candidates()
        picked = seed_picker.select_seeds(rows)
        self.assertEqual(len(picked["train"]), 6)
        self.assertEqual(len(picked["val"]), 6)
        self.assertEqual(len(picked["test"]), 18)
        self.assertEqual(len(picked["shift"]), 2)
        sets = {k: set(picked[k]) for k in ("train", "val", "test", "shift")}
        for a in sets:
            for b in sets:
                if a < b:
                    self.assertFalse(sets[a] & sets[b], f"{a} & {b} overlap")
        self.assertEqual(len(picked["test_groups"]), 3)
        for g in picked["test_groups"]:
            self.assertEqual(len(g["seeds"]), 6)
            self.assertEqual(len(set(g["seeds"])), 6)
        # All test group seeds belong to the group's declared regime.
        for g in picked["test_groups"]:
            for s in g["seeds"]:
                row = next(r for r in rows if r["seed"] == s)
                self.assertEqual(row["dominant_regime"], g["regime"])

    def test_slot_pattern_is_as_documented(self):
        rows = _fake_candidates()
        picked = seed_picker.select_seeds(rows)
        by_regime = {
            r: sorted(
                [x for x in rows if x["dominant_regime"] == r],
                key=seed_picker._rank_key,
            )[:10]
            for r in seed_picker.REGIMES
        }
        expected = {"test": [], "train": [], "val": []}
        for regime in seed_picker.REGIMES:
            for row, slot in zip(by_regime[regime], seed_picker.SLOT_PATTERN):
                expected[slot].append(row["seed"])
        self.assertEqual(picked["train"], sorted(expected["train"]))
        self.assertEqual(picked["val"], sorted(expected["val"]))
        self.assertEqual(sorted(picked["test"]), sorted(expected["test"]))
        # Test group order is bull, range, bear and preserves each regime's order.
        for group, regime in zip(picked["test_groups"], seed_picker.REGIMES):
            expected_group = [
                row["seed"]
                for row, slot in zip(by_regime[regime], seed_picker.SLOT_PATTERN)
                if slot == "test"
            ]
            self.assertEqual(group["seeds"], expected_group)
            self.assertEqual(group["name"], seed_picker.TEST_GROUP_NAMES[regime])

    def test_selection_ignores_realized_returns(self):
        rows = _fake_candidates()
        altered = []
        for r in rows:
            r2 = dict(r)
            r2["total_return"] = -r2.get("total_return", 0)
            r2["final_equity"] = 1_000_000 * (1 + r2["total_return"])
            altered.append(r2)
        a = seed_picker.select_seeds(rows)
        b = seed_picker.select_seeds(altered)
        self.assertEqual(a, b)

    def test_insufficient_candidates_raise(self):
        rows = _fake_candidates(n_per_regime=9)
        with self.assertRaises(ValueError):
            seed_picker.select_seeds(rows)

    def test_shift_prefers_bull_and_bear(self):
        rows = _fake_candidates()
        picked = seed_picker.select_seeds(rows)
        by_seed = {r["seed"]: r for r in rows}
        regimes = [by_seed[s]["dominant_regime"] for s in picked["shift"]]
        self.assertEqual(regimes, ["bull", "bear"])

    def test_invalid_sizes(self):
        rows = _fake_candidates()
        with self.assertRaises(ValueError):
            seed_picker.select_seeds(rows, n_train=5)
        with self.assertRaises(ValueError):
            seed_picker.select_seeds(rows, n_test_per_group=0)


class TestManifestIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = seed_picker.build_manifest(
            n_candidates=90, seed_start=1000, progress=False
        )

    def test_sizes_and_schema(self):
        m = self.manifest
        self.assertEqual(m["schema"], "rfb-seeds-v1")
        self.assertEqual(len(m["seed_sets"]["train"]), 6)
        self.assertEqual(len(m["seed_sets"]["val"]), 6)
        self.assertEqual(len(m["seed_sets"]["test"]), 18)
        self.assertEqual(len(m["seed_sets"]["shift"]), 2)
        self.assertEqual(len(m["test_groups"]), 3)
        self.assertEqual(len(m["seeds"]["test_groups"]), 3)
        self.assertTrue(all(len(g["seeds"]) == 6 for g in m["test_groups"]))
        self.assertEqual([g["regime"] for g in m["test_groups"]], ["bull", "range", "bear"])
        self.assertEqual(
            sorted(m["seeds"]["test_groups"][0] + m["seeds"]["test_groups"][1] + m["seeds"]["test_groups"][2]),
            sorted(m["seed_sets"]["test"]),
        )

    def test_disjoint(self):
        keys = ["train", "val", "test", "shift"]
        sets = {k: set(self.manifest["seed_sets"][k]) for k in keys}
        union = set().union(*sets.values())
        self.assertEqual(len(union), sum(len(s) for s in sets.values()))

    def test_candidate_pool_and_selection_metadata(self):
        m = self.manifest
        self.assertEqual(m["candidate_pool"]["seeds"], list(range(1000, 1090)))
        self.assertEqual(len(m["candidate_pool"]["seeds"]), 90)
        self.assertFalse(m["selection"]["sort_key"].lower().startswith("return"))
        self.assertIn("never", m["selection"]["sort_key"].lower())
        self.assertTrue(m["selection"]["disjoint_by_construction"])
        self.assertEqual(sum(m["stats"]["candidates_by_dominant_regime"].values()), 90)

    def test_test_groups_match_dominant_regime(self):
        for g in self.manifest["test_groups"]:
            self.assertEqual(len(g["env_hashes"]), len(g["seeds"]))
            for seed in g["seeds"]:
                days = g["regime_days"][str(seed)]
                dom = max(days, key=days.get)
                self.assertEqual(dom, g["regime"])
                self.assertGreaterEqual(g["mean_purity"], 0.5)

    def test_shift_overrides_and_hashes(self):
        m = self.manifest
        overrides = m["shift"]["overrides"]
        self.assertAlmostEqual(overrides["p_breaking"], 0.18 * 2.0)
        self.assertAlmostEqual(overrides["p_sentiment"], 0.25 * 1.5)
        self.assertAlmostEqual(overrides["sigma"], 0.25 * 1.3)
        self.assertAlmostEqual(overrides["jump_prob"], 0.001 * 3.0)
        self.assertAlmostEqual(overrides["flash_prob"], 0.004 * 4.0)
        for detail in m["shift"]["details"]:
            seed = detail["seed"]
            base = MarketSimulator(MarketConfig(n_stocks=120, n_days=180, seed=seed)).generate()
            self.assertEqual(m["stats"]["env_hashes"][str(seed)], base.env_hash)
            self.assertNotEqual(detail["env_hash"], base.env_hash)
            shifted = MarketSimulator(
                seed_picker._shift_config(
                    MarketConfig(n_stocks=120, n_days=180, seed=seed)
                )
            ).generate()
            self.assertEqual(detail["env_hash"], shifted.env_hash)
            self.assertEqual(
                detail["regime_days"],
                {
                    name: int((shifted.regime_labels == i).sum())
                    for i, name in enumerate(seed_picker.REGIMES)
                },
            )
        regimes = {d["dominant_regime"] for d in m["shift"]["details"]}
        self.assertEqual(regimes, {"bull", "bear"})

    def test_manifest_is_deterministic(self):
        again = seed_picker.build_manifest(
            n_candidates=90, seed_start=1000, progress=False
        )
        self.assertEqual(self.manifest, again)
        blob = json.dumps(self.manifest, ensure_ascii=False, sort_keys=True)
        self.assertEqual(blob, json.dumps(again, ensure_ascii=False, sort_keys=True))

    def test_cli_writes_file(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "seeds.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "seed_picker.py"),
                    "--out",
                    str(out),
                    "--n-candidates",
                    "90",
                    "--seed-start",
                    "1000",
                    "--quiet",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(len(data["seed_sets"]["test"]), 18)
            self.assertEqual(data["schema"], "rfb-seeds-v1")
            # Output is byte-identical to the in-process manifest.
            self.assertEqual(data, self.manifest)

    def test_cli_stdout_mode(self):
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools" / "seed_picker.py"),
                "--out",
                "-",
                "--n-candidates",
                "90",
                "--seed-start",
                "1000",
                "--quiet",
                "--summary",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(len(data["test_groups"]), 3)
        self.assertTrue(data["disjoint"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
