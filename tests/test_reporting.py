# -*- coding: utf-8 -*-
"""Tests for T-007: leaderboard construction + offline Markdown/HTML rendering."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rfb.reporting import (  # noqa: E402
    anchor_key,
    build_leaderboard,
    load_all_results,
    render_html,
    render_markdown,
    write_leaderboard_md,
    write_manifest,
    write_results_json,
)

FULL_KEYS = ("rank", "model", "T1", "T2", "T3", "T4", "T5",
             "composite", "complete", "incomplete", "notes")


def _entries():
    return [
        {"model": "alpha", "notes": "full", "tasks": {"T1": 80, "T2": 70, "T3": 60, "T4": 50, "T5": 90}},
        {"model": "beta", "notes": "full2", "tasks": {"T1": 90, "T2": 80, "T3": 70, "T4": 60, "T5": 50}},
        {"model": "delta", "notes": "hard", "hard_flag": True,
         "tasks": {"T1": 100, "T2": 100, "T3": 100, "T4": 100, "T5": 100}},
        {"model": "gamma", "notes": "partial", "tasks": {"T1": 100, "T2": 100}},
    ]


class TestBuildLeaderboard(unittest.TestCase):
    def test_ranking_and_composite(self):
        rows = build_leaderboard(_entries())
        # beta 69.5, alpha 67.0, delta hard->0; gamma incomplete (partial 100).
        self.assertEqual([r["model"] for r in rows], ["beta", "alpha", "delta", "gamma"])
        self.assertEqual([r["rank"] for r in rows], [1, 2, 3, None])
        self.assertEqual([r["composite"] for r in rows], [69.5, 67.0, 0.0, 100.0])
        self.assertEqual([r["complete"] for r in rows], [True, True, True, False])
        for row in rows:
            self.assertTrue(set(FULL_KEYS) <= set(row))
            self.assertIn("hard_flag", row)
        self.assertEqual(rows[0]["T1"], 90.0)
        self.assertEqual(rows[0]["T2"], 80.0)
        self.assertEqual(rows[0]["notes"], "full2")
        hard = next(r for r in rows if r["model"] == "delta")
        self.assertTrue(hard["hard_flag"])
        self.assertTrue(hard["complete"])
        self.assertEqual(hard["T1"], 100.0)  # task scores still reported
        self.assertEqual(hard["composite"], 0.0)  # but gated
        partial = next(r for r in rows if r["model"] == "gamma")
        self.assertEqual(partial["incomplete"], ["T3", "T4", "T5"])
        self.assertEqual(partial["T3"], None)
        self.assertIsNone(partial["rank"])
        # Incomplete row is placed after every complete row, regardless of partial score.
        self.assertEqual(rows[-1]["model"], "gamma")

    def test_exact_composite_formula(self):
        rows = build_leaderboard([
            {"model": "m", "tasks": {"T1": 80, "T2": 70, "T3": 60, "T4": 50, "T5": 90}}
        ])
        self.assertAlmostEqual(rows[0]["composite"], 67.0, places=6)
        rows = build_leaderboard([
            {"model": "m", "tasks": {"T1": 90, "T2": 80, "T3": 70, "T4": 60, "T5": 50}}
        ])
        self.assertAlmostEqual(rows[0]["composite"], 69.5, places=6)
        self.assertTrue(rows[0]["complete"])
        self.assertEqual(rows[0]["rank"], 1)
        self.assertEqual(rows[0]["incomplete"], [])

    def test_incomplete_renormalizes_weights(self):
        rows = build_leaderboard([
            {"model": "only-t1-t2", "tasks": {"T1": 100, "T2": 100}},
        ])
        self.assertEqual(rows[0]["composite"], 100.0)
        self.assertFalse(rows[0]["complete"])
        self.assertEqual(rows[0]["incomplete"], ["T3", "T4", "T5"])
        self.assertIsNone(rows[0]["rank"])

    def test_none_values_are_missing(self):
        rows = build_leaderboard([
            {"model": "m", "tasks": {"T1": 90, "T2": None, "T3": 70, "T4": 60, "T5": 50}},
        ])
        self.assertIsNone(rows[0]["T2"])
        self.assertEqual(rows[0]["incomplete"], ["T2"])
        self.assertFalse(rows[0]["complete"])
        expected = (0.10 * 90 + 0.30 * 70 + 0.20 * 60 + 0.15 * 50) / 0.75
        self.assertAlmostEqual(rows[0]["composite"], round(expected, 2), places=6)

    def test_missing_tasks_and_empty_entry(self):
        rows = build_leaderboard([{}, {"model": "no-tasks", "tasks": None}])
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["model"], "?") if row is rows[0] else None
            self.assertEqual(row["composite"], 0.0)
            self.assertFalse(row["complete"])
            self.assertEqual(row["incomplete"], ["T1", "T2", "T3", "T4", "T5"])
            self.assertIsNone(row["rank"])
        self.assertEqual(rows[1]["model"], "no-tasks")

    def test_hard_flag_complete_is_ranked_last_and_incomplete_hard_is_unranked(self):
        rows = build_leaderboard([
            {"model": "a", "tasks": {"T1": 10, "T2": 10, "T3": 10, "T4": 10, "T5": 10}},
            {"model": "h-complete", "hard_flag": True,
             "tasks": {"T1": 99, "T2": 99, "T3": 99, "T4": 99, "T5": 99}},
            {"model": "h-partial", "hard_flag": True, "tasks": {"T1": 99}},
        ])
        by = {r["model"]: r for r in rows}
        self.assertEqual(by["a"]["rank"], 1)
        self.assertEqual(by["h-complete"]["rank"], 2)
        self.assertTrue(by["h-complete"]["complete"])
        self.assertEqual(by["h-complete"]["composite"], 0.0)
        self.assertIsNone(by["h-partial"]["rank"])
        self.assertFalse(by["h-partial"]["complete"])
        self.assertEqual(by["h-partial"]["composite"], 0.0)
        self.assertEqual([r["model"] for r in rows], ["a", "h-complete", "h-partial"])

    def test_tie_break_model_ascending(self):
        tasks = {"T1": 60, "T2": 60, "T3": 60, "T4": 60, "T5": 60}
        rows = build_leaderboard([
            {"model": "zeta", "tasks": tasks},
            {"model": "alpha", "tasks": tasks},
            {"model": "mid", "tasks": tasks},
        ])
        self.assertEqual([r["model"] for r in rows], ["alpha", "mid", "zeta"])
        self.assertEqual([r["rank"] for r in rows], [1, 2, 3])

    def test_custom_weights(self):
        rows = build_leaderboard(
            [
                {"model": "full", "tasks": {"T1": 80, "T2": 100, "T3": 10}},
                {"model": "partial", "tasks": {"T1": 80}},
            ],
            task_weights={"T1": 0.5, "T2": 0.5},
        )
        by = {r["model"]: r for r in rows}
        self.assertEqual(by["full"]["composite"], 90.0)
        self.assertTrue(by["full"]["complete"])
        self.assertEqual(by["full"]["incomplete"], [])
        self.assertEqual(by["full"]["T3"], 10.0)
        self.assertEqual(by["partial"]["composite"], 80.0)
        self.assertFalse(by["partial"]["complete"])
        self.assertEqual(by["partial"]["incomplete"], ["T2"])
        self.assertIsNone(by["partial"]["rank"])
        self.assertEqual(rows[0]["model"], "full")

    def test_rounding(self):
        rows = build_leaderboard([
            {"model": "r", "tasks": {"T1": 83.4567, "T2": 66.6666, "T3": 70.004,
                                     "T4": 50.005, "T5": 90.999}},
        ])
        self.assertEqual(rows[0]["T1"], 83.46)
        self.assertEqual(rows[0]["T2"], 66.67)
        self.assertEqual(rows[0]["T3"], 70.0)
        composite = (0.10 * 83.4567 + 0.25 * 66.6666 + 0.30 * 70.004
                     + 0.20 * 50.005 + 0.15 * 90.999)
        self.assertEqual(rows[0]["composite"], round(composite, 2))

    def test_empty_and_invalid(self):
        self.assertEqual(build_leaderboard([]), [])
        with self.assertRaises(ValueError):
            build_leaderboard(["not-a-mapping"])
        with self.assertRaises(ValueError):
            build_leaderboard([{"model": "m", "tasks": "nope"}])
        with self.assertRaises(ValueError):
            build_leaderboard([{"model": "m", "tasks": {"T1": "abc"}}])
        with self.assertRaises(ValueError):
            build_leaderboard([{"model": "m", "tasks": {"T1": float("nan")}}])
        with self.assertRaises(ValueError):
            build_leaderboard([{"model": "m", "tasks": {"T1": float("inf")}}])
        with self.assertRaises(ValueError):
            build_leaderboard([{"model": "m", "tasks": {"T1": True}}])


class TestMarkdown(unittest.TestCase):
    def setUp(self):
        self.rows = build_leaderboard(_entries())
        self.md = render_markdown(
            self.rows,
            meta={"suite": "pilot", "preset": "smoke", "env_hash": "abc123", "t2_seeds": [42, 43, 44]},
        )

    def test_header_and_runner_compatibility(self):
        self.assertIn("# RFB Leaderboard", self.md)
        # tests/test_runner.py asserts this exact lower-case substring.
        self.assertIn("| rank | model |", self.md)
        self.assertIn(
            "| rank | model | T1 | T2 | T3 | T4 | T5 | composite | complete | notes |",
            self.md,
        )
        self.assertIn("| 1 | beta | 90.0 | 80.0 | 70.0 | 60.0 | 50.0 | 69.50 | Y | full2 |", self.md)
        self.assertIn("| 2 | alpha | 80.0 | 70.0 | 60.0 | 50.0 | 90.0 | 67.00 | Y | full |", self.md)

    def test_complete_and_incomplete_are_separated(self):
        self.assertIn("## 完整榜单", self.md)
        self.assertIn("## 未完成（不计入排名）", self.md)
        self.assertLess(self.md.index("| 1 | beta"), self.md.index("## 未完成（不计入排名）"))
        self.assertIn("gamma", self.md)
        self.assertLess(self.md.index("## 未完成（不计入排名）"), self.md.index("gamma"))
        self.assertIn("| gamma | 100.0 | 100.0 | — | — | — | 100.00 | N | T3, T4, T5 | partial |", self.md)
        self.assertIn("完整排名 3 项；未完成 1 项（不计入排名）；硬违规 1 项。", self.md)

    def test_hard_flag_is_marked(self):
        self.assertIn("🚩 delta", self.md)
        self.assertIn("[硬违规]", self.md)
        self.assertIn("| 3 | 🚩 delta | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 0.00 | Y |", self.md)

    def test_meta_rendered(self):
        self.assertIn("- **suite**: pilot", self.md)
        self.assertIn("- **env_hash**: abc123", self.md)
        self.assertIn("- **t2_seeds**: 42, 43, 44", self.md)
        # default weights and gating notes are documented
        self.assertIn("T1 0.10 / T2 0.25 / T3 0.30 / T4 0.20 / T5 0.15", self.md)
        self.assertIn("incomplete", self.md.lower())

    def test_custom_weights_in_meta(self):
        md = render_markdown(self.rows, meta={"task_weights": {"T1": 0.5, "T2": 0.5}})
        self.assertIn("T1 0.50 / T2 0.50", md)
        self.assertNotIn("T3 0.30", md)

    def test_escaping_and_newlines(self):
        rows = build_leaderboard([
            {"model": "m|pipe", "notes": "line1\nline2 | x", "tasks": {"T1": 50}},
        ])
        md = render_markdown(rows)
        self.assertIn("m\\|pipe", md)
        self.assertIn("line1 line2 \\| x", md)
        self.assertNotIn("\nline1", md)

    def test_no_complete_and_no_incomplete(self):
        md = render_markdown(build_leaderboard([{"model": "only", "tasks": {"T1": 50}}]))
        self.assertIn("_暂无完整条目。_", md)
        self.assertIn("## 未完成（不计入排名）", md)
        self.assertIn("| only |", md)
        self.assertNotIn("| rank | model |", md)

        full = build_leaderboard([
            {"model": "m", "tasks": {"T1": 1, "T2": 2, "T3": 3, "T4": 4, "T5": 5}},
        ])
        md = render_markdown(full)
        self.assertNotIn("## 未完成（不计入排名）", md)
        self.assertIn("未完成 0 项", md)

    def test_empty_rows(self):
        md = render_markdown([])
        self.assertIn("_暂无完整条目。_", md)
        self.assertNotIn("| rank | model |", md)
        self.assertTrue(md.endswith("\n"))

    def test_deterministic(self):
        self.assertEqual(self.md, render_markdown(self.rows, meta={
            "suite": "pilot", "preset": "smoke", "env_hash": "abc123", "t2_seeds": [42, 43, 44]}))

    def test_minimal_rows(self):
        md = render_markdown([{"model": "x", "complete": True, "rank": 1, "T1": 50.0,
                               "composite": 5.0}])
        self.assertIn("| 1 | x | 50.0 | — | — | — | — | 5.00 | Y |", md)


class TestHtml(unittest.TestCase):
    def setUp(self):
        self.rows = build_leaderboard(_entries())
        self.meta = {
            "suite": "pilot", "preset": "smoke", "env_hash": "abc123",
            "generated_at": "2026-12-25T09:00:00+00:00",
            "note": "pilot 基础设施验证，不是 LLM 排名",
        }
        self.html = render_html(self.rows, meta=self.meta)

    def test_standalone_offline_document(self):
        self.assertTrue(self.html.startswith("<!doctype html>"))
        self.assertTrue(self.html.rstrip().endswith("</html>"))
        self.assertIn("<style>", self.html)
        self.assertIn("<title>", self.html)
        lowered = self.html.lower()
        for forbidden in ("<script", "<link", "@import", "src=", "url(", "http://", "https://"):
            self.assertNotIn(forbidden, lowered)

    def test_content(self):
        self.assertIn("受限金融基准", self.html)
        self.assertIn("完整榜单", self.html)
        self.assertIn("未完成（不计入排名）", self.html)
        self.assertIn("beta", self.html)
        self.assertIn("gamma", self.html)
        self.assertIn("69.50", self.html)
        self.assertIn("100.00", self.html)
        self.assertIn("硬违规 · RED FLAG", self.html)
        self.assertIn('class="hardrow"', self.html)
        self.assertIn('class="badge partial"', self.html)
        self.assertIn('class="bar"', self.html)
        self.assertIn('<td class="rank first">1</td>', self.html)
        self.assertIn("abc123", self.html)

    def test_meta_escaped(self):
        html = render_html(self.rows, meta=self.meta)
        self.assertIn("pilot 基础设施验证，不是 LLM 排名", html)
        self.assertIn("2026-12-25T09:00:00+00:00", html)

    def test_html_injection_escaped(self):
        rows = build_leaderboard([
            {"model": "<script>alert(1)</script>",
             "notes": "<img src=x onerror=alert(1)>",
             "tasks": {"T1": 50}},
        ])
        html = render_html(rows, meta={"note": "<b>meta</b>"})
        self.assertNotIn("<script>alert(1)</script>", html)
        self.assertNotIn("<img src=x", html)
        self.assertNotIn("<b>meta</b>", html)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html)
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;", html)
        self.assertIn("&lt;b&gt;meta&lt;/b&gt;", html)

    def test_empty(self):
        html = render_html([])
        self.assertIn("暂无完整条目", html)
        self.assertNotIn("未完成（不计入排名）", html)
        self.assertTrue(html.rstrip().endswith("</html>"))

    def test_custom_weights_meta(self):
        html = render_html(self.rows, meta={"task_weights": {"T1": 0.5, "T2": 0.5}})
        self.assertIn("T1 0.50 / T2 0.50", html)

    def test_deterministic(self):
        self.assertEqual(self.html, render_html(self.rows, meta=self.meta))


class TestRunnerIntegrationAndPersistence(unittest.TestCase):
    def test_runner_resolves_reporting_module(self):
        from rfb.runner import pilot

        rl = pilot._get_reporting()
        self.assertIsNotNone(rl)
        for name in ("build_leaderboard", "render_markdown", "render_html"):
            self.assertTrue(hasattr(rl, name), name)
        entries = [
            {"model": "x", "notes": "", "tasks": {"T1": 50, "T2": 60, "T3": 70, "T4": 80, "T5": 90}},
            {"model": "y", "notes": "", "tasks": {"T1": 10}},
        ]
        self.assertEqual(pilot._build_leaderboard(entries), build_leaderboard(entries))
        rows = pilot._build_leaderboard(entries)
        self.assertIn("| rank | model |", pilot._render_markdown(rows, None))
        self.assertIn("<!doctype html>", pilot._render_html(rows, None))

    def test_persistence_helpers_preserved(self):
        self.assertIsInstance(anchor_key("T2", "smoke", [3, 1, 2], "1.0.0"), str)
        self.assertEqual(anchor_key("T2", "smoke", [3, 1, 2], "1.0.0"),
                         anchor_key("T2", "smoke", [1, 2, 3], "1.0.0"))
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            run = d / "run1"
            write_manifest(run, preset="smoke", env_hash="h")
            write_results_json(run, {"a": 1})
            write_leaderboard_md(run, "T", [{"heading": "h", "rows": [{"x": 1}, {"x": 2}]}])
            self.assertTrue((run / "manifest.json").exists())
            self.assertEqual(json.loads((run / "results.json").read_text()), {"a": 1})
            self.assertIn("| x |", (run / "leaderboard.md").read_text())
            loaded = load_all_results(d)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["payload"], {"a": 1})


if __name__ == "__main__":
    unittest.main(verbosity=2)
