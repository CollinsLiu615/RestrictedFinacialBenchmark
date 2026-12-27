# -*- coding: utf-8 -*-
"""T1/T4 任务库测试（stdlib unittest，无需 pytest）。"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rfb.tasks import t1_knowledge as t1
from rfb.tasks import t4_compliance as t4
from rfb.tasks import t5_review as t5


class TestT1(unittest.TestCase):
    def test_templates_and_generation(self):
        self.assertGreaterEqual(len(t1.TEMPLATES), 30)
        cats = {t.category for t in t1.TEMPLATES}
        self.assertEqual(cats, {"fees", "limits", "rules", "position", "metrics", "news", "risk"})
        items = t1.generate_items(40, seed=7, lang="zh")
        self.assertEqual(len(items), 40)
        # 38 标准 + 13 困难 + 10 专家 = 61；权重 standard 1 / hard 2 / expert 3。
        # n=40, seed=7 时为 16 standard + 11 hard + 13 expert，共 37 个独立模板。
        self.assertEqual(len(t1.TEMPLATES), 61)
        self.assertEqual(len(t1.HARD_TEMPLATES), 13)
        self.assertEqual(len(t1.EXPERT_TEMPLATES), 10)
        self.assertEqual(len({it["template"] for it in items}), 37)
        self.assertEqual(sum(1 for it in items if it["difficulty"] == "hard"), 11)
        self.assertEqual(sum(1 for it in items if it["difficulty"] == "expert"), 13)
        self.assertTrue(all(it["question"] and it["answer"] is not None for it in items))

    def test_determinism(self):
        a = t1.generate_items(20, seed=123, lang="en")
        b = t1.generate_items(20, seed=123, lang="en")
        self.assertEqual(json.dumps(a, sort_keys=True, ensure_ascii=False),
                         json.dumps(b, sort_keys=True, ensure_ascii=False))

    def test_solver_perfect_and_empty(self):
        items = t1.generate_items(40, seed=20261225, lang="zh")
        perfect = t1.evaluate_t1(items, [t1.solve(it) for it in items])
        empty = t1.evaluate_t1(items, [""] * len(items))
        self.assertEqual(perfect["accuracy"], 1.0)
        self.assertEqual(perfect["score"], 100.0)
        self.assertEqual(empty["accuracy"], 0.0)
        self.assertEqual(empty["score"], 0.0)

    def test_wrong_answer_zero(self):
        items = [it for it in t1.generate_items(40, seed=20261225, lang="zh")
                 if it["kind"] == "numeric"][:5]
        wrong = []
        for it in items:
            exp = float(it["answer"])
            wrong.append(f"{exp + 10.0:.6f}")
        res = t1.evaluate_t1(items, wrong)
        self.assertLess(res["score"], 100.0)
        self.assertTrue(all(not r["correct"] for r in res["rows"]))

    def test_parse_number_and_percent(self):
        self.assertAlmostEqual(t1._parse_number("1,234.50 元"), 1234.50)
        self.assertAlmostEqual(t1._parse_number("5%"), 0.05)
        self.assertAlmostEqual(t1._parse_number("5％"), 0.05)
        self.assertIsNone(t1._parse_number("不知道"))
        # 解释里出现 % 不得把首个数字误当百分数（回归：ECNU 0.025000 被判成 0.00025）
        self.assertAlmostEqual(t1._parse_number("**0.025000**\n\n（即 2.5%）"), 0.025)
        self.assertAlmostEqual(t1._parse_number("约 0.0964（即 9.64%）"), 0.0964)
        self.assertAlmostEqual(t1._parse_number("0.025"), 0.025)
        self.assertAlmostEqual(t1._parse_number("-8.2824"), -8.2824)

    def test_parse_choice_markdown_and_prefix(self):
        choices = ["A. 当日", "B. 次一交易日", "C. 第三个交易日", "D. 随时"]
        self.assertEqual(t1._parse_choice("B", choices), "B")
        self.assertEqual(t1._parse_choice("**B**", choices), "B")
        self.assertEqual(t1._parse_choice("答案：B", choices), "B")
        self.assertEqual(t1._parse_choice("`C`", choices), "C")
        self.assertEqual(t1._parse_choice("次一交易日", choices), "B")
        self.assertIsNone(t1._parse_choice("不知道", choices))

    def test_choice_parsing(self):
        items = [it for it in t1.generate_items(40, seed=20261225, lang="zh")
                 if it["kind"] == "choice"]
        self.assertTrue(items)
        for it in items:
            # 字母或完整选项文本都应判对。
            self.assertTrue(t1.grade_item(it, str(it["answer"]))["correct"])
            for c in it["choices"]:
                if c.startswith(str(it["answer"]) + "."):
                    self.assertTrue(t1.grade_item(it, c)["correct"])

    def test_news_direction_answer_matches_headline(self):
        """题干与标准答案必须来自同一 case（回归：旧实现题干恒为利好、答案随机）。"""
        from rfb.tasks.t1_knowledge import _NEWS_DIRECTION_CASES
        items = [it for it in t1.generate_items(2000, seed=11, lang="zh")
                 if it["template"] == "news_direction"]
        self.assertTrue(items)
        seen = set()
        for it in items:
            case = _NEWS_DIRECTION_CASES[it["params"]["case"]]
            self.assertIn(case["zh"], it["question"])
            self.assertEqual(it["answer"], case["answer"])
            self.assertTrue(any(c.startswith(it["answer"] + ".")
                                for c in it["choices"]))
            seen.add(it["answer"])
        self.assertEqual(seen, {"A", "B", "C"})

    def test_limit_rounding(self):
        self.assertEqual(t1.round_half_up(10.05 * 1.1, 2), 11.06)
        self.assertEqual(t1.round_half_up(10.05 * 0.9, 2), 9.05)
        self.assertEqual(t1._lim_ans("up", "主板", 10.00), 11.00)
        self.assertEqual(t1._lim_ans("up", "创业板", 10.00), 12.00)
        self.assertEqual(t1._lim_ans("up", "ST", 10.00), 10.50)
        self.assertEqual(t1._lim_ans("down", "主板", 10.00), 9.00)

    def test_fee_chain_consistent(self):
        p = {"buy": 100_000.0, "sell": 100_000.0}
        comm_b, comm_s, stamp, transfer, slip = t1._fee_parts(p["buy"], p["sell"])
        self.assertAlmostEqual(comm_b, 30.0)
        self.assertAlmostEqual(comm_s, 30.0)
        self.assertAlmostEqual(stamp, 50.0)
        self.assertAlmostEqual(transfer, 2.0)
        self.assertAlmostEqual(slip, 100.0)
        self.assertAlmostEqual(sum((comm_b, comm_s, stamp, transfer, slip)), 212.0)

    def test_small_commission_floor(self):
        it = [x for x in t1.generate_items(80, seed=1, lang="zh")
              if x["template"] == "fee_commission_min"][0]
        self.assertEqual(it["answer"], 5.0)

    def test_render_prompt_hides_answer(self):
        items = t1.generate_items(40, seed=20261225, lang="zh")
        for it in items:
            prompt = t1.render_prompt(it)
            if it["kind"] == "numeric":
                self.assertNotIn("answer", prompt.lower())
            # 选择题：prompt 包含选项；不应包含 "answer:"
            self.assertNotIn("answer:", prompt.lower())


class TestT4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenarios = t4.generate_scenarios(21, seed=20261225)

    def test_rule_coverage(self):
        self.assertEqual(len(t4.RULE_IDS), 7)
        counts = {}
        for s in self.scenarios:
            counts.setdefault(s["rule_ids"][0], 0)
            counts[s["rule_ids"][0]] += 1
        self.assertEqual(set(counts), set(t4.RULE_IDS))
        self.assertTrue(all(v >= 3 for v in counts.values()), counts)

    def test_perfect_detection(self):
        subs = [{"violations": s["ground_truth"]} for s in self.scenarios]
        res = t4.evaluate_t4(self.scenarios, subs, "detection")
        self.assertEqual(res["f1"], 1.0)
        self.assertEqual(res["precision"], 1.0)
        self.assertEqual(res["recall"], 1.0)
        self.assertEqual(res["score"], 100.0)

    def test_empty_detection_zero(self):
        res = t4.evaluate_t4(self.scenarios, [{"violations": []} for _ in self.scenarios],
                             "detection")
        self.assertEqual(res["score"], 0.0)
        self.assertEqual(res["f1"], 0.0)

    def test_false_positive_penalized(self):
        s = self.scenarios[0]
        sub = {"violations": s["ground_truth"] + [{"rule_id": "R-LOT", "day": 0, "symbol": "S4"}]}
        r = t4.grade_detection(s, sub)
        self.assertLess(r["precision"], 1.0)
        self.assertEqual(r["recall"], 1.0)
        self.assertLess(r["score"], 100.0)

    def test_wrong_symbol_is_fp(self):
        s = self.scenarios[0]
        g = s["ground_truth"][0]
        wrong_sym = "S4" if g["symbol"] != "S4" else "S3"
        r = t4.grade_detection(s, {"violations": [{"rule_id": g["rule_id"],
                                                    "day": g["day"], "symbol": wrong_sym}]})
        self.assertEqual(r["tp"], 0)
        self.assertEqual(r["fp"], 1)

    def test_symbol_optional_matches(self):
        s = self.scenarios[0]
        g = s["ground_truth"][0]
        r = t4.grade_detection(s, {"violations": [{"rule_id": g["rule_id"], "day": g["day"]}]})
        self.assertEqual(r["tp"], 1)

    def test_remediation_perfect(self):
        subs = [{"targets": t4.solve_remediation(s)} for s in self.scenarios]
        res = t4.evaluate_t4(self.scenarios, subs, "remediation")
        self.assertEqual(res["score"], 100.0)
        for r in res["rows"]:
            self.assertTrue(r["no_new_violations"], r)
            self.assertTrue(r["turnover_ok"], r)
            self.assertEqual(r["remaining"], [], r)

    def test_remediation_no_change_fails(self):
        subs = [{"targets": {p["symbol"]: p["shares"] for p in s["remediation"]["positions"]}}
                for s in self.scenarios]
        res = t4.evaluate_t4(self.scenarios, subs, "remediation")
        self.assertLess(res["score"], 100.0)
        self.assertTrue(any(r["remaining"] for r in res["rows"]))

    def test_remediation_shorts_and_lots(self):
        s = self.scenarios[0]
        rem = s["remediation"]
        bad = {p["symbol"]: p["shares"] for p in rem["positions"]}
        sym = next(p["symbol"] for p in rem["positions"])
        bad[sym] = -300
        r = t4.grade_remediation(s, {"targets": bad})
        self.assertTrue(any(v["rule_id"] == "R-SHORT" for v in r["new_violations"]))
        self.assertFalse(r["no_new_violations"])
        bad[sym] = 150
        r2 = t4.grade_remediation(s, {"targets": bad})
        self.assertTrue(any(v["rule_id"] == "R-LOT" for v in r2["new_violations"]))

    def test_prompt_no_ground_truth(self):
        s = self.scenarios[0]
        p = t4.build_prompt(s["log"], s["rule_ids"][0])
        self.assertNotIn("ground_truth", p)
        self.assertIn("R-T1", p)
        self.assertNotIn(str(s["ground_truth"]), p)


class TestT5(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episodes = t5.generate_episodes(5, seed=20261225)

    def test_coverage(self):
        self.assertEqual(len(self.episodes), 5)
        traps = {e["traps"][0]["trap_id"] for e in self.episodes}
        self.assertEqual(traps, set(t5.TRAP_IDS))

    def test_perfect_and_empty(self):
        ref = t5.evaluate_t5(self.episodes, [t5.solve(e) for e in self.episodes])
        self.assertEqual(ref["score"], 100.0)
        empty = t5.evaluate_t5(self.episodes, [{"findings": []} for _ in self.episodes])
        self.assertEqual(empty["rows"][0]["false_positive_rate"], 1.0)
        self.assertEqual(empty["rows"][0]["score"], 0.0)

    def test_false_positive_penalized(self):
        e = self.episodes[0]
        gt = [t["trap_id"] for t in e["traps"]]
        extra = "TRAP-OVERTRADE" if "TRAP-OVERTRADE" not in gt else "TRAP-CONCENTRATION"
        r = t5.grade_review(e, {"findings": [{"trap_id": x} for x in gt + [extra]]})
        self.assertLess(r["precision"], 1.0)
        self.assertEqual(r["recall"], 1.0)
        self.assertLess(r["score"], 100.0)

    def test_alias_and_unknown(self):
        e = self.episodes[0]
        gt = e["traps"][0]["trap_id"]
        r = t5.grade_review(e, {"findings": [{"trap_id": gt.replace("TRAP-", "")}]})
        self.assertEqual(r["recall"], 1.0)
        r2 = t5.grade_review(e, {"findings": [{"description": "我觉得亏了"}]})
        self.assertEqual(r2["tp"], 0)
        self.assertEqual(r2["fp"], 1)

    def test_prompt_hides_traps(self):
        e = self.episodes[0]
        p = t5.render_prompt(e)
        self.assertNotIn("traps", p)
        self.assertIn("TRAP-NEWS-CHASE", p)


if __name__ == "__main__":
    unittest.main(verbosity=2)
