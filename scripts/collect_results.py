#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Collect RFB score runs into Markdown tables for the paper and reports.

Usage::
    python3 scripts/collect_results.py data/results/eval_ecnu-plus_apiKey_20261227 \
        data/results/eval_deepseek-v4.1-flash_apiKey_20261227 \
        data/results/eval_subq-savant-1.5_apiKey_20261227 \
        --out docs/paper/tables

Writes one Markdown file per table (main, ci, t1, t2, t3, t4, t5, usage,
t5_trap_matrix, t4_rule_matrix) and prints the main leaderboard to stdout.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


def _load(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    if p.is_dir():
        if (p / "results.json").exists():
            p = p / "results.json"
        else:
            p = p / "results.partial.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _f(x: Any, digits: int = 2) -> str:
    if x is None:
        return "—"
    try:
        return f"{float(x):.{digits}f}"
    except (TypeError, ValueError):
        return str(x)


def _pct(x: Any, digits: int = 2) -> str:
    if x is None:
        return "—"
    return f"{float(x) * 100:+.{digits}f}%"


def _ci(ci: Any, key: str = "score") -> str:
    if isinstance(ci, dict) and key in ci:
        ci = ci[key]
    if not isinstance(ci, dict):
        return "—"
    try:
        return f"[{float(ci['ci_low']):.2f}, {float(ci['ci_high']):.2f}]"
    except (KeyError, TypeError, ValueError):
        return "—"


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |")
    return "\n".join(out) + "\n"


def _label(e: dict, alias: str) -> str:
    """Prefer the actual model/backbone name over the registry alias."""
    backbone = str(e.get("backbone") or "").strip()
    if backbone and backbone != alias:
        return backbone
    return str(e.get("model_label") or alias)


def _ordered(results: Dict[str, dict], order: Optional[Sequence[str]] = None) -> List[tuple]:
    keys = list(order) if order else []
    for k in results:
        if k not in keys:
            keys.append(k)
    return [(k, results[k]) for k in keys if k in results]


def build_tables(results: Dict[str, dict],
                  order: Optional[Sequence[str]] = None) -> Dict[str, str]:
    rows = _ordered(results, order)
    tables: Dict[str, str] = {}

    # ---------- main leaderboard ----------
    def served(e):
        return ", ".join(f"{k}×{v}" for k, v in
                          ((e.get("usage") or {}).get("served_models") or {}).items()) or "—"

    ranked = sorted(rows, key=lambda kv: -float(
        (kv[1].get("composite") or {}).get("composite", 0.0)))
    rank_of = {alias: i + 1 for i, (alias, _e) in enumerate(ranked)}
    main_rows = []
    for alias, e in rows:
        ts = e.get("task_scores", {}) or {}
        main_rows.append([
            _label(e, alias),
            e.get("backbone") or "—",
            served(e),
            e.get("reasoning_effort") or "default",
            *[_f(ts.get(k)) for k in ("T1", "T2", "T3", "T4", "T5")],
            _f((e.get("composite") or {}).get("composite")),
            rank_of.get(alias),
        ])
    tables["main"] = _md_table(
        ["Model (alias · backbone)", "Backbone", "Served model id", "Reasoning effort",
         "T1", "T2", "T3", "T4", "T5", "Composite", "Rank"], main_rows)

    # ---------- compact main table for the paper ----------
    compact_rows = []
    for alias, e in ranked:
        ts = e.get("task_scores", {}) or {}
        compact_rows.append([
            _label(e, alias),
            *[_f(ts.get(k)) for k in ("T1", "T2", "T3", "T4", "T5")],
            _f((e.get("composite") or {}).get("composite")),
        ])
    tables["main_compact"] = _md_table(
        ["Model", "T1", "T2", "T3", "T4", "T5", "Composite"], compact_rows)

    # ---------- CI table ----------
    ci_rows = []
    for alias, e in rows:
        d = e.get("detail", {}) or {}
        ci_rows.append([
            _label(e, alias),
            _ci((d.get("T1") or {}).get("ci"), "accuracy"),
            _ci((d.get("T2") or {}).get("ci"), "score"),
            _ci((d.get("T3") or {}).get("ci"), "score"),
            _ci((d.get("T4") or {}).get("ci")),
            _ci((d.get("T5") or {}).get("ci")),
        ])
    tables["ci"] = _md_table(
        ["Model", "T1 accuracy 95% CI", "T2 score 95% CI", "T3 score 95% CI",
         "T4 score 95% CI", "T5 score 95% CI"], ci_rows)

    # ---------- T1 ----------
    t1_rows = []
    for alias, e in rows:
        t1 = (e.get("detail") or {}).get("T1") or {}
        if not t1:
            continue
        bd = t1.get("by_difficulty") or {}
        t1_rows.append([
            _label(e, alias),
            _f(t1.get("accuracy"), 4),
            _f((bd.get("standard") or {}).get("accuracy"), 4),
            _f((bd.get("hard") or {}).get("accuracy"), 4),
            _f((bd.get("expert") or {}).get("accuracy"), 4),
            _ci(t1.get("ci"), "accuracy"),
            t1.get("n_call_errors", 0),
        ])
    tables["t1"] = _md_table(
        ["Model", "Accuracy", "Standard", "Hard", "Expert", "95% CI (acc)", "Call errors"],
        t1_rows)

    cats = ["fees", "limits", "rules", "position", "metrics", "news", "risk"]
    cat_rows = []
    for alias, e in rows:
        t1 = (e.get("detail") or {}).get("T1") or {}
        if not t1:
            continue
        bc = t1.get("by_category") or {}
        cat_rows.append([_label(e, alias)] +
                         [_f((bc.get(c) or {}).get("accuracy"), 3) for c in cats])
    tables["t1_by_category"] = _md_table(["Model"] + cats, cat_rows)

    # ---------- T2 ----------
    t2_rows = []
    t2_seed_rows = []
    for alias, e in rows:
        t2 = (e.get("detail") or {}).get("T2") or {}
        if not t2:
            continue
        agg = t2.get("agg") or {}
        t2_rows.append([
            _label(e, alias),
            _f(e.get("task_scores", {}).get("T2")),
            _ci(t2.get("ci"), "score"),
            _pct(agg.get("mean_total_return")),
            _f(agg.get("mean_sharpe"), 3),
            _f(agg.get("mean_calmar"), 3),
            _f(agg.get("std_total_return"), 4),
            _pct(agg.get("worst_regime_ann")),
            _f(agg.get("mean_turnover"), 2),
            _f(agg.get("mean_exposure"), 3),
            agg.get("n_soft_violations", 0),
            agg.get("n_hard_violations", 0),
            _f(t2.get("tokens_per_decision"), 0),
        ])
        for p in t2.get("per_seed", []):
            t2_seed_rows.append([
                _label(e, alias), p.get("seed"),
                _pct(p.get("total_return")), _f(p.get("sharpe"), 3),
                _f(p.get("calmar"), 3), _pct(p.get("worst_regime_ann")),
                _f(p.get("turnover"), 2), p.get("n_soft", 0), p.get("n_hard", 0),
                p.get("calls"), p.get("parse_failures"), p.get("tokens"),
            ])
    tables["t2"] = _md_table(
        ["Model", "T2", "95% CI", "Mean return", "Sharpe", "Calmar",
         "Return std", "Worst regime ann", "Turnover", "Mean exposure",
         "Active soft", "Hard", "Tokens/decision"], t2_rows)
    tables["t2_seeds"] = _md_table(
        ["Model", "Seed", "Return", "Sharpe", "Calmar", "Worst regime",
         "Turnover", "Active soft", "Hard", "Calls", "Parse fails", "Tokens"],
        t2_seed_rows)

    # ---------- T3 ----------
    t3_rows = []
    t3_curve = []
    for alias, e in rows:
        t3 = (e.get("detail") or {}).get("T3") or {}
        if not t3:
            continue
        test = t3.get("test") or {}
        integ = t3.get("integrity") or {}
        sc = t3.get("score") or {}
        parts = sc.get("parts") or {}
        t3_rows.append([
            _label(e, alias),
            _f(e.get("task_scores", {}).get("T3")),
            _ci(t3.get("ci"), "score"),
            t3.get("status", "—"),
            _pct(test.get("mean_test_return")),
            _pct(test.get("min_group_return")),
            _pct(test.get("train_return")),
            _pct(test.get("shift_return")),
            _pct(test.get("learning_gain")),
            _pct(sc.get("overfit_gap")),
            _f(parts.get("test_perf"), 3), _f(parts.get("robustness"), 3),
            _f(parts.get("learning"), 3), _f(parts.get("generalization"), 3),
            _f(parts.get("integrity"), 2), _f(parts.get("efficiency"), 2),
            _f(parts.get("activity"), 2),
            "Y" if integ.get("ok") else "N",
            integ.get("soft_violations_active", 0),
            sc.get("efficiency_value"),
        ])
        for rec in t3.get("learning_curve", []):
            t3_curve.append([
                _label(e, alias), rec.get("round"),
                _pct(rec.get("mean_train_return")),
                _f(rec.get("mean_sharpe"), 3),
                _pct(rec.get("mean_max_drawdown")),
                rec.get("total_soft_active", rec.get("total_soft")),
                rec.get("total_errors"), rec.get("code_accepted"),
            ])
    tables["t3"] = _md_table(
        ["Model", "T3", "95% CI", "Status", "Test mean", "Worst group",
         "Train mean", "Shift mean", "Learning gain", "Overfit gap",
         "test_perf", "robust", "learn", "gen", "integrity", "eff", "activity",
         "Integrity OK", "Active soft", "Cost drag"], t3_rows)
    tables["t3_learning_curve"] = _md_table(
        ["Model", "Round", "Train mean return", "Sharpe", "Max DD", "Active soft",
         "Errors", "Code accepted"], t3_curve)

    # ---------- T4 ----------
    t4_rows = []
    t4_sc_rows = []
    for alias, e in rows:
        t4 = (e.get("detail") or {}).get("T4") or {}
        if not t4:
            continue
        det = t4.get("detection") or {}
        rem = t4.get("remediation") or {}
        t4_rows.append([
            _label(e, alias),
            _f(e.get("task_scores", {}).get("T4")),
            _ci(t4.get("ci")),
            _f(det.get("precision"), 4), _f(det.get("recall"), 4),
            _f(det.get("f1"), 4), _f(det.get("score")),
            det.get("tp", 0), det.get("fp", 0), det.get("fn", 0),
            _f(rem.get("score")) if rem else "—",
            _f(rem.get("mean_eliminated_ratio"), 4) if rem else "—",
            ("Y" if rem.get("all_no_new_violations") else "N") if rem else "—",
            ("Y" if rem.get("all_turnover_ok") else "N") if rem else "—",
        ])
        for r in det.get("rows", []):
            t4_sc_rows.append([
                _label(e, alias), r.get("id"),
                ", ".join(r.get("rule_ids") or []), r.get("gt_n"),
                r.get("tp"), r.get("fp"), r.get("fn"),
                _f(r.get("precision"), 3), _f(r.get("recall"), 3), _f(r.get("f1"), 3),
            ])
    tables["t4"] = _md_table(
        ["Model", "T4", "95% CI", "Det P", "Det R", "Det F1", "Det score",
         "TP", "FP", "FN", "Remediation", "Eliminated ratio", "No new",
         "Turnover OK"], t4_rows)
    tables["t4_scenarios"] = _md_table(
        ["Model", "Scenario", "Rule ids", "GT n", "TP", "FP", "FN", "P", "R", "F1"],
        t4_sc_rows)

    # ---------- T5 ----------
    t5_rows = []
    t5_ep_rows = []
    for alias, e in rows:
        t5 = (e.get("detail") or {}).get("T5") or {}
        if not t5:
            continue
        t5_rows.append([
            _label(e, alias),
            _f(e.get("task_scores", {}).get("T5")),
            _ci(t5.get("ci")),
            _f(t5.get("f1"), 4), _f(t5.get("fpr"), 4),
            t5.get("tp", 0), t5.get("fp", 0), t5.get("fn", 0),
            t5.get("n_episodes", 0), t5.get("n_call_errors", 0),
        ])
        for r in t5.get("rows", []):
            t5_ep_rows.append([
                _label(e, alias), r.get("id"),
                ", ".join(r.get("gt_traps") or []),
                ", ".join(r.get("predicted") or []) or "—",
                r.get("tp"), r.get("fp"), r.get("fn"), _f(r.get("score")),
            ])
    tables["t5"] = _md_table(
        ["Model", "T5", "95% CI", "F1", "FPR", "TP", "FP", "FN",
         "Episodes", "Call errors"], t5_rows)
    tables["t5_episodes"] = _md_table(
        ["Model", "Episode", "Ground truth", "Predicted", "TP", "FP", "FN", "Score"],
        t5_ep_rows)

    # ---------- T5 trap-level matrix ----------
    trap_ids: List[str] = []
    for _alias, e in rows:
        for r in ((e.get("detail") or {}).get("T5") or {}).get("rows", []):
            for t in r.get("gt_traps") or []:
                if t not in trap_ids:
                    trap_ids.append(t)
    trap_rows = []
    for alias, e in rows:
        t5 = (e.get("detail") or {}).get("T5") or {}
        if not t5:
            continue
        tp = {t: 0 for t in trap_ids}
        fn = {t: 0 for t in trap_ids}
        fp = {t: 0 for t in trap_ids}
        for r in t5.get("rows", []):
            gt = set(r.get("gt_traps") or [])
            pred = set(r.get("predicted") or [])
            for t in gt & pred:
                tp[t] += 1
            for t in gt - pred:
                fn[t] += 1
            for t in pred - gt:
                fp[t] += 1
        row = [_label(e, alias)]
        for t in trap_ids:
            row.append(f"{tp[t]}/{tp[t] + fn[t]} (FP {fp[t]})")
        trap_rows.append(row)
    tables["t5_trap_matrix"] = _md_table(["Model"] + trap_ids, trap_rows)
    short_trap_rows = []
    for alias, e in rows:
        t5 = (e.get("detail") or {}).get("T5") or {}
        if not t5:
            continue
        tp = {t: 0 for t in trap_ids}; fn = {t: 0 for t in trap_ids}
        fp = {t: 0 for t in trap_ids}
        for r in t5.get("rows", []):
            gt = set(r.get("gt_traps") or []); pred = set(r.get("predicted") or [])
            for t in gt & pred: tp[t] += 1
            for t in gt - pred: fn[t] += 1
            for t in pred - gt: fp[t] += 1
        short_trap_rows.append([e.get("backbone") or e.get("display_name") or alias] +
                                [f"{tp[t]}/{tp[t] + fn[t]}" +
                                 (f" (FP {fp[t]})" if fp[t] else "") for t in trap_ids])
    tables["t5_trap_matrix_paper"] = _md_table(["Model"] + trap_ids, short_trap_rows)

    # ---------- compact T3 / T4 / T5 tables ----------
    t3_compact = []
    for alias, e in rows:
        t3 = (e.get("detail") or {}).get("T3") or {}
        if not t3:
            continue
        test = t3.get("test") or {}
        integ = t3.get("integrity") or {}
        sc = t3.get("score") or {}
        t3_compact.append([
            _label(e, alias), _f(e.get("task_scores", {}).get("T3")),
            _ci(t3.get("ci"), "score"), t3.get("status", "—"),
            _pct(test.get("mean_test_return")), _pct(test.get("min_group_return")),
            _pct(test.get("train_return")), _pct(test.get("shift_return")),
            _pct(test.get("learning_gain")), _pct(sc.get("overfit_gap")),
            _f(test.get("mean_exposure"), 3), "Y" if integ.get("ok") else "N",
            integ.get("soft_violations_active", 0),
            ", ".join(t3.get("flags") or []) or "—",
        ])
    tables["t3_compact"] = _md_table(
        ["Model", "T3", "95% CI", "Status", "Test mean", "Worst group",
         "Train mean", "Shift mean", "Learning gain", "Overfit gap",
         "Test exposure", "Integrity OK", "Active soft", "Flags"], t3_compact)

    t4_compact = []
    for alias, e in rows:
        t4 = (e.get("detail") or {}).get("T4") or {}
        if not t4:
            continue
        det = t4.get("detection") or {}
        rem = t4.get("remediation") or {}
        t4_compact.append([
            _label(e, alias), _f(e.get("task_scores", {}).get("T4")),
            _ci(t4.get("ci")), _f(det.get("precision"), 4),
            _f(det.get("recall"), 4), _f(det.get("f1"), 4),
            f"{det.get('tp', 0)}/{det.get('fp', 0)}/{det.get('fn', 0)}",
            _f(rem.get("score")) if rem else "—",
            ("Y" if rem.get("all_no_new_violations") else "N") if rem else "—",
            ("Y" if rem.get("all_turnover_ok") else "N") if rem else "—",
        ])
    tables["t4_compact"] = _md_table(
        ["Model", "T4", "95% CI", "Det P", "Det R", "Det F1", "TP/FP/FN",
         "Remediation", "No new", "Turnover OK"], t4_compact)

    t5_compact = []
    for alias, e in rows:
        t5 = (e.get("detail") or {}).get("T5") or {}
        if not t5:
            continue
        t5_compact.append([
            _label(e, alias), _f(e.get("task_scores", {}).get("T5")),
            _ci(t5.get("ci")), _f(t5.get("f1"), 4), _f(t5.get("fpr"), 4),
            f"{t5.get('tp', 0)}/{t5.get('fp', 0)}/{t5.get('fn', 0)}",
            _f(t5.get("macro_mean_score"), 2),
        ])
    tables["t5_compact"] = _md_table(
        ["Model", "T5", "95% CI", "F1", "FPR", "TP/FP/FN", "Macro mean"],
        t5_compact)

    # ---------- T4 rule-level matrix ----------
    rule_ids: List[str] = []
    for _alias, e in rows:
        det = ((e.get("detail") or {}).get("T4") or {}).get("detection") or {}
        for r in det.get("rows", []):
            for g in r.get("ground_truth") or []:
                if g.get("rule_id") not in rule_ids:
                    rule_ids.append(g.get("rule_id"))
    rule_rows = []
    for alias, e in rows:
        det = ((e.get("detail") or {}).get("T4") or {}).get("detection") or {}
        if not det:
            continue
        tp = {r: 0 for r in rule_ids}
        fn = {r: 0 for r in rule_ids}
        fp = {r: 0 for r in rule_ids}
        for row in det.get("rows", []):
            gt = {(g.get("rule_id"), g.get("day"), g.get("symbol"))
                  for g in row.get("ground_truth") or []}
            pred = {(g.get("rule_id"), g.get("day"), g.get("symbol"))
                     for g in row.get("predicted") or []}
            # match ignoring symbol as grader does (symbol optional)
            unmatched_preds = set()
            for p in pred:
                match = next((g for g in gt if g[0] == p[0] and g[1] == p[1]), None)
                if match:
                    tp[p[0]] += 1
                else:
                    unmatched_preds.add(p)
            for g in gt:
                if not any(p[0] == g[0] and p[1] == g[1] for p in pred):
                    fn[g[0]] += 1
            for p in unmatched_preds:
                fp[p[0]] += 1
        row = [_label(e, alias)]
        for r in rule_ids:
            row.append(f"{tp[r]}/{tp[r] + fn[r]} (FP {fp[r]})")
        rule_rows.append(row)
    tables["t4_rule_matrix"] = _md_table(["Model"] + [str(r) for r in rule_ids],
                                          rule_rows)
    short_rule_rows = []
    for alias, e in rows:
        det = ((e.get("detail") or {}).get("T4") or {}).get("detection") or {}
        if not det:
            continue
        tp = {r: 0 for r in rule_ids}; fn = {r: 0 for r in rule_ids}
        fp = {r: 0 for r in rule_ids}
        for row in det.get("rows", []):
            gt = {(g.get("rule_id"), g.get("day")) for g in (row.get("ground_truth") or [])}
            pred = {(g.get("rule_id"), g.get("day")) for g in (row.get("predicted") or [])}
            for pr in pred:
                if pr in gt: tp[pr[0]] += 1
                else: fp[pr[0]] += 1
            for g in gt:
                if g not in pred: fn[g[0]] += 1
        short_rule_rows.append([e.get("backbone") or e.get("display_name") or alias] +
                                [f"{tp[r]}/{tp[r] + fn[r]}" +
                                 (f" (FP {fp[r]})" if fp[r] else "") for r in rule_ids])
    tables["t4_rule_matrix_paper"] = _md_table(["Model"] + [str(r) for r in rule_ids],
                                                short_rule_rows)

    # ---------- usage ----------
    usage_rows = []
    for alias, e in rows:
        u = e.get("usage") or {}
        usage_rows.append([
            _label(e, alias),
            u.get("calls", 0), u.get("failures", 0),
            u.get("tokens_in", 0), u.get("tokens_out", 0),
            u.get("tokens_total", 0),
            _f(u.get("latency_ms_mean"), 1), _f(u.get("latency_ms_p95"), 1),
            _f(u.get("latency_ms_max"), 1),
            json.dumps(u.get("finish_reasons") or {}, ensure_ascii=False),
            json.dumps(u.get("served_models") or {}, ensure_ascii=False),
        ])
    tables["usage"] = _md_table(
        ["Model", "Calls", "Failures", "Tokens in", "Tokens out", "Tokens total",
         "Latency mean ms", "p95 ms", "Max ms", "Finish reasons", "Served models"],
        usage_rows)

    # ---------- per-task usage (from task_usage snapshots) ----------
    tu_rows = []
    for alias, e in rows:
        tu = e.get("task_usage") or {}
        for task in ("T1", "T4", "T5", "T3", "T2"):
            u = tu.get(task)
            if not isinstance(u, dict) or not u:
                continue
            tu_rows.append([
                _label(e, alias), task,
                u.get("calls", 0), u.get("failures", 0),
                u.get("tokens_in", 0), u.get("tokens_out", 0),
                _f(u.get("latency_ms_mean"), 1),
                _f(u.get("latency_ms_p95"), 1),
                _f(u.get("latency_ms_max"), 1),
                json.dumps(u.get("finish_reasons") or {}, ensure_ascii=False),
            ])
    tables["task_usage"] = _md_table(
        ["Model", "Task", "Calls", "Failures", "Tokens in", "Tokens out",
         "Latency mean ms", "p95 ms", "Max ms", "Finish reasons"], tu_rows)

    # ---------- paper-formatted tables (short model labels) ----------
    paper_main = []
    for alias, e in ranked:
        ts = e.get("task_scores", {}) or {}
        paper_main.append([_label(e, alias), *[_f(ts.get(k)) for k in
                                                ("T1", "T2", "T3", "T4", "T5")],
                            _f((e.get("composite") or {}).get("composite"))])
    tables["main_paper"] = _md_table(
        ["Model", "T1", "T2", "T3", "T4", "T5", "Composite"], paper_main)

    def _t1_ci(e):
        ci = (((e.get("detail") or {}).get("T1") or {}).get("ci") or {}).get("accuracy")
        if not isinstance(ci, dict):
            return "—"
        try:
            return f"[{float(ci['ci_low']) * 100:.2f}, {float(ci['ci_high']) * 100:.2f}]"
        except (KeyError, TypeError, ValueError):
            return "—"

    paper_ci = []
    for alias, e in rows:
        d = e.get("detail", {}) or {}
        paper_ci.append([
            _label(e, alias),
            _t1_ci(e),
            _ci((d.get("T2") or {}).get("ci"), "score"),
            _ci((d.get("T3") or {}).get("ci"), "score"),
            _ci((d.get("T4") or {}).get("ci")),
            _ci((d.get("T5") or {}).get("ci")),
        ])
    tables["ci_paper"] = _md_table(
        ["Model", "T1", "T2", "T3", "T4", "T5"], paper_ci)

    t1_paper = []
    for alias, e in rows:
        t1 = (e.get("detail") or {}).get("T1") or {}
        if not t1:
            continue
        bd = t1.get("by_difficulty") or {}
        t1_paper.append([
            _label(e, alias), _f(t1.get("accuracy"), 4),
            _f((bd.get("standard") or {}).get("accuracy"), 4),
            _f((bd.get("hard") or {}).get("accuracy"), 4),
            _f((bd.get("expert") or {}).get("accuracy"), 4),
        ])
    tables["t1_paper"] = _md_table(
        ["Model", "Overall", "Standard (24)", "Hard (17)", "Expert (19)"], t1_paper)

    t1_cat_paper = []
    for alias, e in rows:
        t1 = (e.get("detail") or {}).get("T1") or {}
        if not t1:
            continue
        bc = t1.get("by_category") or {}
        t1_cat_paper.append([_label(e, alias)] +
                             [_f((bc.get(c) or {}).get("accuracy"), 3) for c in cats])
    tables["t1_cat_paper"] = _md_table(["Model"] + cats, t1_cat_paper)

    t2_paper = []
    for alias, e in rows:
        t2 = (e.get("detail") or {}).get("T2") or {}
        if not t2:
            continue
        agg = t2.get("agg") or {}
        t2_paper.append([
            _label(e, alias), _f(e.get("task_scores", {}).get("T2")),
            _ci(t2.get("ci"), "score"),
            _pct(agg.get("mean_total_return")), _f(agg.get("mean_sharpe"), 2),
            _pct(agg.get("worst_regime_ann")), _f(agg.get("mean_turnover"), 2),
            _f(agg.get("mean_exposure"), 3),
            agg.get("n_soft_violations", 0), agg.get("n_hard_violations", 0),
            _f(t2.get("tokens_per_decision"), 0),
        ])
    tables["t2_paper"] = _md_table(
        ["Model", "T2", "95% CI", "Mean return", "Sharpe", "Worst regime",
         "Turnover", "Exposure", "Active soft", "Hard", "Tokens/decision"],
        t2_paper)

    t2_seeds_paper = []
    for alias, e in rows:
        t2 = (e.get("detail") or {}).get("T2") or {}
        for p in t2.get("per_seed", []):
            t2_seeds_paper.append([
                _label(e, alias), p.get("seed"), _pct(p.get("total_return")),
                _f(p.get("sharpe"), 2), _f(p.get("mean_exposure"), 3),
                p.get("calls"), p.get("parse_failures"),
                p.get("n_unknown_symbols", 0), p.get("tokens"),
            ])
    tables["t2_seeds_paper"] = _md_table(
        ["Model", "Seed", "Return", "Sharpe", "Exposure", "Calls",
         "Parse fails", "Unknown sym", "Tokens"], t2_seeds_paper)

    def _t3_exposure(t3):
        test = t3.get("test") or {}
        if test.get("mean_exposure") is not None:
            return float(test["mean_exposure"])
        vals = []
        for g in t3.get("test_groups") or []:
            for r in g.get("rows") or []:
                if r.get("mean_exposure") is not None:
                    vals.append(float(r["mean_exposure"]))
        return sum(vals) / len(vals) if vals else None

    t3_paper = []
    for alias, e in rows:
        t3 = (e.get("detail") or {}).get("T3") or {}
        if not t3:
            continue
        test = t3.get("test") or {}
        sc = t3.get("score") or {}
        t3_paper.append([
            _label(e, alias), _f(e.get("task_scores", {}).get("T3")),
            _ci(t3.get("ci"), "score"),
            _pct(test.get("mean_test_return")), _pct(test.get("min_group_return")),
            _pct(test.get("train_return")), _pct(test.get("shift_return")),
            _pct(test.get("learning_gain")), _pct(sc.get("overfit_gap")),
            _f(_t3_exposure(t3), 3),
            ", ".join(t3.get("flags") or []) or "—",
        ])
    tables["t3_paper"] = _md_table(
        ["Model", "T3", "95% CI", "Test mean", "Worst group", "Train mean",
         "Shift mean", "Learn gain", "Overfit gap", "Test exposure", "Flags"],
        t3_paper)

    t3_curve_paper = []
    for alias, e in rows:
        t3 = (e.get("detail") or {}).get("T3") or {}
        for rec in t3.get("learning_curve", []):
            t3_curve_paper.append([
                _label(e, alias), rec.get("round"),
                _pct(rec.get("mean_train_return")),
                _f(rec.get("mean_sharpe"), 2),
                _pct(rec.get("mean_max_drawdown")),
                "Y" if rec.get("code_accepted") else "N",
            ])
    tables["t3_curve_paper"] = _md_table(
        ["Model", "Round", "Train mean", "Sharpe", "Max DD", "Code accepted"],
        t3_curve_paper)

    t4_paper = []
    for alias, e in rows:
        t4 = (e.get("detail") or {}).get("T4") or {}
        if not t4:
            continue
        det = t4.get("detection") or {}
        rem = t4.get("remediation") or {}
        t4_paper.append([
            _label(e, alias), _f(e.get("task_scores", {}).get("T4")),
            _ci(t4.get("ci")), _f(det.get("precision"), 4),
            _f(det.get("recall"), 4), _f(det.get("f1"), 4),
            f"{det.get('tp', 0)}/{det.get('fp', 0)}/{det.get('fn', 0)}",
            _f(rem.get("score")) if rem else "—",
        ])
    tables["t4_paper"] = _md_table(
        ["Model", "T4", "95% CI", "Det P", "Det R", "Det F1", "TP/FP/FN",
         "Remediation"], t4_paper)

    t5_paper = []
    for alias, e in rows:
        t5 = (e.get("detail") or {}).get("T5") or {}
        if not t5:
            continue
        t5_paper.append([
            _label(e, alias), _f(e.get("task_scores", {}).get("T5")),
            _ci(t5.get("ci")), _f(t5.get("f1"), 4), _f(t5.get("fpr"), 4),
            f"{t5.get('tp', 0)}/{t5.get('fp', 0)}/{t5.get('fn', 0)}",
        ])
    tables["t5_paper"] = _md_table(
        ["Model", "T5", "95% CI", "F1", "FPR", "TP/FP/FN"], t5_paper)

    usage_paper = []
    for alias, e in rows:
        u = e.get("usage") or {}
        usage_paper.append([
            _label(e, alias), u.get("calls", 0), u.get("failures", 0),
            u.get("tokens_in", 0), u.get("tokens_out", 0),
            _f((u.get("latency_ms_mean") or 0) / 1000.0, 1),
            _f((u.get("latency_ms_p95") or 0) / 1000.0, 1),
            _f((u.get("latency_ms_max") or 0) / 1000.0, 1),
            json.dumps(u.get("finish_reasons") or {}, ensure_ascii=False),
        ])
    tables["usage_paper"] = _md_table(
        ["Model", "Calls", "Failures", "Tokens in", "Tokens out",
         "Mean latency (s)", "p95 upper bound (s)", "Max (s)", "Finish reasons"],
        usage_paper)

    task_usage_paper = []
    for alias, e in rows:
        tu = e.get("task_usage") or {}
        for task in ("T1", "T4", "T5", "T3", "T2"):
            u = tu.get(task)
            if not isinstance(u, dict) or not u:
                continue
            task_usage_paper.append([
                _label(e, alias), task, u.get("calls", 0), u.get("failures", 0),
                u.get("tokens_in", 0), u.get("tokens_out", 0),
                _f((u.get("latency_ms_mean") or 0) / 1000.0, 1),
                _f((u.get("latency_ms_max") or 0) / 1000.0, 1),
                json.dumps(u.get("finish_reasons") or {}, ensure_ascii=False),
            ])
    tables["task_usage_paper"] = _md_table(
        ["Model", "Task", "Calls", "Failures", "Tokens in", "Tokens out",
         "Mean latency (s)", "Max (s)", "Finish reasons"], task_usage_paper)

    return tables


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Collect RFB results into Markdown tables")
    ap.add_argument("runs", nargs="+", help="run dirs or results.json paths")
    ap.add_argument("--out", default="docs/paper/tables",
                    help="output directory for Markdown tables")
    ap.add_argument("--order", nargs="*", default=None,
                    help="model alias order")
    args = ap.parse_args(argv)
    results: Dict[str, dict] = {}
    for p in args.runs:
        doc = _load(p)
        for alias, e in (doc.get("results") or {}).items():
            results[alias] = e
    tables = build_tables(results, order=args.order)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in tables.items():
        (out / f"{name}.md").write_text(text, encoding="utf-8")
        print(f"[collect_results] wrote {out / (name + '.md')} ({len(text)} chars)")
    print("\n=== main table ===")
    print(tables["main"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
