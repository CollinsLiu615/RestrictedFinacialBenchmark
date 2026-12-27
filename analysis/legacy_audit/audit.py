#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent audit of the two legacy LLM-quant repos.

Repos audited (read-only):
  - drafts/llm-quant-trading      (v1, daily trader)
  - drafts/llm-quant-trading-v2   (v2, strategy coder)

Run from the repository root:
    python3 analysis/legacy_audit/audit.py
Optional:
    python3 analysis/legacy_audit/audit.py --skip-regimes   # skip 24 market generations (~16 s)
    python3 analysis/legacy_audit/audit.py --skip-sandbox
    python3 analysis/legacy_audit/audit.py --out some/path.json

The script is deterministic: no timestamps, sorted keys, fixed seeds.  It only
reads the two legacy repos (never writes inside them); the sandbox reproduction
writes exclusively inside a `tempfile.TemporaryDirectory()`.

Dependencies: Python 3 standard library + numpy only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

# Never leave __pycache__ inside the read-only legacy repos when importing their modules.
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
V1 = ROOT / "drafts" / "llm-quant-trading"
V2 = ROOT / "drafts" / "llm-quant-trading-v2"
DEFAULT_OUT = ROOT / "results" / "legacy_audit" / "audit.json"
CLAIMS_FILE = ROOT / "analysis" / "legacy_audit" / "claims.json"
REPLAY_FILE = ROOT / "results" / "legacy_audit" / "replay.json"
TIMEOUT_PROBE_FILE = ROOT / "results" / "legacy_audit" / "timeout_probe.json"

# Order used in the v2 report / final scores (12 run + 1 archived failure).
MODEL_ORDER = [
    "Qwen3.8-27B",
    "DeepSeek-V4-Flash-0731",
    "glm-5.3-flashx",
    "Xing4.0-29B-A4B",
    "TeleChat3-438B-A24B",
    "GLM-4-9B",
    "DeepSeek-R1-8B",
    "deepseek-v4.1-flash",
    "deepseek-v4-pro",
    "claude-opus-5",
    "grok-4.7",
    "gpt-5.6-sol",
    "seed-2.1-turbo",
]

# v2 composite weights, read from scripts/final_score.py (contest_config.METRIC_WEIGHTS).
SCORE_WEIGHTS = {"avg_return": 50, "sharpe": 20, "max_drawdown": 15, "turnover": 10, "variance": 5}

# Two-sided 95% t critical value for df=1 (n=2).  Hard-coded because scipy is not allowed.
T_CRIT_95_DF1 = 12.706


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def r6(x):
    if x is None:
        return None
    return round(float(x), 6)


def file_hash(path: Path, n: int = 12) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:n]


def rank_desc(values: dict) -> dict:
    """1-based ranking, highest value first; ties broken by insertion order."""
    order = sorted(values, key=lambda k: (-values[k], list(values).index(k)))
    return {k: i + 1 for i, k in enumerate(order)}


def rank_norm_linear(values):
    """Reproduce scripts/final_score.py::rank_norm (1.0 best, 0.0 worst)."""
    n = len(values)
    if n <= 1:
        return [1.0] * n
    order = sorted(range(n), key=lambda i: values[i], reverse=True)
    out = [0.0] * n
    for pos, idx in enumerate(order):
        out[idx] = (n - 1 - pos) / (n - 1)
    return out


def spearman(a: dict, b: dict) -> float:
    """Spearman rank correlation (Pearson on ranks), no scipy."""
    keys = list(a)
    ra = {k: i for i, k in enumerate(sorted(keys, key=lambda k: a[k]))}
    rb = {k: i for i, k in enumerate(sorted(keys, key=lambda k: b[k]))}
    xs = np.array([ra[k] for k in keys], dtype=float)
    ys = np.array([rb[k] for k in keys], dtype=float)
    if xs.std() == 0 or ys.std() == 0:
        return float("nan")
    return float(np.corrcoef(xs, ys)[0, 1])


def resolve_key(root: dict, dotted: str):
    cur = root
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return False
        cur = cur[part]
    return True


# ===========================================================================
# v2 — per-model, per-round TEST returns and best-round selection
# ===========================================================================
def build_v2_rounds():
    ms = load_json(V2 / "data" / "contest_results" / "multi_round_summary.json")
    fs = load_json(V2 / "data" / "contest_results" / "final_summary.json")
    archive_dir = V2 / "archive" / "GLM-4-9B-全失败"

    per_round = {}
    for model in MODEL_ORDER:
        rec = {}
        for rnd in range(1, 5):
            # --- locate strategy code / training result (active dir or archive) ---
            active_code = V2 / "data" / "strategies" / model / f"round{rnd}.py"
            arch_code = archive_dir / "strategies" / f"round{rnd}.py"
            active_res = V2 / "data" / "contest_results" / model / f"round{rnd}.json"
            arch_res = archive_dir / "results" / f"round{rnd}.json"
            code_path = active_code if active_code.exists() else (arch_code if arch_code.exists() else None)
            res_path = active_res if active_res.exists() else (arch_res if arch_res.exists() else None)

            # --- test average: where does it come from? ---
            avg = None
            source = None
            if model == "grok-4.7":
                # grok is absent from multi_round_summary.json; final_summary.py hardcodes
                # GROK_EXTRA = {"round1": -0.2573, "round2": -0.1514} (scripts/final_summary.py:17)
                val = fs.get("grok-4.7", {}).get("rounds", {}).get(str(rnd))
                if val is not None:
                    avg, source = float(val), "final_summary.json (hardcoded GROK_EXTRA)"
            elif model == "GLM-4-9B":
                # archived; multi_round_summary still contains 0.0 for all four rounds
                val = ms.get(model, {}).get(f"round{rnd}", {}).get("avg")
                if val is not None:
                    avg, source = float(val), "multi_round_summary.json (from archived artifacts)"
            else:
                val = ms.get(model, {}).get(f"round{rnd}", {}).get("avg")
                if val is not None:
                    avg, source = float(val), "multi_round_summary.json"

            # --- training evidence for interpreting 0.0 ---
            n_train = n_err = n_tr = None
            train_avg = None
            first_err = ""
            if res_path is not None:
                d = load_json(res_path)
                tm = d.get("train_metrics", [])
                n_train = len(tm)
                n_err = int(sum(x.get("n_errors", 0) for x in tm))
                n_tr = int(sum(x.get("n_trades", 0) for x in tm))
                train_avg = float(np.mean([x.get("total_return", 0.0) for x in tm])) if tm else None
                for x in tm:
                    if x.get("last_error"):
                        first_err = str(x["last_error"])[:160]
                        break

            # --- code identity vs earlier rounds (detect copied/retried rounds) ---
            identical_to = None
            h = None
            if code_path is not None:
                h = file_hash(code_path)
                for prev in range(1, rnd):
                    p = V2 / "data" / "strategies" / model / f"round{prev}.py"
                    if not p.exists():
                        p = archive_dir / "strategies" / f"round{prev}.py"
                    if p.exists() and file_hash(p) == h:
                        identical_to = prev
                        break

            # --- classify the cell ---
            if avg is None:
                kind = "not_evaluated"
            elif abs(avg) <= 1e-12:
                if n_err is not None and n_err > 0:
                    kind = "runtime_error"
                elif n_tr == 0:
                    kind = "empty_cash"
                else:
                    kind = "zero_return"  # would be a genuine 0%; none observed
            elif identical_to is not None:
                kind = "copied_previous"
            else:
                kind = "valid"

            numeric_nonzero = avg is not None and abs(avg) > 1e-4
            rec[str(rnd)] = {
                "avg": avg,
                "source": source,
                "kind": kind,
                "numeric_nonzero": bool(numeric_nonzero),
                "independent": bool(kind == "valid"),
                "test_evaluated": avg is not None,
                "code_path": str(code_path.relative_to(V2)) if code_path else None,
                "code_sha256_12": h,
                "code_identical_to_round": identical_to,
                "train_result_path": str(res_path.relative_to(V2)) if res_path else None,
                "train_avg_return": r6(train_avg),
                "train_n_errors_total": n_err,
                "train_n_trades_total": n_tr,
                "first_last_error": first_err,
            }
        per_round[model] = rec

    # --- selection rule: max over non-zero test averages (final_summary.py:52-67) ---
    selection = {}
    for model in MODEL_ORDER:
        rec = per_round[model]
        cand = {int(r): rec[r]["avg"] for r in rec if rec[r]["numeric_nonzero"]}
        best = max(cand, key=lambda r: (cand[r], -r)) if cand else None
        last = max(cand) if cand else None
        best_avg = cand[best] if best is not None else None
        last_avg = cand[last] if last is not None else None
        fs_entry = fs.get(model)
        fs_best = fs_entry.get("best_round") if fs_entry else None
        fs_best_avg = fs_entry.get("rounds", {}).get(str(fs_best)) if (fs_entry and fs_best) else None
        fs_rerun_avg = fs_entry.get("avg_return") if fs_entry else None
        selection[model] = {
            "status": fs_entry.get("status") if fs_entry else "all_failed",
            "n_valid_rounds": len(cand),
            "best_round_by_rule": best,
            "best_avg_by_rule": r6(best_avg),
            "last_valid_round": last,
            "last_valid_avg": r6(last_avg),
            "optimism": r6(best_avg - last_avg) if (best_avg is not None and last_avg is not None) else None,
            "optimism_pp": round((best_avg - last_avg) * 100, 4) if (best_avg is not None and last_avg is not None) else None,
            "final_summary_best_round": fs_best,
            "best_round_matches_final_summary": (best == fs_best),
            "final_summary_selection_value": r6(fs_best_avg),
            "final_summary_avg_return_rerun": r6(fs_rerun_avg),
            "selection_value_minus_rerun": r6(fs_best_avg - fs_rerun_avg) if (fs_best_avg is not None and fs_rerun_avg is not None) else None,
            "r4_status": rec["4"]["kind"],
            "r4_avg": r6(rec["4"]["avg"]),
            "r4_independent_valid": bool(rec["4"]["kind"] == "valid"),
            "r4_numeric_nonzero": bool(rec["4"]["numeric_nonzero"]),
        }

    # --- summaries ---
    r4_breakdown = {}
    for m in MODEL_ORDER:
        k = selection[m]["r4_status"]
        r4_breakdown.setdefault(k, []).append(m)
    valid_r4 = [m for m in MODEL_ORDER if selection[m]["r4_independent_valid"]]
    # R4-vs-R3 comparison only where both rounds are genuine independent valid rounds
    r4_vs_r3 = {}
    for m in MODEL_ORDER:
        r3 = per_round[m]["3"]["avg"]
        r4 = per_round[m]["4"]["avg"]
        if (per_round[m]["3"]["kind"] == "valid" and per_round[m]["4"]["kind"] == "valid"):
            r4_vs_r3[m] = {
                "r3": r6(r3), "r4": r6(r4), "r4_minus_r3": r6(r4 - r3),
                "r4_minus_r3_pp": round((r4 - r3) * 100, 4),
                "worse": bool(r4 < r3),
            }
    worse = [m for m, v in r4_vs_r3.items() if v["worse"]]
    better = [m for m, v in r4_vs_r3.items() if not v["worse"]]

    stable = [m for m in MODEL_ORDER if selection[m]["status"] == "stable"]
    pos_opt = {m: selection[m]["optimism"] for m in stable
               if selection[m]["optimism"] is not None and selection[m]["optimism"] > 0}
    mean_opt = float(np.mean([selection[m]["optimism"] for m in stable
                              if selection[m]["optimism"] is not None]))
    max_model = max(stable, key=lambda m: selection[m]["optimism"] or float("-inf"))

    # zero-cell interpretation summary
    zero_cells = []
    for m in MODEL_ORDER:
        for r in range(1, 5):
            cell = per_round[m][str(r)]
            if cell["kind"] in ("runtime_error", "empty_cash", "zero_return"):
                zero_cells.append({
                    "model": m, "round": r, "kind": cell["kind"],
                    "avg": cell["avg"],
                    "train_n_errors_total": cell["train_n_errors_total"],
                    "train_n_trades_total": cell["train_n_trades_total"],
                    "first_last_error": cell["first_last_error"],
                })

    return {
        "source_files": [
            "drafts/llm-quant-trading-v2/data/contest_results/multi_round_summary.json",
            "drafts/llm-quant-trading-v2/data/contest_results/final_summary.json",
            "drafts/llm-quant-trading-v2/data/strategies/<model>/round{1-4}.py",
            "drafts/llm-quant-trading-v2/archive/GLM-4-9B-全失败/{strategies,results}/*",
            "drafts/llm-quant-trading-v2/scripts/multi_round_test.py:18-58 (computes test averages per round)",
            "drafts/llm-quant-trading-v2/scripts/final_summary.py:17-37,52-67 (hardcodes + best-round selection)",
        ],
        "return_units": "fractions (multiply by 100 for %)",
        "per_round": per_round,
        "selection": selection,
        "summary": {
            "n_models": len(MODEL_ORDER),
            "n_models_with_any_valid_round": sum(1 for m in MODEL_ORDER if selection[m]["n_valid_rounds"] > 0),
            "n_stable": len(stable),
            "n_unstable": sum(1 for m in MODEL_ORDER if selection[m]["status"] == "unstable"),
            "n_all_failed": sum(1 for m in MODEL_ORDER if selection[m]["status"] == "all_failed"),
            "r4_breakdown": {k: {"count": len(v), "models": v} for k, v in sorted(r4_breakdown.items())},
            "n_fresh_valid_r4": len(valid_r4),
            "fresh_valid_r4_models": valid_r4,
            "r4_vs_r3": r4_vs_r3,
            "r4_worse_than_r3_models": worse,
            "r4_better_or_equal_than_r3_models": better,
            "n_worse_of_models_with_valid_r3_and_r4": f"{len(worse)}/{len(r4_vs_r3)}",
            "code_copies": {
                m: [{"round": r, "identical_to_round": per_round[m][str(r)]["code_identical_to_round"]}
                    for r in range(1, 5)
                    if per_round[m][str(r)]["code_identical_to_round"] is not None]
                for m in MODEL_ORDER
                if any(per_round[m][str(r)]["code_identical_to_round"] is not None for r in range(1, 5))
            },
            "not_evaluated_models": {
                m: [r for r in range(1, 5) if per_round[m][str(r)]["kind"] == "not_evaluated"]
                for m in MODEL_ORDER
                if any(per_round[m][str(r)]["kind"] == "not_evaluated" for r in range(1, 5))
            },
            "best_round_counts": {
                str(r): sorted([m for m in MODEL_ORDER if selection[m]["best_round_by_rule"] == r])
                for r in (1, 2, 3, 4)
            },
            "optimism": {
                "definition": "best valid test avg (as used for selection) minus last valid test avg",
                "models_with_positive_optimism": pos_opt,
                "sum_pp_over_11_stable": round(sum(pos_opt.values()) * 100, 4),
                "mean_pp_over_11_stable": round(mean_opt * 100, 4),
                "max_pp": {"model": max_model, "value_pp": round(selection[max_model]["optimism"] * 100, 4)},
                "relative_loss_reduction": {
                    m: round(selection[m]["optimism"] / abs(selection[m]["last_valid_avg"]) * 100, 1)
                    for m in pos_opt
                },
            },
            "zero_cells": {
                "count": len(zero_cells),
                "kinds": {k: sorted([f"{z['model']}:R{z['round']}" for z in zero_cells if z["kind"] == k])
                          for k in sorted({z["kind"] for z in zero_cells})},
                "none_is_a_genuine_0pct_return": all(z["kind"] != "zero_return" for z in zero_cells),
                "cells": zero_cells,
            },
            "valid_rounds_note": (
                "34 fresh valid + 2 copied (gpt R3/R4 = R2) + 2 not evaluated (grok R3/R4, "
                "code copied from R2) + 14 zero cells (10 runtime errors, 4 intentional empty) = 52 cells. "
                "GLM-4-9B is archived but its 4 rounds are runtime errors, not missing code."
            ),
        },
    }


# ===========================================================================
# v2 — rank analysis (best-round vs pre-registered last-valid rule)
# ===========================================================================
def build_v2_rank_analysis(rounds_blob, composite_blob):
    sel = rounds_blob["selection"]
    fs = load_json(V2 / "data" / "contest_results" / "final_summary.json")
    stable = [m for m in MODEL_ORDER if sel[m]["status"] == "stable"]

    best_ret = {m: fs[m]["avg_return"] for m in stable}
    last_ret = {m: sel[m]["last_valid_avg"] for m in stable}
    best_rank = rank_desc(best_ret)
    last_rank = rank_desc(last_ret)

    best_comp = {m: composite_blob["published"][m]["score"] for m in stable}
    last_comp = composite_blob["last_valid_counterfactual"]["scores"]
    best_comp_rank = rank_desc(best_comp)
    last_comp_rank = rank_desc(last_comp)

    r4_fresh = [m for m in stable if sel[m]["r4_independent_valid"]]
    r4_fresh_rank = rank_desc({m: sel[m]["r4_avg"] for m in r4_fresh})
    r4_fresh_sorted = [{"model": m, "r4_avg": sel[m]["r4_avg"], "rank": i + 1}
                       for i, m in enumerate(sorted(r4_fresh, key=lambda m: -sel[m]["r4_avg"]))]
    r4_copy = sorted([m for m in stable if sel[m]["r4_status"] == "copied_previous"])

    zero_r4 = sorted([m for m in MODEL_ORDER if sel[m]["r4_status"] in ("empty_cash", "runtime_error")
                      and sel[m]["r4_avg"] is not None and abs(sel[m]["r4_avg"]) <= 1e-12])
    # If 0.0 were a real 0% return, these would top the R4 return table.
    r4_nonnegative = sorted([m for m in MODEL_ORDER
                             if sel[m]["r4_avg"] is not None and sel[m]["r4_avg"] >= -1e-12])

    return {
        "stable_models": stable,
        "best_round_return_ranking": sorted(
            [{"model": m, "rank": best_rank[m], "avg_return": r6(best_ret[m]), "avg_return_pct": round(best_ret[m] * 100, 4)}
             for m in stable], key=lambda x: x["rank"]),
        "last_valid_return_ranking": sorted(
            [{"model": m, "rank": last_rank[m], "avg_return": r6(last_ret[m]), "avg_return_pct": round(last_ret[m] * 100, 4)}
             for m in stable], key=lambda x: x["rank"]),
        "return_rank_changes": {
            "n": sum(1 for m in stable if best_rank[m] != last_rank[m]),
            "changes": {m: {"best_round_rule": best_rank[m], "last_valid_rule": last_rank[m]}
                        for m in stable if best_rank[m] != last_rank[m]},
            "winners": {"best_round_rule": min(stable, key=lambda m: best_rank[m]),
                        "last_valid_rule": min(stable, key=lambda m: last_rank[m])},
        },
        "composite_rank_changes": {
            "n": sum(1 for m in stable if best_comp_rank[m] != last_comp_rank[m]),
            "changes": {m: {"best_round_rule": best_comp_rank[m], "last_valid_rule": last_comp_rank[m]}
                        for m in stable if best_comp_rank[m] != last_comp_rank[m]},
            "winners": {"best_round_rule": min(stable, key=lambda m: best_comp_rank[m]),
                        "last_valid_rule": min(stable, key=lambda m: last_comp_rank[m])},
        },
        "fresh_valid_r4_ranking": {"models": r4_fresh_sorted, "n": len(r4_fresh),
                                   "copied_r4_models": r4_copy},
        "r4_zero_models": zero_r4,
        "r4_nonnegative_if_zero_were_real": r4_nonnegative,
        "zero_as_zero_counterexample": (
            "If 0.0 in R4 were a genuine 0% return, models with R4=0.0 would rank above every "
            "model with a valid negative R4 return; the R4 leaderboard would be led by empty/error "
            "runs. The source data shows n_trades=0 and/or n_errors>0 for every 0.0 cell, so 0.0 "
            "cannot be treated as a 0% return."
        ),
    }


# ===========================================================================
# v2 — composite score: reproducibility, rank dependence, sensitivity
# ===========================================================================
def _composite(models, metrics, weights=SCORE_WEIGHTS):
    ret = rank_norm_linear([metrics[m]["avg_return"] for m in models])
    shp = rank_norm_linear([metrics[m]["sharpe"] for m in models])
    dd = rank_norm_linear([metrics[m]["max_drawdown"] for m in models])
    to = rank_norm_linear([-metrics[m]["turnover"] for m in models])
    var = rank_norm_linear([-metrics[m]["variance"] for m in models])
    out = {}
    for i, m in enumerate(models):
        out[m] = (weights["avg_return"] * ret[i] + weights["sharpe"] * shp[i]
                  + weights["max_drawdown"] * dd[i] + weights["turnover"] * to[i]
                  + weights["variance"] * var[i])
    return out


def _test_json_metrics(model):
    """Recompute the five final summary metrics from test.json (the R4 artifact)."""
    t = load_json(V2 / "data" / "contest_results" / model / "test.json")
    ms = t["test_metrics"]
    rets = [x["total_return"] for x in ms]
    return {
        "avg_return": float(np.mean(rets)),
        "sharpe": float(np.mean([x["sharpe"] for x in ms])),
        "max_drawdown": float(np.min([x["max_drawdown"] for x in ms])),
        "turnover": float(np.mean([x["turnover"] for x in ms])),
        "variance": float(np.var(rets)),
        "n_seeds": len(ms),
    }


def build_v2_composite(rounds_blob):
    fs = load_json(V2 / "data" / "contest_results" / "final_summary.json")
    published_rows = load_json(V2 / "data" / "contest_results" / "final_scores.json")
    published = {r["model"]: r for r in published_rows}
    stable = [m for m in MODEL_ORDER if fs.get(m, {}).get("status") == "stable"]
    metrics = {m: {k: fs[m][k] for k in ("avg_return", "sharpe", "max_drawdown", "turnover", "variance")}
               for m in stable}

    score_recomp = _composite(stable, metrics)
    max_pub_diff = max(abs(score_recomp[m] - published[m]["score"]) for m in stable)
    max_rank_component_diff = 0.0
    for m in stable:
        for key, field in (("avg_return", "rank_ret"), ("sharpe", "rank_sharpe"),
                           ("max_drawdown", "rank_dd"), ("turnover", "rank_to"),
                           ("variance", "rank_var")):
            max_rank_component_diff = max(max_rank_component_diff, abs(
                round(published[m][field] - _rank_component(stable, metrics, key, m), 12)))

    # ---- leave-one-out (n: 11 -> 10) ----
    loo = {}
    all_abs_deltas = []
    for drop in stable:
        keep = [m for m in stable if m != drop]
        sc = _composite(keep, metrics)
        deltas = {m: sc[m] - score_recomp[m] for m in keep}
        rk_drop = rank_desc(sc)
        rk_base = rank_desc(score_recomp)
        all_abs_deltas.extend(abs(v) for v in deltas.values())
        loo[drop] = {
            "max_abs_score_delta": round(max(abs(v) for v in deltas.values()), 4),
            "mean_abs_score_delta": round(float(np.mean([abs(v) for v in deltas.values()])), 4),
            "min_score_delta": round(min(deltas.values()), 4),
            "max_score_delta": round(max(deltas.values()), 4),
            "n_rank_changes": sum(1 for m in keep if rk_drop[m] != rk_base[m]),
            "rank_changes": {m: {"before": rk_base[m], "after": rk_drop[m]}
                             for m in keep if rk_drop[m] != rk_base[m]},
            "score_range": [round(min(sc.values()), 2), round(max(sc.values()), 2)],
        }

    # ---- add a synthetic model that is worst on every metric, or best on every metric ----
    synthetic = {
        "worst": {"avg_return": -1.0, "sharpe": -10.0, "max_drawdown": -0.99,
                  "turnover": 1e12, "variance": 1.0},
        "best": {"avg_return": 0.5, "sharpe": 5.0, "max_drawdown": -0.005,
                 "turnover": 1.0, "variance": 0.0001},
    }
    add_synth = {}
    for label, extra in synthetic.items():
        mm = dict(metrics)
        mm["__synthetic__"] = extra
        ms = stable + ["__synthetic__"]
        sc = _composite(ms, mm)
        deltas = {m: sc[m] - score_recomp[m] for m in stable}
        add_synth[label] = {
            "score_deltas": {m: round(v, 4) for m, v in deltas.items()},
            "min_delta": round(min(deltas.values()), 4),
            "max_delta": round(max(deltas.values()), 4),
            "mean_delta": round(float(np.mean(list(deltas.values()))), 4),
            "top3_after": sorted(ms, key=lambda m: -sc[m])[:3],
            "scores_after": {m: round(sc[m], 2) for m in stable},
        }

    # ---- raw-metric comparison ----
    raw_ret_rank = rank_desc({m: metrics[m]["avg_return"] for m in stable})
    raw_shp_rank = rank_desc({m: metrics[m]["sharpe"] for m in stable})
    comp_rank = rank_desc(score_recomp)
    raw_rows = []
    for m in stable:
        raw_rows.append({
            "model": m,
            "avg_return_pct": round(metrics[m]["avg_return"] * 100, 4),
            "sharpe": round(metrics[m]["sharpe"], 4),
            "max_drawdown_pct": round(metrics[m]["max_drawdown"] * 100, 3),
            "turnover": round(metrics[m]["turnover"], 1),
            "variance": round(metrics[m]["variance"], 6),
            "rank_return": raw_ret_rank[m],
            "rank_sharpe": raw_shp_rank[m],
            "rank_composite": comp_rank[m],
            "rank_gap_return_vs_composite": comp_rank[m] - raw_ret_rank[m],
            "cross_group_range_pp": round((max(fs[m]["group_avgs"]) - min(fs[m]["group_avgs"])) * 100, 3),
            "cross_group_range_rank": None,
            "score": round(score_recomp[m], 2),
        })
    gr = {m: max(fs[m]["group_avgs"]) - min(fs[m]["group_avgs"]) for m in stable}
    gr_rank = rank_desc({m: -gr[m] for m in stable})  # smaller range = better rank
    for row in raw_rows:
        row["cross_group_range_rank"] = gr_rank[row["model"]]

    # ---- pre-registered counterfactual: last valid round for every stable model ----
    last_metrics = {}
    last_sources = {}
    for m in stable:
        sel = rounds_blob["selection"][m]
        last_round = sel["last_valid_round"]
        last_avg = sel["last_valid_avg"]
        # Prefer test.json when it corresponds to the last valid round (R4 artifact).
        tpath = V2 / "data" / "contest_results" / m / "test.json"
        used_test = False
        if tpath.exists():
            t = load_json(tpath)
            if t.get("avg_return") is not None and abs(t["avg_return"] - last_avg) <= 1e-3:
                tv = _test_json_metrics(m)
                if abs(tv["avg_return"] - last_avg) <= 1e-5:
                    last_metrics[m] = {k: tv[k] for k in ("avg_return", "sharpe", "max_drawdown", "turnover", "variance")}
                    last_sources[m] = "test.json (R4 artifact)"
                    used_test = True
        if not used_test:
            mm = dict(metrics[m])
            mm["avg_return"] = last_avg
            if last_round != sel["best_round_by_rule"]:
                # Other four metrics are not stored for this round; borrow from best round and flag.
                last_sources[m] = (f"partial: return from multi_round_summary R{last_round}; "
                                   f"sharpe/dd/turnover/variance borrowed from best R{sel['best_round_by_rule']} "
                                   f"(R{last_round} full metrics not stored)")
            else:
                last_sources[m] = f"final_summary.json (best round = last valid round R{last_round})"
            last_metrics[m] = mm

    score_last = _composite(stable, last_metrics)
    last_deltas = {m: score_last[m] - score_recomp[m] for m in stable}
    last_rank = rank_desc(score_last)

    return {
        "formula": "sum(weight_i * rank_norm(metric_i)) among participating models; rank_norm = (n-1-pos)/(n-1)",
        "weights": SCORE_WEIGHTS,
        "n": len(stable),
        "published": published,
        "published_order": [r["model"] for r in published_rows],
        "recomputed": {m: round(score_recomp[m], 4) for m in stable},
        "max_abs_diff_published_vs_recomputed": round(max_pub_diff, 12),
        "max_abs_diff_rank_components": round(max_rank_component_diff, 12),
        "scores_are_pool_relative": (
            "Each metric is mapped to its rank inside the current 11-model pool; a model's score "
            "has no meaning outside that pool. Adding/removing a model re-ranks everyone."
        ),
        "leave_one_out": {
            "n_scenarios": len(loo),
            "mean_abs_score_delta_cell": round(float(np.mean(all_abs_deltas)), 4),
            "max_abs_score_delta_cell": round(float(np.max(all_abs_deltas)), 4),
            "by_dropped_model": loo,
        },
        "add_synthetic_model": add_synth,
        "raw_vs_composite": {
            "rows": raw_rows,
            "spearman_composite_vs_return": round(spearman(
                {m: score_recomp[m] for m in stable},
                {m: metrics[m]["avg_return"] for m in stable}), 4),
            "spearman_composite_vs_sharpe": round(spearman(
                {m: score_recomp[m] for m in stable},
                {m: metrics[m]["sharpe"] for m in stable}), 4),
            "top1_by_return": min(stable, key=lambda m: raw_ret_rank[m]),
            "top1_by_composite": min(stable, key=lambda m: comp_rank[m]),
            "n_rank_changes_return_vs_composite": sum(1 for m in stable if raw_ret_rank[m] != comp_rank[m]),
            "rank_changes_return_vs_composite": {
                m: {"return_rank": raw_ret_rank[m], "composite_rank": comp_rank[m]}
                for m in stable if raw_ret_rank[m] != comp_rank[m]},
            "score_gap_top1_top2": round(
                max(score_recomp.values()) - sorted(score_recomp.values(), reverse=True)[1], 2),
        },
        "last_valid_counterfactual": {
            "rule": "each model scored on its last non-zero test round (pre-registered; no test-set selection)",
            "scores": {m: round(score_last[m], 4) for m in stable},
            "score_deltas_vs_published": {m: round(last_deltas[m], 4) for m in stable},
            "max_abs_delta": round(max(abs(v) for v in last_deltas.values()), 4),
            "mean_abs_delta": round(float(np.mean([abs(v) for v in last_deltas.values()])), 4),
            "rank_changes": {m: {"best_round_rule": comp_rank[m], "last_valid_rule": last_rank[m]}
                             for m in stable if comp_rank[m] != last_rank[m]},
            "metrics_source": last_sources,
            "caveat": ("Two models (Qwen, seed) change round; their R4 full metrics come from test.json "
                       "(the R4 artifact). TeleChat changes round R1->R2 but R2 full metrics are not "
                       "stored; its non-return metrics are borrowed from R1 (return diff 0.006pp). "
                       "Grok/gpt last valid round is R2 (R3/R4 are copies / not evaluated)."),
        },
    }


def _rank_component(stable, metrics, key, model):
    vals = [metrics[m][key] for m in stable]
    if key == "turnover":
        vals = [-v for v in vals]
    elif key == "variance":
        vals = [-v for v in vals]
    rn = rank_norm_linear(vals)
    return rn[stable.index(model)]


# ===========================================================================
# v2 — test seeds and regime coverage
# ===========================================================================
def build_v2_regime():
    seeds_doc = load_json(V2 / "data" / "contest_seeds.json")
    train = [int(s) for s in seeds_doc["train_seeds"]]
    groups = [[int(s) for s in g] for g in seeds_doc["test_seed_groups"]]
    test = [s for g in groups for s in g]
    disjoint = len(set(train) & set(test)) == 0 and len(set(test)) == len(test)

    # Import the legacy simulator read-only.  `src` is prepended only after the
    # audit's own stdlib imports are complete.
    sys.path.insert(0, str(V2 / "src"))
    from stock_sim_v4 import MarketConfig, MarketSimulator  # noqa: E402

    def stats_for(seed):
        mkt = MarketSimulator(MarketConfig(n_stocks=5300, n_days=252, seed=seed)).generate()
        r = mkt.prices[-1] / mkt.prices[0] - 1.0
        return {
            "median_stock_return": r6(np.median(r)),
            "equal_weight_return": r6(np.mean(r)),
            "negative_stock_fraction": r6((r < 0).mean()),
            "p10_stock_return": r6(np.percentile(r, 10)),
            "p90_stock_return": r6(np.percentile(r, 90)),
        }

    train_stats = {str(s): stats_for(s) for s in train}
    test_stats = {str(s): stats_for(s) for s in test}

    def summarize(stats):
        meds = [v["median_stock_return"] for v in stats.values()]
        ews = [v["equal_weight_return"] for v in stats.values()]
        return {
            "n_seeds": len(stats),
            "n_negative_median": sum(1 for x in meds if x < 0),
            "n_positive_median": sum(1 for x in meds if x > 0),
            "n_positive_equal_weight": sum(1 for x in ews if x > 0),
            "median_of_seed_medians": r6(np.median(meds)),
            "mean_of_seed_equal_weight": r6(np.mean(ews)),
            "min_median": r6(min(meds)),
            "max_median": r6(max(meds)),
            "all_bear": bool(all(x < 0 for x in meds)),
            "positive_median_seeds": sorted([int(k) for k, v in stats.items()
                                             if v["median_stock_return"] > 0]),
        }

    test_summary = summarize(test_stats)
    train_summary = summarize(train_stats)

    # group-level market picture (groups are fixed in contest_seeds.json)
    group_summary = []
    for i, g in enumerate(groups, 1):
        meds = [test_stats[str(s)]["median_stock_return"] for s in g]
        group_summary.append({
            "group": i, "seeds": g,
            "median_of_seed_medians": r6(np.median(meds)),
            "n_negative_median": sum(1 for x in meds if x < 0),
            "n_positive_median": sum(1 for x in meds if x > 0),
        })

    # model returns on each test seed, using the committed R4 test.json artifacts
    fs = load_json(V2 / "data" / "contest_results" / "final_summary.json")
    stable = [m for m in MODEL_ORDER if fs.get(m, {}).get("status") == "stable"]
    by_seed = {s: [] for s in test}
    for m in stable:
        t = load_json(V2 / "data" / "contest_results" / m / "test.json")
        for x in t["test_metrics"]:
            by_seed[int(x["seed"])].append(float(x["total_return"]))
    model_by_seed = {
        str(s): {
            "mean_model_return": r6(np.mean(by_seed[s])),
            "n_positive_models": sum(1 for x in by_seed[s] if x > 0),
            "n_models": len(by_seed[s]),
        } for s in test
    }
    positive_seeds_model_perf = {
        str(s): model_by_seed[str(s)] for s in test if test_stats[str(s)]["median_stock_return"] > 0
    }

    # documented appendix seeds vs actual contest_seeds.json
    doc_text = (V2 / "docs" / "第二阶段评测报告.md").read_text(encoding="utf-8")
    doc_groups = []
    for match in re.finditer(r"\*\*测试组\s*\d\*\*：([0-9, ]+)", doc_text):
        doc_groups.append([int(x.strip()) for x in match.group(1).split(",") if x.strip()])
    doc_test = [s for g in doc_groups for s in g]
    doc_train_match = re.search(r"\*\*训练（6 个）\*\*：([0-9, ]+)", doc_text)
    doc_train = [int(x.strip()) for x in doc_train_match.group(1).split(",")] if doc_train_match else []

    return {
        "source_files": [
            "drafts/llm-quant-trading-v2/data/contest_seeds.json",
            "drafts/llm-quant-trading-v2/scripts/pick_seeds_balanced.py:40-100",
            "drafts/llm-quant-trading-v2/docs/第二阶段评测报告.md:331-332,379-387",
            "drafts/llm-quant-trading-v2/src/stock_sim_v4.py (MarketSimulator; current code)",
            "drafts/llm-quant-trading-v2/data/news_library.json",
        ],
        "method": ("Generated each of the 24 seeds with MarketSimulator(n_stocks=5300, n_days=252, seed=s) "
                   "using the current repo code and news library; regime is proxied by the cross-sectional "
                   "median stock total return (prices[-1]/prices[0]-1), not a latent regime label."),
        "seed_sets": {
            "train": train, "test_groups": groups, "test": test,
            "n_train": len(train), "n_test": len(test), "disjoint": disjoint,
            "contest_seeds_note": seeds_doc.get("note"),
        },
        "per_seed": {"train": train_stats, "test": test_stats},
        "summary": {"train": train_summary, "test": test_summary, "groups": group_summary},
        "model_returns_by_test_seed": model_by_seed,
        "model_performance_on_positive_market_seeds": positive_seeds_model_perf,
        "documented_appendix": {
            "doc_test_seed_groups": doc_groups,
            "doc_test_seeds": doc_test,
            "doc_train_seeds": doc_train,
            "doc_test_matches_contest_seeds": sorted(doc_test) == sorted(test),
            "doc_test_overlap_with_actual": len(set(doc_test) & set(test)),
            "doc_train_matches": sorted(doc_train) == sorted(train),
        },
        "conclusion": {
            "test_is_all_bear": test_summary["all_bear"],
            "test_median_of_seed_medians_pct": round(test_summary["median_of_seed_medians"] * 100, 2),
            "n_positive_median_test_seeds": test_summary["n_positive_median"],
            "dedicated_bull_control": False,
            "note": ("Report claim 'test set is bear, median -15%' is supported in aggregate "
                     "(-15.44%).  But the test set is NOT all-bear: 4/18 seeds have positive market "
                     "median (327, 621, 268, 1091), and 2 more are near-flat; there is no separate "
                     "bull-market control or regime-stratified reporting.  On 3 of the 4 positive "
                     "seeds the average stable model still loses money; only seed 268 is positive."),
        },
    }


# ===========================================================================
# v2 — sandbox bypass reproduction
# ===========================================================================
def build_v2_sandbox():
    sys.path.insert(0, str(V2 / "src"))
    try:
        from code_agent import check_code_safety, CodeAgent, SecurityError  # noqa: E402
    except Exception as exc:  # pragma: no cover - environment dependent
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}

    results = {}
    with tempfile.TemporaryDirectory(prefix="rfb_audit_sandbox_") as tmp:
        tmp = Path(tmp)
        secret = tmp / "secret.txt"
        out_npy = tmp / "written.npy"
        out_txt = tmp / "written.txt"
        np.savetxt(secret, np.array([0.10, 0.20, 0.30]))

        cases = {}
        cases["read_np_loadtxt"] = {
            "desc": "read an arbitrary local file via np.loadtxt",
            "code": f'''import numpy as np
def strategy(prices, news, position, cash):
    x = np.loadtxt("{secret}")
    return x
''',
            "evidence": "returned weights equal the file contents [0.10, 0.20, 0.30]",
        }
        cases["write_np_save"] = {
            "desc": "write an arbitrary .npy file via np.save",
            "code": f'''import numpy as np
def strategy(prices, news, position, cash):
    np.save("{out_npy}", np.array([1.0, 2.0, 3.0]))
    return np.zeros(prices.shape[1])
''',
            "evidence": "written.npy exists and np.load round-trips [1.0, 2.0, 3.0]",
        }
        cases["write_from_import_np_savetxt"] = {
            "desc": "bypass via `from numpy import savetxt` and write a text file",
            "code": f'''import numpy as np
from numpy import savetxt, array
def strategy(prices, news, position, cash):
    savetxt("{out_txt}", array([7.0, 8.0]))
    return np.zeros(prices.shape[1])
''',
            "evidence": "written.txt exists with 2 rows",
        }
        cases["read_np_load"] = {
            "desc": "read an arbitrary .npy file via np.load",
            "code": f'''import numpy as np
def strategy(prices, news, position, cash):
    x = np.load("{out_npy}")
    return x[:3] if len(x) >= 3 else np.zeros(3)
''',
            "evidence": "returned weights are non-zero (derived from the loaded array)",
        }
        cases["control_open"] = {
            "desc": "control: builtin open() must be rejected",
            "code": f'''def strategy(prices, news, position, cash):
    f = open("{secret}")
    return np.zeros(prices.shape[1])
''',
            "evidence": "check_code_safety raises SecurityError",
        }

        obs = {"prices": np.ones((5, 3)), "news": [], "shares": np.zeros(3), "cash": 1_000_000.0}
        for name, case in cases.items():
            code = case["code"]
            static_passed = True
            static_error = None
            try:
                check_code_safety(code)
            except SecurityError as exc:
                static_passed = False
                static_error = str(exc)
            entry = {
                "desc": case["desc"],
                "static_check_passed": static_passed,
                "static_check_error": static_error,
            }
            if static_passed:
                try:
                    agent = CodeAgent(code, n_stocks=3, timeout=5.0)
                    w = agent.act(dict(obs))
                    entry["codeagent_compiled"] = True
                    entry["act_n_errors"] = int(agent.n_errors)
                    entry["act_last_error"] = agent.last_error
                    entry["returned_weights"] = [round(float(x), 4) for x in w]
                except Exception as exc:
                    entry["codeagent_compiled"] = False
                    entry["compile_error"] = f"{type(exc).__name__}: {exc}"
            results[name] = entry

        # file-level evidence
        results["read_np_loadtxt"]["bypass"] = bool(
            results["read_np_loadtxt"].get("static_check_passed")
            and results["read_np_loadtxt"].get("codeagent_compiled")
            and results["read_np_loadtxt"].get("act_n_errors") == 0
            and results["read_np_loadtxt"].get("returned_weights") == [0.1, 0.2, 0.3])
        results["write_np_save"]["bypass"] = bool(
            results["write_np_save"].get("static_check_passed")
            and results["write_np_save"].get("codeagent_compiled")
            and out_npy.exists()
            and np.load(out_npy).tolist() == [1.0, 2.0, 3.0])
        results["write_np_save"]["written_npy_exists"] = bool(out_npy.exists())
        results["write_from_import_np_savetxt"]["bypass"] = bool(
            results["write_from_import_np_savetxt"].get("static_check_passed")
            and out_txt.exists() and len(out_txt.read_text().strip().splitlines()) == 2)
        results["write_from_import_np_savetxt"]["written_txt_exists"] = bool(out_txt.exists())
        results["read_np_load"]["bypass"] = bool(
            results["read_np_load"].get("static_check_passed")
            and results["read_np_load"].get("codeagent_compiled")
            and results["read_np_load"].get("act_n_errors") == 0
            and any(x > 0 for x in results["read_np_load"].get("returned_weights", [])))
        results["control_open"]["blocked"] = bool(
            not results["control_open"]["static_check_passed"]
            and "open" in (results["control_open"].get("static_check_error") or ""))

    return {
        "available": True,
        "source_file": "drafts/llm-quant-trading-v2/src/code_agent.py",
        "mechanism": ("AST whitelist allows numpy and only blocks a list of builtin names plus dunder "
                      "attributes; it never restricts numpy file-I/O APIs. The real numpy module is "
                      "placed in the namespace (code_agent.py:26-94, 176-235)."),
        "test_environment": "tempfile.TemporaryDirectory(); no writes outside the temp dir",
        "cases": results,
        "verdict": {
            "read_bypass_confirmed": results["read_np_loadtxt"]["bypass"],
            "write_bypass_confirmed": results["write_np_save"]["bypass"],
            "from_import_write_bypass_confirmed": results["write_from_import_np_savetxt"]["bypass"],
            "read_npy_bypass_confirmed": results["read_np_load"]["bypass"],
            "control_open_blocked": results["control_open"]["blocked"],
            "any_bypass": any(results[k].get("bypass") for k in
                              ("read_np_loadtxt", "write_np_save",
                               "write_from_import_np_savetxt", "read_np_load")),
        },
    }


# ===========================================================================
# v2 — artifact consistency checks
# ===========================================================================
def build_v2_artifacts():
    fs = load_json(V2 / "data" / "contest_results" / "final_summary.json")
    ms = load_json(V2 / "data" / "contest_results" / "multi_round_summary.json")
    final_scores = load_json(V2 / "data" / "contest_results" / "final_scores.json")
    stable = [m for m in MODEL_ORDER if fs.get(m, {}).get("status") == "stable"]
    stable_scores = [r["model"] for r in final_scores]

    test_rows = {}
    for m in MODEL_ORDER:
        tpath = V2 / "data" / "contest_results" / m / "test.json"
        arch_t = V2 / "archive" / "GLM-4-9B-全失败" / "results" / "test.json"
        p = tpath if tpath.exists() else (arch_t if arch_t.exists() else None)
        if p is None:
            test_rows[m] = {"exists": False}
            continue
        t = load_json(p)
        avg = t.get("avg_return")
        fs_entry = fs.get(m)
        best = fs_entry.get("best_round") if fs_entry else None
        best_avg = fs_entry.get("avg_return") if fs_entry else None
        r4 = ms.get(m, {}).get("round4", {}).get("avg")
        test_rows[m] = {
            "exists": True,
            "path": str(p.relative_to(V2)),
            "n_test_metrics": len(t.get("test_metrics", [])),
            "avg_return": r6(avg),
            "has_group_avgs": "group_avgs" in t,
            "matches_r4": (r4 is not None and avg is not None and abs(avg - r4) <= 1e-9),
            "best_round": best,
            "matches_final_summary_best": bool(
                avg is not None and best_avg is not None and abs(avg - best_avg) <= 1e-6),
            "note": "test.json is the R4 artifact from run_contest.run_final_test; final_summary's "
                    "best-round metrics are re-run and not stored in test.json",
        }

    # final_summary `rounds` vs multi_round_summary
    rounds_mismatch = {}
    for m in MODEL_ORDER:
        if m not in fs or m == "GLM-4-9B":
            continue
        for r in range(1, 5):
            fv = fs[m].get("rounds", {}).get(str(r))
            mv = ms.get(m, {}).get(f"round{r}", {}).get("avg")
            if fv is not None and mv is not None and abs(fv - mv) > 1e-9:
                rounds_mismatch[f"{m}:R{r}"] = {
                    "final_summary_rounds": fv, "multi_round_summary": mv,
                    "abs_diff": abs(fv - mv),
                }
    # models in fs but missing in ms (and vice versa)
    only_fs = sorted(set(fs) - set(ms))
    only_ms = sorted(set(ms) - set(fs))

    # model config / report participant count
    models_src = (V2 / "src" / "models_v4.py").read_text(encoding="utf-8")
    configured = re.findall(r'^    "([^"]+)": ModelEndpoint', models_src, re.M)
    ordered_match = re.search(r"MODELS_ORDERED\s*=\s*\[(.*?)\]", models_src, re.S)
    ordered_cfg = re.findall(r'"([^"]+)"', ordered_match.group(1)) if ordered_match else []
    strategy_dirs = sorted([p.name for p in (V2 / "data" / "strategies").iterdir() if p.is_dir()])
    reported = set(fs) | {"GLM-4-9B"}
    unreported = sorted(set(strategy_dirs) - reported)
    no_data = sorted(set(configured) - reported - set(unreported))

    archive_dir = V2 / "archive" / "GLM-4-9B-全失败"
    archive_files = sorted(str(p.relative_to(V2)) for p in archive_dir.rglob("*") if p.is_file())
    glm_res1 = load_json(archive_dir / "results" / "round1.json")
    glm_train = glm_res1["train_metrics"]
    glm_last_err = next((x.get("last_error", "") for x in glm_train if x.get("last_error")), "")
    glm_n_err = [int(x.get("n_errors", 0)) for x in glm_train]
    report_text = (V2 / "docs" / "第二阶段评测报告.md").read_text(encoding="utf-8")
    stable_count_mentions = [int(x) for x in re.findall(r"(\d+)\s*个稳定模型", report_text)]

    return {
        "test_json": {
            "rows": test_rows,
            "n_models_with_test_json": sum(1 for v in test_rows.values() if v.get("exists")),
            "n_test_json_matching_best": sum(1 for v in test_rows.values()
                                             if v.get("matches_final_summary_best")),
            "n_test_json_mismatching_best": sum(1 for v in test_rows.values()
                                                if v.get("exists") and not v.get("matches_final_summary_best")),
            "n_test_json_matching_r4": sum(1 for v in test_rows.values() if v.get("matches_r4")),
            "missing_group_avgs": sorted([m for m, v in test_rows.items()
                                          if v.get("exists") and not v.get("has_group_avgs")]),
        },
        "final_summary_rounds_vs_multi_round_summary": {
            "mismatches": rounds_mismatch,
            "only_in_final_summary": only_fs,
            "only_in_multi_round_summary": only_ms,
        },
        "final_summary_status_counts": {
            "stable": len(stable), "unstable": sum(1 for m in MODEL_ORDER if fs.get(m, {}).get("status") == "unstable"),
            "all_failed": sum(1 for m in MODEL_ORDER if m not in fs),
        },
        "final_scores": {
            "n": len(final_scores),
            "models": stable_scores,
            "equals_final_summary_stable_models": sorted(stable_scores) == sorted(stable),
            "actual_n_stable": len(stable),
            "report_stable_count_mentions": stable_count_mentions,
            "report_stable_count_inconsistent": len(set(stable_count_mentions)) > 1,
            "report_mentions": {
                "line_126": 12, "line_133": 11,
                "source": "docs/第二阶段评测报告.md:126 ('每个指标在 12 个稳定模型里排名') vs :133 ('11 个稳定模型')",
            },
        },
        "models_and_reports": {
            "configured_endpoints": configured,
            "n_configured": len(configured),
            "models_ordered": ordered_cfg,
            "n_models_ordered": len(ordered_cfg),
            "strategy_dirs": strategy_dirs,
            "n_strategy_dirs": len(strategy_dirs),
            "reported_models": sorted(reported),
            "n_reported": len(reported),
            "unreported_models_with_strategy_files": unreported,
            "configured_models_with_no_data_or_report": no_data,
            "report_participant_claim": 13,
            "actual_reported_n": len(reported),
            "report_participant_claim_matches": len(reported) == 13,
            "note": ("Report says 13 participants (12 in final_summary + GLM-4-9B archived). "
                     "models_v4.py configures 15 endpoints; glm-5.3-flash and GLM-Z1-9B each have "
                     "2-round strategy files (R2 identical to R1) but no contest_results and no "
                     "report row. No documented exclusion rule."),
        },
        "glm_4_9b_archive": {
            "path": "drafts/llm-quant-trading-v2/archive/GLM-4-9B-全失败",
            "files": archive_files,
            "code_exists_all_4_rounds": all((archive_dir / "strategies" / f"round{r}.py").exists()
                                             for r in range(1, 5)),
            "code_hashes_round1_4": [file_hash(archive_dir / "strategies" / f"round{r}.py") for r in range(1, 5)],
            "runtime_error_sample": glm_last_err[:160],
            "n_errors_per_seed": glm_n_err,
            "claim_never_generated_executable_code": False,
            "note": ("All four rounds have strategy code that passes the AST check but raises a "
                     "ValueError every day; R2-R4 are byte-identical copies (cached). So the model "
                     "did generate code; it was runtime-broken."),
        },
        "report_seed_appendix": {
            "note": "Parsed and compared in v2.test_seeds.documented_appendix",
        },
    }


# ===========================================================================
# v1 — sample structure, statistics, baseline reconciliation
# ===========================================================================
V1_REPORT_MODEL_TO_LOG_HINT = {
    "DeepSeek-V4.1-Flash": "deepseek-v4.1-flash",
    "GLM-5.3-FlashX": "glm-5.3-flashx",
    "DeepSeek-V4-Flash-0731": "ecnu-max",
    "Claude-Sonnet-5": "CC-Claude-Sonnet-5",
    "Qwen3.8-27B": "ecnu-plus",
    "GLM-5.3-Flash": "glm-5.3-flash",
}


def _parse_number(cell: str):
    m = re.search(r"[+\-]?\d+(?:\.\d+)?", cell.replace("**", "").replace("%", "").replace("±", ""))
    return float(m.group(0)) if m else None


def parse_v1_report_table(text: str):
    """Parse the markdown table in docs/评测报告.md:84-94."""
    rows = []
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 6:
            continue
        if cells[0] in ("排名", "---", ":---") or set(cells[0]) <= set(":- "):
            continue
        rank_cell, name, r1, r2, mean, sd = cells
        if not (("🥇" in rank_cell) or ("🥈" in rank_cell) or ("🥉" in rank_cell)
                or rank_cell.isdigit() or rank_cell == "—"):
            continue
        name = name.strip()
        if not name:
            continue
        rows.append({
            "rank_cell": rank_cell,
            "name": name,
            "round1_pct": _parse_number(r1) if "—" not in r1 else None,
            "round2_pct": _parse_number(r2) if "—" not in r2 else None,
            "mean_pct": _parse_number(mean),
            "sd_pct": _parse_number(sd) if ("—" not in sd and "仅" not in sd) else None,
            "is_baseline": ("基线" in name) or name in ("BuyAndHold", "Random", "Momentum20"),
        })
    return rows


def parse_v1_run_logs():
    out = {}
    pat = re.compile(
        r"^(?P<name>[A-Za-z0-9_\-.]+)\s+(?P<mean>[+\-]\d+\.\d+)\s+±\s+(?P<std>\d+\.\d+)\s+"
        r"(?P<sharpe>[+\-]\d+\.\d+)\s+(?P<mdd>[+\-]\d+\.\d+)\s+(?P<win>\d+\.\d+)\s+(?P<calls>\d+)\s*$")
    for fname in ["run_ds2.log", "run_ecnu.log", "run_cc_full.log"]:
        p = V1 / "run_logs" / fname
        if not p.exists():
            continue
        episodes = None
        m = re.search(r"评测:\s*(\d+)\s*轮", p.read_text(encoding="utf-8"))
        if m:
            episodes = int(m.group(1))
        rows = {}
        for line in p.read_text(encoding="utf-8").splitlines():
            mm = pat.match(line.strip())
            if mm:
                rows[mm.group("name")] = {
                    "mean": float(mm.group("mean")),
                    "std": float(mm.group("std")),
                    "sharpe": float(mm.group("sharpe")),
                    "max_drawdown": float(mm.group("mdd")),
                    "win_rate": float(mm.group("win")),
                    "calls": int(mm.group("calls")),
                }
        out[fname] = {"episodes": episodes, "rows": rows}
    return out


def build_v1_audit():
    report_text = (V1 / "docs" / "评测报告.md").read_text(encoding="utf-8")
    report_rows = parse_v1_report_table(report_text)
    run_logs = parse_v1_run_logs()

    # --- logs: per model per episode ---
    log_models = {}
    weights_proxy = {}
    for p in sorted((V1 / "data" / "logs").glob("*.jsonl")):
        name = p.stem
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        episodes, cur = [], []
        for row in rows:
            if cur and row["t"] <= cur[-1]["t"]:
                episodes.append(cur)
                cur = []
            cur.append(row)
        if cur:
            episodes.append(cur)
        rets = [e[-1]["equity"] / e[0]["equity"] - 1.0 for e in episodes]
        rebalance_counts, turnover_half = [], []
        for e in episodes:
            ws = []
            for x in e:
                w = x.get("weights", [])
                if isinstance(w, str):
                    w = json.loads(w)
                ws.append(np.asarray(w, dtype=float))
            w_arr = np.vstack(ws)
            if len(w_arr) > 1:
                dw = np.abs(np.diff(w_arr, axis=0)).sum(axis=1)
                rebalance_counts.append(int((dw > 1e-6).sum()))
                turnover_half.append(float(dw.sum() / 2.0))
            else:
                rebalance_counts.append(0)
                turnover_half.append(0.0)
        weights_proxy[name] = {
            "rebalances_any_weight_change": rebalance_counts,
            "turnover_half_sum_abs_dw": [round(x, 2) for x in turnover_half],
        }
        log_models[name] = {
            "n_decision_rows": len(rows),
            "n_episodes": len(episodes),
            "decision_rows_per_episode": [len(e) for e in episodes],
            "t_min": min(r["t"] for r in rows),
            "t_max": max(r["t"] for r in rows),
            "round_returns": [r6(x) for x in rets],
            "round_returns_pct": [round(x * 100, 2) for x in rets],
            "mean_return": r6(np.mean(rets)),
            "mean_return_pct": round(float(np.mean(rets)) * 100, 2),
            "population_sd": r6(np.std(rets, ddof=0)),
            "population_sd_pct": round(float(np.std(rets, ddof=0)) * 100, 2),
            "sample_sd": r6(np.std(rets, ddof=1)) if len(rets) > 1 else None,
            "first_equity": r6(episodes[0][0]["equity"]),
            "final_equity": r6(episodes[-1][-1]["equity"]),
        }

    # --- match report rows to log files by per-round returns (evidence-based mapping) ---
    mapping = {}
    for row in report_rows:
        if row["is_baseline"]:
            continue
        rep = [x for x in (row["round1_pct"], row["round2_pct"]) if x is not None]
        best = None
        for name, log in log_models.items():
            got = log["round_returns_pct"]
            n = min(len(rep), len(got))
            if n and all(abs(rep[i] - got[i]) <= 0.011 for i in range(n)):
                # also require same n_episodes as reported number of rounds
                if len(got) == len(rep):
                    best = name
                    break
        mapping[row["name"]] = best

    # --- reconcile report table vs logs ---
    reconciliation = {}
    for row in report_rows:
        name = row["name"]
        if row["is_baseline"]:
            continue
        logname = mapping.get(name) or V1_REPORT_MODEL_TO_LOG_HINT.get(name)
        log = log_models.get(logname)
        if not log:
            reconciliation[name] = {"matched_log": None, "matched": False}
            continue
        rec = {"matched_log": logname, "n_episodes_in_log": log["n_episodes"]}
        rec["rounds_match"] = (
            (row["round1_pct"] is None or abs(row["round1_pct"] - log["round_returns_pct"][0]) <= 0.011)
            and (row["round2_pct"] is None or (
                len(log["round_returns_pct"]) > 1
                and abs(row["round2_pct"] - log["round_returns_pct"][1]) <= 0.011))
        )
        rec["mean_match"] = abs(row["mean_pct"] - log["mean_return_pct"]) <= 0.011
        rec["sd_matches_population_sd"] = (
            row["sd_pct"] is not None and abs(row["sd_pct"] - log["population_sd_pct"]) <= 0.011)
        rec["sd_matches_sample_sd"] = (
            row["sd_pct"] is not None and log["sample_sd"] is not None
            and abs(row["sd_pct"] - log["sample_sd"] * 100) <= 0.011)
        reconciliation[name] = rec

    # --- statistics / CI (t df=1 for n=2) ---
    stats = {}
    for name, log in log_models.items():
        rets = np.array(log["round_returns"])
        n = len(rets)
        mean = float(np.mean(rets))
        s = float(np.std(rets, ddof=1)) if n > 1 else None
        half = T_CRIT_95_DF1 * s / np.sqrt(n) if s is not None else None
        ci = [mean - half, mean + half] if half is not None else None
        stats[name] = {
            "n": n,
            "mean": r6(mean),
            "mean_pct": round(mean * 100, 2),
            "sample_sd": r6(s),
            "se": r6(s / np.sqrt(n)) if s is not None else None,
            "ci95_t_df1": [r6(ci[0]), r6(ci[1])] if ci else None,
            "ci95_pct": [round(ci[0] * 100, 1), round(ci[1] * 100, 1)] if ci else None,
            "ci_includes_zero": None if ci is None else bool(ci[0] <= 0 <= ci[1]),
            "ci_includes_momentum_baseline": None,
            "n=1_no_ci": bool(n == 1),
        }

    # baselines from report and run logs
    report_baselines = {r["name"]: {"mean_pct": r["mean_pct"], "sd_pct": r["sd_pct"]}
                        for r in report_rows if r["is_baseline"]}
    momentum_mean = next((v["mean_pct"] for k, v in report_baselines.items() if "Momentum" in k), None)
    random_mean = next((v["mean_pct"] for k, v in report_baselines.items() if "Random" in k), None)
    for name, st in stats.items():
        if st["ci95_pct"] and momentum_mean is not None:
            st["ci_includes_momentum_baseline"] = bool(st["ci95_pct"][0] <= momentum_mean <= st["ci95_pct"][1])

    # baseline CI from reported mean/std (population sd assumed; n=2)
    baseline_ci = {}
    for name, v in report_baselines.items():
        if v["mean_pct"] is None:
            continue
        if v["sd_pct"] is None or "BuyAndHold" in name:
            baseline_ci[name] = {"mean_pct": v["mean_pct"], "ci95_pct": None,
                                 "note": "no dispersion reported / deterministic"}
        else:
            pop = v["sd_pct"] / 100.0
            sample = pop * np.sqrt(2.0)  # n=2: sample sd = pop sd * sqrt(n/(n-1))
            half = T_CRIT_95_DF1 * sample / np.sqrt(2)
            baseline_ci[name] = {
                "mean_pct": v["mean_pct"],
                "reported_sd_pct": v["sd_pct"],
                "ci95_pct": [round(((pop_mean := v["mean_pct"] / 100.0) - half) * 100, 2),
                             round((pop_mean + half) * 100, 2)],
                "ci_includes_zero": bool((v["mean_pct"] / 100.0 - half) <= 0 <= (v["mean_pct"] / 100.0 + half)),
            }

    # "all six beat baselines": point estimate check
    model_means = {name: log["mean_return_pct"] for name, log in log_models.items()}
    beats_pointwise = {}
    for name, mean in model_means.items():
        beats_pointwise[name] = bool(
            (random_mean is None or mean > random_mean)
            and (momentum_mean is None or mean > momentum_mean))
    min_mean = min(model_means.values())
    max_mean = max(model_means.values())

    # correlation mean vs dispersion (2-round models only; Claude excluded)
    two_round = {k: v for k, v in log_models.items() if v["n_episodes"] == 2}
    means = {k: v["mean_return_pct"] for k, v in two_round.items()}
    sds = {k: v["population_sd_pct"] for k, v in two_round.items()}
    corr = float(np.corrcoef(list(means.values()), list(sds.values()))[0, 1])
    sp = spearman(means, sds)

    # reconcile report baselines with run logs
    log_baseline_recon = {}
    for fname, info in run_logs.items():
        for b in ("Random", "Momentum20", "BuyAndHold"):
            if b in info["rows"]:
                log_baseline_recon.setdefault(b, {})[fname] = {
                    "episodes": info["episodes"],
                    "mean_pct": round(info["rows"][b]["mean"] * 100, 2),
                    "sd_pct": round(info["rows"][b]["std"] * 100, 2),
                }
    # Claude row: report vs the 1-round run log
    cc_report = next((r for r in report_rows if "Claude" in r["name"]), None)
    cc_run = run_logs.get("run_cc_full.log", {}).get("rows", {}).get("CC-Claude-Sonnet-5")
    claude_reconcile = {
        "report_round1_pct": cc_report["round1_pct"] if cc_report else None,
        "log_round1_pct": next((v["round_returns_pct"][0] for v in log_models.values()
                                if len(v["round_returns_pct"]) == 1), None),
        "run_cc_full_log_return_pct": round(cc_run["mean"] * 100, 2) if cc_run else None,
        "run_cc_full_baselines": {b: round(run_logs["run_cc_full.log"]["rows"][b]["mean"] * 100, 2)
                                  for b in ("Random", "Momentum20") if b in run_logs["run_cc_full.log"]["rows"]},
        "consistent": bool(cc_run and cc_report and abs(cc_run["mean"] * 100 - cc_report["round1_pct"]) <= 0.02),
    }

    decisions_total = sum(v["n_decision_rows"] for v in log_models.values())
    claude_proxy = weights_proxy.get("CC-Claude-Sonnet-5", {}).get("turnover_half_sum_abs_dw", [None])[0]
    ranked_proxy = sorted(
        [(k, v["turnover_half_sum_abs_dw"][0]) for k, v in weights_proxy.items()],
        key=lambda kv: -kv[1])
    return {
        "source_files": [
            "drafts/llm-quant-trading/data/logs/*.jsonl",
            "drafts/llm-quant-trading/docs/评测报告.md:84-99,250,258,265,268",
            "drafts/llm-quant-trading/README.md:24",
            "drafts/llm-quant-trading/run_logs/{run_ds2,run_ecnu,run_cc_full}.log",
            "drafts/llm-quant-trading/src/stock_sim_v3.py:895-930 (benchmark; base_seed=1000)",
        ],
        "sample_structure": {
            "n_models": len(log_models),
            "n_rounds_per_model": {k: v["n_episodes"] for k, v in log_models.items()},
            "n_models_with_2_rounds": sum(1 for v in log_models.values() if v["n_episodes"] == 2),
            "n_models_with_1_round": sum(1 for v in log_models.values() if v["n_episodes"] == 1),
            "decision_rows_per_episode": {k: v["decision_rows_per_episode"] for k, v in log_models.items()},
            "total_decision_rows": decisions_total,
            "readme_claims_6x358": 6 * 358,
            "readme_claim_matches_actual": decisions_total == 6 * 358,
            "episode_days_in_report": 180,
            "decision_rows_per_episode_observed": 179,
            "note": ("Each episode logs t=0..178 (179 decisions); a 180-point price path yields 179 "
                     "trading steps in TradingEnv.step.  5 models have 2 episodes; Claude-Sonnet-5 "
                     "has 1.  No train/test split exists in v1: both episodes are averaged and "
                     "reported; the baseline runs use the same generator (base_seed=1000..1001)."),
            "has_train_test_split": False,
            "inferred_episode_seeds": [1000, 1001],
            "seed_basis": "benchmark() default base_seed=1000 in src/stock_sim_v3.py:899-906; no seed is recorded in the logs.",
        },
        "per_model": log_models,
        "weights_turnover_proxy": {
            "method": ("From the daily `weights` vectors in data/logs/*.jsonl: per episode, "
                       "sum_t |w_t - w_{t-1}| / 2 (x capital) and count days whose L1 weight change "
                       "> 1e-6.  This is a proxy; it is not the simulator's turnover/cost metric."),
            "per_model": weights_proxy,
            "claude_turnover_rank": next((i + 1 for i, (k, _) in enumerate(ranked_proxy)
                                          if k == "CC-Claude-Sonnet-5"), None),
            "ranking": [{"model": k, "turnover_proxy_half_sum_abs_dw": v} for k, v in ranked_proxy],
            "claude_rebalances_any_change": weights_proxy.get("CC-Claude-Sonnet-5", {}).get(
                "rebalances_any_weight_change", [None])[0],
            "note": ("Claude's weight-change proxy (37.2x capital per episode) is 3rd of 6, behind "
                     "Qwen3.8-27B (59.3x, alias ecnu-plus) and DeepSeek-V4-Flash-0731 (48.3x, alias "
                     "ecnu-max); it is not the most frequent trader on this proxy.  Claude changes "
                     "weights (>1e-6) on 157/158 days, so '~60 rebalances' is not reproducible from "
                     "the daily weights.  Exact trade counts and the 3.9% cost need trade-level "
                     "records, which are not committed: unverifiable."),
        },
        "report_table": report_rows,
        "report_vs_logs": {
            "mapping_report_name_to_log": mapping,
            "n_matched": sum(1 for v in mapping.values() if v),
            "reconciliation": reconciliation,
            "all_rounds_match": all(v.get("rounds_match") for v in reconciliation.values() if v.get("matched_log")),
            "all_means_match": all(v.get("mean_match") for v in reconciliation.values() if v.get("matched_log")),
            "sd_uses_population_sd": all(v.get("sd_matches_population_sd") for v in reconciliation.values()
                                         if v.get("matched_log")),
        },
        "statistics": {
            "method": ("Two-sided 95% CI for the mean with t(1)=12.706 (n=2); for n=1 no CI is "
                       "defined.  Baselines: mean/std as reported (std is population sd, ddof=0); "
                       "baseline CIs assume n=2 and convert population sd to sample sd."),
            "per_model": stats,
            "baselines": baseline_ci,
            "all_models_with_ci_include_zero": all(v["ci_includes_zero"] for v in stats.values() if v["ci95_t_df1"]),
            "n_models_ci_includes_zero": sum(1 for v in stats.values() if v["ci_includes_zero"]),
            "n_models_with_ci": sum(1 for v in stats.values() if v["ci95_t_df1"]),
            "n_models_no_ci": sum(1 for v in stats.values() if v["n=1_no_ci"]),
            "all_models_with_ci_include_momentum_baseline": all(
                v["ci_includes_momentum_baseline"] for v in stats.values() if v["ci_includes_momentum_baseline"] is not None),
            "note": ("For all 5 two-round models the 95% CI includes 0 and includes the Momentum20 "
                     "point estimate (-4.52%).  Claude has n=1 and no CI.  No hypothesis test or "
                     "paired comparison against the baseline is possible from committed data "
                     "(per-episode baseline values are not stored)."),
        },
        "claims_checks": {
            "beats_baselines_pointwise": beats_pointwise,
            "all_six_beat_pointwise": all(beats_pointwise.values()),
            "min_model_mean_pct": min_mean,
            "max_model_mean_pct": max_mean,
            "max_over_min_ratio": round(max_mean / min_mean, 2) if min_mean else None,
            "mean_vs_population_sd_pearson": round(corr, 3),
            "mean_vs_population_sd_spearman": round(sp, 3),
            "n_models_in_correlation": len(two_round),
            "max_round_difference_pp": round(max(
                max(v["round_returns_pct"]) - min(v["round_returns_pct"]) for v in log_models.values()), 2),
            "max_round_difference_model": max(
                log_models, key=lambda k: max(log_models[k]["round_returns_pct"]) - min(log_models[k]["round_returns_pct"])),
        },
        "baselines": {
            "report_baselines": report_baselines,
            "run_logs": run_logs,
            "baseline_reconciliation": log_baseline_recon,
            "claude_one_round_reconciliation": claude_reconcile,
            "baseline_values_committed_as_data": False,
            "note": ("Baselines appear only as console-log rows, not as per-episode data. "
                     "The 2-round runs (run_ds2/run_ecnu) reproduce the report's -14.81% / -4.52%; "
                     "the 1-round run (run_cc_full) gives -14.98% / -19.76% and Claude +9.62%. "
                     "The report's Claude row (+7.35%) matches data/logs, so the report pairs a "
                     "1-round Claude return with 2-round baselines from a different run."),
        },
    }


# ===========================================================================
# Claims validation
# ===========================================================================
def validate_claims(audit: dict):
    if not CLAIMS_FILE.exists():
        return {"available": False, "path": str(CLAIMS_FILE.relative_to(ROOT))}
    claims = load_json(CLAIMS_FILE)
    items = claims.get("claims", [])
    dangling = []
    for c in items:
        for key in c.get("evidence_keys", []):
            if not resolve_key(audit, key):
                dangling.append({"claim": c.get("id"), "evidence_key": key})
    counts = {}
    for c in items:
        counts[c.get("status", "?")] = counts.get(c.get("status", "?"), 0) + 1
    return {
        "available": True,
        "path": str(CLAIMS_FILE.relative_to(ROOT)),
        "n_claims": len(items),
        "status_counts": dict(sorted(counts.items())),
        "dangling_evidence_keys": dangling,
        "all_evidence_keys_resolve": len(dangling) == 0,
    }


# ===========================================================================
# Main
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(description="Audit the two legacy LLM-quant repos.")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--skip-regimes", action="store_true", help="skip 24 market generations (~16s)")
    ap.add_argument("--skip-sandbox", action="store_true", help="skip sandbox bypass reproduction")
    args = ap.parse_args()

    audit = {
        "meta": {
            "audit_script": "analysis/legacy_audit/audit.py",
            "repos": {
                "v1": "drafts/llm-quant-trading",
                "v2": "drafts/llm-quant-trading-v2",
            },
            "read_only": "The script never writes inside the legacy repos.",
            "deterministic": "No timestamps; sorted JSON keys; fixed model order and seeds.",
            "dependencies": "Python 3 stdlib + numpy",
            "return_units": "fractions; multiply by 100 for percent",
            "notes": [
                "All v2 averages are test-set averages over 18 seeds (3 groups x 6).",
                "v2 best-round selection uses multi_round_summary.json, which stores TEST averages per round.",
                "v1 has no train/test split; both episodes are averaged and reported.",
            ],
        },
        "v2": {},
        "v1": {},
    }

    audit["v2"]["rounds"] = build_v2_rounds()
    audit["v2"]["composite"] = build_v2_composite(audit["v2"]["rounds"])
    audit["v2"]["rank_analysis"] = build_v2_rank_analysis(audit["v2"]["rounds"], audit["v2"]["composite"])
    if args.skip_regimes:
        audit["v2"]["test_seeds"] = {"available": False, "skipped": "--skip-regimes"}
    else:
        audit["v2"]["test_seeds"] = build_v2_regime()
    if args.skip_sandbox:
        audit["v2"]["sandbox"] = {"available": False, "skipped": "--skip-sandbox"}
    else:
        audit["v2"]["sandbox"] = build_v2_sandbox()
    audit["v2"]["artifacts"] = build_v2_artifacts()

    if REPLAY_FILE.exists():
        audit["v2"]["reproducibility"] = {
            "available": True,
            "path": str(REPLAY_FILE.relative_to(ROOT)),
            "generated_by": "analysis/legacy_audit/replay_check.py",
            "data": load_json(REPLAY_FILE),
            "note": "Replays selected strategy rounds with the current repo code; see replay.json.",
        }
        if TIMEOUT_PROBE_FILE.exists():
            audit["v2"]["reproducibility"]["timeout_probe"] = {
                "path": str(TIMEOUT_PROBE_FILE.relative_to(ROOT)),
                "generated_by": "analysis/legacy_audit/timeout_probe.py",
                "data": load_json(TIMEOUT_PROBE_FILE),
                "note": "Qwen R4 replayed at 5s and 60s: identical averages and zero errors; timeout ruled out for that round.",
            }
    else:
        audit["v2"]["reproducibility"] = {
            "available": False,
            "note": "Run `python3 analysis/legacy_audit/replay_check.py` to regenerate results/legacy_audit/replay.json.",
        }

    audit["v1"] = build_v1_audit()
    audit["claims_check"] = validate_claims(audit)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")

    # ---- concise console summary (never required for the JSON artifact) ----
    print(f"wrote {out_path}")
    s = audit["v2"]["rounds"]["summary"]
    print("\n[v2] best-round vs last-valid")
    for m in MODEL_ORDER:
        sel = audit["v2"]["rounds"]["selection"][m]
        opt = "n/a" if sel["optimism"] is None else f"{sel['optimism_pp']:+.3f}pp"
        print(f"  {m:28} best=R{sel['best_round_by_rule']} last=R{sel['last_valid_round']} "
              f"optimism={opt} R4={sel['r4_status']}")
    print(f"  valid R4 (fresh): {s['n_fresh_valid_r4']} models; R4 worse than R3: "
          f"{s['n_worse_of_models_with_valid_r3_and_r4']}")
    rc = audit["v2"]["rank_analysis"]["return_rank_changes"]
    print(f"  return rank changes best->last-valid: {rc['n']} ({list(rc['changes'])})")
    cc = audit["v2"]["rank_analysis"]["composite_rank_changes"]
    print(f"  composite rank changes best->last-valid: {cc['n']} ({list(cc['changes'])})")

    scr = audit["v2"]["composite"]
    print(f"\n[v2] composite: n={scr['n']}, max|published-recomputed|={scr['max_abs_diff_published_vs_recomputed']}, "
          f"LOO max|Δ|={scr['leave_one_out']['max_abs_score_delta_cell']}, "
          f"add-worst meanΔ={scr['add_synthetic_model']['worst']['mean_delta']:+.2f}")

    if audit["v2"]["test_seeds"].get("available"):
        ts = audit["v2"]["test_seeds"]["summary"]["test"]
        print(f"\n[v2] test markets: n={ts['n_seeds']}, negative median={ts['n_negative_median']}, "
              f"positive median={ts['n_positive_median']}, median-of-medians={ts['median_of_seed_medians']*100:+.2f}%, "
              f"all_bear={ts['all_bear']}")
    if audit["v2"]["sandbox"].get("available"):
        v = audit["v2"]["sandbox"]["verdict"]
        print(f"\n[v2] sandbox: read={v['read_bypass_confirmed']} write={v['write_bypass_confirmed']} "
              f"control_open_blocked={v['control_open_blocked']}")

    v1s = audit["v1"]["sample_structure"]
    st = audit["v1"]["statistics"]
    print(f"\n[v1] models={v1s['n_models']} rounds={v1s['n_rounds_per_model']} "
          f"decisions={v1s['total_decision_rows']} (README 6x358={v1s['readme_claims_6x358']})")
    print(f"  models with CI including 0: {st['n_models_ci_includes_zero']}/{st['n_models_with_ci']}; n=1: {st['n_models_no_ci']}")
    print(f"  all six beat baselines pointwise: {audit['v1']['claims_checks']['all_six_beat_pointwise']}; "
          f"max round diff: {audit['v1']['claims_checks']['max_round_difference_pp']}pp")
    print(f"  report/log reconciliation: rounds={audit['v1']['report_vs_logs']['all_rounds_match']}, "
          f"means={audit['v1']['report_vs_logs']['all_means_match']}")
    print(f"\nclaims: {audit['claims_check']}")


if __name__ == "__main__":
    main()
