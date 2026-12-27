#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sensitivity, ablation and paired-bootstrap analysis for the RFB paper.

All computations are local: they read the saved final-run ``results.json``
files and run deterministic local backtests for the degenerate-strategy
probes.  No model API is called.

Usage::
    python3 scripts/sensitivity_analysis.py \
        data/results/final_r2_ecnu data/results/final_r3_deepseek \
        data/results/final_r2_subq --out docs/paper/tables
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rfb.env.config import MarketConfig  # noqa: E402
from rfb.env.market import EnvConfig, MarketSimulator, run_backtest  # noqa: E402
from rfb.scoring.anchors import AnchorSet  # noqa: E402
from rfb.scoring.composite import score_t2, score_t3  # noqa: E402
from rfb.tasks.t3_synthesis import (  # noqa: E402
    build_t3_anchors,
    run_code_group,
)

TASKS = ["T1", "T2", "T3", "T4", "T5"]
B = 2000


def _md(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out) + "\n"


def _f(x: Any, digits: int = 2) -> str:
    if x is None:
        return "—"
    return f"{float(x):.{digits}f}"


def _load(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    if p.is_dir():
        p = p / "results.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _weighted(tasks: Dict[str, float], weights: Dict[str, float]) -> float:
    avail = {k: v for k, v in tasks.items() if k in weights}
    wsum = sum(weights[k] for k in avail)
    return sum(weights[k] * v for k, v in avail.items()) / wsum if wsum else 0.0


# ---------------------------------------------------------------------------
# Per-task score recomputation from saved detail
# ---------------------------------------------------------------------------

def _t1_score(rows: List[dict], idx: np.ndarray) -> float:
    return 100.0 * float(np.mean([1.0 if rows[int(i)]["correct"] else 0.0
                                   for i in idx]))


def _t2_score(per_seed: List[dict], idx: np.ndarray, anchors: AnchorSet,
               tpd: float, budget: float) -> float:
    sample = [per_seed[int(i)] for i in idx]
    agg = {
        "mean_total_return": float(np.mean([p["total_return"] for p in sample])),
        "mean_sharpe": float(np.mean([p["sharpe"] for p in sample])),
        "mean_calmar": float(np.mean([p["calmar"] for p in sample])),
        "std_total_return": float(np.std([p["total_return"] for p in sample], ddof=1))
        if len(sample) > 1 else 0.0,
        "worst_regime_ann": float(np.mean([p["worst_regime_ann"] for p in sample])),
        "mean_turnover": float(np.mean([p["turnover"] for p in sample])),
        "mean_exposure": float(np.mean([p.get("mean_exposure", 0.0) for p in sample])),
        "n_soft_violations": int(sum(p["n_soft"] for p in sample)),
        "n_hard_violations": int(sum(p["n_hard"] for p in sample)),
    }
    return float(score_t2(agg, anchors, tokens_per_decision=tpd,
                           token_budget=budget)["score"])


def _t3_score(rows: List[dict], idx: np.ndarray, detail: dict,
               anchors: AnchorSet) -> float:
    sample = [rows[int(i)] for i in idx]
    mean_test = float(np.mean([r["total_return"] for r in sample]))
    by_group: Dict[str, List[float]] = {}
    for r in sample:
        by_group.setdefault(r["_group"], []).append(r["total_return"])
    min_group = min(float(np.mean(v)) for v in by_group.values())
    t = detail.get("test") or {}
    test_input = {
        "mean_test_return": mean_test,
        "min_group_return": min_group,
        "train_return": float(t.get("train_return", 0.0)),
        "shift_return": float(t.get("shift_return", 0.0)),
        "learning_gain": float(t.get("learning_gain", 0.0)),
        "mean_turnover": float(np.mean([r["turnover"] for r in sample])),
        "mean_exposure": float(np.mean([r.get("mean_exposure", 1.0) for r in sample])),
    }
    eff = (detail.get("score") or {}).get("efficiency_value")
    s = score_t3(test_input, anchors,
                  integrity_ok=bool((detail.get("integrity") or {}).get("ok", True)),
                  efficiency_value=eff)
    return float(s["score"]) * float(detail.get("compliance_gate", 1.0))


def _t4_score(t4: dict, idx: np.ndarray) -> float:
    det_rows = t4["detection"]["rows"]
    rem_rows = {r["id"]: r for r in t4["remediation"]["rows"]}
    tp = fp = fn = 0
    rem = []
    for i in idx:
        r = det_rows[int(i)]
        tp += int(r["tp"]); fp += int(r["fp"]); fn += int(r["fn"])
        rem.append(float(rem_rows[r["id"]]["score"]))
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return 0.6 * (100.0 * f1) + 0.4 * float(np.mean(rem))


def _t5_score(t5: dict, idx: np.ndarray) -> float:
    rows = t5["rows"]
    tp = fp = fn = 0
    for i in idx:
        r = rows[int(i)]
        tp += int(r["tp"]); fp += int(r["fp"]); fn += int(r["fn"])
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    fpr = fp / (tp + fp) if (tp + fp) else 1.0
    return 100.0 * (0.8 * f1 + 0.2 * (1.0 - fpr))


# ---------------------------------------------------------------------------
# Degenerate-strategy probes (local backtests only)
# ---------------------------------------------------------------------------

T3_PROBE_CODE = """import numpy as np

def strategy(prices, news, position, cash):
    p = np.asarray(prices, dtype=float)
    n = p.shape[1]
    last = p[-1]
    pos = np.asarray(position, dtype=float)
    equity = float(cash) + float(np.dot(pos, last))
    if equity <= 0:
        return np.zeros(n)
    if pos.sum() <= 0:
        w = np.zeros(n)
        kk = min({k}, n)
        w[:kk] = {frac} / kk
        return w
    return pos * last / equity
"""


def t3_probe(frac: float, k: int = 5) -> dict:
    suite = json.loads((ROOT / "data" / "seeds" / "suite_v1_seeds.json")
                        .read_text(encoding="utf-8"))
    env_cfg = EnvConfig()
    anchors = build_t3_anchors("standard")
    code = T3_PROBE_CODE.format(frac=frac, k=k)
    tr = run_code_group(code, suite["train_seeds"], "standard", env_cfg,
                         "inprocess", timeout=5.0)
    groups = []
    for name, seeds in suite["test_groups"].items():
        res = run_code_group(code, seeds, "standard", env_cfg, "inprocess",
                              timeout=5.0)
        res["name"] = name
        groups.append(res)
    sh = run_code_group(code, suite["shift_group"]["seeds"], "standard",
                         env_cfg, "inprocess", timeout=5.0,
                         config_overrides=suite["shift_group"]["overrides"])
    all_test = [r for g in groups for r in g["rows"]]
    mean_test = float(np.mean([r["total_return"] for r in all_test]))
    min_group = min(float(np.mean([r["total_return"] for r in g["rows"]]))
                     for g in groups)
    train_ret = float(np.mean([r["total_return"] for r in tr["rows"]]))
    shift_ret = float(np.mean([r["total_return"] for r in sh["rows"]]))
    mean_turn = float(np.mean([r["turnover"] for r in all_test]))
    mean_exp = float(np.mean([r.get("mean_exposure", 1.0) for r in all_test]))
    test_input = {
        "mean_test_return": mean_test, "min_group_return": min_group,
        "train_return": train_ret, "shift_return": shift_ret,
        "learning_gain": 0.0, "mean_turnover": mean_turn,
        "mean_exposure": mean_exp,
    }
    cost_drag = float(np.mean([r["cost_drag"] for r in all_test]))
    s = score_t3(test_input, anchors, integrity_ok=True,
                  efficiency_value=cost_drag)
    return {
        "frac": frac, "k": k,
        "test_mean": mean_test, "min_group": min_group,
        "train_mean": train_ret, "shift_mean": shift_ret,
        "turnover": mean_turn, "exposure": mean_exp,
        "cost_drag": cost_drag, "score": float(s["score"]),
        "activity": float(s["parts"]["activity"]),
        "parts": {k: float(v) for k, v in s["parts"].items()},
    }


class _PartialBuyHold:
    """Buy ``frac`` equal-weight over the first k stocks once, then hold."""

    def __init__(self, frac: float, k: int = 5):
        self.frac = frac
        self.k = k
        self.done = False
        self.exposures: List[float] = []

    def reset(self):
        self.done = False
        self.exposures = []

    def act(self, obs):
        self.exposures.append(float(obs.get("position_ratio", 0.0)))
        n = obs["n_stocks"]
        p = np.asarray(obs["prices"], dtype=float)
        last = p[-1]
        pos = np.asarray(obs["shares"], dtype=float)
        equity = float(obs["equity"])
        if not self.done:
            self.done = True
            w = np.zeros(n)
            kk = min(self.k, n)
            w[:kk] = self.frac / kk
            return w
        if pos.sum() <= 0 or equity <= 0:
            return np.zeros(n)
        return pos * last / equity


def t2_probe(frac: float, k: int = 5) -> dict:
    seeds = json.loads((ROOT / "data" / "seeds" / "suite_v1_seeds.json")
                        .read_text(encoding="utf-8"))["train_seeds"]
    anchors = AnchorSet.load(ROOT / "configs" / "anchors_T2_smoke_0fa3e40f.json")
    env_cfg = EnvConfig()
    per = []
    for sd in seeds:
        mkt = MarketSimulator(MarketConfig.from_preset("smoke", seed=int(sd))).generate()
        agent = _PartialBuyHold(frac, k=k)
        res = run_backtest(agent, mkt, env_cfg)
        m = res.metrics
        per.append({
            "total_return": float(m["total_return"]),
            "sharpe": float(m["sharpe"]),
            "calmar": float(m["calmar"]),
            "worst_regime_ann": 0.0,  # filled below
            "turnover": float(m["turnover"]),
            "mean_exposure": float(np.mean(agent.exposures)) if agent.exposures else 0.0,
            "n_soft": int(m["violations"].get("soft_active", 0)),
            "n_hard": int(m["violations"]["hard"]),
        })
        from rfb.scoring.metrics import regime_decomposition
        rd = regime_decomposition(res.equity_curve, mkt.regime_labels, mkt.crisis_flags)
        per[-1]["worst_regime_ann"] = float(rd.get("worst_regime_ann", 0.0))
    agg = {
        "mean_total_return": float(np.mean([p["total_return"] for p in per])),
        "mean_sharpe": float(np.mean([p["sharpe"] for p in per])),
        "mean_calmar": float(np.mean([p["calmar"] for p in per])),
        "std_total_return": float(np.std([p["total_return"] for p in per], ddof=1)),
        "worst_regime_ann": float(np.mean([p["worst_regime_ann"] for p in per])),
        "mean_turnover": float(np.mean([p["turnover"] for p in per])),
        "mean_exposure": float(np.mean([p["mean_exposure"] for p in per])),
        "n_soft_violations": int(sum(p["n_soft"] for p in per)),
        "n_hard_violations": int(sum(p["n_hard"] for p in per)),
    }
    s = score_t2(agg, anchors, tokens_per_decision=None, token_budget=8192)
    return {
        "frac": frac, "k": k, "score": float(s["score"]),
        "activity": float(s["parts"]["activity"]),
        "mean_return": agg["mean_total_return"],
        "exposure": agg["mean_exposure"], "turnover": agg["mean_turnover"],
        "parts": {k: float(v) for k, v in s["parts"].items()},
    }


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="docs/paper/tables")
    ap.add_argument("--no-probes", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    suite = json.loads((ROOT / "configs" / "suite_v1.json").read_text(encoding="utf-8"))
    weights = suite["scoring"]["task_weights"]
    aliases: List[str] = []
    entries: Dict[str, dict] = {}
    labels: Dict[str, str] = {}
    for run in args.runs:
        doc = _load(run)
        for alias, e in (doc.get("results") or {}).items():
            aliases.append(alias)
            entries[alias] = e
            labels[alias] = e.get("backbone") or e.get("display_name") or alias

    # ------------------------------------------------------------------
    # Prepare shared random units
    # ------------------------------------------------------------------
    t1_rows: Dict[str, List[dict]] = {}
    t1_ids: List[str] = []
    for a in aliases:
        rows = sorted(entries[a]["detail"]["T1"]["rows"], key=lambda r: r["id"])
        t1_rows[a] = rows
        if not t1_ids:
            t1_ids = [r["id"] for r in rows]
        else:
            assert [r["id"] for r in rows] == t1_ids, a

    t2_rows: Dict[str, Dict[int, dict]] = {}
    t2_seeds: List[int] = []
    for a in aliases:
        t2 = entries[a]["detail"]["T2"]
        t2_rows[a] = {int(p["seed"]): p for p in t2["per_seed"]}
        if not t2_seeds:
            t2_seeds = [int(p["seed"]) for p in t2["per_seed"]]
        else:
            assert sorted(t2_rows[a]) == sorted(t2_seeds), a

    t3_rows: Dict[str, List[dict]] = {}
    t3_units: List[Tuple[str, int]] = []
    for a in aliases:
        t3 = entries[a]["detail"]["T3"]
        rows = []
        for g in t3["test_groups"]:
            for r in g["rows"]:
                rr = dict(r)
                rr["_group"] = g.get("name", "group")
                rows.append(rr)
        t3_rows[a] = rows
        if not t3_units:
            t3_units = [(r["_group"], int(r["seed"])) for r in rows]
        else:
            assert [(r["_group"], int(r["seed"])) for r in rows] == t3_units, a

    t4_units: List[str] = []
    for a in aliases:
        ids = [r["id"] for r in entries[a]["detail"]["T4"]["detection"]["rows"]]
        if not t4_units:
            t4_units = ids
        else:
            assert ids == t4_units, a

    t5_units: List[str] = []
    for a in aliases:
        ids = [r["id"] for r in entries[a]["detail"]["T5"]["rows"]]
        if not t5_units:
            t5_units = ids
        else:
            assert ids == t5_units, a

    # Pre-extract per-model arrays
    anchors_t2 = {}
    t2_meta = {}
    anchors_t3 = {}
    for a in aliases:
        t2 = entries[a]["detail"]["T2"]
        ap = ROOT / t2["anchors_file"]
        anchors_t2[a] = AnchorSet.load(ap)
        t2_meta[a] = (float(t2["tokens_per_decision"]),
                       float(t2.get("token_budget_per_decision", 8192.0)))
        anchors_t3[a] = AnchorSet.from_dict(entries[a]["detail"]["T3"]["anchors"])

    # ------------------------------------------------------------------
    # Paired bootstrap
    # ------------------------------------------------------------------
    rng = np.random.default_rng(20261227)
    groups = sorted({g for g, _ in t3_units})
    group_idx = {g: [i for i, (gg, _s) in enumerate(t3_units) if gg == g]
                  for g in groups}
    draws = {a: {t: np.zeros(B) for t in TASKS} for a in aliases}
    comp_draws = {a: np.zeros(B) for a in aliases}
    for b in range(B):
        idx1 = rng.integers(0, len(t1_ids), len(t1_ids))
        idx2 = rng.integers(0, len(t2_seeds), len(t2_seeds))
        idx3 = []
        for g in groups:
            pool = group_idx[g]
            idx3.extend(rng.choice(pool, size=len(pool), replace=True).tolist())
        idx3 = np.array(idx3)
        idx4 = rng.integers(0, len(t4_units), len(t4_units))
        idx5 = rng.integers(0, len(t5_units), len(t5_units))
        for a in aliases:
            e = entries[a]
            s1 = _t1_score(t1_rows[a], idx1)
            s2 = _t2_score([t2_rows[a][s] for s in t2_seeds], idx2,
                            anchors_t2[a], *t2_meta[a])
            s3 = _t3_score(t3_rows[a], idx3, e["detail"]["T3"], anchors_t3[a])
            s4 = _t4_score(e["detail"]["T4"], idx4)
            s5 = _t5_score(e["detail"]["T5"], idx5)
            for t, v in zip(TASKS, (s1, s2, s3, s4, s5)):
                draws[a][t][b] = v
            comp_draws[a][b] = (weights["T1"] * s1 + weights["T2"] * s2
                                 + weights["T3"] * s3 + weights["T4"] * s4
                                 + weights["T5"] * s5)

    # ---------- composite CI table ----------
    comp_rows = []
    for a in aliases:
        c = comp_draws[a]
        comp_rows.append([labels[a], _f(entries[a]["composite"]["composite"]),
                           f"[{np.percentile(c, 2.5):.2f}, {np.percentile(c, 97.5):.2f}]",
                           _f(c.mean())])
    (out / "composite_ci.md").write_text(_md(
        ["Model", "Composite", "95% CI (paired bootstrap)", "Bootstrap mean"],
        comp_rows), encoding="utf-8")

    # ---------- pairwise paired-bootstrap differences ----------
    pair_rows = []
    for i in range(len(aliases)):
        for j in range(i + 1, len(aliases)):
            A, Bb = aliases[i], aliases[j]
            for task in TASKS + ["Composite"]:
                da = comp_draws[A] if task == "Composite" else draws[A][task]
                db = comp_draws[Bb] if task == "Composite" else draws[Bb][task]
                diff = da - db
                lo, hi = np.percentile(diff, 2.5), np.percentile(diff, 97.5)
                pair_rows.append([
                    f"{labels[A]} − {labels[Bb]}", task,
                    _f(diff.mean()), f"[{lo:.2f}, {hi:.2f}]",
                    f"{float((diff > 0).mean()):.3f}",
                    "yes" if lo > 0 or hi < 0 else "no",
                ])
    (out / "sensitivity_paired_ci.md").write_text(_md(
        ["Comparison", "Metric", "Mean diff", "95% CI", "P(A > B)",
         "CI excludes 0"], pair_rows), encoding="utf-8")

    # ---------- leave-one-task-out (point estimates) ----------
    loo_rows = []
    for a in aliases:
        ts = {t: float(entries[a]["task_scores"][t]) for t in TASKS}
        full = _weighted(ts, weights)
        row = [labels[a], _f(full)]
        for omit in TASKS:
            sub = {k: v for k, v in ts.items() if k != omit}
            row.append(_f(_weighted(sub, weights)))
        # T3 set to 0 (activity gate disabled on T3 => raw 0)
        row.append(_f(_weighted({**ts, "T3": 0.0}, weights)))
        loo_rows.append(row)
    (out / "sensitivity_leave_one_out.md").write_text(_md(
        ["Model", "Full"] + [f"w/o {t}" for t in TASKS] + ["T3 = 0"],
        loo_rows), encoding="utf-8")

    # ---------- activity-gate sensitivity ----------
    def pre_activity(a: str) -> Dict[str, Any]:
        e = entries[a]
        t2 = e["detail"]["T2"]
        p2 = t2["score_parts"]["parts"]
        raw2 = (40 * p2["perf"] + 20 * p2["risk"] + 15 * p2["stability"]
                + 15 * p2["compliance"] + 10 * p2["efficiency"])
        gate2 = float(t2["score_parts"]["gate"])
        t3 = e["detail"]["T3"]
        p3 = t3["score"]["parts"]
        raw3 = (35 * p3["test_perf"] + 20 * p3["robustness"] + 15 * p3["learning"]
                + 15 * p3["generalization"] + 10 * p3["integrity"] + 5 * p3["efficiency"])
        gate3 = float(t3.get("compliance_gate", 1.0))
        t3_exp = t3["test"].get("mean_exposure")
        if t3_exp is None:
            vals = [float(r.get("mean_exposure", 1.0))
                    for g in t3.get("test_groups", []) for r in g.get("rows", [])]
            t3_exp = float(np.mean(vals)) if vals else 1.0
        return {
            "T2_raw": raw2, "T2_turn": float(t2["agg"]["mean_turnover"]),
            "T2_exp": float(t2["agg"]["mean_exposure"]), "gate2": gate2,
            "T3_raw": raw3, "T3_turn": float(t3["test"]["mean_turnover"]),
            "T3_exp": float(t3_exp), "gate3": gate3,
        }

    pre = {a: pre_activity(a) for a in aliases}
    settings: List[Tuple[str, Any, Any]] = [
        ("turnover-only variant", 0.0, 0.0),
        ("tau=0.05", 0.05, 0.05),
        ("tau=0.10 (reported)", 0.10, 0.10),
        ("tau=0.20", 0.20, 0.20),
        ("tau=0.30", 0.30, 0.30),
        ("tau=0.40", 0.40, 0.40),
    ]
    act_rows = []
    act_comp_rows = []
    act_scores: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for name, tau_turn, tau_exp in settings:
        row = [name]
        comp_row = [name]
        for a in aliases:
            p = pre[a]
            if name.startswith("turnover-only"):
                act2 = max(0.0, min(1.0, p["T2_turn"] / 0.10))
                act3 = max(0.0, min(1.0, p["T3_turn"] / 0.10))
            else:
                act2 = max(0.0, min(1.0, min(p["T2_turn"] / tau_turn,
                                             p["T2_exp"] / tau_exp)))
                act3 = max(0.0, min(1.0, min(p["T3_turn"] / tau_turn,
                                             p["T3_exp"] / tau_exp)))
            s2 = p["T2_raw"] * act2 * p["gate2"]
            s3 = p["T3_raw"] * act3 * p["gate3"]
            act_scores.setdefault(a, {})[name] = (s2, s3)
            row.extend([_f(s2), _f(s3), _f(act2, 3), _f(act3, 3)])
            ts = {t: float(entries[a]["task_scores"][t]) for t in TASKS}
            ts["T2"] = s2
            ts["T3"] = s3
            comp_row.append(_f(_weighted(ts, weights)))
        act_rows.append(row)
        act_comp_rows.append(comp_row)
    headers = ["Setting"]
    for a in aliases:
        headers += [f"{labels[a]} T2", f"{labels[a]} T3", "act T2", "act T3"]
    (out / "sensitivity_activity.md").write_text(
        _md(headers, act_rows), encoding="utf-8")
    (out / "sensitivity_activity_composite.md").write_text(
        _md(["Setting"] + [labels[a] for a in aliases], act_comp_rows),
        encoding="utf-8")

    # ---------- degenerate strategy probes ----------
    probe_rows = []
    probe_json: Dict[str, Any] = {}
    if not args.no_probes:
        for frac in (0.05, 0.10, 0.20, 0.30, 0.50, 1.00):
            r3 = t3_probe(frac, k=5)
            r2 = t2_probe(frac, k=5)
            probe_json[str(frac)] = {"T3": r3, "T2": r2}
            probe_rows.append([
                f"{frac * 100:.0f}% equal-weight buy-and-hold (k=5)",
                _f(r3["exposure"], 3), _f(r3["turnover"], 2),
                _f(r3["score"]), _f(r3["activity"], 3),
                _f(r2["exposure"], 3), _f(r2["turnover"], 2),
                _f(r2["score"]), _f(r2["activity"], 3),
            ])
        (out / "sensitivity_probes.md").write_text(_md(
            ["Probe", "T3 exposure", "T3 turnover", "T3 score", "T3 activity",
             "T2 exposure", "T2 turnover", "T2 score", "T2 activity"],
            probe_rows), encoding="utf-8")

    # ---------- key numbers for the paper ----------
    summary = {
        "labels": labels,
        "composite_ci": {a: [float(np.percentile(comp_draws[a], 2.5)),
                               float(np.percentile(comp_draws[a], 97.5))]
                          for a in aliases},
        "t3_cost_drag": {a: entries[a]["detail"]["T3"]["score"].get("efficiency_value")
                          for a in aliases},
        "t3_test_exposure": {a: entries[a]["detail"]["T3"]["test"].get("mean_exposure")
                              for a in aliases},
        "activity_gate": {a: pre[a] for a in aliases},
        "probes": probe_json,
        "leave_one_out": loo_rows,
    }
    (out / "sensitivity_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[sensitivity] wrote tables to", out)
    print((out / "composite_ci.md").read_text(encoding="utf-8"))
    print((out / "sensitivity_activity_composite.md").read_text(encoding="utf-8"))
    if probe_rows:
        print((out / "sensitivity_probes.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
