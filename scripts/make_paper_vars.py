#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the T2-dependent placeholder values for the RFB paper from result runs.

Usage::
    python3 scripts/make_paper_vars.py \
        data/results/final_r2_ecnu data/results/final_r3_deepseek \
        data/results/final_r2_subq --out .tmp/paper_vars.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rfb.env.baselines import build_baseline_anchors
from rfb.env.market import EnvConfig
from rfb.scoring.composite import score_t2

ORDER = ["ecnu-plus", "deepseek-v4.1-flash", "subq-savant-1.5"]
SHORT = {"ecnu-plus": "Qwen-4-35B-A3B", "deepseek-v4.1-flash": "DeepSeek V4.1 Flash 1214",
         "subq-savant-1.5": "SubQ Savant 1.5"}


def _load(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    if p.is_dir():
        rp = p / "results.json"
        if not rp.exists():
            rp = p / "results.partial.json"
        p = rp
    return json.loads(p.read_text(encoding="utf-8"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=".tmp/paper_vars.json")
    ap.add_argument("--run-end", default=None)
    args = ap.parse_args(argv)

    results: Dict[str, dict] = {}
    for run in args.runs:
        doc = _load(run)
        for alias, e in (doc.get("results") or {}).items():
            results[alias] = e

    # baseline scores on the frozen smoke anchors (same 6 train seeds)
    seeds = json.loads((Path("data/seeds/suite_v1_seeds.json")).read_text(encoding="utf-8"))["train_seeds"]
    anchors, bm = build_baseline_anchors("smoke", seeds, EnvConfig())
    base_scores = {}
    for name, v in bm.items():
        agg = {
            "mean_total_return": v["total_return"], "mean_sharpe": v["sharpe"],
            "mean_calmar": v["calmar"], "std_total_return": v["return_std"],
            "worst_regime_ann": v["worst_regime_ann"], "mean_turnover": v["turnover"],
            "mean_exposure": 1.0, "n_soft_violations": 0, "n_hard_violations": 0,
        }
        s = score_t2(agg, anchors, tokens_per_decision=None, token_budget=8192)
        base_scores[name] = {"score": float(s["score"]), "ret": float(v["total_return"])}
    order_base = ["equal_weight", "momentum20", "random", "rule_topk"]

    rows = {}
    for alias in ORDER:
        e = results.get(alias)
        if not e:
            continue
        t2 = (e.get("detail") or {}).get("T2") or {}
        agg = t2.get("agg") or {}
        per = t2.get("per_seed") or []
        u = (e.get("task_usage") or {}).get("T2") or {}
        rows[alias] = {
            "alias": alias, "label": SHORT[alias],
            "t2": float((e.get("task_scores") or {}).get("T2", 0.0)),
            "composite": float((e.get("composite") or {}).get("composite", 0.0)),
            "mean_ret": float(agg.get("mean_total_return", 0.0)),
            "sharpe": float(agg.get("mean_sharpe", 0.0)),
            "exposure": float(agg.get("mean_exposure", 0.0)),
            "turnover": float(agg.get("mean_turnover", 0.0)),
            "tpd": float(t2.get("tokens_per_decision", 0.0)),
            "eff": float((t2.get("score_parts") or {}).get("parts", {}).get("efficiency", 0.0)),
            "gate": float((t2.get("score_parts") or {}).get("gate", 1.0)),
            "soft": int(agg.get("n_soft_violations", 0)),
            "parse_fail": int(sum(p.get("parse_failures", 0) for p in per)),
            "resolved": int(sum(p.get("n_resolved_by_index", 0) for p in per)),
            "unknown": int(sum(p.get("n_unknown_symbols", 0) for p in per)),
            "ci_low": float(((t2.get("ci") or {}).get("score") or {}).get("ci_low", 0.0)),
            "ci_high": float(((t2.get("ci") or {}).get("score") or {}).get("ci_high", 0.0)),
            "finish": u.get("finish_reasons") or {},
            "n_length": int((u.get("finish_reasons") or {}).get("length", 0)),
        }

    ecnu = rows.get("ecnu-plus", {})
    ds = rows.get("deepseek-v4.1-flash", {})
    subq = rows.get("subq-savant-1.5", {})
    eq = base_scores["equal_weight"]

    def pct(x):
        return f"{x * 100:+.2f}%"

    ordered = sorted(rows.values(), key=lambda r: -r["t2"])
    best = ordered[0] if ordered else {}
    worst = ordered[-1] if ordered else {}
    rest_txt = " and ".join(f"{r['label']} ({r['t2']:.2f})" for r in ordered[1:])

    beat_rule = [r["label"] for r in ordered if r["t2"] > base_scores["rule_topk"]["score"]]
    below_rule = [r["label"] for r in ordered if r["t2"] <= base_scores["rule_topk"]["score"]]
    if len(beat_rule) > 1:
        beat_txt = ", ".join(beat_rule[:-1]) + " and " + beat_rule[-1]
    else:
        beat_txt = "".join(beat_rule)
    rule_txt = (f"only {beat_txt} beat the rule_topk baseline "
                 f"({base_scores['rule_topk']['score']:.2f}, {pct(base_scores['rule_topk']['ret'])})")
    if below_rule:
        rule_txt += f"; {', '.join(below_rule)} scores below it"
    t2_analysis = (
        f"All three LLM traders lose money on the 40-day basic market and rank below the frozen "
        f"equal-weight baseline (T2 = {eq['score']:.2f}, mean return {pct(eq['ret'])}), "
        f"below momentum20 ({base_scores['momentum20']['score']:.2f}) and below random "
        f"({base_scores['random']['score']:.2f}); {rule_txt}. "
        f"Their turnover is an order of magnitude higher than buy-and-hold "
        f"({min(r['turnover'] for r in rows.values()):.1f}-{max(r['turnover'] for r in rows.values()):.1f} "
        f"versus {bm['equal_weight']['turnover']:.2f}), so transaction costs and drawdowns dominate. "
        f"{best['label']} has the best T2 ({best['t2']:.2f}; mean return {pct(best['mean_ret'])}, "
        f"Sharpe {best['sharpe']:.2f}, exposure {best['exposure'] * 100:.1f}%, turnover "
        f"{best['turnover']:.1f}), followed by {rest_txt}. "
        f"Per-decision token use is {ecnu['tpd']:.0f} ({ecnu['label']}), {ds['tpd']:.0f} "
        f"({ds['label']}) and {subq['tpd']:.0f} ({subq['label']}); the 8,192-token per-decision budget "
        f"gives efficiency components of {ecnu['eff']:.3f}, {ds['eff']:.3f} and {subq['eff']:.3f}. "
        f"Parse failures are {ecnu['parse_fail']}/{ds['parse_fail']}/"
        f"{subq['parse_fail']}; the parser resolved {ecnu['resolved']}/{ds['resolved']}/"
        f"{subq['resolved']} exchange-prefix slips by index. "
        + (f"SubQ Savant 1.5 had {subq['n_length']} responses truncated at the 32,768-token "
           f"completion cap (empty content, counted as parse failures). "
           if subq.get('n_length') else "")
        + (f"ECNU-Plus had {ecnu['n_length']} and DeepSeek V4.1 Flash 1214 {ds['n_length']} "
           f"truncated responses. " if (ecnu.get('n_length') or ds.get('n_length')) else "")
        + f"All three 6-seed bootstrap confidence intervals overlap ({ecnu['label']} "
        f"[{ecnu['ci_low']:.2f}, {ecnu['ci_high']:.2f}], {ds['label']} [{ds['ci_low']:.2f}, "
        f"{ds['ci_high']:.2f}], {subq['label']} [{subq['ci_low']:.2f}, {subq['ci_high']:.2f}]); "
        f"we therefore do not claim a statistically significant T2 ranking among the three models, "
        f"although the point ordering matches the mean returns."
    )

    t2_finding = (
        f"All three trail the frozen equal-weight baseline (T2 {eq['score']:.2f}, mean return "
        f"{pct(eq['ret'])}) and the 6-seed bootstrap CIs overlap, so no significant T2 ranking is "
        f"claimed; {ecnu['label']} has the highest T2 ({ecnu['t2']:.2f}, mean return "
        f"{pct(ecnu['mean_ret'])}), while {subq['label']} has the highest per-decision token use "
        f"({subq['tpd']:.0f}) and the lowest efficiency ({subq['eff']:.3f})."
    )

    run_end = args.run_end or datetime.now().strftime("%H:%M")
    out = {
        "RUN_END": run_end,
        "T2_ANALYSIS": t2_analysis,
        "T2_FINDING": t2_finding,
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                               encoding="utf-8")
    print(f"[make_paper_vars] wrote {args.out}")
    print(json.dumps({k: v for k, v in rows.items()}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
