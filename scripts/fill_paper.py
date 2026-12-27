#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fill the RFB paper placeholders from collected result tables and run data.

Usage::
    python3 scripts/collect_results.py \
        data/results/final_r2_ecnu data/results/final_r3_deepseek \
        data/results/final_r2_subq --out docs/paper/tables
    python3 scripts/fill_paper.py --tables docs/paper/tables \
        data/results/final_r2_ecnu data/results/final_r3_deepseek \
        data/results/final_r2_subq \
        --vars .tmp/paper_vars.json \
        --in docs/paper/RFB_paper_final.md --out docs/paper/RFB_paper_final.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

TABLE_MAP = {
    "{{MAIN_TABLE}}": "main_paper.md",
    "{{CI_TABLE}}": "ci_paper.md",
    "{{T1_TABLE}}": "t1_paper.md",
    "{{T1_CAT_TABLE}}": "t1_cat_paper.md",
    "{{T2_TABLE}}": "t2_paper.md",
    "{{T2_SEED_TABLE}}": "t2_seeds_paper.md",
    "{{T3_TABLE}}": "t3_paper.md",
    "{{T3_CURVE_TABLE}}": "t3_curve_paper.md",
    "{{T4_TABLE}}": "t4_paper.md",
    "{{T4_RULE_MATRIX}}": "t4_rule_matrix_paper.md",
    "{{T5_TABLE}}": "t5_paper.md",
    "{{T5_TRAP_MATRIX}}": "t5_trap_matrix_paper.md",
    "{{USAGE_TABLE}}": "usage_paper.md",
    "{{TASK_USAGE_TABLE}}": "task_usage_paper.md",
    "{{COMPOSITE_CI_TABLE}}": "composite_ci.md",
    "{{LOO_TABLE}}": "sensitivity_leave_one_out.md",
    "{{ACTIVITY_TABLE}}": "sensitivity_activity.md",
    "{{ACTIVITY_COMP_TABLE}}": "sensitivity_activity_composite.md",
    "{{PROBE_TABLE}}": "sensitivity_probes.md",
    "{{PAIRED_TABLE}}": "sensitivity_paired_ci.md",
}

ALIAS_TAGS = {
    "ecnu-plus": "QWEN",
    "deepseek-v4.1-flash": "DEEPSEEK",
    "subq-savant-1.5": "SUBQ",
}


def _load_run(path: str | Path) -> Dict[str, Any]:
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
    ap.add_argument("--tables", required=True)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vars", default=None,
                    help="JSON file with extra placeholder values (T2_ANALYSIS, T2_FINDING, RUN_END, ...)")
    args = ap.parse_args(argv)

    md = Path(args.inp).read_text(encoding="utf-8")
    tables_dir = Path(args.tables)
    for ph, fname in TABLE_MAP.items():
        f = tables_dir / fname
        if not f.exists():
            raise SystemExit(f"missing table {f}")
        md = md.replace(ph, f.read_text(encoding="utf-8").strip())

    results: Dict[str, dict] = {}
    for run in args.runs:
        doc = _load_run(run)
        for alias, e in (doc.get("results") or {}).items():
            results[alias] = e

    values: Dict[str, str] = {}
    for alias, tag in ALIAS_TAGS.items():
        e = results.get(alias)
        if not e:
            continue
        ts = e.get("task_scores") or {}
        for task in ("T1", "T2", "T3", "T4", "T5"):
            if task in ts:
                values[f"{{{{{task}_{tag}}}}}"] = f"{float(ts[task]):.2f}"
        comp = (e.get("composite") or {}).get("composite")
        if comp is not None:
            values[f"{{{{COMP_{tag}}}}}"] = f"{float(comp):.2f}"
    if args.vars:
        extra = json.loads(Path(args.vars).read_text(encoding="utf-8"))
        for k, v in extra.items():
            key = k if k.startswith("{{") else f"{{{{{k}}}}}"
            values[key] = str(v)

    for k, v in values.items():
        md = md.replace(k, v)

    leftover = sorted({t for t in md.split() if t.startswith("{{") and t.endswith("}}")})
    Path(args.out).write_text(md, encoding="utf-8")
    print(f"[fill_paper] wrote {args.out} ({len(md)} chars)")
    if leftover:
        print(f"[fill_paper] WARNING leftover placeholders: {leftover}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
