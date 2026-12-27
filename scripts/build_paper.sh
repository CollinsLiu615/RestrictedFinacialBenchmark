#!/usr/bin/env bash
# Rebuild the RFB paper (tables → figures → markdown → PDF).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .tmp
RUNS=(data/results/rfb_v1.0.0_ecnu-plus data/results/rfb_v1.0.0_deepseek-v4.1-flash data/results/rfb_v1.0.0_subq-savant-1.5)
python3 scripts/collect_results.py "${RUNS[@]}" --out docs/paper/tables
python3 scripts/sensitivity_analysis.py "${RUNS[@]}" --out docs/paper/tables
python3 scripts/make_paper_vars.py "${RUNS[@]}" --run-end "${RUN_END:-06:21}" --out .tmp/paper_vars.json
python3 scripts/make_paper_figures.py --out docs/paper/figures "${RUNS[@]}"
python3 scripts/fill_paper.py --tables docs/paper/tables "${RUNS[@]}" \
    --vars .tmp/paper_vars.json \
    --in docs/paper/RFB_paper_final.template.md \
    --out docs/paper/RFB_paper_final.md
python3 -m pip install --quiet --target .tmp/pylibs reportlab
PYTHONPATH=.tmp/pylibs python3 scripts/md_to_pdf.py \
    docs/paper/RFB_paper_final.md docs/paper/RFB_paper_final.pdf \
    --title "Restricted Financial Benchmark (RFB)"
