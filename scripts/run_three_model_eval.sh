#!/usr/bin/env bash
# Reproducible three-model RFB evaluation (basic run).
#
# Usage:
#   scripts/run_three_model_eval.sh [tag] [t2_preset] [tasks...]
#
# Defaults:
#   tag       = basic
#   t2_preset = smoke   (30 stocks × 40 trading days; see docs/FINAL_EVAL.md)
#   tasks     = T3 first, then T1 T4 T5 T2 merged with the T3 run
#
# API keys are read from api-Key/Key.txt into environment variables only
# (never printed, never written to configs or results).
set -euo pipefail
cd "$(dirname "$0")/.."

TAG="${1:-basic}"
T2_PRESET="${2:-smoke}"
ROUND_TASKS="${3:-T3}"
REST_TASKS="${4:-T1 T4 T5 T2}"
WORKERS="${WORKERS:-4}"
T2_WORKERS="${T2_WORKERS:-6}"

MODELS=("ecnu-plus" "deepseek-v4.1-flash" "subq-savant-1.5")
short_name() {
  case "$1" in
    ecnu-plus) echo "ecnu" ;;
    deepseek-v4.1-flash) echo "deepseek" ;;
    subq-savant-1.5) echo "subq" ;;
    *) echo "$1" ;;
  esac
}

mkdir -p .tmp
echo "[eval] tag=$TAG t2_preset=$T2_PRESET round_tasks='$ROUND_TASKS' rest_tasks='$REST_TASKS'"

# Phase 1: T3 (slow code generation) for each model in parallel.
pids=()
for alias in "${MODELS[@]}"; do
  s="$(short_name "$alias")"
  log=".tmp/eval_${TAG}_t3_${s}.log"
  echo "[eval] phase1 $alias ($s) -> $log"
  python3 -m rfb.runner.cli score --key-file api-Key/Key.txt \
    --model "$alias" --tasks $ROUND_TASKS \
    --run-id "eval_${TAG}_t3_${s}" > "$log" 2>&1 &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid" || echo "[eval] phase1 pid $pid exited non-zero"; done

# Phase 2: remaining tasks merged with the T3 run.
pids=()
for alias in "${MODELS[@]}"; do
  s="$(short_name "$alias")"
  log=".tmp/eval_${TAG}_${s}.log"
  echo "[eval] phase2 $alias ($s) -> $log"
  python3 -m rfb.runner.cli score --key-file api-Key/Key.txt \
    --model "$alias" --tasks $REST_TASKS \
    --merge-from "data/results/eval_${TAG}_t3_${s}" \
    --t2-preset "$T2_PRESET" --workers "$WORKERS" --t2-workers "$T2_WORKERS" \
    --run-id "eval_${TAG}_${s}" > "$log" 2>&1 &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid" || echo "[eval] phase2 pid $pid exited non-zero"; done

echo "[eval] all model runs finished; aggregating report"
python3 -m rfb.runner.cli report
echo "[eval] done. See data/results/eval_${TAG}_*/ and data/results/leaderboard_all.md"
