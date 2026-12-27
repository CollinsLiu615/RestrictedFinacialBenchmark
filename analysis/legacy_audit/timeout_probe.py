#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Timeout-sensitivity probe for one v2 strategy round.

The stored Qwen R4 test average (-24.12%) does not reproduce under the current
checkout (-23.98%).  One possible explanation is timeout-induced fallback.  This
replays the same code/markets at timeout=5s and timeout=60s and compares the
per-seed results bit-for-bit.  Writes results/legacy_audit/timeout_probe.json.

    python3 analysis/legacy_audit/timeout_probe.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "drafts" / "llm-quant-trading-v2"
OUT = ROOT / "results" / "legacy_audit" / "timeout_probe.json"
MODEL, ROUND = "Qwen3.8-27B", 4
TIMEOUTS = (5.0, 60.0)


def main():
    sys.path.insert(0, str(V2 / "src"))
    sys.path.insert(0, str(V2 / "scripts"))
    import contest_config as cfg  # noqa: E402
    from code_agent import CodeAgent  # noqa: E402
    from stock_sim_v4 import MarketConfig, MarketSimulator, EnvConfig, run_backtest  # noqa: E402

    seeds_doc = json.loads((V2 / "data" / "contest_seeds.json").read_text())
    seeds = [int(s) for g in seeds_doc["test_seed_groups"] for s in g]
    code = (V2 / "data" / "strategies" / MODEL / f"round{ROUND}.py").read_text(encoding="utf-8")

    runs = {}
    t0 = time.time()
    for to in TIMEOUTS:
        rets, errors = [], []
        for s in seeds:
            mkt = MarketSimulator(MarketConfig(n_stocks=cfg.N_STOCKS, n_days=cfg.N_DAYS, seed=s)).generate()
            agent = CodeAgent(code, n_stocks=cfg.N_STOCKS, timeout=to)
            res = run_backtest(agent, mkt, EnvConfig(initial_cash=cfg.INITIAL_CASH))
            rets.append(float(res.metrics["total_return"]))
            errors.append(int(agent.n_errors))
        runs[str(to)] = {
            "timeout_s": to,
            "avg": float(np.mean(rets)),
            "n_errors_total": int(sum(errors)),
            "n_errors_per_seed": errors,
            "seed_returns": {str(s): round(r, 10) for s, r in zip(seeds, rets)},
        }
        print(f"timeout={to}s avg={np.mean(rets)*100:+.4f}% errors={sum(errors)} "
              f"elapsed={time.time()-t0:.1f}s", flush=True)

    a, b = runs[str(TIMEOUTS[0])]["seed_returns"], runs[str(TIMEOUTS[1])]["seed_returns"]
    diffs = {k: abs(a[k] - b[k]) for k in a}
    out = {
        "script": "analysis/legacy_audit/timeout_probe.py",
        "model": MODEL,
        "round": ROUND,
        "dataset": "test (18 seeds)",
        "runs": runs,
        "bit_identical_avg": runs[str(TIMEOUTS[0])]["avg"] == runs[str(TIMEOUTS[1])]["avg"],
        "n_seeds_identical": sum(1 for d in diffs.values() if d == 0.0),
        "max_abs_seed_diff": max(diffs.values()),
        "verdict": ("timeout does not explain the replay-vs-stored gap"
                    if runs[str(TIMEOUTS[0])]["avg"] == runs[str(TIMEOUTS[1])]["avg"]
                    else "timeout changes results"),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT}; {out['verdict']}; identical seeds {out['n_seeds_identical']}/18")


if __name__ == "__main__":
    main()
