#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Replay selected v2 strategies with the current repo code.

Writes results/legacy_audit/replay.json, which audit.py includes under
`v2.reproducibility`.  Deliberately separate from audit.py because it is slow
(6 test replays + 2 training replays; several minutes).

    python3 analysis/legacy_audit/replay_check.py
    python3 analysis/legacy_audit/replay_check.py --rounds Qwen3.8-27B:4
    python3 analysis/legacy_audit/replay_check.py --rounds grok-4.7:2 gpt-5.6-sol:2 \
        --skip-train --merge
    python3 analysis/legacy_audit/replay_check.py --timeout 60

The script is read-only w.r.t. the legacy repos: it reads strategy code,
seeds and stored results, and writes only results/legacy_audit/replay.json
(`sys.dont_write_bytecode` avoids __pycache__ under drafts/).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True  # keep the legacy repos read-only (no __pycache__)

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "drafts" / "llm-quant-trading-v2"
OUT = ROOT / "results" / "legacy_audit" / "replay.json"

DEFAULT_TEST_ROUNDS = [
    ("Qwen3.8-27B", 4),       # best-round = R3; R4 is last-valid
    ("claude-opus-5", 4),     # best-round
    ("deepseek-v4-pro", 4),   # best-round
    ("seed-2.1-turbo", 3),    # best-round (R4 is last-valid)
    ("grok-4.7", 2),          # only two independent rounds
    ("gpt-5.6-sol", 2),       # R3/R4 are copies of R2
]
DEFAULT_TRAIN_ROUNDS = [
    ("claude-opus-5", 4),
    ("Qwen3.8-27B", 4),
]


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", nargs="*", default=None,
                    help="model:round pairs for test replay (default: 6 selected rounds; empty = none)")
    ap.add_argument("--train-rounds", nargs="*", default=None,
                    help="model:round pairs for train replay (default: 2 selected rounds)")
    ap.add_argument("--skip-train", action="store_true", help="do not replay train rounds")
    ap.add_argument("--merge", action="store_true", help="update existing replay.json instead of replacing it")
    ap.add_argument("--timeout", type=float, default=None,
                    help="CodeAgent timeout in seconds (default: contest_config.STRATEGY_TIMEOUT)")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    sys.path.insert(0, str(V2 / "src"))
    sys.path.insert(0, str(V2 / "scripts"))
    import contest_config as cfg  # noqa: E402
    from code_agent import CodeAgent  # noqa: E402
    from stock_sim_v4 import MarketConfig, MarketSimulator, EnvConfig, run_backtest  # noqa: E402

    timeout = cfg.STRATEGY_TIMEOUT if args.timeout is None else args.timeout
    if args.rounds is None:
        test_rounds = DEFAULT_TEST_ROUNDS
    else:
        test_rounds = [(m, int(r)) for m, r in (x.split(":") for x in args.rounds)]
    if args.skip_train:
        train_rounds = []
    elif args.train_rounds is None:
        train_rounds = DEFAULT_TRAIN_ROUNDS
    else:
        train_rounds = [(m, int(r)) for m, r in (x.split(":") for x in args.train_rounds)]

    seeds_doc = load_json(V2 / "data" / "contest_seeds.json")
    train_seeds = [int(s) for s in seeds_doc["train_seeds"]]
    test_seeds = [int(s) for g in seeds_doc["test_seed_groups"] for s in g]
    ms = load_json(V2 / "data" / "contest_results" / "multi_round_summary.json")
    fs = load_json(V2 / "data" / "contest_results" / "final_summary.json")

    def stored_test_avg(model, rnd):
        """Return (avg, source, is_precise).  Prefer final_summary.avg_return (best-round
        rerun, full precision) over its 4-decimal `rounds` table (grok/gpt hardcodes)."""
        f = fs.get(model, {})
        if f.get("best_round") == rnd and f.get("avg_return") is not None:
            return float(f["avg_return"]), "final_summary.avg_return (best-round rerun, full precision)", True
        v = ms.get(model, {}).get(f"round{rnd}", {}).get("avg")
        if v is not None:
            return float(v), "multi_round_summary.json round avg", True
        v = f.get("rounds", {}).get(str(rnd))
        if v is not None:
            return float(v), "final_summary.rounds (4-decimal hardcode)", False
        return None, "missing", False

    def stored_train_avg(model, rnd):
        p = V2 / "data" / "contest_results" / model / f"round{rnd}.json"
        d = load_json(p)
        return float(np.mean([x["total_return"] for x in d["train_metrics"]]))

    def run_test(model, rnd):
        code = (V2 / "data" / "strategies" / model / f"round{rnd}.py").read_text(encoding="utf-8")
        rets, errors, group_avgs = [], [], []
        for group in seeds_doc["test_seed_groups"]:
            g_rets = []
            for s in group:
                mkt = MarketSimulator(MarketConfig(n_stocks=cfg.N_STOCKS, n_days=cfg.N_DAYS, seed=s)).generate()
                agent = CodeAgent(code, n_stocks=cfg.N_STOCKS, timeout=timeout)
                res = run_backtest(agent, mkt, EnvConfig(initial_cash=cfg.INITIAL_CASH))
                g_rets.append(float(res.metrics["total_return"]))
                errors.append(int(agent.n_errors))
            rets.extend(g_rets)
            group_avgs.append(float(np.mean(g_rets)))
        avg = float(np.mean(rets))
        stored, source, precise = stored_test_avg(model, rnd)
        entry = {
            "model": model,
            "round": rnd,
            "dataset": "test (18 seeds = 3 groups x 6)",
            "timeout_s": timeout,
            "n_seeds": len(rets),
            "replay_avg": round(avg, 10),
            "stored_avg": round(stored, 10) if stored is not None else None,
            "stored_source": source,
            "stored_is_full_precision": precise,
            "delta_vs_stored": round(avg - stored, 10) if stored is not None else None,
            "delta_vs_stored_pp": round((avg - stored) * 100, 4) if stored is not None else None,
            "n_seeds_exact_match": None,
            "max_abs_seed_diff": None,
            "n_errors_total": int(sum(errors)),
            "n_errors_per_seed": errors,
            "group_avgs": [round(x, 10) for x in group_avgs],
            "seed_returns": {str(s): round(r, 10) for s, r in zip(test_seeds, rets)},
        }
        # Per-seed stored comparison when test.json is the same artifact as the replayed round.
        tp = V2 / "data" / "contest_results" / model / "test.json"
        if stored is not None and tp.exists():
            t = load_json(tp)
            if t.get("avg_return") is not None and abs(t["avg_return"] - stored) <= 1e-6:
                stored_by_seed = {int(x["seed"]): float(x["total_return"]) for x in t["test_metrics"]}
                diffs = [abs(r - stored_by_seed[s]) for s, r in zip(test_seeds, rets)]
                entry["n_seeds_exact_match"] = sum(1 for d in diffs if d <= 1e-9)
                entry["max_abs_seed_diff"] = round(max(diffs), 10)
                entry["stored_source"] = "test.json (same artifact as this round)"
        return entry

    def run_train(model, rnd):
        code = (V2 / "data" / "strategies" / model / f"round{rnd}.py").read_text(encoding="utf-8")
        rets, errors = [], []
        for s in train_seeds:
            mkt = MarketSimulator(MarketConfig(n_stocks=cfg.N_STOCKS, n_days=cfg.N_DAYS, seed=s)).generate()
            agent = CodeAgent(code, n_stocks=cfg.N_STOCKS, timeout=timeout)
            res = run_backtest(agent, mkt, EnvConfig(initial_cash=cfg.INITIAL_CASH))
            rets.append(float(res.metrics["total_return"]))
            errors.append(int(agent.n_errors))
        avg = float(np.mean(rets))
        stored = stored_train_avg(model, rnd)
        return {
            "model": model,
            "round": rnd,
            "dataset": "train (6 seeds)",
            "timeout_s": timeout,
            "n_seeds": len(rets),
            "replay_avg": round(avg, 10),
            "stored_avg": round(stored, 10),
            "delta_vs_stored": round(avg - stored, 10),
            "delta_vs_stored_pp": round((avg - stored) * 100, 4),
            "n_errors_total": int(sum(errors)),
            "n_errors_per_seed": errors,
            "seed_returns": {str(s): round(r, 10) for s, r in zip(train_seeds, rets)},
        }

    if args.merge and Path(args.out).exists():
        existing = load_json(args.out)
        test_results = dict(existing.get("test", {}))
        train_results = dict(existing.get("train", {}))
        for entry in list(test_results.values()) + list(train_results.values()):
            entry.setdefault("stored_is_full_precision", True)
            entry.setdefault("max_abs_seed_diff", None)
        # Enrich older entries with per-seed comparison when test.json is the same artifact.
        for entry in test_results.values():
            tp = V2 / "data" / "contest_results" / entry["model"] / "test.json"
            stored = entry.get("stored_avg")
            if tp.exists() and stored is not None:
                t = load_json(tp)
                if t.get("avg_return") is not None and abs(t["avg_return"] - stored) <= 1e-6:
                    stored_by_seed = {int(x["seed"]): float(x["total_return"]) for x in t["test_metrics"]}
                    rets = entry.get("seed_returns", {})
                    diffs = [abs(rets[str(s)] - stored_by_seed[s]) for s in stored_by_seed
                             if str(s) in rets]
                    if diffs:
                        entry["n_seeds_exact_match"] = sum(1 for d in diffs if d <= 1e-9)
                        entry["max_abs_seed_diff"] = round(max(diffs), 10)
                        entry["stored_source"] = "test.json (same artifact as this round)"
                        entry["stored_is_full_precision"] = True
    else:
        test_results, train_results = {}, {}

    t0 = time.time()
    for model, rnd in test_rounds:
        entry = run_test(model, rnd)
        test_results[f"{model}|R{rnd}"] = entry
        print(f"[test] {model} R{rnd}: replay={entry['replay_avg']*100:+.3f}% "
              f"stored={entry['stored_avg']*100:+.3f}% ({entry['stored_source']}) "
              f"errors={entry['n_errors_total']} exact_seeds={entry['n_seeds_exact_match']} "
              f"elapsed={time.time()-t0:.1f}s", flush=True)
    for model, rnd in train_rounds:
        entry = run_train(model, rnd)
        train_results[f"{model}|R{rnd}"] = entry
        print(f"[train] {model} R{rnd}: replay={entry['replay_avg']*100:+.3f}% "
              f"stored={entry['stored_avg']*100:+.3f}% errors={entry['n_errors_total']} "
              f"elapsed={time.time()-t0:.1f}s", flush=True)

    deltas = [v["delta_vs_stored_pp"] for v in test_results.values() if v.get("delta_vs_stored_pp") is not None]
    summary = {
        "test_rounds": len(test_results),
        "train_rounds": len(train_results),
        "n_test_rounds_within_0.01pp": sum(1 for d in deltas if abs(d) <= 0.01),
        "n_test_rounds_within_0.1pp": sum(1 for d in deltas if abs(d) <= 0.1),
        "n_test_rounds_within_1pp": sum(1 for d in deltas if abs(d) <= 1.0),
        "max_abs_test_delta_pp": max(abs(d) for d in deltas) if deltas else None,
        "max_abs_train_delta_pp": max((abs(v["delta_vs_stored_pp"]) for v in train_results.values()), default=None),
        "total_errors": int(sum(v["n_errors_total"] for v in test_results.values())
                            + sum(v["n_errors_total"] for v in train_results.values())),
        "timeout_s": timeout,
        "interpretation": (
            "Some rounds reproduce exactly and others do not.  It is the same strategy code and "
            "same seeds under the current environment, so this is not a test-set-selection issue.  "
            "The Qwen R4 timeout probe (5s vs 60s) gave bit-identical averages and zero errors, so "
            "timeouts are ruled out for that round.  Likely causes are floating-point/library-version "
            "drift amplified by daily rank decisions or post-hoc edits to strategy files; the legacy "
            "repos have no usable history to decide.  Stored per-seed returns are therefore not "
            "byte-reproducible from the current checkout."),
    }
    out = {
        "script": "analysis/legacy_audit/replay_check.py",
        "method": ("Re-ran selected strategy rounds on the current repo code and data; compared with "
                   "stored averages (full precision where available).  `merge` keeps prior entries."),
        "summary": summary,
        "test": test_results,
        "train": train_results,
    }
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {outp}")


if __name__ == "__main__":
    main()
