#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RFB seed picker (T-010).

Builds a deterministic, balanced seed suite for the standard RFB-Env:

* ``train``  : 6 seeds (2 per dominant regime) for T3 feedback rounds.
* ``val``    : 6 seeds (2 per dominant regime) for T2 evaluation / T3 checks.
* ``test``   : 18 seeds = 3 regime groups x 6 seeds (bull / range / bear).
* ``shift``  : 2 seeds instantiated with reserved distribution-shift overrides.

Selection uses ONLY ex-ante market characteristics (dominant regime, purity,
seed order), never realized returns or strategy performance.  Candidate seeds
are a fixed contiguous block, so the suite is reproducible without cherry
picking.  All four sets are disjoint by construction.

Usage:
    python3 tools/seed_picker.py --out configs/seeds_pilot.json
    python3 tools/seed_picker.py --out - --n-candidates 110 --seed-start 1000 --quiet
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rfb.env import ENV_VERSION, MarketConfig, MarketSimulator  # noqa: E402
from rfb.env.config import news_template_hash  # noqa: E402

SCHEMA = "rfb-seeds-v1"
VERSION = "1.0.0"

REGIMES = ("bull", "range", "bear")
REGIME_INDEX = {name: i for i, name in enumerate(REGIMES)}
TEST_GROUP_NAMES = {"bull": "test_bull", "range": "test_range", "bear": "test_bear"}

# Allocation pattern for the 10 seeds selected from each dominant regime:
# 6 test + 2 train + 2 val, interleaved so the three partitions get comparable
# regime purity (test covers high, middle and lower ranks).
SLOT_PATTERN = ["test", "train", "test", "val", "test", "test", "train", "val", "test", "test"]

SHIFT_OVERRIDES = {
    "p_breaking": 2.0,
    "p_sentiment": 1.5,
    "sigma": 1.3,
    "jump_prob": 3.0,
    "flash_prob": 4.0,
}


def _regime_counts(market: Any) -> List[int]:
    return [int(x) for x in np.bincount(np.asarray(market.regime_labels), minlength=3)]


def analyze_seed(
    seed: int,
    *,
    n_stocks: int = 120,
    n_days: int = 180,
    base_config: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Generate one standard market and return ex-ante selection features."""
    kwargs: Dict[str, Any] = {"n_stocks": int(n_stocks), "n_days": int(n_days), "seed": int(seed)}
    if base_config:
        kwargs.update(base_config)
    cfg = MarketConfig(**kwargs)
    market = MarketSimulator(cfg).generate()
    counts = _regime_counts(market)
    dominant_idx = int(np.argmax(counts))
    dominant = REGIMES[dominant_idx]
    return {
        "seed": int(seed),
        "dominant_regime": dominant,
        "dominant_regime_index": dominant_idx,
        "regime_days": {"bull": counts[0], "range": counts[1], "bear": counts[2]},
        "regime_fractions": {
            name: round(counts[i] / max(1, len(market.regime_labels)), 6)
            for i, name in enumerate(REGIMES)
        },
        "dominant_purity": round(counts[dominant_idx] / max(1, len(market.regime_labels)), 6),
        "crisis_days": int(np.asarray(market.crisis_flags).sum()),
        "env_hash": str(market.env_hash),
    }


def _rank_key(row: Mapping[str, Any]) -> tuple:
    """Purity first, then fewer crisis days, then seed (never returns)."""
    return (-float(row["dominant_purity"]), int(row.get("crisis_days", 0)), int(row["seed"]))


def select_seeds(
    candidates: Sequence[Mapping[str, Any]],
    *,
    n_test_per_group: int = 6,
    n_train: int = 6,
    n_val: int = 6,
    n_shift: int = 2,
) -> Dict[str, Any]:
    """Pure selection from analyzed candidate rows.

    Raises ``ValueError`` if the candidate pool cannot fill every partition.
    """
    if n_test_per_group < 1 or n_train < 0 or n_val < 0 or n_shift < 0:
        raise ValueError("invalid selection sizes")
    if n_train % len(REGIMES) or n_val % len(REGIMES):
        raise ValueError("n_train and n_val must be divisible by 3 for regime balance")
    per_regime_train = n_train // len(REGIMES)
    per_regime_val = n_val // len(REGIMES)
    need_per_regime = n_test_per_group + per_regime_train + per_regime_val

    by_regime: Dict[str, List[Mapping[str, Any]]] = {r: [] for r in REGIMES}
    for row in candidates:
        regime = str(row.get("dominant_regime"))
        if regime in by_regime:
            by_regime[regime].append(row)
    for regime in REGIMES:
        by_regime[regime].sort(key=_rank_key)
        if len(by_regime[regime]) < need_per_regime:
            raise ValueError(
                f"not enough candidates for regime {regime!r}: "
                f"need {need_per_regime}, have {len(by_regime[regime])}"
            )

    groups: Dict[str, Dict[str, Any]] = {}
    train: List[Mapping[str, Any]] = []
    val: List[Mapping[str, Any]] = []

    for regime in REGIMES:
        chosen = list(by_regime[regime][:need_per_regime])
        test_rows: List[Mapping[str, Any]] = []
        for row, slot in zip(chosen, SLOT_PATTERN):
            if slot == "test":
                test_rows.append(row)
            elif slot == "train":
                train.append(row)
            elif slot == "val":
                val.append(row)
        assert len(test_rows) == n_test_per_group
        groups[regime] = {
            "name": TEST_GROUP_NAMES[regime],
            "regime": regime,
            "seeds": [int(r["seed"]) for r in test_rows],
            "purity": [float(r.get("dominant_purity", 0.0)) for r in test_rows],
            "env_hashes": [str(r.get("env_hash", "")) for r in test_rows],
        }

    used = {int(r["seed"]) for r in train} | {int(r["seed"]) for r in val}
    for g in groups.values():
        used.update(int(s) for s in g["seeds"])

    # Shift group: unused seeds, one bull and one bear where possible (the two
    # regimes that stress long-only strategies differently).
    shift: List[Mapping[str, Any]] = []
    shift_regimes = ["bull", "bear", "range"]
    for regime in shift_regimes:
        if len(shift) >= n_shift:
            break
        for row in by_regime[regime]:
            if int(row["seed"]) in used:
                continue
            shift.append(row)
            used.add(int(row["seed"]))
            break
    if len(shift) < n_shift:
        # Fall back to any unused seed if a regime ran out after allocation.
        for regime in REGIMES:
            for row in by_regime[regime]:
                if int(row["seed"]) in used:
                    continue
                if len(shift) >= n_shift:
                    break
                shift.append(row)
                used.add(int(row["seed"]))
            if len(shift) >= n_shift:
                break
    if len(shift) < n_shift:
        raise ValueError(f"not enough unused candidates for shift: need {n_shift}")

    test_flat = [s for regime in REGIMES for s in groups[regime]["seeds"]]
    train_sorted = sorted(int(r["seed"]) for r in train)
    val_sorted = sorted(int(r["seed"]) for r in val)
    shift_sorted = sorted(int(r["seed"]) for r in shift)
    return {
        "train": train_sorted,
        "val": val_sorted,
        "test": test_flat,
        "test_groups": [groups[r] for r in REGIMES],
        "shift": shift_sorted,
        "shift_seed_rows": [
            {"seed": int(r["seed"]), "dominant_regime": r["dominant_regime"]}
            for r in sorted(shift, key=lambda x: int(x["seed"]))
        ],
    }


def _shift_config(base: MarketConfig) -> MarketConfig:
    updates = {
        "p_breaking": base.p_breaking * SHIFT_OVERRIDES["p_breaking"],
        "p_sentiment": base.p_sentiment * SHIFT_OVERRIDES["p_sentiment"],
        "sigma": base.sigma * SHIFT_OVERRIDES["sigma"],
        "jump_prob": base.jump_prob * SHIFT_OVERRIDES["jump_prob"],
        "flash_prob": base.flash_prob * SHIFT_OVERRIDES["flash_prob"],
    }
    return MarketConfig(**{**base.__dict__, **updates})


def build_manifest(
    *,
    n_candidates: int = 300,
    seed_start: int = 1000,
    n_stocks: int = 120,
    n_days: int = 180,
    n_test_per_group: int = 6,
    n_train: int = 6,
    n_val: int = 6,
    n_shift: int = 2,
    progress: bool = False,
) -> Dict[str, Any]:
    if n_candidates < 1:
        raise ValueError("n_candidates must be positive")
    base_cfg = MarketConfig(n_stocks=int(n_stocks), n_days=int(n_days), seed=int(seed_start))
    candidates: List[Dict[str, Any]] = []
    for i in range(int(n_candidates)):
        seed = int(seed_start) + i
        if progress and i and i % 50 == 0:
            print(f"  analyzed {i}/{n_candidates} candidate seeds…", file=sys.stderr)
        candidates.append(
            analyze_seed(seed, n_stocks=n_stocks, n_days=n_days)
        )
    if progress:
        print(f"  analyzed {len(candidates)} candidate seeds", file=sys.stderr)

    picked = select_seeds(
        candidates,
        n_test_per_group=n_test_per_group,
        n_train=n_train,
        n_val=n_val,
        n_shift=n_shift,
    )

    # Verify disjointness before writing anything.
    parts = {
        "train": set(picked["train"]),
        "val": set(picked["val"]),
        "test": set(picked["test"]),
        "shift": set(picked["shift"]),
    }
    for a in parts:
        for b in parts:
            if a < b:
                overlap = parts[a] & parts[b]
                if overlap:
                    raise AssertionError(f"seed sets overlap: {a} & {b}: {sorted(overlap)}")

    by_seed = {int(c["seed"]): c for c in candidates}
    test_groups = []
    for g in picked["test_groups"]:
        rows = [by_seed[s] for s in g["seeds"]]
        test_groups.append(
            {
                "name": g["name"],
                "regime": g["regime"],
                "seeds": g["seeds"],
                "env_hashes": g["env_hashes"],
                "mean_purity": round(float(np.mean(g["purity"])), 6),
                "regime_days": {str(r["seed"]): r["regime_days"] for r in rows},
            }
        )
    all_env_hashes = {str(s): str(by_seed[s]["env_hash"]) for s in sorted(by_seed)}

    # Instantiate shift seeds under the reserved overrides to record their hash.
    shift_details = []
    for seed in picked["shift"]:
        cfg = _shift_config(
            MarketConfig(n_stocks=int(n_stocks), n_days=int(n_days), seed=int(seed))
        )
        mkt = MarketSimulator(cfg).generate()
        shift_details.append(
            {
                "seed": int(seed),
                "dominant_regime": by_seed[seed]["dominant_regime"],
                "env_hash": str(mkt.env_hash),
                "regime_days": {r: int(np.bincount(mkt.regime_labels, minlength=3)[i]) for i, r in enumerate(REGIMES)},
                "crisis_days": int(np.asarray(mkt.crisis_flags).sum()),
            }
        )

    dominant_counts = {r: sum(1 for c in candidates if c["dominant_regime"] == r) for r in REGIMES}
    manifest: Dict[str, Any] = {
        "schema": SCHEMA,
        "version": VERSION,
        "generated_by": "tools/seed_picker.py",
        "benchmark_version": "RFB-SPEC-v1.0.0",
        "env_version": ENV_VERSION,
        "purpose": {
            "train": "T3 strategy synthesis feedback rounds (6 seeds; 2 per dominant regime)",
            "val": "T2 evaluation and T3 model-selection checks (6 seeds; 2 per dominant regime; disjoint from train/test)",
            "test": "T3 held-out evaluation: 3 regime groups x 6 seeds = 18 runs",
            "test_groups": "one group per dominant regime (bull/range/bear) for worst-group robustness",
            "shift": "T3 distribution-shift group: 2 seeds with reserved overrides (not used in prompts)",
            "t2_default": "T2 standard 6-seed evaluation uses the val set unless a task-specific manifest says otherwise",
        },
        "env": {
            "preset": "standard",
            "n_stocks": int(n_stocks),
            "n_days": int(n_days),
            "window": 20,
            "base_config": {
                "sigma": base_cfg.sigma,
                "mu": base_cfg.mu,
                "bear_mu": base_cfg.bear_mu,
                "range_mu": base_cfg.range_mu,
                "p_breaking": base_cfg.p_breaking,
                "p_sentiment": base_cfg.p_sentiment,
                "jump_prob": base_cfg.jump_prob,
                "flash_prob": base_cfg.flash_prob,
            },
            "news_template_hash": news_template_hash(),
        },
        "candidate_pool": {
            "seed_start": int(seed_start),
            "n_candidates": int(n_candidates),
            "seeds": [int(seed_start) + i for i in range(int(n_candidates))],
            "note": "fixed contiguous block; no seed is added or removed based on results",
        },
        "selection": {
            "dominant_regime": "argmax of regime day counts in the generated standard market",
            "sort_key": "dominant_purity desc, crisis_days asc, seed asc (realized returns NEVER used)",
            "allocation": {
                "pattern_per_regime": SLOT_PATTERN,
                "test": f"{n_test_per_group} per regime x 3 = {n_test_per_group * 3}",
                "train": f"{n_train} total; 2 per regime",
                "val": f"{n_val} total; 2 per regime",
                "shift": f"{n_shift} unused seeds; prefer bull+bear coverage",
            },
            "disjoint_by_construction": True,
            "deterministic": True,
        },
        "seed_sets": {
            "train": picked["train"],
            "val": picked["val"],
            "test": picked["test"],
            "shift": picked["shift"],
            "test_groups": [
                {"name": g["name"], "regime": g["regime"], "seeds": g["seeds"]}
                for g in test_groups
            ],
        },
        "seeds": {
            "train": picked["train"],
            "val": picked["val"],
            "test_groups": [g["seeds"] for g in test_groups],
            "test": picked["test"],
            "shift": picked["shift"],
        },
        "test_groups": test_groups,
        "shift": {
            "seeds": picked["shift"],
            "overrides_multiplier": SHIFT_OVERRIDES,
            "overrides": {
                "p_breaking": base_cfg.p_breaking * SHIFT_OVERRIDES["p_breaking"],
                "p_sentiment": base_cfg.p_sentiment * SHIFT_OVERRIDES["p_sentiment"],
                "sigma": base_cfg.sigma * SHIFT_OVERRIDES["sigma"],
                "jump_prob": base_cfg.jump_prob * SHIFT_OVERRIDES["jump_prob"],
                "flash_prob": base_cfg.flash_prob * SHIFT_OVERRIDES["flash_prob"],
            },
            "details": shift_details,
        },
        "stats": {
            "candidates_by_dominant_regime": dominant_counts,
            "env_hashes": all_env_hashes,
        },
        "provenance": {
            "spec": "spec/01-tasks.md §RFB-T3; spec/03-scoring.md; spec/04-protocol.md",
            "env_hash_definition": "sha256(env_version‖canonical_config‖news_template_hash)[:16]",
            "notes": "Env hash includes the seed; shift hashes use reserved overrides.",
        },
    }
    return manifest


def _summary(manifest: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "schema": manifest["schema"],
        "env": {k: manifest["env"][k] for k in ("preset", "n_stocks", "n_days", "window")},
        "candidate_count": len(manifest["candidate_pool"]["seeds"]),
        "train": manifest["seed_sets"]["train"],
        "val": manifest["seed_sets"]["val"],
        "test_groups": [
            {"name": g["name"], "regime": g["regime"], "n": len(g["seeds"]), "seeds": g["seeds"]}
            for g in manifest["test_groups"]
        ],
        "shift": manifest["seed_sets"]["shift"],
        "disjoint": True,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RFB deterministic seed picker")
    parser.add_argument("--out", default=str(ROOT / "configs" / "seeds_pilot.json"))
    parser.add_argument("--n-candidates", type=int, default=300)
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--stocks", type=int, default=120)
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument("--test-per-group", type=int, default=6)
    parser.add_argument("--train", type=int, default=6)
    parser.add_argument("--val", type=int, default=6)
    parser.add_argument("--shift", type=int, default=2)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--summary", action="store_true", help="print compact summary instead of full manifest when --out -")
    args = parser.parse_args(argv)

    try:
        manifest = build_manifest(
            n_candidates=args.n_candidates,
            seed_start=args.seed_start,
            n_stocks=args.stocks,
            n_days=args.days,
            n_test_per_group=args.test_per_group,
            n_train=args.train,
            n_val=args.val,
            n_shift=args.shift,
            progress=not args.quiet,
        )
    except (ValueError, AssertionError) as exc:
        print(f"seed_picker: {exc}", file=sys.stderr)
        return 2

    text = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    if args.out == "-":
        if args.summary:
            print(json.dumps(_summary(manifest), ensure_ascii=False, indent=2))
        else:
            print(text, end="")
        return 0

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, out)
    if not args.quiet:
        print(f"wrote {out} ({len(text.encode('utf-8'))} bytes)")
        print(json.dumps(_summary(manifest), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
