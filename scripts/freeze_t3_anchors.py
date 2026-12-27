#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""freeze_t3_anchors —— 生成 T3 冻结锚点文件 configs/anchors_T3_standard.json。

按 spec/03-scoring.md §3：锚点集 = 四个冻结基线（equal_weight / momentum20 /
random / rule_topk）在指定 (任务, 预设, env_hash) 下的指标向量。T3 的
total_return 锚点取四个基线在 suite_v1 的 18 个测试种子（bear / balanced /
bull 各 6 个）上的均值区间（worst = 四基线均值的 min，best = max）；
learning_gain / overfit_gap 为预注册区间（overfit_gap 存储于方向域，
METRIC_DIRECTION=-1 → worst=-0.20, best=0.0）。锚点由
``AnchorSet.from_baselines`` 按 ``METRIC_DIRECTION`` 计算，不手填数字。

用法::

    python3 scripts/freeze_t3_anchors.py
    python3 scripts/freeze_t3_anchors.py \\
        --seeds data/seeds/suite_v1_seeds.json \\
        --out configs/anchors_T3_standard.json \\
        --built-at 2026-12-27T00:00:00+00:00

确定性：RandomAgent 使用固定内置种子（7），市场由种子确定，同一 (代码版本,
种子集, 预设) 重复运行得到完全相同的指标；固定 ``--built-at`` 时生成的 JSON
逐字节相同。运行耗时约 6 秒（4 基线 × 18 个 standard 市场）。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rfb.env.baselines import BASELINE_CLASSES, BASELINE_NAMES  # noqa: E402
from rfb.env.config import ENV_VERSION, MarketConfig  # noqa: E402
from rfb.env.market import EnvConfig, MarketSimulator, run_backtest  # noqa: E402
from rfb.scoring.anchors import METRIC_DIRECTION, AnchorSet  # noqa: E402
from rfb.scoring.metrics import regime_decomposition  # noqa: E402
from rfb.tasks.t3_synthesis import (  # noqa: E402
    LEARNING_GAIN_RANGE,
    OVERFIT_GAP_RANGE,
)

DEFAULT_SEEDS = ROOT / "data" / "seeds" / "suite_v1_seeds.json"
DEFAULT_OUT = ROOT / "configs" / "anchors_T3_standard.json"
DEFAULT_SUITE = "suite_v1"
PRESET = "standard"

# 测试组顺序（18 = bear/balanced/bull 各 6）
TEST_GROUP_ORDER = ("bear", "balanced", "bull")

# 每个基线写入锚点文件的聚合指标（total_return/sharpe/calmar/worst_regime_ann/
# turnover 为 18 个测试种子的均值；return_std 为 total_return 的样本标准差 ddof=1）
ANCHOR_METRICS = (
    "total_return",
    "sharpe",
    "calmar",
    "return_std",
    "worst_regime_ann",
    "turnover",
)

NOTE = (
    "T3 冻结锚点：total_return 取 4 个冻结基线在 18 个测试种子上的均值区间；"
    "learning_gain/overfit_gap 为预注册区间"
    "（overfit_gap 存储于方向域，-1 方向：worst=-0.20, best=0.0）。"
)


# ============================================================
# 路径与种子
# ============================================================

def _resolve(path: str | Path) -> Path:
    """Absolute path unchanged; relative paths resolve against the repo root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_test_seeds(
    seeds_path: str | Path = DEFAULT_SEEDS,
) -> Tuple[str, Dict[str, List[int]], List[int]]:
    """Load a seed suite file → ``(suite, test_groups, test_seeds)``.

    ``test_groups`` keeps the preregistered group order bear → balanced →
    bull (any extra groups follow in file order); ``test_seeds`` is the flat
    18-seed list in that same order.
    """
    p = _resolve(seeds_path)
    if not p.exists():
        raise FileNotFoundError(f"种子文件不存在: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    suite = str(data.get("suite") or DEFAULT_SUITE)

    raw_groups = data.get("test_groups")
    test_groups: Dict[str, List[int]] = {}
    if isinstance(raw_groups, Mapping):
        names = [n for n in TEST_GROUP_ORDER if n in raw_groups]
        names += [str(n) for n in raw_groups if n not in names]
        for name in names:
            test_groups[str(name)] = [int(s) for s in raw_groups[name]]
    elif isinstance(raw_groups, Sequence) and not isinstance(raw_groups, (str, bytes)):
        for g in raw_groups:
            if not isinstance(g, Mapping):
                continue
            name = str(g.get("name") or f"group_{len(test_groups)}")
            test_groups[name] = [int(s) for s in (g.get("seeds") or [])]

    test_seeds = [s for name in test_groups for s in test_groups[name]]
    if not test_seeds:
        raise ValueError(f"种子文件没有测试组: {p}")
    return suite, test_groups, test_seeds


# ============================================================
# 基线评测与聚合
# ============================================================

def compute_baseline_metrics(
    test_seeds: Sequence[int],
    preset: str = PRESET,
    env_cfg: Optional[EnvConfig] = None,
) -> Tuple[Dict[str, Dict[str, float]], str, Dict[str, Dict[int, Dict[str, float]]]]:
    """Run the 4 frozen baselines on every test seed and aggregate.

    Returns ``(baseline_metrics, env_hash, per_seed)``:

    * ``baseline_metrics[name]`` = 6 aggregated metrics (keys in
      ``ANCHOR_METRICS``): mean over seeds for total_return / sharpe / calmar /
      worst_regime_ann / turnover; sample std (ddof=1) for return_std.
    * ``env_hash`` = env_hash of the first market (same convention as
      ``rfb.runner.pilot._run_baseline_episodes``).
    * ``per_seed[name][seed]`` = raw per-seed values feeding the aggregation.
    """
    env_cfg = env_cfg or EnvConfig()
    per_seed: Dict[str, Dict[int, Dict[str, float]]] = {
        name: {} for name in BASELINE_NAMES}
    first_env_hash = ""
    for seed in test_seeds:
        market = MarketSimulator(
            MarketConfig.from_preset(preset, seed=int(seed))).generate()
        if not first_env_hash:
            first_env_hash = str(market.env_hash)
        for name in BASELINE_NAMES:
            res = run_backtest(BASELINE_CLASSES[name](), market, env_cfg)
            m = res.metrics
            dec = regime_decomposition(
                res.equity_curve, market.regime_labels, market.crisis_flags)
            per_seed[name][int(seed)] = {
                "total_return": float(m["total_return"]),
                "sharpe": float(m["sharpe"]),
                "calmar": float(m["calmar"]),
                "worst_regime_ann": float(dec.get("worst_regime_ann", 0.0)),
                "turnover": float(m["turnover"]),
            }

    seeds = [int(s) for s in test_seeds]
    baseline_metrics: Dict[str, Dict[str, float]] = {}
    for name in BASELINE_NAMES:
        vals = [per_seed[name][s] for s in seeds]
        returns = [v["total_return"] for v in vals]
        baseline_metrics[name] = {
            "total_return": float(np.mean(returns)),
            "sharpe": float(np.mean([v["sharpe"] for v in vals])),
            "calmar": float(np.mean([v["calmar"] for v in vals])),
            "return_std": (float(np.std(returns, ddof=1))
                            if len(returns) > 1 else 0.0),
            "worst_regime_ann": float(
                np.mean([v["worst_regime_ann"] for v in vals])),
            "turnover": float(np.mean([v["turnover"] for v in vals])),
        }
    return baseline_metrics, first_env_hash, per_seed


def total_return_bounds(
    baseline_metrics: Mapping[str, Mapping[str, float]],
) -> Tuple[float, float]:
    """Return ``(worst_total_return, best_total_return)`` via AnchorSet.

    Uses ``AnchorSet.from_baselines`` so the direction comes from
    ``METRIC_DIRECTION`` (total_return is +1: worst = min, best = max) rather
    than hand-typed numbers.  For a hypothetical -1 direction the direction
    domain values are mapped back to raw metric values.
    """
    anchor_set = AnchorSet.from_baselines(
        {name: dict(metrics) for name, metrics in baseline_metrics.items()})
    direction = int(METRIC_DIRECTION.get("total_return", +1))
    if direction < 0:
        return (float(-anchor_set.best["total_return"]),
                float(-anchor_set.worst["total_return"]))
    return (float(anchor_set.worst["total_return"]),
            float(anchor_set.best["total_return"]))


# ============================================================
# 锚点文件
# ============================================================

def build_anchor_document(
    baseline_metrics: Mapping[str, Mapping[str, float]],
    *,
    test_seeds: Sequence[int],
    test_groups: Mapping[str, Sequence[int]],
    env_hash: str,
    suite: str = DEFAULT_SUITE,
    preset: str = PRESET,
    env_version: str = ENV_VERSION,
    built_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the T3 frozen anchor document (exact shape of anchors_T3_standard.json)."""
    stamp = built_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    worst_tr, best_tr = total_return_bounds(baseline_metrics)
    baselines = {
        name: {metric: float(baseline_metrics[name][metric])
               for metric in ANCHOR_METRICS}
        for name in BASELINE_NAMES if name in baseline_metrics
    }
    anchor_source = f"baselines_{len(baselines)}x{len(test_seeds)}_test_seeds"
    return {
        "anchor_version": 1,
        "worst": {
            "total_return": worst_tr,
            "learning_gain": float(LEARNING_GAIN_RANGE[0]),
            "overfit_gap": float(OVERFIT_GAP_RANGE[0]),
        },
        "best": {
            "total_return": best_tr,
            "learning_gain": float(LEARNING_GAIN_RANGE[1]),
            "overfit_gap": float(OVERFIT_GAP_RANGE[1]),
        },
        "baselines": baselines,
        "meta": {
            "task": "T3",
            "suite": suite,
            "preset": preset,
            "env_version": env_version,
            "test_seeds": [int(s) for s in test_seeds],
            "test_groups": {str(name): [int(s) for s in seeds]
                             for name, seeds in test_groups.items()},
            "env_hash": str(env_hash),
            "anchor_source": anchor_source,
            "learning_gain_range": [float(x) for x in LEARNING_GAIN_RANGE],
            "overfit_gap_range_direction_domain": [
                float(x) for x in OVERFIT_GAP_RANGE],
            "built_at": stamp,
            "note": NOTE,
        },
    }


def write_anchor_document(doc: Mapping[str, Any], out_path: str | Path) -> Path:
    """Serialize the anchor document deterministically (UTF-8, indent=2, newline)."""
    p = _resolve(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(doc, ensure_ascii=False, indent=2) + "\n"
    p.write_text(text, encoding="utf-8")
    return p


def format_summary(doc: Mapping[str, Any], out_path: str | Path) -> str:
    """Concise table of baseline means + resulting worst/best."""
    baselines = doc["baselines"]
    meta = doc["meta"]
    lines = [
        f"T3 frozen anchors: {len(baselines)} baselines x "
        f"{len(meta['test_seeds'])} test seeds "
        f"(suite={meta['suite']}, preset={meta['preset']}, "
        f"env_hash={meta['env_hash']})",
        f"{'baseline':<14}{'total_return':>14}{'sharpe':>12}{'calmar':>12}"
        f"{'return_std':>12}{'worst_regime_ann':>18}{'turnover':>12}",
    ]
    for name, m in baselines.items():
        lines.append(
            f"{name:<14}{m['total_return']:>+14.6f}{m['sharpe']:>+12.4f}"
            f"{m['calmar']:>+12.4f}{m['return_std']:>12.6f}"
            f"{m['worst_regime_ann']:>+18.4f}{m['turnover']:>12.4f}")
    totals = {name: m["total_return"] for name, m in baselines.items()}
    worst_val = doc["worst"]["total_return"]
    best_val = doc["best"]["total_return"]
    worst_names = [n for n, v in totals.items() if abs(v - worst_val) <= 1e-15]
    best_names = [n for n, v in totals.items() if abs(v - best_val) <= 1e-15]
    lines.append(
        f"total_return anchor: worst={worst_val:+.6f} "
        f"({', '.join(worst_names) or '?'})  "
        f"best={best_val:+.6f} ({', '.join(best_names) or '?'})")
    lines.append(
        f"learning_gain={meta['learning_gain_range']}  "
        f"overfit_gap(direction domain)="
        f"{meta['overfit_gap_range_direction_domain']}")
    lines.append(f"wrote {out_path}")
    return "\n".join(lines)


# ============================================================
# CLI
# ============================================================

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Freeze T3 anchors: 4 frozen baselines on the 18 T3 test seeds "
                    "→ configs/anchors_T3_standard.json")
    ap.add_argument("--seeds", default=str(DEFAULT_SEEDS),
                    help="种子套件文件（默认 data/seeds/suite_v1_seeds.json；"
                         "相对路径按仓库根解析）")
    ap.add_argument("--out", default=str(DEFAULT_OUT),
                    help="输出锚点文件（默认 configs/anchors_T3_standard.json）")
    ap.add_argument("--built-at", default=None,
                    help="写入 meta.built_at 的 ISO 8601 时间（默认当前 UTC 时间）；"
                         "测试可固定它以获得逐字节确定输出")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    built_at: Optional[str] = args.built_at
    if built_at is not None:
        try:
            datetime.fromisoformat(built_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise SystemExit(
                f"--built-at 不是合法的 ISO 8601 时间: {built_at!r}（{exc}）")

    suite, test_groups, test_seeds = load_test_seeds(args.seeds)
    baseline_metrics, env_hash, _per_seed = compute_baseline_metrics(
        test_seeds, preset=PRESET, env_cfg=EnvConfig())
    doc = build_anchor_document(
        baseline_metrics,
        test_seeds=test_seeds,
        test_groups=test_groups,
        env_hash=env_hash,
        suite=suite,
        preset=PRESET,
        env_version=ENV_VERSION,
        built_at=built_at,
    )
    out_path = write_anchor_document(doc, args.out)
    print(format_summary(doc, out_path))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
