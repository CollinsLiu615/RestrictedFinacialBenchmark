# -*- coding: utf-8 -*-
"""rfb.runner.seed_picker —— T-010 种子平衡选择器（spec/01-tasks.md T3、spec/02 §5）。

用途：为套件 v1 选出**regime 平衡**的种子集合——训练种子取「典型市场」，
测试组分 bear 主导 / balanced / bull 主导三组，偏移组复用 bear 组种子 +
held-out 参数扰动（p_breaking×2, p_sentiment×1.5, sigma×1.3, jump_prob×3,
flash_prob×4；评测时实例化并计入该组 env_hash）。

确定性：候选池固定（默认 1000–1059），选择按 (profile, seed) 排序，无随机性。
产物：data/seeds/suite_v1_seeds.json（含每个候选的 regime 画像，供 manifest 引用）。
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..env.config import MarketConfig
from ..env.market import MarketSimulator

# 偏移组参数倍率（spec/02-environment.md §5；评测时乘到基础 config 上）
SHIFT_OVERRIDES: Dict[str, float] = {
    "p_breaking": 2.0,
    "p_sentiment": 1.5,
    "sigma": 1.3,
    "jump_prob": 3.0,
    "flash_prob": 4.0,
}

DEFAULT_POOL = (1000, 1060)


def market_profile(cfg: MarketConfig) -> dict:
    """模拟一个市场并提取 regime 画像（选种子的依据）。"""
    mkt = MarketSimulator(cfg).generate()
    labels = np.asarray(mkt.regime_labels)
    rets = mkt.prices[1:] / mkt.prices[:-1] - 1.0
    return {
        "seed": int(cfg.seed),
        "bear_frac": float((labels == 2).mean()),
        "bull_frac": float((labels == 0).mean()),
        "crisis_frac": float(np.asarray(mkt.crisis_flags).mean()),
        "vol": float(rets.std() * math.sqrt(252)),
        "n_events": int(len(mkt.events)),
        "env_hash": mkt.env_hash,
    }


def _slice_take(profiles: List[dict], lo: int, hi: int, k: int) -> List[int]:
    """在排序后的画像切片 [lo, hi) 中均匀取 k 个种子（确定性）。"""
    seg = profiles[lo:hi]
    if not seg:
        return []
    idx = np.linspace(0, len(seg) - 1, num=min(k, len(seg))).round().astype(int)
    return [seg[i]["seed"] for i in sorted(set(idx.tolist()))]


def pick_seeds(preset: str = "standard",
               pool: Tuple[int, int] = DEFAULT_POOL,
               n_train: int = 6, n_groups: int = 3, group_size: int = 6,
               n_shift: Optional[int] = None,
               verbose: bool = False) -> dict:
    """返回 suite_v1_seeds 结构（dict，可 json 序列化）。"""
    t0 = time.time()
    profiles: List[dict] = []
    for s in range(pool[0], pool[1]):
        profiles.append(market_profile(MarketConfig.from_preset(preset, seed=s)))
        if verbose:
            print(f"  profile seed={s} bear={profiles[-1]['bear_frac']:.2f} "
                  f"crisis={profiles[-1]['crisis_frac']:.2f}")
    # 按 bear 占比排序（平手按 seed，保证确定性）
    by_bear = sorted(profiles, key=lambda p: (p["bear_frac"], p["seed"]))
    n = len(by_bear)
    third = max(1, n // 3)
    bear_pool = by_bear[:third]                    # bear 主导（前 1/3）
    balanced_pool = by_bear[third:2 * third]       # 均衡（中 1/3）
    bull_pool = by_bear[2 * third:]                # bull 主导（后 1/3）

    # 训练种子：均衡池中靠近「中位画像」的 n_train 个（典型市场）
    med_bear = float(np.median([p["bear_frac"] for p in balanced_pool]))
    med_crisis = float(np.median([p["crisis_frac"] for p in balanced_pool]))
    train_sorted = sorted(
        balanced_pool,
        key=lambda p: (abs(p["bear_frac"] - med_bear) + abs(p["crisis_frac"] - med_crisis),
                       p["seed"]))
    train_seeds = sorted(p["seed"] for p in train_sorted[:n_train])

    # 测试组与训练种子**零重叠**（T3 过拟合度量依赖 train/test 分离）：
    # balanced 组从剔除训练种子后的均衡池取；bear/bull 组本就在不同切片。
    train_set = set(train_seeds)
    balanced_test_pool = [p for p in balanced_pool if p["seed"] not in train_set]
    test_groups = {
        "bear": _slice_take(bear_pool, 0, len(bear_pool), group_size),
        "balanced": _slice_take(balanced_test_pool, 0, len(balanced_test_pool),
                                group_size),
        "bull": _slice_take(bull_pool, 0, len(bull_pool), group_size),
    }
    for g in test_groups:
        test_groups[g] = sorted(test_groups[g])
    # 防御：任何组与训练种子重叠都视为选择器 bug
    overlap = train_set & {s for g in test_groups.values() for s in g}
    if overlap:
        raise RuntimeError(f"种子泄漏：train/test 重叠 {sorted(overlap)}")
    if n_groups == 2:  # 容错：只要两组时去掉 balanced
        test_groups = {"bear": test_groups["bear"], "bull": test_groups["bull"]}

    # 偏移组独立于 train/test：从 bear 池未用种子里取（避免与测试组同种子）。
    used = train_set | {s for g in test_groups.values() for s in g}
    shift_pool = [p for p in bear_pool if p["seed"] not in used]
    shift_seeds = _slice_take(shift_pool, 0, len(shift_pool),
                              n_shift if n_shift is not None else 2)

    return {
        "suite": "suite_v1",
        "preset": preset,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "candidate_pool": [pool[0], pool[1]],
        "picker_version": "1.0.0",
        "train_seeds": train_seeds,
        "test_groups": test_groups,
        "shift_group": {"seeds": shift_seeds, "overrides": dict(SHIFT_OVERRIDES)},
        "profiles": {str(p["seed"]): p for p in profiles},
        "elapsed_sec": round(time.time() - t0, 1),
    }


def save_seeds(suite: dict, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(suite, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def apply_shift_overrides(base: MarketConfig, overrides: Dict[str, float]) -> MarketConfig:
    """偏移组 config：基础预设 × 倍率（评测时调用，env_hash 随之变化）。"""
    import dataclasses
    updates = {k: getattr(base, k) * v for k, v in overrides.items()
               if hasattr(base, k)}
    return dataclasses.replace(base, **updates)