# -*- coding: utf-8 -*-
"""rfb.scoring.metrics —— 基础指标、分 regime 分解、bootstrap CI。"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np


def compute_metrics(eq_curve, periods_per_year: int = 252) -> Dict[str, float]:
    """对日频权益曲线计算全套指标（spec/03-scoring.md §2）。

    eq_curve: 长度 T+1 的权益序列（含初始）。返回 dict，键见各指标注释。
    """
    eq = np.asarray(eq_curve, dtype=float)
    eq = eq[eq > 0]
    zero = {k: 0.0 for k in ("total_return", "annual_return", "volatility",
                             "sharpe", "max_drawdown", "calmar", "win_rate",
                             "var_95", "cvar_95", "worst_day")}
    if eq.size < 2:
        return zero
    rets = np.diff(eq) / eq[:-1]
    n = rets.size
    total = float(eq[-1] / eq[0] - 1.0)
    ann = float((1 + total) ** (periods_per_year / max(n, 1)) - 1.0)
    std = float(rets.std(ddof=1)) if n > 1 else 0.0
    vol = std * math.sqrt(periods_per_year)
    sharpe = float(rets.mean() / std * math.sqrt(periods_per_year)) if std > 1e-12 else 0.0
    peak = np.maximum.accumulate(eq)
    mdd = float(((eq - peak) / peak).min())
    calmar = float(ann / abs(mdd)) if mdd < -1e-9 else 0.0
    var95 = float(np.percentile(rets, 5))
    cvar95 = float(rets[rets <= var95].mean()) if np.any(rets <= var95) else var95
    return {
        "total_return": total,
        "annual_return": ann,
        "volatility": vol,
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "calmar": calmar,
        "win_rate": float((rets > 0).mean()) if n else 0.0,
        "var_95": var95,
        "cvar_95": cvar95,
        "worst_day": float(rets.min()),
    }


def regime_decomposition(eq_curve, regime_labels: Sequence[int],
                         crisis_flags: Optional[Sequence[bool]] = None,
                         periods_per_year: int = 252) -> Dict[str, dict]:
    """按 regime 标签分解权益曲线（spec/03-scoring.md §2「分 regime 分解」）。

    regime_labels[t] 是第 t 天的市场状态（0=牛 1=震荡 2=熊）；
    第 t 天（t≥1）的日收益归属于 regime_labels[t]。
    返回 {"bull"/"range"/"bear"/"crisis": {days, total_return, ann_return,
    mean_daily}}，以及 "worst_regime_ann"（各 regime 年化收益最小值）。
    """
    eq = np.asarray(eq_curve, dtype=float)
    labels = np.asarray(regime_labels)
    # 收益数 = eq 长 − 1；第 i 个收益（eq[i+1]/eq[i]）归属 labels[i+1]
    n = min(eq.size, labels.size) - 1
    if n < 1:
        return {}
    rets = eq[1:n + 1] / eq[:n] - 1.0
    names = {0: "bull", 1: "range", 2: "bear"}
    out: Dict[str, dict] = {}
    for code, name in names.items():
        mask = labels[1:n + 1] == code
        if not mask.any():
            out[name] = {"days": 0, "total_return": 0.0, "ann_return": 0.0,
                         "mean_daily": 0.0}
            continue
        seg = rets[mask]
        total = float(np.prod(1.0 + seg) - 1.0)
        ann = float((1 + total) ** (periods_per_year / max(seg.size, 1)) - 1.0) \
            if total > -1 else -1.0
        out[name] = {"days": int(seg.size), "total_return": total,
                     "ann_return": ann, "mean_daily": float(seg.mean())}
    if crisis_flags is not None:
        cf = np.asarray(crisis_flags, dtype=bool)
        take = min(cf.size, n)
        mask = np.zeros(n, dtype=bool)
        mask[:take] = cf[1:take + 1]   # rets[i]（第 i+1 天收益）↔ crisis_flags[i+1]
        seg = rets[mask] if mask.any() else np.array([])
        if seg.size:
            total = float(np.prod(1.0 + seg) - 1.0)
            out["crisis"] = {"days": int(seg.size), "total_return": total,
                             "mean_daily": float(seg.mean())}
        else:
            out["crisis"] = {"days": 0, "total_return": 0.0, "mean_daily": 0.0}
    anns = [out[k]["ann_return"] for k in ("bull", "range", "bear")
            if out.get(k, {}).get("days", 0) > 0]
    out["worst_regime_ann"] = min(anns) if anns else 0.0
    return out


def bootstrap_ci(per_seed_scores: Sequence[float], B: int = 1000,
                 seed: int = 0) -> Dict[str, float]:
    """跨种子 bootstrap 均值的 95% CI（spec/03-scoring.md §7）。

    per_seed_scores: 每个种子一个分数（如各 seed 的 total_return）。
    返回 {"mean", "ci_low", "ci_high", "n"}。
    """
    x = np.asarray(per_seed_scores, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}
    if x.size == 1:
        return {"mean": float(x[0]), "ci_low": float(x[0]),
                "ci_high": float(x[0]), "n": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(B, x.size))
    means = x[idx].mean(axis=1)
    return {
        "mean": float(x.mean()),
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)),
        "n": int(x.size),
    }