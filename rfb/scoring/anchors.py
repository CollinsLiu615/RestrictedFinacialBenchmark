# -*- coding: utf-8 -*-
"""rfb.scoring.anchors —— 冻结基线锚点与绝对归一（spec/03-scoring.md §3）。

与 v2 相对 rank 归一的差异：锚点来自**冻结的基线策略**，与参赛模型集合无关，
因此增删模型不改变他人分数、跨 cohort/跨版本可解释（manifest 记录锚点文件哈希）。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional

# 指标方向：+1 = 越大越好；-1 = 越小越好（归一时取负）
METRIC_DIRECTION: Dict[str, int] = {
    "total_return": +1,
    "annual_return": +1,
    "sharpe": +1,
    "calmar": +1,
    "max_drawdown": +1,      # 负值，越接近 0 越好
    "win_rate": +1,
    "var_95": +1,
    "cvar_95": +1,
    "worst_day": +1,
    "volatility": -1,
    "turnover": -1,
    "cost_drag": -1,
    # 跨种子/跨轮聚合指标（锚点构建时由多种子基线算出）
    "return_std": -1,          # 跨种子收益标准差，越小越好
    "worst_regime_ann": +1,    # 最差 regime 段年化收益
    "learning_gain": +1,       # T3：R4 − R1 训练收益提升
    "overfit_gap": -1,         # T3：训练分 − 偏移组分，越小越好
}

# 归一时使用的核心指标集（任务分公式的输入）
CORE_METRICS = ("total_return", "sharpe", "calmar", "max_drawdown",
                "volatility", "turnover", "cost_drag")


class AnchorSet:
    """一组冻结锚点：每个指标记录 (worst, best) 与基线明细。"""

    def __init__(self, worst: Dict[str, float], best: Dict[str, float],
                 baselines: Optional[Dict[str, dict]] = None,
                 meta: Optional[dict] = None):
        self.worst = worst
        self.best = best
        self.baselines = baselines or {}
        self.meta = meta or {}

    # ---- 构造 ----

    @classmethod
    def from_baselines(cls, baseline_metrics: Dict[str, Dict[str, float]],
                       meta: Optional[dict] = None) -> "AnchorSet":
        """baseline_metrics: {基线名: {指标: 值}}（如 compute_baselines 的输出）。"""
        if not baseline_metrics:
            raise ValueError("锚点集不能为空：至少需要一个基线")
        metrics = sorted({m for d in baseline_metrics.values() for m in d})
        worst, best = {}, {}
        for m in metrics:
            vals = [d[m] for d in baseline_metrics.values()
                    if m in d and d[m] == d[m]]  # 去 NaN
            if not vals:
                continue
            direction = METRIC_DIRECTION.get(m, +1)
            if direction < 0:
                # 方向域：y = -x，越大越好；worst = min(y)，best = max(y)。
                vals = [-v for v in vals]
            worst[m], best[m] = min(vals), max(vals)
        return cls(worst, best, baseline_metrics, meta)

    # ---- 归一 ----

    def normalize(self, metric: str, x: float) -> float:
        """绝对归一到 [0, 1]；best==worst 退化时返回 0.5。

        负向指标（direction=-1，如 volatility/turnover）在「方向域」内比较：
        from_baselines 已将锚点取负存入 worst/best，此处对输入取负后同域计算。
        """
        if metric not in self.worst or x != x:
            return 0.5
        direction = METRIC_DIRECTION.get(metric, +1)
        v = -x if direction < 0 else x
        lo, hi = self.worst[metric], self.best[metric]   # 均已在方向域
        if hi - lo < 1e-12:
            return 0.5
        return float(min(1.0, max(0.0, (v - lo) / (hi - lo))))

    # ---- 持久化 ----

    def to_dict(self) -> dict:
        return {
            "anchor_version": 1,
            "worst": self.worst,
            "best": self.best,
            "baselines": self.baselines,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AnchorSet":
        return cls(d["worst"], d["best"], d.get("baselines", {}), d.get("meta", {}))

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
                     encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "AnchorSet":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @property
    def file_hash(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def excess_over_market(metric_value: float, baseline_metrics: Dict[str, dict],
                       market_baseline: str = "equal_weight",
                       metric: str = "total_return") -> float:
    """对基线锚的超额（「跑赢市场了吗」的直接回答）。"""
    ref = baseline_metrics.get(market_baseline, {}).get(metric)
    if ref is None:
        return float("nan")
    return metric_value - ref