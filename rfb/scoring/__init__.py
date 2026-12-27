# -*- coding: utf-8 -*-
"""rfb.scoring —— 评分体系（规范见 spec/03-scoring.md）。

  metrics    基础指标 + 分 regime 分解 + bootstrap CI
  anchors    冻结基线锚点与绝对归一
  composite  任务分公式、合规门控、综合分
"""
from .metrics import compute_metrics, regime_decomposition, bootstrap_ci
from .anchors import AnchorSet, METRIC_DIRECTION, excess_over_market
from .composite import (
    DEFAULT_TASK_WEIGHTS, compliance_gate,
    score_t1, score_t2, score_t3, score_t4, score_t5, composite_score,
)

__all__ = [
    "compute_metrics", "regime_decomposition", "bootstrap_ci",
    "AnchorSet", "METRIC_DIRECTION", "excess_over_market",
    "DEFAULT_TASK_WEIGHTS", "compliance_gate",
    "score_t1", "score_t2", "score_t3", "score_t4", "score_t5",
    "composite_score",
]