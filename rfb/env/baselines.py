# -*- coding: utf-8 -*-
"""rfb.env.baselines —— 基线策略（绝对锚点的来源，spec/02-environment.md §6）。

四个冻结基线：
  equal_weight  首日等权买入持有（市场锚 β）
  momentum20    20 日动量为正的券等权，否则空仓（简单择时锚）
  random        每日随机权重（下界锚，含成本拖累）
  rule_topk     每日动量 Top-K（K=N/10）等权（参考策略锚，「合格线」）

锚点指标向量按 (任务, 预设, env_hash) 冻结于 configs/anchors_*.json。
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .market import Agent, Market, EnvConfig, run_backtest

BASELINE_NAMES = ["equal_weight", "momentum20", "random", "rule_topk"]


class EqualWeightAgent(Agent):
    """首日等权买入全部股票；之后返回 None（不操作 = 真实持有）。

    注意：草稿 v4 的 BuyAndHoldAgent 在首日之后返回全零向量，被环境解释为
    「目标仓位 0」而次日清仓 —— RFB 修复为 None（持仓维持）语义。
    """

    def __init__(self):
        self._done = False

    def reset(self):
        self._done = False

    def act(self, obs):
        if self._done:
            return None
        self._done = True
        return np.ones(obs["n_stocks"]) / obs["n_stocks"]


class MomentumAgent(Agent):
    """window 日动量为正的券等权；全为非正则空仓。"""

    def __init__(self, window: int = 20):
        self.window = window

    def act(self, obs):
        n = obs["n_stocks"]
        p = obs["prices"]
        if p.shape[0] < 2:
            return np.zeros(n)
        h = p[-min(self.window, p.shape[0]):]
        ret = h[-1] / np.where(h[0] > 0, h[0], 1e-9) - 1.0
        sig = (ret > 0).astype(float)
        return sig / sig.sum() if sig.sum() > 0 else np.zeros(n)


class RandomAgent(Agent):
    """每日独立随机权重（单纯形）。"""

    def __init__(self, seed: Optional[int] = 7):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        pass

    def act(self, obs):
        w = self.rng.random(obs["n_stocks"])
        s = w.sum()
        return w / s if s > 0 else w


class RuleTopKAgent(Agent):
    """每日动量 Top-K（K = max(1, N//10)）等权 —— 「合格线」参考策略。"""

    def __init__(self, k_divisor: int = 10):
        self.k_divisor = k_divisor

    def act(self, obs):
        n = obs["n_stocks"]
        p = obs["prices"]
        if p.shape[0] < 2:
            return np.zeros(n)
        h = p[-min(20, p.shape[0]):]
        ret = h[-1] / np.where(h[0] > 0, h[0], 1e-9) - 1.0
        k = max(1, n // self.k_divisor)
        top = np.argsort(-ret)[:k]
        w = np.zeros(n)
        w[top] = 1.0 / k
        return w


BASELINE_CLASSES = {
    "equal_weight": EqualWeightAgent,
    "momentum20": MomentumAgent,
    "random": RandomAgent,
    "rule_topk": RuleTopKAgent,
}


def compute_baselines(market: Market,
                      env_cfg: Optional[EnvConfig] = None,
                      names: Optional[List[str]] = None) -> Dict[str, dict]:
    """在给定市场上跑全部基线，返回 {baseline_name: metrics}。"""
    names = names or BASELINE_NAMES
    out: Dict[str, dict] = {}
    for name in names:
        agent = BASELINE_CLASSES[name]()
        res = run_backtest(agent, market, env_cfg)
        m = dict(res.metrics)
        m.pop("violations", None)  # 基线的违规不计入其锚点
        out[name] = m
    return out


def build_baseline_anchors(preset: str, seeds: List[int],
                           env_cfg: Optional[EnvConfig] = None,
                           names: Optional[List[str]] = None,
                           meta: Optional[dict] = None):
    """跨多种子跑全部基线 → 冻结锚点集（spec/03-scoring.md §3）。

    聚合口径：每个基线取跨种子均值；另加两个聚合指标供 T2/T3 稳定性项归一：
      return_std      跨种子 total_return 标准差（方向 -1）
      worst_regime_ann 各种子「最差 regime 段年化」的均值（方向 +1）
    返回 (AnchorSet, baseline_metrics)。确定性：同版本+同种子集 → 同锚点。
    """
    from ..scoring.anchors import AnchorSet
    from ..scoring.metrics import regime_decomposition
    from .config import MarketConfig, ENV_VERSION
    from .market import MarketSimulator

    names = names or BASELINE_NAMES
    per_seed: Dict[str, Dict[int, dict]] = {n: {} for n in names}
    for seed in seeds:
        cfg = MarketConfig.from_preset(preset, seed=int(seed))
        mkt = MarketSimulator(cfg).generate()
        for name in names:
            res = run_backtest(BASELINE_CLASSES[name](), mkt, env_cfg)
            m = {k: v for k, v in res.metrics.items() if k != "violations"}
            rd = regime_decomposition(res.equity_curve, mkt.regime_labels,
                                      mkt.crisis_flags)
            m["worst_regime_ann"] = float(rd.get("worst_regime_ann", 0.0))
            per_seed[name][int(seed)] = m
    baseline_metrics: Dict[str, dict] = {}
    for name, per in per_seed.items():
        vals = list(per.values())
        if not vals:
            continue
        agg = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
        agg["return_std"] = (float(np.std([v["total_return"] for v in vals], ddof=1))
                             if len(vals) > 1 else 0.0)
        baseline_metrics[name] = agg
    meta = meta if meta is not None else {
        "preset": preset,
        "seeds": [int(s) for s in seeds],
        "env_version": ENV_VERSION,
        "builder": "rfb.env.baselines.build_baseline_anchors",
    }
    return AnchorSet.from_baselines(baseline_metrics, meta=meta), baseline_metrics