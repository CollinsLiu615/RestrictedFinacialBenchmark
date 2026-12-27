# -*- coding: utf-8 -*-
"""rfb.env.config —— 环境配置、预设与环境哈希（规范见 spec/02-environment.md）。

确定性契约：env_hash 只依赖 (ENV_VERSION, 规范化配置, 种子, 新闻模板)。
同 hash ⇒ 同种子 ⇒ 逐字节相同的市场（tests/test_env.py 强制验证）。
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

ENV_VERSION = "1.0.0"


# ============================================================
# 板块 & 行业（继承 v4）
# ============================================================

SECTOR_LIMITS = {
    "主板": 0.10,
    "创业板": 0.20,
    "科创板": 0.20,
    "北交所": 0.30,
}

SECTOR_RATIOS = {
    "主板": 0.59,
    "创业板": 0.25,
    "科创板": 0.11,
    "北交所": 0.05,
}

INDUSTRY_NAMES = [
    "新能源", "半导体", "医药", "白酒", "地产",
    "银行", "军工", "AI算力", "消费", "券商",
]

# 10×10 行业相关矩阵（对称）
INDUSTRY_CORR = [
    [1.00, 0.65, 0.30, 0.25, 0.35, 0.20, 0.40, 0.55, 0.35, 0.25],
    [0.65, 1.00, 0.30, 0.20, 0.25, 0.15, 0.45, 0.75, 0.30, 0.30],
    [0.30, 0.30, 1.00, 0.35, 0.25, 0.25, 0.25, 0.30, 0.45, 0.20],
    [0.25, 0.20, 0.35, 1.00, 0.30, 0.35, 0.20, 0.20, 0.60, 0.30],
    [0.35, 0.25, 0.25, 0.30, 1.00, 0.60, 0.20, 0.20, 0.35, 0.40],
    [0.20, 0.15, 0.25, 0.35, 0.60, 1.00, 0.20, 0.15, 0.35, 0.80],
    [0.40, 0.45, 0.25, 0.20, 0.20, 0.20, 1.00, 0.35, 0.25, 0.25],
    [0.55, 0.75, 0.30, 0.20, 0.20, 0.15, 0.35, 1.00, 0.30, 0.25],
    [0.35, 0.30, 0.45, 0.60, 0.35, 0.35, 0.25, 0.30, 1.00, 0.35],
    [0.25, 0.30, 0.20, 0.30, 0.40, 0.80, 0.25, 0.25, 0.35, 1.00],
]

# 行业市值权重（申万一级映射，继承 v4）
INDUSTRY_WEIGHTS = {
    "半导体": 0.173, "银行": 0.115, "AI算力": 0.097, "新能源": 0.071,
    "消费": 0.060, "券商": 0.053, "医药": 0.046, "白酒": 0.028,
    "军工": 0.025, "地产": 0.025,
}


# ============================================================
# 市场配置
# ============================================================

@dataclass
class MarketConfig:
    # 规模
    n_stocks: int = 120
    n_days: int = 180
    start_price: float = 20.0
    seed: Optional[int] = 42

    # 漂移 / 波动（震荡态为基准）
    mu: float = 0.10            # 牛市年化漂移
    bear_mu: float = -0.20      # 熊市年化漂移
    range_mu: float = 0.00
    sigma: float = 0.25
    dt: float = 1.0 / 252

    # 板块 / ST
    sector_ratios: Optional[Dict[str, float]] = None
    st_ratio: float = 0.03
    st_limit: float = 0.05

    # 新闻触发概率（standard 档）
    p_policy: float = 0.12
    p_breaking: float = 0.18
    p_sentiment: float = 0.25
    p_earnings: float = 0.08

    # GARCH(1,1)
    garch_alpha: float = 0.10
    garch_beta: float = 0.85

    # 行业相关
    n_industries: int = 10
    cross_industry_corr: float = 0.35
    within_industry_corr: float = 0.55

    # 三态 regime
    bull_sigma: float = 0.20
    range_sigma: float = 0.25
    bear_sigma: float = 0.40
    regime_switch_bull: float = 0.01
    regime_switch_bear: float = 0.03

    # 黑天鹅
    jump_prob: float = 0.001
    jump_mean: float = -0.15
    jump_std: float = 0.05

    # RFB 新增：板块闪崩（偏移组放大使用）
    flash_prob: float = 0.004
    flash_magnitude: float = 0.08
    flash_reversal_days: int = 5
    flash_reversal_ratio: float = 0.5

    # RFB 新增：成交量与市场冲击
    volume_base: float = 5.0e7        # 每券日基准成交额（元）
    volume_log_std: float = 0.6
    price_impact_k: float = 0.1       # 冲击系数：impact = k·√(参与率)

    # 停牌 / 分红
    suspend_prob: float = 0.002
    dividend_prob: float = 0.005
    dividend_yield: float = 0.02

    # crisis 判定：等权市场日收益 ≤ 该值记为 crisis 日
    crisis_threshold: float = -0.02

    # 新闻：外部库（None = 内置模板生成，防污染默认）
    news_library: Optional[str] = None
    news_template_variant: int = 0

    stock_names: Optional[List[str]] = None

    # ---- 预设 ----

    @classmethod
    def from_preset(cls, name: str = "standard", **overrides: Any) -> "MarketConfig":
        """预设见 spec/02-environment.md §5；configs/env_presets.json 为同步文档。"""
        presets: Dict[str, Dict[str, Any]] = {
            "smoke":    dict(n_stocks=30,  n_days=40),
            "standard": dict(n_stocks=120, n_days=180),
            "full":     dict(n_stocks=750, n_days=252),
        }
        if name not in presets:
            raise KeyError(f"未知预设 {name!r}，可选：{list(presets)}")
        params = {**presets[name], **overrides}
        return cls(**params)


# ============================================================
# 环境哈希
# ============================================================

def canonical_config(cfg: MarketConfig) -> Dict[str, Any]:
    """可 JSON 序列化的规范配置（哈希输入之一）。"""
    d = dataclasses.asdict(cfg)
    return json.loads(json.dumps(d, sort_keys=True, default=str))


def news_template_hash() -> str:
    """新闻模板 + 槽位池的哈希（模板变更 ⇒ env_hash 变更）。"""
    from .market import NEWS_TEMPLATES, NEWS_SLOTS  # 延迟导入避免环
    templates = {f"{k[0]}|{k[1]}": v for k, v in NEWS_TEMPLATES.items()}
    blob = json.dumps({"templates": templates, "slots": NEWS_SLOTS},
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def env_hash(cfg: MarketConfig) -> str:
    """sha256(ENV_VERSION ‖ canonical_config ‖ news_template_hash)[:16]。

    种子在 canonical_config 内；外部新闻库挂载时其文件哈希并入配置
    （调用方应先把库文件摘要写入 cfg.news_library 字段或改用模板模式）。
    """
    payload = json.dumps({
        "env_version": ENV_VERSION,
        "config": canonical_config(cfg),
        "news_templates": news_template_hash(),
    }, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]