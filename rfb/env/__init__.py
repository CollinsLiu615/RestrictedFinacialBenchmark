# -*- coding: utf-8 -*-
"""rfb.env —— RFB-Env v1 市场环境（规范见 spec/02-environment.md）。"""
from .config import ENV_VERSION, MarketConfig, env_hash, canonical_config
from .market import (
    Market, MarketSimulator, EnvConfig, TradingEnv, Violation,
    NewsEvent, TemplateNewsGenerator, NewsLibrary,
    Agent, run_backtest, BacktestResult,
)
from .baselines import (
    EqualWeightAgent, MomentumAgent, RandomAgent, RuleTopKAgent,
    BASELINE_NAMES, compute_baselines,
)

__all__ = [
    "ENV_VERSION", "MarketConfig", "env_hash", "canonical_config",
    "Market", "MarketSimulator", "EnvConfig", "TradingEnv", "Violation",
    "NewsEvent", "TemplateNewsGenerator", "NewsLibrary",
    "Agent", "run_backtest", "BacktestResult",
    "EqualWeightAgent", "MomentumAgent", "RandomAgent", "RuleTopKAgent",
    "BASELINE_NAMES", "compute_baselines",
]