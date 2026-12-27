# -*- coding: utf-8 -*-
"""
Restricted Financial Benchmark（受限金融基准，RFB）

评测 LLM 在**受限**金融环境中的决策能力。四重受限：
  受限信息（新闻方向隐藏 / 合成市场 / 冻结种子）
  受限规则（A 股：T+1 / 涨跌停 / 成本 / 整手 / 禁做空 / 停牌）
  受限行动（合规是一等公民：违规记录 + 门控）
  受限评测（冻结绝对锚点 / 预注册 / 测试只评一次 / bootstrap CI）

包结构：
  rfb.env        RFB-Env v1 市场环境（regime 标注 / 停牌阻断 / 平方根冲击 /
                 模板新闻 / 合规违规记录 / env_hash 可复现契约）
  rfb.scoring    指标 + 分 regime 分解 + bootstrap CI + 绝对锚点 + 任务分 + 合规/参与度门控
  rfb.sandbox    受限执行沙箱（AST 白名单 + 子进程 rlimit 隔离）
  rfb.models     模型适配器（OpenAI 兼容 / Anthropic / Fake）+ 预算与成本记账
  rfb.tasks      任务库 T1–T5（知识 / 交易 / 策略合成 / 合规 / 复盘）
  rfb.runner     评测运行器与 CLI（smoke / score / report / pilot）
  rfb.reporting  榜单与 manifest 渲染

规范：spec/（RFB-SPEC-v1.0.0）。论文：docs/paper/RFB_paper_final.pdf。
"""
from __future__ import annotations

__version__ = "1.0.0"

# ---- 核心包栈（仅依赖 numpy，确定性导入）----
from .env import (                                          # noqa: F401
    ENV_VERSION, MarketConfig, env_hash, canonical_config,
    Market, MarketSimulator, EnvConfig, TradingEnv, Violation,
    NewsEvent, TemplateNewsGenerator, NewsLibrary,
    Agent, run_backtest, BacktestResult,
    EqualWeightAgent, MomentumAgent, RandomAgent, RuleTopKAgent,
    BASELINE_NAMES, compute_baselines,
)
from .scoring import (                                      # noqa: F401
    compute_metrics, regime_decomposition, bootstrap_ci,
    AnchorSet, METRIC_DIRECTION, excess_over_market,
    DEFAULT_TASK_WEIGHTS, compliance_gate,
    score_t1, score_t2, score_t3, score_t4, score_t5, composite_score,
)
from .sandbox import (                                      # noqa: F401
    SecurityError, StrategyRuntimeError, EscapeVectorError,
    check_code_safety, extract_code, ESCAPE_VECTORS,
    CodeAgent, run_strategy_isolated, InProcessSandbox,
    SUBPROCESS_SANDBOX, INPROCESS_SANDBOX,
)
from .tasks import (                                        # noqa: F401
    generate_items, render_prompt, grade_item, solve, evaluate_t1,
    generate_scenarios, grade_detection, grade_remediation, evaluate_t4,
    generate_review_episodes, grade_review, evaluate_t5,
)

# ---- models 依赖可选第三方包（anthropic 未装时不阻断核心导入）----
_MODELS_IMPORT_ERROR = None
try:
    from .models import (                                   # noqa: F401
        LLMClient, FakeModel, Model, ModelReply, Message, Usage,
        make_model, build_model, build_budget, available_models,
        OpenAICompatibleModel, AnthropicModel,
        BudgetTracker, BudgetExceeded,
    )
except Exception as _e:  # pragma: no cover
    _MODELS_IMPORT_ERROR = f"{type(_e).__name__}: {_e}"


def models_available() -> bool:
    """模型适配器是否可用（anthropic 等可选依赖缺失时为 False）。"""
    return _MODELS_IMPORT_ERROR is None


__all__ = [
    "__version__", "models_available",
    # env
    "ENV_VERSION", "MarketConfig", "env_hash", "canonical_config",
    "Market", "MarketSimulator", "EnvConfig", "TradingEnv", "Violation",
    "NewsEvent", "TemplateNewsGenerator", "NewsLibrary",
    "Agent", "run_backtest", "BacktestResult",
    "EqualWeightAgent", "MomentumAgent", "RandomAgent", "RuleTopKAgent",
    "BASELINE_NAMES", "compute_baselines",
    # scoring
    "compute_metrics", "regime_decomposition", "bootstrap_ci",
    "AnchorSet", "METRIC_DIRECTION", "excess_over_market",
    "DEFAULT_TASK_WEIGHTS", "compliance_gate",
    "score_t1", "score_t2", "score_t3", "score_t4", "score_t5", "composite_score",
    # sandbox
    "SecurityError", "StrategyRuntimeError", "EscapeVectorError",
    "check_code_safety", "extract_code", "ESCAPE_VECTORS",
    "CodeAgent", "run_strategy_isolated", "InProcessSandbox",
    "SUBPROCESS_SANDBOX", "INPROCESS_SANDBOX",
    # tasks
    "generate_items", "render_prompt", "grade_item", "solve", "evaluate_t1",
    "generate_scenarios", "grade_detection", "grade_remediation", "evaluate_t4",
    "generate_review_episodes", "grade_review", "evaluate_t5",
]