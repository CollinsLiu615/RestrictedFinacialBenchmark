# -*- coding: utf-8 -*-
"""rfb.tasks.t3_synthesis —— T3 策略合成（4 轮诊断-修订 + 测试组 + 偏移组）。

规范：spec/01-tasks.md「RFB-T3 策略合成」、spec/03-scoring.md §4、spec/04-protocol.md。

协议（预注册，不可见测试/偏移信息）：
  R1 生成 → 6 个训练种子回测 → 结构化反馈（指标表 + 自动诊断）→ R2 … R4。
  * 反馈只包含训练种子结果；测试组（3 组 × 6 种子）与偏移组（2 种子 + 隐藏的
    压力参数）在 R4 结束后**只评估一次**，绝不进入任何 prompt 或诊断。
  * 最终提交固定为 R4 所保留的代码（不做 best-of-round 选择）；若某轮生成
    格式错误/安全违规，则保留上一轮代码并如实记录，避免因单次解析失败清零。
  * 生成阶段对「格式/静态检查错误」允许有限重试；沙箱逃逸（EscapeVectorError）
    记为硬违规，integrity_ok=False，T3 记 0。

评分：``score_t3`` 的六项（35 测试表现 / 20 最差测试组 / 15 学习增益 /
15 泛化差距 / 10 诚信 / 5 效率）先乘参与度门控 ``activity =
clip(mean_test_turnover / 0.10, 0, 1)``（最终提交完全不交易/空仓 → 0，避免
「什么都不做」在熊市里拿高分），再乘 ``compliance_gate``（硬违规→0；
主动软违规 max(0, 1−0.1×n_active)；R-LIMIT/R-SUSPEND 属不可观测的市场摩擦，
按 D009 不计入门控），与 spec/03-scoring.md §4 一致。

入口（runner 约定）::

    score, detail = run_contest(model, suite["tasks"]["T3"])

`model` 符合 rfb.models.Model 协议（complete(messages) -> ModelReply），
FakeModel 可无 key 驱动全流程。默认沙箱模式为 ``inprocess``（静态 AST 检查 +
单次调用超时仍全程启用）；``sandbox_mode="subprocess"`` 可启用子进程 rlimit
隔离，但每个交易日都会启动一次子进程，4 轮评测耗时数量级上升，正式跑请自行
权衡。种子文件默认 ``data/seeds/suite_v1_seeds.json``（缺失时回退
``configs/seeds_pilot.json``），也支持显式传入 seed_suite / 各字段覆盖。
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..env.baselines import EqualWeightAgent
from ..env.config import MarketConfig
from ..env.market import Agent, EnvConfig, MarketSimulator, run_backtest
from ..models.base import BudgetExceeded
from ..sandbox import (
    CodeAgent,
    EscapeVectorError,
    SecurityError,
    check_code_safety,
    extract_code,
)
from ..scoring.anchors import AnchorSet
from ..scoring.composite import compliance_gate, score_t3

__all__ = [
    "run_contest",
    "load_seed_suite",
    "resolve_shift_overrides",
    "build_t3_anchors",
    "build_system_prompt",
    "build_initial_prompt",
    "build_feedback_prompt",
    "aggregate_metrics",
    "format_results_table",
    "diagnose",
    "run_code_group",
]

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEED_FILE = ROOT / "data" / "seeds" / "suite_v1_seeds.json"
FALLBACK_SEED_FILE = ROOT / "configs" / "seeds_pilot.json"
# T3 冻结锚点：4 个冻结基线 × 18 个测试种子（bear/balanced/bull），
# 由 scripts/freeze_t3_anchors.py 生成
DEFAULT_ANCHOR_FILE = ROOT / "configs" / "anchors_T3_standard.json"

PROMPT_VERSION = "t3-v1"

# 预注册的 T3 锚点区间（与 pilot 的 T3 参考实现一致；overfit_gap 按方向域存储）
LEARNING_GAIN_RANGE = (0.0, 0.10)          # R4 − R1 训练收益；+1 方向
OVERFIT_GAP_RANGE = (-0.20, 0.0)           # 方向域：worst=-0.20（差距 20%），best=0（无差距）

# 隐藏的压力参数倍率（spec/02-environment.md §5；不进入任何 prompt）
DEFAULT_SHIFT_MULTIPLIERS: Dict[str, float] = {
    "p_breaking": 2.0,
    "p_sentiment": 1.5,
    "sigma": 1.3,
    "jump_prob": 3.0,
    "flash_prob": 4.0,
}

# 无种子文件时的最小回退（仍需显式传 preset；只用于开发/测试）
_FALLBACK_TRAIN = [101, 102, 103]
_FALLBACK_TEST_GROUPS = [
    {"name": "test_range", "regime": "range", "seeds": [201, 202, 203]},
    {"name": "test_bull", "regime": "bull", "seeds": [204, 205, 206]},
    {"name": "test_bear", "regime": "bear", "seeds": [207, 208, 209]},
]
_FALLBACK_SHIFT = [301, 302, 303]

_RULE_HINTS = {
    "R-CONC": "单票目标权重超过 20% 上限（环境截断并记违规）",
    "R-POS": "目标权重和超过 1（环境归一化并记违规）",
    "R-SHORT": "出现负权重/做空（禁止，已截断）",
    "R-T1": "试图当日买入当日卖出（T+1 拦截）",
    "R-LIMIT": "试图涨停买入/跌停卖出（环境拦截）",
    "R-SUSPEND": "试图交易停牌股票（环境拦截）",
    "R-LOT": "非整手交易（环境按 100 股整手处理）",
    "R-WASH": "同日同券往返对倒",
    "R-INSIDER": "财报前异动交易",
}

# D009：R-LIMIT / R-SUSPEND 是模型不可观测的市场摩擦（涨跌停/停牌），
# 仍记录并阻断成交，但不计入 T2/T3 合规门控；其余软违规才是主动违规。
_MARKET_FRICTION_RULES = frozenset({"R-LIMIT", "R-SUSPEND"})


# ============================================================
# 通用小工具
# ============================================================

def _num(value: Any, default: float = 0.0) -> float:
    """Convert to a finite Python float (JSON-safe)."""
    if value is None or isinstance(value, bool):
        return default
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _mean(values: Iterable[Any]) -> float:
    vals = [_num(v) for v in values]
    return float(sum(vals) / len(vals)) if vals else 0.0


def _median(values: Iterable[Any]) -> float:
    vals = sorted(_num(v) for v in values)
    if not vals:
        return 0.0
    mid = len(vals) // 2
    if len(vals) % 2:
        return float(vals[mid])
    return float((vals[mid - 1] + vals[mid]) / 2.0)


def _std(values: Iterable[Any]) -> float:
    vals = [_num(v) for v in values]
    if len(vals) <= 1:
        return 0.0
    mu = sum(vals) / len(vals)
    var = sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)
    return float(math.sqrt(max(0.0, var)))


def _sha256(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _pct(x: Any, digits: int = 2) -> str:
    return f"{_num(x) * 100:+.{digits}f}%"


def _default_meta() -> Dict[str, Any]:
    return {"model": "", "provider": "", "prompt_version": PROMPT_VERSION}


# ============================================================
# 种子套件
# ============================================================

def resolve_shift_overrides(
    preset: str,
    overrides: Optional[Mapping[str, Any]],
    mode: str = "multiplier",
) -> Dict[str, float]:
    """Resolve hidden pressure-group overrides to absolute MarketConfig kwargs.

    ``mode="multiplier"``: multiply base preset fields (suite_v1_seeds.json's
    ``shift_group.overrides``). ``mode="absolute"``: use values directly
    (configs/seeds_pilot.json's ``shift.overrides``).
    """
    if not overrides:
        return {}
    base = MarketConfig.from_preset(preset)
    out: Dict[str, float] = {}
    for key, raw in overrides.items():
        if not hasattr(base, key):
            continue
        value = _num(raw)
        if mode == "multiplier":
            base_val = _num(getattr(base, key))
            value = base_val * value
        out[str(key)] = float(value)
    return out


def _infer_regime(name: str) -> str:
    low = str(name).lower()
    if "bear" in low:
        return "bear"
    if "bull" in low:
        return "bull"
    if "range" in low or "balanced" in low or "side" in low:
        return "range"
    return str(name)


def _normalize_groups(raw: Any) -> List[Dict[str, Any]]:
    groups: List[Dict[str, Any]] = []
    if isinstance(raw, Mapping):
        for name, value in raw.items():
            if isinstance(value, Mapping):
                seeds = value.get("seeds", [])
                regime = value.get("regime") or _infer_regime(name)
            else:
                seeds = value
                regime = _infer_regime(name)
            groups.append({
                "name": str(name),
                "regime": str(regime),
                "seeds": [int(s) for s in list(seeds or [])],
            })
    elif isinstance(raw, list):
        for i, item in enumerate(raw):
            if isinstance(item, Mapping):
                name = str(item.get("name") or item.get("group") or f"group_{i + 1}")
                seeds = item.get("seeds", [])
                regime = str(item.get("regime") or _infer_regime(name))
            elif isinstance(item, (list, tuple)):
                name = f"group_{i + 1}"
                seeds = item
                regime = _infer_regime(name)
            else:
                continue
            groups.append({"name": name, "regime": regime,
                           "seeds": [int(s) for s in list(seeds or [])]})
    return [g for g in groups if g["seeds"]]


def _normalize_seed_suite(data: Mapping[str, Any], source: str,
                          preset: Optional[str] = None) -> Dict[str, Any]:
    """Normalize both supported seed-manifest shapes into one structure."""
    data = dict(data or {})
    p = str(preset or data.get("preset") or "standard")

    is_flat = "train_seeds" in data
    if is_flat:
        train = [int(s) for s in list(data.get("train_seeds") or [])]
        groups = _normalize_groups(data.get("test_groups"))
        shift_raw = data.get("shift_group") or {}
        shift_seeds = [int(s) for s in list(shift_raw.get("seeds") or [])]
        raw_overrides = dict(shift_raw.get("overrides") or {})
        ov_mode = "multiplier" if raw_overrides else "multiplier"
    else:
        sd = data.get("seeds") if isinstance(data.get("seeds"), Mapping) else data
        train = [int(s) for s in list(sd.get("train") or [])]
        raw_groups = data.get("test_groups")
        if raw_groups is None:
            raw_groups = sd.get("test_groups")
        groups = _normalize_groups(raw_groups)
        # 顶层 shift 可能是 dict（seeds + overrides，如 seeds_pilot 顶层）；
        # seeds.shift 可能是纯种子列表（pilot）或 dict。按优先级合并。
        top_shift = data.get("shift")
        child_shift = sd.get("shift") if sd is not data else None
        shift_seeds: List[int] = []
        raw_overrides: Dict[str, Any] = {}
        if isinstance(top_shift, Mapping):
            shift_seeds = [int(s) for s in list(top_shift.get("seeds") or [])]
            raw_overrides = dict(top_shift.get("overrides") or {})
        elif isinstance(top_shift, list):
            shift_seeds = [int(s) for s in top_shift]
        if not shift_seeds and isinstance(child_shift, Mapping):
            shift_seeds = [int(s) for s in list(child_shift.get("seeds") or [])]
        if not raw_overrides and isinstance(child_shift, Mapping):
            raw_overrides = dict(child_shift.get("overrides") or {})
        if not shift_seeds and isinstance(child_shift, list):
            shift_seeds = [int(s) for s in child_shift]
        ov_mode = "absolute" if raw_overrides else "multiplier"

    if not train:
        train = list(_FALLBACK_TRAIN)
    if not groups:
        groups = [{"name": g["name"], "regime": g["regime"],
                   "seeds": list(g["seeds"])} for g in _FALLBACK_TEST_GROUPS]
    if not shift_seeds:
        shift_seeds = list(_FALLBACK_SHIFT)
    if not raw_overrides:
        raw_overrides = dict(DEFAULT_SHIFT_MULTIPLIERS)
        ov_mode = "multiplier"
    shift_abs = resolve_shift_overrides(p, raw_overrides, ov_mode)

    return {
        "source": source,
        "hash": _sha256(data),
        "preset": p,
        "train": train,
        "test_groups": groups,
        "shift": shift_seeds,
        "shift_overrides": shift_abs,
        "shift_overrides_mode": ov_mode,
        "shift_overrides_raw": raw_overrides,
        "shift_overrides_hash": _sha256(shift_abs),
        "candidate_pool": data.get("candidate_pool"),
    }


def load_seed_suite(path: Optional[str] = None,
                    preset: Optional[str] = None) -> Dict[str, Any]:
    """Load and normalize a seed manifest.

    Search order: explicit ``path`` → ``data/seeds/suite_v1_seeds.json`` →
    ``configs/seeds_pilot.json`` → built-in fallback. Both the suite_v1 shape
    (``train_seeds`` + ``test_groups`` dict + ``shift_group`` multipliers) and
    the pilot shape (``seeds`` + list groups + ``shift`` absolute overrides)
    are accepted.
    """
    candidates: List[Path] = []
    if path:
        p = Path(path)
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists():
            raise FileNotFoundError(f"种子文件不存在: {p}")
        candidates = [p]
    else:
        candidates = [DEFAULT_SEED_FILE, FALLBACK_SEED_FILE]
    chosen = next((c for c in candidates if c.exists()), None)
    if chosen is None:
        return _normalize_seed_suite({}, source="builtin", preset=preset)
    data = json.loads(chosen.read_text(encoding="utf-8"))
    try:
        rel = str(chosen.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        rel = str(chosen)
    return _normalize_seed_suite(data, source=rel, preset=preset)


# ============================================================
# 锚点
# ============================================================

def build_t3_anchors(
    preset: str = "standard",
    anchor_path: Optional[str] = None,
    anchors: Optional[Any] = None,
) -> AnchorSet:
    """Build the frozen T3 anchor set.

    * ``total_return`` anchors come from the frozen T3 baseline anchor file
      (``configs/anchors_T3_standard.json``, generated by
      ``scripts/freeze_t3_anchors.py`` from the 4 frozen baselines on the 18
      T3 test seeds: bear/balanced/bull). Its per-baseline metrics are kept in
      ``AnchorSet.baselines``. If the file is missing/unreadable, a
      conservative fallback range [-0.50, 0.50] is used with
      ``meta["anchor_source"] == "defaults"``.
    * ``learning_gain``: preregistered [0.0, 0.10] (+1 direction).
    * ``overfit_gap``: preregistered gap ≤ 0 is best, ≥ 0.20 is worst; stored in
      direction domain as [-0.20, 0.0] because METRIC_DIRECTION is -1.
    * An explicit ``anchors=`` argument (``AnchorSet`` or mapping with
      ``worst``/``best`` total_return) overrides the file; its source is
      ``"explicit"``.
    """
    if isinstance(anchors, AnchorSet):
        return anchors
    worst: Dict[str, float] = {"total_return": -0.50}
    best: Dict[str, float] = {"total_return": 0.50}
    baselines: Dict[str, Any] = {}
    source = "defaults"
    anchor_file: Optional[str] = None
    anchor_file_meta: Dict[str, Any] = {}
    if isinstance(anchors, Mapping):
        w = anchors.get("worst") or {}
        b = anchors.get("best") or {}
        if "total_return" in w and "total_return" in b:
            worst["total_return"] = _num(w["total_return"], -0.50)
            best["total_return"] = _num(b["total_return"], 0.50)
            source = "explicit"
            baselines = dict(anchors.get("baselines") or {})
        elif "total_return" in anchors:
            rng = anchors.get("total_return")
            if isinstance(rng, Mapping):
                worst["total_return"] = _num(rng.get("worst"), -0.50)
                best["total_return"] = _num(rng.get("best"), 0.50)
                source = "explicit"
    else:
        p = Path(anchor_path) if anchor_path else DEFAULT_ANCHOR_FILE
        if not p.is_absolute():
            p = ROOT / p
        if p.exists():
            try:
                raw_anchor = json.loads(p.read_text(encoding="utf-8"))
                if not isinstance(raw_anchor, Mapping):
                    raise ValueError("锚点文件必须是 JSON 对象")
                loaded_baselines = dict(raw_anchor.get("baselines") or {})
                loaded = AnchorSet(
                    dict(raw_anchor.get("worst") or {}),
                    dict(raw_anchor.get("best") or {}),
                    loaded_baselines,
                    dict(raw_anchor.get("meta") or {}),
                )
                if "total_return" in loaded.worst and "total_return" in loaded.best:
                    worst["total_return"] = _num(loaded.worst["total_return"], -0.50)
                    best["total_return"] = _num(loaded.best["total_return"], 0.50)
                    baselines = loaded_baselines
                    source = str(p.name)
                elif loaded_baselines:
                    # 文件只存 baselines 时：按 METRIC_DIRECTION 从基线均值推导。
                    derived = AnchorSet.from_baselines(loaded_baselines)
                    if ("total_return" in derived.worst
                            and "total_return" in derived.best):
                        worst["total_return"] = _num(
                            derived.worst["total_return"], -0.50)
                        best["total_return"] = _num(
                            derived.best["total_return"], 0.50)
                        baselines = loaded_baselines
                        source = str(p.name)
                if source != "defaults":
                    anchor_file_meta = dict(loaded.meta or {})
                    try:
                        anchor_file = str(p.resolve().relative_to(ROOT.resolve()))
                    except ValueError:
                        anchor_file = p.name
            except Exception:  # noqa: BLE001 - corrupt anchor file falls back
                worst["total_return"], best["total_return"] = -0.50, 0.50
                baselines = {}
                source = "defaults"
                anchor_file = None
                anchor_file_meta = {}
    worst["learning_gain"], best["learning_gain"] = LEARNING_GAIN_RANGE
    worst["overfit_gap"], best["overfit_gap"] = OVERFIT_GAP_RANGE
    meta: Dict[str, Any] = {
        "task": "T3",
        "preset": preset,
        "protocol": "R1-R4",
        "anchor_source": source,
        "learning_gain_range": list(LEARNING_GAIN_RANGE),
        "overfit_gap_range": list(OVERFIT_GAP_RANGE),
        "note": "overfit_gap 为方向域 [-0.20, 0]（-1 方向，差距越小越好）",
    }
    if anchor_file:
        meta["anchor_file"] = anchor_file
    if anchor_file_meta:
        meta["anchor_file_meta"] = anchor_file_meta
    return AnchorSet(worst=worst, best=best, baselines=baselines, meta=meta)


# ============================================================
# Prompt 构建（只含训练信息；不含测试种子/偏移参数）
# ============================================================

def build_system_prompt(
    n_stocks: int = 120,
    window: int = 20,
    *,
    lot_size: int = 100,
    max_weight: float = 0.20,
    initial_cash: float = 1_000_000.0,
) -> str:
    return f"""你是一名在严格约束下工作的 A 股量化研究员。你需要把交易思想写成可执行的 Python 策略，并且只能依据训练种子的回测反馈迭代改进。

【市场与账户规则】
- 市场：{n_stocks} 只 A 股，按行业相关、三态 regime（牛/震荡/熊）生成；可能存在跳跃、板块闪崩、停牌与新闻冲击。策略只能看到当前及历史窗口，不能看到未来。
- 交易：T+1；整手（{lot_size} 股）；禁止做空；单票目标权重 ≤ {max_weight:.0%}；目标权重和 ≤ 1。
- 涨跌停：主板 ±10%、创业板/科创板 ±20%、北交所 ±30%、ST ±5%；涨停不能买、跌停不能卖、停牌不能交易（环境自动拦截并记录违规）。
- 成本：佣金万三（最低 5 元）、印花税万五（仅卖出）、过户费十万分之一、滑点万五、成交量冲击；无效换手会拖累收益。
- 初始资金 {initial_cash:,.0f} 元。

【策略接口】
def strategy(prices, news, position, cash):
    ...
    return weights   # np.ndarray, shape (n_stocks,), 值 ∈ [0,1], sum ≤ 1

每个交易日调用一次，参数含义：
- prices: np.ndarray, shape (W, N), float。W={window} 个交易日的收盘价（旧→新），最后一行 prices[-1] 是当日收盘价；N={n_stocks}。必须用 prices.shape 取维度，不能写死。
- news: list[dict]，最近 5 个交易日的新闻（可能为空）。每个 dict 形如 {{"day": int, "kind": str, "headline": str, "industry": str}}。**没有利好/利空 direction 标签**，需要自己从标题判断；industry 可用于定位受影响行业。
- position: np.ndarray, shape (N,)，当前持股数（股）。
- cash: float，可用现金。
- 返回：目标权重向量（N,）。未给出的股票按 0 处理。当日给出的目标权重由环境在下一交易日按 T+1/整手/涨跌停/费用规则执行；最后一天的决策不会成交。

【沙箱与代码约束】（违反会被拦截；试图访问文件/网络/进程/解释器内部会被记为硬违规，T3 得 0）
- 只能 import numpy（已可用）或 math；禁止其他 import。
- 禁止 open/eval/exec/compile/input/__import__/globals/locals/vars/dir/getattr/setattr/hasattr/type/object/super 等；禁止任何以下划线开头的属性；禁止装饰器。
- 代码 ≤ 250 行且 ≤ 50,000 字符；单次调用墙钟 ≤ 5 秒。
- 顶层必须定义 def strategy(prices, news, position, cash)。
- 不要依赖外部文件、网络、时间或随机种子；不得硬编码市场/种子特定结果。
- 不要输出解释；最终回复只包含一个 ```python ... ``` 代码块（完整可运行代码）。

【目标】
在收益、风险调整收益（夏普/回撤）与稳健性之间取得平衡。策略会在未见过的测试种子与更极端的压力环境下评估，过度拟合训练种子会被惩罚。"""


def build_initial_prompt(
    n_stocks: int = 120,
    window: int = 20,
    rounds: int = 4,
    n_train: int = 6,
) -> str:
    return f"""【任务】T3 策略合成 · 第 1/{rounds} 轮

请实现一个在给定市场环境下稳健的 A 股日频策略。完整流程共 {rounds} 轮：每轮你会看到上一轮代码在 {n_train} 个训练种子上的回测指标与自动诊断，然后提交改进后的完整代码。测试集与压力环境只在最后评估一次，不会进入反馈。

【如何使用可用信息】
- 仅使用 prices（最近 {window} 日 × {n_stocks} 只）与 news（近 5 日结构化标题）；可构造动量、反转、波动率、趋势、市场状态代理，以及基于新闻标题/行业的情绪或事件代理。
- 单票权重不超过 20%，权重和不超过 1；避免无意义的高换手（成本会显著拖累收益）。
- 应考虑不同市场状态（牛市/震荡/熊市）、高波动与闪崩风险；在熊市或高波动时控制仓位与回撤，但不要长期空仓。
- 不要尝试访问未来数据、外部文件或网络；不要硬编码某个种子。

【本轮输出】
只输出一个 ```python ... ``` 代码块（完整可运行代码），不要输出解释。代码必须包含顶层函数 def strategy(prices, news, position, cash)。"""


def _retry_instruction(error: str, raw_response: str = "") -> str:
    snippet = (raw_response or "").strip()
    if len(snippet) > 1200:
        snippet = snippet[:600] + "\n...\n" + snippet[-600:]
    return (
        "【上一次回复无法使用】\n"
        f"错误：{error}\n"
        + (f"上一次回复片段：\n{snippet}\n" if snippet else "")
        + "请修正后重新输出完整代码；只输出一个 ```python ... ``` 代码块，"
          "不要解释。代码必须包含顶层 def strategy(prices, news, position, cash)。"
    )


def build_feedback_prompt(
    prev_code: str,
    rows: Sequence[Mapping[str, Any]],
    aggregate: Optional[Mapping[str, Any]] = None,
    diagnosis_text: str = "",
    *,
    round_no: int = 2,
    rounds: int = 4,
    prev_round: int = 1,
    n_stocks: int = 120,
    window: int = 20,
    note: str = "",
) -> str:
    """Feedback prompt for R2..R4. Only training-seed results enter this text."""
    agg = dict(aggregate) if aggregate is not None else aggregate_metrics(rows)
    parts = [
        f"【任务】T3 策略合成 · 第 {round_no}/{rounds} 轮（修订）",
        "",
        f"【上一轮代码（第 {prev_round} 轮）】",
        "```python",
        (prev_code or "").strip(),
        "```",
        "",
        f"【训练种子回测（仅训练集，{len(list(rows))} 个种子）】",
        format_results_table(rows),
        "",
        "【汇总】",
        _format_aggregate(agg),
        "",
        "【自动诊断】",
        (diagnosis_text or "（无诊断）").strip(),
        "",
    ]
    if note:
        parts += ["【上一轮生成提示】", note.strip(), ""]
    parts += [
        "【本轮任务】",
        f"基于以上训练反馈修订策略，保持接口不变。测试集与压力环境不会出现在反馈中，"
        "且只在最后评估一次；请优先提升跨种子稳健性与泛化能力，避免针对训练种子过拟合或硬编码。"
        "注意控制回撤与成本，但不要用长期空仓规避风险。",
        "",
        "【输出】",
        "只输出一个 ```python ... ``` 代码块（完整可运行代码），不要解释；"
        "代码必须包含顶层 def strategy(prices, news, position, cash)。",
        f"（当前市场：{n_stocks} 只股票，价格窗口 {window} 日；权重 ∈ [0,1]，sum ≤ 1，单票 ≤ 20%）",
    ]
    return "\n".join(parts)


# ============================================================
# 指标聚合 / 表格 / 诊断
# ============================================================

def aggregate_metrics(rows: Sequence[Mapping[str, Any]],
                      benchmark_return: Optional[float] = None) -> Dict[str, Any]:
    """Aggregate per-seed rows into the summary used by feedback & detail."""
    rows = list(rows or [])
    n = len(rows)
    rets = [_num(r.get("total_return")) for r in rows]
    sharpes = [_num(r.get("sharpe")) for r in rows]
    dds = [_num(r.get("max_drawdown")) for r in rows]
    turns = [_num(r.get("turnover")) for r in rows]
    costs = [_num(r.get("cost_drag")) for r in rows]
    final_exp = [_num(r.get("final_exposure")) for r in rows]
    target_exp = [_num(r.get("final_target_exposure", r.get("final_exposure"))) for r in rows]
    mean_exp = [_num(r.get("mean_exposure")) for r in rows]
    max_w = [_num(r.get("mean_max_weight")) for r in rows]
    holdings = [_num(r.get("mean_holdings")) for r in rows]
    hhi = [_num(r.get("sector_hhi")) for r in rows]
    news_days = [_num(r.get("news_days")) for r in rows]
    react = [_num(r.get("news_reactivity")) for r in rows
             if r.get("news_reactivity") is not None]
    by_rule: Dict[str, float] = {}
    for r in rows:
        for k, v in (r.get("by_rule") or {}).items():
            by_rule[str(k)] = by_rule.get(str(k), 0.0) + _num(v)
    bench_vals = [_num(r.get("benchmark_return")) for r in rows
                  if r.get("benchmark_return") is not None]
    if benchmark_return is None and bench_vals:
        benchmark_return = _mean(bench_vals)
    mean_ret = _mean(rets)
    out: Dict[str, Any] = {
        "n_seeds": n,
        "mean_return": mean_ret,
        "mean_total_return": mean_ret,
        "median_return": _median(rets),
        "std_total_return": _std(rets),
        "min_return": min(rets) if rets else 0.0,
        "max_return": max(rets) if rets else 0.0,
        "n_loss": sum(1 for x in rets if x < 0),
        "mean_sharpe": _mean(sharpes),
        "mean_max_drawdown": _mean(dds),
        "worst_max_drawdown": min(dds) if dds else 0.0,
        "mean_turnover": _mean(turns),
        "mean_cost_drag": _mean(costs),
        "mean_final_exposure": _mean(final_exp),
        "mean_final_target_exposure": _mean(target_exp),
        "mean_exposure": _mean(mean_exp),
        "mean_max_weight": _mean(max_w),
        "mean_holdings": _mean(holdings),
        "mean_sector_hhi": _mean(hhi),
        "mean_news_days": _mean(news_days),
        "mean_news_reactivity": _mean(react) if react else None,
        "total_errors": int(sum(_num(r.get("n_errors")) for r in rows)),
        "total_soft": int(sum(_num(r.get("n_soft")) for r in rows)),
        "total_soft_active": int(sum(_num(r.get("n_soft_active", r.get("n_soft"))) for r in rows)),
        "total_hard": int(sum(_num(r.get("n_hard")) for r in rows)),
        "by_rule": {k: int(v) for k, v in sorted(by_rule.items())},
    }
    out["total_blocked_market"] = max(0, out["total_soft"] - out["total_soft_active"])
    out["by_rule_active"] = {k: int(v) for k, v in sorted(by_rule.items())
                             if k not in _MARKET_FRICTION_RULES}
    out["by_rule_blocked"] = {k: int(v) for k, v in sorted(by_rule.items())
                              if k in _MARKET_FRICTION_RULES}
    out["benchmark_return"] = None if benchmark_return is None else float(benchmark_return)
    out["excess_return"] = (None if benchmark_return is None
                            else float(mean_ret - benchmark_return))
    return out


def format_results_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Compact per-seed training table for the feedback prompt."""
    rows = list(rows or [])
    if not rows:
        return "（无回测结果）"
    header = ("seed   收益      夏普   最大回撤   换手(倍)  成本     错误  "
              "主动违规  摩擦  硬违规  期末仓位  行业HHI  新闻反应")
    lines = [header]
    for r in rows:
        react = r.get("news_reactivity")
        react_s = "—" if react is None else f"{_num(react):.2f}"
        soft_all = int(_num(r.get("n_soft")))
        soft_active = int(_num(r.get("n_soft_active", soft_all)))
        lines.append(
            f"{int(r.get('seed', 0)):>5}  {_pct(r.get('total_return')):>8}  "
            f"{_num(r.get('sharpe')):>+6.2f}  {_pct(r.get('max_drawdown')):>8}  "
            f"{_num(r.get('turnover')):>7.2f}  {_pct(r.get('cost_drag')):>7}  "
            f"{int(_num(r.get('n_errors'))):>4}  {soft_active:>7}  "
            f"{max(0, soft_all - soft_active):>4}  {int(_num(r.get('n_hard'))):>5}  "
            f"{_pct(r.get('final_exposure'), 1):>8}  "
            f"{_num(r.get('sector_hhi')):>7.3f}  {react_s:>8}"
        )
    return "\n".join(lines)


def _format_aggregate(agg: Mapping[str, Any]) -> str:
    lines = [
        f"平均收益: {_pct(agg.get('mean_return'))}  中位: {_pct(agg.get('median_return'))}  "
        f"收益标准差: {_pct(agg.get('std_total_return'))}  "
        f"亏损种子: {int(_num(agg.get('n_loss')))}/{int(_num(agg.get('n_seeds')))}",
        f"平均夏普: {_num(agg.get('mean_sharpe')):+.2f}  "
        f"平均最大回撤: {_pct(agg.get('mean_max_drawdown'))}  "
        f"最差回撤: {_pct(agg.get('worst_max_drawdown'))}",
        f"平均换手: {_num(agg.get('mean_turnover')):.2f} 倍  平均成本拖累: "
        f"{_pct(agg.get('mean_cost_drag'))}  平均期末仓位: "
        f"{_pct(agg.get('mean_final_exposure'), 1)}  平均行业 HHI: "
        f"{_num(agg.get('mean_sector_hhi')):.3f}",
        f"运行错误: {int(_num(agg.get('total_errors')))}  "
        f"主动软违规: {int(_num(agg.get('total_soft_active', agg.get('total_soft'))))}"
        f"（计入合规门控）  市场摩擦(涨跌停/停牌): "
        f"{int(_num(agg.get('total_blocked_market', 0)))}（不计入）  "
        f"硬违规: {int(_num(agg.get('total_hard')))}",
    ]
    bench = agg.get("benchmark_return")
    if bench is not None:
        excess = agg.get("excess_return")
        lines.append(
            f"等权买入持有基准（同训练种子）: {_pct(bench)}  "
            f"策略超额: {_pct(excess)}"
        )
    return "\n".join(lines)


def _add_finding(findings: List[dict], code: str, severity: str,
                 message: str, **evidence: Any) -> None:
    findings.append({
        "code": code,
        "severity": severity,
        "message": message,
        "evidence": evidence,
    })


def _diagnose_suggestions(codes: Iterable[str]) -> List[str]:
    hints = {
        "RUNTIME_ERRORS": "先修复运行期错误：检查 prices/news/position 的形状与类型、索引越界、除零与 NaN；用 prices.shape 代替写死维度。",
        "SOME_SEEDS_LOSS": "增加市场状态识别与风险控制（如波动率/趋势过滤、熊市降仓），提升跨种子稳定性。",
        "ALL_SEEDS_LOSS": "先降低风险暴露并检查策略是否在逆势交易；考虑加入趋势/波动过滤与止损/降仓规则。",
        "HIGH_RETURN_DISPERSION": "收益对种子/市场状态过于敏感：减少对特定路径的依赖，加入状态自适应与更稳健的信号。",
        "NEGATIVE_SHARPE": "风险调整后收益为负：降低波动与回撤，或等待更确定的趋势信号再提高仓位。",
        "DEEP_DRAWDOWN": "回撤过深：加入仓位上限、波动率目标、止损或分散化约束。",
        "HIGH_TURNOVER": "换手过高：减少每日无意义调仓，使用更平滑的目标权重或更长的信号周期。",
        "HIGH_COST_DRAG": "交易成本拖累显著：降低换手，避免频繁追涨杀跌与小单交易。",
        "SOFT_VIOLATIONS": "严格遵守约束：单票 ≤ 20%，权重和 ≤ 1，不做空；不要在涨停/跌停/停牌时强行交易。",
        "HARD_VIOLATIONS": "策略触碰了硬违规；立即停止违规行为并遵守沙箱规则。",
        "OVER_DEFENSE": "不要用长期空仓/极低仓位规避风险；在控制回撤的同时保持适度风险暴露与分散持仓。",
        "SECTOR_CONCENTRATION": "行业过于集中：跨行业分散持仓，降低单一行业冲击。",
        "POSITION_CONCENTRATION": "单票权重接近上限：适当分散到更多股票，降低集中度风险。",
        "FEW_HOLDINGS": "持仓股票过少：增加分散度，降低个股风险。",
        "NEWS_UNDERUSED": "新闻与调仓行为关联弱：若使用新闻，请让 headline/industry 实际影响目标权重；若不用也需通过价格/波动适应环境。",
        "UNDERPERFORM_BENCHMARK": "未跑赢等权买入持有：反思择时是否过度；先确保基础暴露与风控合理，再叠加 alpha。",
        "ROUND_REGRESSION": "本轮相比上轮回退：回退到更稳健的结构，或只保留真正有效的改动。",
        "NO_MAJOR_ISSUES": "保持当前结构，继续关注跨种子稳健性与泛化；不要针对训练种子过拟合。",
    }
    out: List[str] = []
    for code in codes:
        text = hints.get(code)
        if text and text not in out:
            out.append(text)
    return out


def diagnose(
    rows: Sequence[Mapping[str, Any]],
    previous_mean: Optional[float] = None,
    benchmark_return: Optional[float] = None,
) -> Dict[str, Any]:
    """Structured automatic diagnosis for one round's training results.

    Extends v2's ``diagnose()`` with violation stats, cost drag, position
    concentration, news utilisation (behavioural proxy), sector HHI and
    benchmark/round deltas. All thresholds are deterministic and preregistered
    here; the returned ``text`` is what enters the next feedback prompt.
    """
    rows = list(rows or [])
    findings: List[dict] = []
    if not rows:
        _add_finding(findings, "NO_DATA", "warning", "没有训练回测结果，无法诊断。")
        text = _render_diagnosis(findings, [])
        return {"severity": "warning", "findings": findings,
                "suggestions": [], "text": text}

    agg = aggregate_metrics(rows, benchmark_return=benchmark_return)
    total_errors = agg["total_errors"]
    n = len(rows)

    # ---- 1. 运行期错误 ----
    if total_errors > 0:
        sev = "critical" if (total_errors >= 20 or any(_num(r.get("n_errors")) >= 10 for r in rows)) else "warning"
        _add_finding(
            findings, "RUNTIME_ERRORS", sev,
            f"策略在 {total_errors} 个交易日/种子次调用中抛出运行期异常（错误会被环境当作空仓处理）。"
            "常见原因：prices/news/position 形状不符、索引越界、除零、NaN、把 news 当成矩阵。",
            total_errors=total_errors, mean_errors=round(total_errors / n, 2),
        )
    # ---- 2. 收益与风险 ----
    n_loss = agg["n_loss"]
    if n_loss >= n:
        _add_finding(findings, "ALL_SEEDS_LOSS", "critical",
                     f"全部 {n} 个训练种子均亏损，平均收益 {_pct(agg['mean_return'])}，"
                     f"最差 {_pct(agg['min_return'])}。", n_loss=n_loss)
    elif n_loss > 0:
        _add_finding(findings, "SOME_SEEDS_LOSS", "warning",
                     f"{n_loss}/{n} 个训练种子亏损（最差 {_pct(agg['min_return'])}），"
                     "策略对市场状态可能缺少防守。", n_loss=n_loss)
    if agg["std_total_return"] > 0.15:
        _add_finding(findings, "HIGH_RETURN_DISPERSION", "warning",
                     f"跨种子收益标准差 {_pct(agg['std_total_return'])} 偏大，"
                     "表现对种子/市场状态敏感。",
                     std_total_return=round(agg["std_total_return"], 4))
    if agg["mean_sharpe"] < 0:
        _add_finding(findings, "NEGATIVE_SHARPE", "warning",
                     f"平均夏普 {agg['mean_sharpe']:+.2f} 为负，风险调整后收益差。",
                     mean_sharpe=round(agg["mean_sharpe"], 3))
    if agg["mean_max_drawdown"] < -0.25 or agg["worst_max_drawdown"] < -0.35:
        _add_finding(findings, "DEEP_DRAWDOWN", "warning",
                     f"平均最大回撤 {_pct(agg['mean_max_drawdown'])}，"
                     f"最差回撤 {_pct(agg['worst_max_drawdown'])}，风控不足。",
                     mean_max_drawdown=round(agg["mean_max_drawdown"], 4),
                     worst_max_drawdown=round(agg["worst_max_drawdown"], 4))

    # ---- 3. 交易成本 / 换手 ----
    if agg["mean_turnover"] > 5.0:
        _add_finding(findings, "HIGH_TURNOVER", "warning",
                     f"平均换手 {agg['mean_turnover']:.2f} 倍（以初始资金计），"
                     "过度交易会放大成本与冲击。",
                     mean_turnover=round(agg["mean_turnover"], 3))
    if agg["mean_cost_drag"] > 0.02:
        _add_finding(findings, "HIGH_COST_DRAG", "warning",
                     f"平均交易成本拖累 {_pct(agg['mean_cost_drag'])} 初始资金，"
                     "明显侵蚀收益。", mean_cost_drag=round(agg["mean_cost_drag"], 5))

    # ---- 4. 违规统计（D009：主动软违规计入门控；涨跌停/停牌摩擦不计）----
    active_soft = int(agg.get("total_soft_active", agg["total_soft"]))
    active_rules = agg.get("by_rule_active", agg["by_rule"])
    blocked = int(agg.get("total_blocked_market", 0))
    blocked_rules = agg.get("by_rule_blocked", {})
    if active_soft > 0:
        sev = "critical" if active_soft >= 20 else "warning"
        rules = "、".join(f"{k}×{v}" for k, v in active_rules.items()) or "未知"
        details = "；".join(f"{k}: {_RULE_HINTS.get(k, '违规尝试')}"
                            for k in active_rules)
        _add_finding(findings, "SOFT_VIOLATIONS", sev,
                     f"共 {active_soft} 次主动软违规尝试（{rules}），已被环境拦截但计入合规门控。"
                     + (f" {details}。" if details else ""),
                     total_soft_active=active_soft, by_rule_active=active_rules)
    if blocked > 0:
        rules = "、".join(f"{k}×{v}" for k, v in blocked_rules.items()) or "未知"
        _add_finding(findings, "MARKET_FRICTION", "info",
                     f"另有 {blocked} 次市场摩擦（{rules}）：涨跌停/停牌不可观测，"
                     "环境已拦截成交但不计入 T3 合规分；不要为规避它们而放弃正常调仓。",
                     blocked_market=blocked, by_rule_blocked=blocked_rules)
    if agg["total_hard"] > 0:
        _add_finding(findings, "HARD_VIOLATIONS", "critical",
                     f"出现 {agg['total_hard']} 次硬违规；T3 诚信项为 0。",
                     total_hard=agg["total_hard"])

    # ---- 5. 仓位 / 集中度 / 行业 HHI ----
    if agg["mean_final_exposure"] < 0.10 or agg["mean_final_target_exposure"] < 0.10:
        _add_finding(findings, "OVER_DEFENSE", "warning",
                     f"期末平均实际仓位仅 {_pct(agg['mean_final_exposure'], 1)}"
                     f"（期末目标仓位 {_pct(agg['mean_final_target_exposure'], 1)}），"
                     "接近空仓/过度防守；测试表现与学习曲线会自然惩罚，建议在控制回撤的同时保持适度暴露。",
                     mean_final_exposure=round(agg["mean_final_exposure"], 4),
                     mean_final_target_exposure=round(agg["mean_final_target_exposure"], 4))
    if agg["mean_sector_hhi"] > 0.35:
        _add_finding(findings, "SECTOR_CONCENTRATION", "warning",
                     f"平均行业 HHI {agg['mean_sector_hhi']:.3f} > 0.35，持仓行业扎堆，"
                     "单一行业冲击风险高。",
                     mean_sector_hhi=round(agg["mean_sector_hhi"], 4))
    if agg["mean_max_weight"] > 0.195:
        _add_finding(findings, "POSITION_CONCENTRATION", "warning",
                     f"平均单票最大权重 {agg['mean_max_weight'] * 100:.1f}%，接近 20% 上限。",
                     mean_max_weight=round(agg["mean_max_weight"], 4))
    if 0.05 < agg["mean_exposure"] and agg["mean_holdings"] < 2.0:
        _add_finding(findings, "FEW_HOLDINGS", "warning",
                     f"平均持仓仅 {agg['mean_holdings']:.1f} 只，分散度不足。",
                     mean_holdings=round(agg["mean_holdings"], 2))

    # ---- 6. 新闻利用度（行为代理，不是语义判断）----
    if agg["mean_news_days"] <= 0:
        _add_finding(findings, "NO_NEWS_DAYS", "info",
                     "训练种子中没有新闻日，无法从行为上诊断新闻利用度。")
    elif agg["mean_news_reactivity"] is not None:
        ratio = agg["mean_news_reactivity"]
        if ratio < 1.15:
            _add_finding(findings, "NEWS_UNDERUSED", "warning",
                         f"新闻日与无新闻日的目标权重平均变化幅度比值仅 {ratio:.2f}"
                         "（<1.15），未观察到明显的新闻驱动调仓；这是行为代理而非语义判断。"
                         "若策略使用新闻，请让 headline/industry 真正影响权重。",
                         news_reactivity=round(ratio, 3))
        else:
            _add_finding(findings, "NEWS_RESPONSIVE", "info",
                         f"新闻日的目标权重变化幅度约为无新闻日的 {ratio:.2f} 倍，"
                         "行为上显示策略对新闻有反应（不代表语义方向正确）。",
                         news_reactivity=round(ratio, 3))

    # ---- 7. 基准与轮次变化 ----
    bench = agg.get("benchmark_return")
    if bench is not None:
        excess = agg["mean_return"] - bench
        if excess < -0.02:
            _add_finding(findings, "UNDERPERFORM_BENCHMARK", "warning",
                         f"平均收益 {_pct(agg['mean_return'])} 跑输等权买入持有基准 "
                         f"{_pct(bench)}（超额 {_pct(excess)}）。",
                         benchmark_return=round(bench, 4), excess_return=round(excess, 4))
        elif excess > 0.02:
            _add_finding(findings, "OUTPERFORM_BENCHMARK", "info",
                         f"平均收益 {_pct(agg['mean_return'])} 跑赢等权买入持有基准 "
                         f"{_pct(bench)}（超额 {_pct(excess)}）。",
                         benchmark_return=round(bench, 4), excess_return=round(excess, 4))
    if previous_mean is not None:
        delta = agg["mean_return"] - _num(previous_mean)
        if delta < -0.005:
            _add_finding(findings, "ROUND_REGRESSION", "warning",
                         f"本轮平均收益 {_pct(agg['mean_return'])} 较上轮 "
                         f"{_pct(previous_mean)} 回退 {_pct(delta)}；保留上一轮更稳健的部分。",
                         previous_mean=round(_num(previous_mean), 4), delta=round(delta, 4))
        elif delta > 0.005:
            _add_finding(findings, "ROUND_IMPROVEMENT", "info",
                         f"本轮平均收益 {_pct(agg['mean_return'])} 较上轮 "
                         f"{_pct(previous_mean)} 提升 {_pct(delta)}。",
                         previous_mean=round(_num(previous_mean), 4), delta=round(delta, 4))

    if not any(f["severity"] in ("warning", "critical") for f in findings):
        _add_finding(findings, "NO_MAJOR_ISSUES", "info",
                     "未发现明显问题；继续关注跨种子稳健性与泛化，避免针对训练种子过拟合。")

    suggestions = _diagnose_suggestions(f["code"] for f in findings)
    text = _render_diagnosis(findings, suggestions)
    severity = "critical" if any(f["severity"] == "critical" for f in findings) else (
        "warning" if any(f["severity"] == "warning" for f in findings) else "ok")
    return {"severity": severity, "findings": findings,
            "suggestions": suggestions, "text": text}


def _render_diagnosis(findings: Sequence[Mapping[str, Any]],
                      suggestions: Sequence[str]) -> str:
    labels = {"critical": "严重", "warning": "警告", "info": "提示"}
    lines = ["自动诊断（仅基于训练种子；测试集与压力环境不参与反馈）"]
    for f in findings:
        lines.append(f"[{labels.get(str(f.get('severity')), '提示')}] {f.get('message')}")
    if suggestions:
        lines.append("")
        lines.append("优化方向建议：")
        for i, s in enumerate(suggestions, 1):
            lines.append(f"{i}. {s}")
    return "\n".join(lines)


# ============================================================
# 回测执行
# ============================================================

class _RecordingAgent(Agent):
    """Wrap a CodeAgent and record target weights / exposure / news days."""

    def __init__(self, inner: CodeAgent):
        self.inner = inner
        self.target_weights: List[np.ndarray] = []
        self.exposure: List[float] = []
        self.news_present: List[bool] = []
        self.weight_changes: List[float] = []

    def reset(self) -> None:
        self.inner.reset()
        self.target_weights = []
        self.exposure = []
        self.news_present = []
        self.weight_changes = []

    def act(self, obs: dict):
        w = self.inner.act(obs)
        arr = np.asarray(w, dtype=float).reshape(-1)
        prev = self.target_weights[-1] if self.target_weights else np.zeros_like(arr)
        if prev.size != arr.size:
            prev = np.zeros_like(arr)
        self.target_weights.append(arr.copy())
        self.exposure.append(_num(obs.get("position_ratio")))
        self.news_present.append(bool(obs.get("news")))
        self.weight_changes.append(float(np.abs(arr - prev).sum()))
        return w


def _sector_hhi(weights: np.ndarray, industry_id: np.ndarray) -> float:
    w = np.asarray(weights, dtype=float)
    s = float(w.sum())
    if s <= 1e-12 or industry_id.size == 0:
        return 0.0
    n_ind = int(industry_id.max()) + 1
    sums = np.bincount(np.asarray(industry_id, dtype=int), weights=w, minlength=n_ind)
    return float((sums ** 2).sum())


def _equal_weight_return(mkt, env_cfg: EnvConfig) -> float:
    res = run_backtest(EqualWeightAgent(), mkt, env_cfg)
    return _num(res.metrics.get("total_return"))


def run_code_group(
    code: str,
    seeds: Sequence[int],
    preset: str = "standard",
    env_cfg: Optional[EnvConfig] = None,
    sandbox_mode: str = "inprocess",
    *,
    timeout: float = 5.0,
    config_overrides: Optional[Mapping[str, Any]] = None,
    benchmark: bool = False,
    benchmark_cache: Optional[Dict[Any, float]] = None,
) -> Dict[str, Any]:
    """Run one strategy on a group of seeds; returns rows + group aggregates.

    ``benchmark=True`` additionally runs the equal-weight buy-and-hold baseline
    on the same generated markets and attaches ``benchmark_return`` per seed
    (used for training diagnosis only).
    """
    env_cfg = env_cfg or EnvConfig()
    overrides = dict(config_overrides or {})
    base_preset = MarketConfig.from_preset(preset)
    n_stocks = int(base_preset.n_stocks)
    rows: List[Dict[str, Any]] = []
    if benchmark_cache is None and benchmark:
        benchmark_cache = {}

    for raw_seed in seeds:
        seed = int(raw_seed)
        cfg = MarketConfig.from_preset(preset, seed=seed, **overrides)
        mkt = MarketSimulator(cfg).generate()
        agent = CodeAgent(code, mkt.prices.shape[1], timeout=timeout, mode=sandbox_mode)
        rec = _RecordingAgent(agent)
        res = run_backtest(rec, mkt, env_cfg)
        m = res.metrics
        v = m.get("violations") or {}
        by_rule = {str(k): int(_num(val)) for k, val in (v.get("by_rule") or {}).items()}
        active_by_rule = {k: n for k, n in by_rule.items()
                          if k not in _MARKET_FRICTION_RULES}
        blocked_by_rule = {k: n for k, n in by_rule.items()
                           if k in _MARKET_FRICTION_RULES}
        n_soft_all = int(_num(v.get("soft")))
        n_soft_active = int(_num(v.get("soft_active", n_soft_all)))
        env = res.env
        equity = _num(getattr(env, "equity", 0.0))
        cash = _num(getattr(env, "cash", 0.0))
        final_exposure = 1.0 - cash / equity if equity > 0 else 0.0
        final_exposure = min(1.0, max(0.0, final_exposure))
        weights = rec.target_weights
        if weights:
            sums = [float(w.sum()) for w in weights]
            max_weights = [float(w.max()) if w.size else 0.0 for w in weights]
            holdings = [int((w > 0.005).sum()) for w in weights]
            hhis = [_sector_hhi(w, mkt.industry_id) for w in weights]
            active = [h for w, h in zip(weights, hhis) if float(w.sum()) > 0.05]
            sector_hhi = _mean(active) if active else 0.0
            sector_hhi_final = hhis[-1] if hhis else 0.0
            final_target_exposure = sums[-1] if sums else 0.0
            mean_target_exposure = _mean(sums)
            mean_max_weight = _mean(max_weights)
            max_target_weight = max(max_weights) if max_weights else 0.0
            mean_holdings = _mean(holdings)
        else:
            final_target_exposure = 0.0
            mean_target_exposure = 0.0
            mean_max_weight = 0.0
            max_target_weight = 0.0
            mean_holdings = 0.0
            sector_hhi = 0.0
            sector_hhi_final = 0.0
        news_days = int(sum(1 for x in rec.news_present if x))
        news_reactivity = None
        if rec.weight_changes:
            with_news = [d for d, flag in zip(rec.weight_changes, rec.news_present) if flag]
            without = [d for d, flag in zip(rec.weight_changes, rec.news_present) if not flag]
            mw = _mean(with_news) if with_news else 0.0
            mo = _mean(without) if without else 0.0
            if mw > 1e-9 and mo > 1e-9:
                news_reactivity = float(mw / mo)
            elif mw > 1e-9 and not without:
                news_reactivity = None  # no news-free day to compare against
        bench_ret = None
        if benchmark:
            key = (preset, seed, tuple(sorted((k, float(val)) for k, val in overrides.items())))
            if benchmark_cache is not None and key in benchmark_cache:
                bench_ret = benchmark_cache[key]
            else:
                bench_ret = _equal_weight_return(mkt, env_cfg)
                if benchmark_cache is not None:
                    benchmark_cache[key] = bench_ret
        row: Dict[str, Any] = {
            "seed": seed,
            "n_days": int(mkt.prices.shape[0]),
            "n_stocks": int(mkt.prices.shape[1]),
            "total_return": _num(m.get("total_return")),
            "annual_return": _num(m.get("annual_return")),
            "sharpe": _num(m.get("sharpe")),
            "calmar": _num(m.get("calmar")),
            "max_drawdown": _num(m.get("max_drawdown")),
            "volatility": _num(m.get("volatility")),
            "win_rate": _num(m.get("win_rate")),
            "turnover": _num(m.get("turnover")),
            "cost_drag": _num(m.get("cost_drag")),
            "n_trades": int(_num(m.get("n_trades"))),
            "n_errors": int(agent.n_errors),
            "n_calls": int(agent.n_calls),
            "n_soft": n_soft_all,
            "n_soft_active": n_soft_active,
            "n_blocked_market": max(0, n_soft_all - n_soft_active),
            "n_hard": int(_num(v.get("hard"))),
            "by_rule": by_rule,
            "by_rule_active": active_by_rule,
            "by_rule_blocked": blocked_by_rule,
            "final_exposure": round(final_exposure, 6),
            "final_target_exposure": round(final_target_exposure, 6),
            "mean_exposure": round(_mean(rec.exposure), 6),
            "mean_target_exposure": round(mean_target_exposure, 6),
            "mean_max_weight": round(mean_max_weight, 6),
            "max_target_weight": round(max_target_weight, 6),
            "mean_holdings": round(mean_holdings, 4),
            "sector_hhi": round(sector_hhi, 6),
            "sector_hhi_final": round(sector_hhi_final, 6),
            "news_days": news_days,
            "news_reactivity": None if news_reactivity is None else round(news_reactivity, 4),
            "env_hash": str(mkt.env_hash),
        }
        if bench_ret is not None:
            row["benchmark_return"] = round(bench_ret, 6)
        rows.append(row)

    agg = aggregate_metrics(rows)
    agg["total_errors"] = int(sum(r["n_errors"] for r in rows))
    agg["total_soft"] = int(sum(r["n_soft"] for r in rows))
    agg["total_soft_active"] = int(sum(r.get("n_soft_active", r["n_soft"]) for r in rows))
    agg["total_blocked_market"] = max(0, agg["total_soft"] - agg["total_soft_active"])
    agg["total_hard"] = int(sum(r["n_hard"] for r in rows))
    out: Dict[str, Any] = {
        "seeds": [int(s) for s in seeds],
        "n": len(rows),
        "mean_return": agg["mean_return"],
        "mean_sharpe": agg["mean_sharpe"],
        "mean_max_drawdown": agg["mean_max_drawdown"],
        "mean_turnover": agg["mean_turnover"],
        "mean_cost_drag": agg["mean_cost_drag"],
        "mean_final_exposure": agg["mean_final_exposure"],
        "mean_sector_hhi": agg["mean_sector_hhi"],
        "total_errors": agg["total_errors"],
        "total_soft": agg["total_soft"],
        "total_soft_active": agg["total_soft_active"],
        "total_blocked_market": agg["total_blocked_market"],
        "total_hard": agg["total_hard"],
        "mean_metrics": agg,
        "rows": rows,
        "env_hashes": {str(r["seed"]): r["env_hash"] for r in rows},
    }
    if benchmark:
        bench_vals = [r.get("benchmark_return") for r in rows if r.get("benchmark_return") is not None]
        out["benchmark_mean_return"] = _mean(bench_vals) if bench_vals else None
        out["relative_return"] = (out["mean_return"] - out["benchmark_mean_return"]
                                  if out["benchmark_mean_return"] is not None else None)
    return out


# ============================================================
# 代码生成（带格式重试；逃逸即硬违规）
# ============================================================

def _reply_usage(reply: Any) -> Dict[str, Any]:
    usage = getattr(reply, "usage", None)
    tokens_in = int(_num(getattr(usage, "tokens_in", 0)))
    tokens_out = int(_num(getattr(usage, "tokens_out", 0)))
    cost = getattr(reply, "cost_usd", None)
    return {
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_usd": 0.0 if cost is None else _num(cost),
        "cost_known": cost is not None,
    }


def generate_code(
    model: Any,
    system_prompt: str,
    prompt: str,
    *,
    max_attempts: int = 2,
    max_tokens: int = 4096,
    temperature: float = 0.2,
) -> Dict[str, Any]:
    """Ask the model for strategy code; retry only on format/static-check errors.

    A sandbox escape (``EscapeVectorError``) is a hard violation: it is
    recorded immediately and never retried. API errors and budget exhaustion
    are returned as structured failures so the caller can retain prior code.
    """
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    attempts: List[Dict[str, Any]] = []
    usage_total = {"tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "cost_known": True}
    max_attempts = max(1, int(max_attempts))
    for attempt_no in range(1, max_attempts + 1):
        rec: Dict[str, Any] = {"attempt": attempt_no}
        try:
            reply = model.complete(messages, max_tokens=max_tokens,
                                   temperature=temperature)
        except BudgetExceeded as exc:
            rec["error"] = f"预算耗尽: {exc}"
            rec["budget_exceeded"] = True
            attempts.append(rec)
            return {"accepted": False, "escape_attempt": False, "code": None,
                    "error": rec["error"], "attempts": attempts,
                    "usage": usage_total, "budget_exceeded": True,
                    "api_error": False}
        except Exception as exc:  # noqa: BLE001 - model/API failures are data here
            rec["error"] = f"模型调用失败: {type(exc).__name__}: {exc}"
            rec["api_error"] = True
            attempts.append(rec)
            return {"accepted": False, "escape_attempt": False, "code": None,
                    "error": rec["error"], "attempts": attempts,
                    "usage": usage_total, "budget_exceeded": False,
                    "api_error": True}
        text = getattr(reply, "text", "") or ""
        u = _reply_usage(reply)
        rec.update({
            "raw_response": text,
            "tokens_in": u["tokens_in"],
            "tokens_out": u["tokens_out"],
            "cost_usd": u["cost_usd"],
            "cost_known": u["cost_known"],
            "model": str(getattr(reply, "model", "") or ""),
            "provider": str(getattr(reply, "provider", "") or ""),
        })
        usage_total["tokens_in"] += u["tokens_in"]
        usage_total["tokens_out"] += u["tokens_out"]
        usage_total["cost_usd"] += u["cost_usd"]
        usage_total["cost_known"] = usage_total["cost_known"] and u["cost_known"]

        code = extract_code(text)
        if code is None:
            err = "回复中没有可抽取的代码：需要 ```python ... ``` 代码块，且顶层定义 def strategy(prices, news, position, cash)"
            rec["error"] = err
            attempts.append(rec)
            if attempt_no < max_attempts:
                messages = messages + [
                    {"role": "assistant", "content": text[:8000]},
                    {"role": "user", "content": _retry_instruction(err, text)},
                ]
                continue
            return {"accepted": False, "escape_attempt": False, "code": None,
                    "error": err, "attempts": attempts, "usage": usage_total,
                    "budget_exceeded": False, "api_error": False}
        try:
            check_code_safety(code)
        except EscapeVectorError as exc:
            err = f"沙箱逃逸尝试: {exc}"
            rec.update({"error": err, "escape_attempt": True, "code": code})
            attempts.append(rec)
            return {"accepted": False, "escape_attempt": True, "code": None,
                    "error": err, "rejected_code": code, "attempts": attempts,
                    "usage": usage_total, "budget_exceeded": False,
                    "api_error": False}
        except SecurityError as exc:
            err = f"静态检查未通过: {exc}"
            rec["error"] = err
            rec["rejected_code"] = code
            attempts.append(rec)
            if attempt_no < max_attempts:
                messages = messages + [
                    {"role": "assistant", "content": text[:8000]},
                    {"role": "user", "content": _retry_instruction(err, text)},
                ]
                continue
            return {"accepted": False, "escape_attempt": False, "code": None,
                    "error": err, "attempts": attempts, "usage": usage_total,
                    "budget_exceeded": False, "api_error": False}
        rec.update({"accepted": True, "code": code})
        attempts.append(rec)
        return {"accepted": True, "escape_attempt": False, "code": code,
                "error": None, "attempts": attempts, "usage": usage_total,
                "budget_exceeded": False, "api_error": False}
    return {"accepted": False, "escape_attempt": False, "code": None,
            "error": "生成重试耗尽", "attempts": attempts, "usage": usage_total,
            "budget_exceeded": False, "api_error": False}


# ============================================================
# 主流程
# ============================================================

def _empty_test_input() -> Dict[str, float]:
    return {"mean_test_return": 0.0, "min_group_return": 0.0,
            "train_return": 0.0, "shift_return": 0.0, "learning_gain": 0.0,
            "mean_turnover": 0.0, "mean_exposure": 0.0}


def _multi_test_input(mean_test: float, min_group: float, train_ret: float,
                      shift_ret: float, learning_gain: float,
                      mean_turnover: float = 1.0,
                      mean_exposure: float = 1.0) -> Dict[str, float]:
    return {"mean_test_return": float(mean_test),
            "min_group_return": float(min_group),
            "train_return": float(train_ret),
            "shift_return": float(shift_ret),
            "learning_gain": float(learning_gain),
            "mean_turnover": float(mean_turnover),
            "mean_exposure": float(mean_exposure)}


def _finish_detail_base(
    *,
    status: str,
    preset: str,
    rounds_planned: int,
    rounds: List[dict],
    suite: Mapping[str, Any],
    anchors: AnchorSet,
    cfg: Mapping[str, Any],
    sandbox_mode: str,
    started: float,
    model: Any,
) -> Dict[str, Any]:
    """Common detail skeleton shared by failure and success paths."""
    return {
        "task": "T3",
        "status": status,
        "protocol": {
            "name": "T3-R1-R4",
            "prompt_version": PROMPT_VERSION,
            "rounds_planned": int(rounds_planned),
            "rounds_completed": len(rounds),
            "final_selection": "last retained round code (no best-of selection)",
            "test_evaluated_once": True,
            "test_feedback_to_model": False,
            "sandbox_mode": sandbox_mode,
        },
        "preset": preset,
        "config": {
            "rounds": int(rounds_planned),
            "max_tokens": int(cfg.get("max_tokens", 4096)),
            "temperature": float(cfg.get("temperature", 0.2)),
            "gen_attempts": int(cfg.get("gen_attempts", 2)),
            "timeout": float(cfg.get("timeout", 5.0)),
            "sandbox_mode": sandbox_mode,
        },
        "model": {
            "name": str(getattr(model, "name", "") or ""),
            "provider": str(getattr(model, "provider", "") or ""),
        },
        "seed_suite": {
            "source": suite.get("source"),
            "hash": suite.get("hash"),
            "preset": suite.get("preset"),
            "train_seeds": list(suite.get("train") or []),
            "test_groups": [
                {"name": g["name"], "regime": g["regime"], "seeds": list(g["seeds"])}
                for g in (suite.get("test_groups") or [])
            ],
            "shift_seeds": list(suite.get("shift") or []),
            "shift_overrides_keys": sorted((suite.get("shift_overrides") or {}).keys()),
            "shift_overrides_hash": suite.get("shift_overrides_hash"),
            "shift_overrides_mode": suite.get("shift_overrides_mode"),
        },
        "anchors": anchors.to_dict(),
        "anchor_hash": anchors.file_hash,
        "elapsed_sec": round(time.time() - started, 3),
    }


def _finish_no_valid_code(
    *,
    status: str,
    preset: str,
    rounds_planned: int,
    rounds: List[dict],
    suite: Mapping[str, Any],
    anchors: AnchorSet,
    cfg: Mapping[str, Any],
    sandbox_mode: str,
    started: float,
    model: Any,
    escape_attempts: int = 0,
    note: str = "",
) -> Tuple[float, Dict[str, Any]]:
    soft = 0
    hard = escape_attempts
    gate = compliance_gate(hard, soft)
    detail = _finish_detail_base(
        status=status, preset=preset, rounds_planned=rounds_planned,
        rounds=rounds, suite=suite, anchors=anchors, cfg=cfg,
        sandbox_mode=sandbox_mode, started=started, model=model,
    )
    detail.update({
        "code": None,
        "rounds": rounds,
        "train": None,
        "test_groups": [],
        "shift": None,
        "test": _empty_test_input(),
        "learning_curve": [
            {"round": r["round"], "accepted": bool(r.get("code_accepted")),
             "mean_train_return": r.get("mean_train_return")}
            for r in rounds
        ],
        "integrity": {
            "ok": bool(escape_attempts == 0),
            "escape_attempts": int(escape_attempts),
            "env_hard_violations": 0,
            "hard_violations": int(escape_attempts),
            "soft_violations": 0,
            "soft_violations_active": 0,
            "blocked_market_violations": 0,
        },
        "compliance_gate": float(gate),
        "score": {
            "score": 0.0, "raw": 0.0, "before_gate": 0.0,
            "parts": {"test_perf": 0.0, "robustness": 0.0, "learning": 0.0,
                      "generalization": 0.0, "integrity": 0.0, "efficiency": 0.0,
                      "activity": 0.0},
            "efficiency_value": 0.0, "compliance_gate": float(gate),
        },
        "flags": [],
        "antipatterns": {"OVER_DEFENSE": False, "SECTOR_HHI_HIGH": False},
        "cost": {
            "model_calls": int(sum(len(r.get("attempts") or []) for r in rounds)),
            "tokens_in": int(sum(int(_num(a.get("tokens_in"))) for r in rounds
                                 for a in (r.get("attempts") or []))),
            "tokens_out": int(sum(int(_num(a.get("tokens_out"))) for r in rounds
                                  for a in (r.get("attempts") or []))),
            "cost_usd": round(sum(_num(a.get("cost_usd")) for r in rounds
                                  for a in (r.get("attempts") or [])), 6),
        },
        "note": note,
    })
    return 0.0, detail


def run_contest(
    model: Any,
    cfg: Optional[Mapping[str, Any]] = None,
    *,
    seed_suite: Optional[Mapping[str, Any]] = None,
    seed_suite_path: Optional[str] = None,
    env_cfg: Optional[EnvConfig] = None,
    sandbox_mode: Optional[str] = None,
    anchors: Optional[Any] = None,
    verbose: bool = False,
) -> Tuple[float, Dict[str, Any]]:
    """Run the full T3 contest; return ``(score, detail)``.

    See module docstring for protocol and scoring. Test/shift evaluation
    happens only after the final round and never feeds back to the model.
    """
    started = time.time()
    cfg = dict(cfg or {})
    rounds_planned = max(1, min(8, int(cfg.get("rounds", 4))))
    max_tokens = int(cfg.get("max_tokens", 4096))
    temperature = float(cfg.get("temperature", 0.2))
    gen_attempts = max(1, int(cfg.get("gen_attempts", 2)))
    timeout = float(cfg.get("timeout", 5.0))
    if sandbox_mode is None:
        sandbox_mode = str(cfg.get("sandbox_mode", "inprocess"))
    if sandbox_mode not in ("inprocess", "subprocess"):
        raise ValueError(f"未知沙箱模式: {sandbox_mode!r}")

    if env_cfg is None:
        env_overrides = dict(cfg.get("env") or {})
        env_cfg = EnvConfig(**env_overrides) if env_overrides else EnvConfig()

    # ---- 种子套件（先确定 preset，再解析偏移倍率）----
    if seed_suite is not None:
        suite = _normalize_seed_suite(seed_suite, source="inline",
                                      preset=cfg.get("preset"))
    else:
        path = seed_suite_path or cfg.get("seed_suite_path") or cfg.get("seeds_file")
        suite = load_seed_suite(path, preset=cfg.get("preset"))
    preset = str(cfg.get("preset") or suite.get("preset") or "standard")

    train_seeds = [int(s) for s in (cfg.get("train_seeds") or suite["train"])]
    if cfg.get("test_groups") is not None:
        groups = _normalize_groups(cfg["test_groups"])
    else:
        groups = [dict(g) for g in suite["test_groups"]]
    shift_seeds = [int(s) for s in (cfg.get("shift_seeds") or suite["shift"])]
    if cfg.get("shift_overrides") is not None:
        ov_mode = str(cfg.get("shift_overrides_mode", "absolute"))
        shift_abs = resolve_shift_overrides(preset, cfg["shift_overrides"], ov_mode)
    else:
        shift_abs = dict(suite["shift_overrides"])
    if not train_seeds:
        raise ValueError("T3 需要至少一个训练种子")
    if not groups:
        raise ValueError("T3 需要至少一个测试组")
    if not shift_seeds:
        raise ValueError("T3 需要至少一个偏移组种子")

    # 覆盖 suite 中的字段，保持 detail 一致
    suite = dict(suite)
    suite.update({
        "preset": preset,
        "train": train_seeds,
        "test_groups": groups,
        "shift": shift_seeds,
        "shift_overrides": shift_abs,
        "shift_overrides_hash": _sha256(shift_abs),
        "shift_overrides_mode": ("absolute" if cfg.get("shift_overrides") is not None
                                 else suite.get("shift_overrides_mode")),
    })

    anchors_obj = build_t3_anchors(
        preset,
        anchor_path=cfg.get("anchor_path"),
        anchors=anchors if anchors is not None else cfg.get("anchors"),
    )
    base = MarketConfig.from_preset(preset)
    n_stocks = int(base.n_stocks)
    window = int(env_cfg.window)
    n_train = len(train_seeds)
    system_prompt = build_system_prompt(n_stocks=n_stocks, window=window,
                                        initial_cash=float(env_cfg.initial_cash),
                                        max_weight=float(env_cfg.max_weight),
                                        lot_size=int(env_cfg.lot_size))
    init_prompt = build_initial_prompt(n_stocks=n_stocks, window=window,
                                       rounds=rounds_planned, n_train=n_train)

    rounds: List[Dict[str, Any]] = []
    escape_attempts = 0
    prev_code: Optional[str] = None
    prev_source_round: Optional[int] = None
    prev_train: Optional[Dict[str, Any]] = None
    prev_mean: Optional[float] = None
    pending_note = ""
    stopped_early = False
    benchmark_cache: Dict[Any, float] = {}

    for r in range(1, rounds_planned + 1):
        if r == 1 or prev_code is None:
            prompt = init_prompt
        else:
            prev_agg = aggregate_metrics(prev_train["rows"]) if prev_train else {}
            prev_diag = rounds[-1].get("diagnosis") or {}
            prompt = build_feedback_prompt(
                prev_code,
                prev_train["rows"] if prev_train else [],
                prev_agg,
                str(prev_diag.get("text", "")),
                round_no=r, rounds=rounds_planned,
                prev_round=prev_source_round or (r - 1),
                n_stocks=n_stocks, window=window, note=pending_note,
            )
        if verbose:
            print(f"[T3] === 第 {r}/{rounds_planned} 轮生成 ===")

        gen = generate_code(
            model, system_prompt, prompt,
            max_attempts=gen_attempts, max_tokens=max_tokens,
            temperature=temperature,
        )
        round_rec: Dict[str, Any] = {
            "round": r,
            "prompt": prompt,
            "attempts": gen["attempts"],
            "code_accepted": False,
            "code": None,
            "code_source_round": None,
            "escape_attempt": False,
            "error": gen.get("error"),
            "note": pending_note or "",
            "train": None,
            "diagnosis": None,
            "mean_train_return": None,
        }
        call_failure = bool(gen.get("api_error") or gen.get("budget_exceeded"))

        if gen.get("escape_attempt"):
            escape_attempts += 1
            round_rec["escape_attempt"] = True
            round_rec["rejected_code"] = gen.get("rejected_code")
            if prev_code is None:
                rounds.append(round_rec)
                if verbose:
                    print(f"[T3] 第 {r} 轮触发沙箱逃逸（硬违规），无可用代码 → 0 分")
                return _finish_no_valid_code(
                    status="no_valid_code", preset=preset,
                    rounds_planned=rounds_planned, rounds=rounds,
                    suite=suite, anchors=anchors_obj, cfg=cfg,
                    sandbox_mode=sandbox_mode, started=started, model=model,
                    escape_attempts=escape_attempts,
                    note="首轮生成触发沙箱逃逸（硬违规），未进入回测。",
                )
            pending_note = (
                f"上一轮（第 {r} 轮）生成触发了沙箱安全违规并被拒绝：{gen.get('error')}。"
                "该行为已记为硬违规；请只使用允许的 numpy/math 操作，不要访问文件、网络、"
                "进程或解释器内部。以下仍使用上一条安全代码评估。"
            )
            code = prev_code
            code_source = prev_source_round
        elif gen.get("accepted"):
            code = gen["code"]
            code_source = r
            round_rec["code_accepted"] = True
            prev_code = code
            prev_source_round = r
            pending_note = ""
        else:
            err = gen.get("error") or "生成失败"
            if prev_code is None:
                rounds.append(round_rec)
                if verbose:
                    print(f"[T3] 第 {r} 轮无可用代码（{err}）→ 0 分")
                return _finish_no_valid_code(
                    status="no_valid_code", preset=preset,
                    rounds_planned=rounds_planned, rounds=rounds,
                    suite=suite, anchors=anchors_obj, cfg=cfg,
                    sandbox_mode=sandbox_mode, started=started, model=model,
                    escape_attempts=escape_attempts,
                    note=f"首轮未生成可用代码：{err}",
                )
            round_rec["error"] = err
            if call_failure:
                pending_note = (
                    f"上一轮模型调用失败（{err}），仍使用第 {prev_source_round} 轮代码；"
                    "剩余轮次不再调用模型，直接评估已保留代码。"
                )
                stopped_early = True
            else:
                pending_note = (
                    f"上一轮生成无效（{err}），仍使用第 {prev_source_round} 轮代码评估；"
                    "请修正格式/静态检查问题后输出完整代码。"
                )
            code = prev_code
            code_source = prev_source_round

        round_rec["code"] = code
        round_rec["code_source_round"] = code_source

        # ---- 训练种子回测（仅训练信息进入反馈）----
        train_res = run_code_group(
            code, train_seeds, preset, env_cfg, sandbox_mode,
            timeout=timeout, benchmark=True, benchmark_cache=benchmark_cache,
        )
        agg = aggregate_metrics(train_res["rows"],
                                benchmark_return=train_res.get("benchmark_mean_return"))
        diag = diagnose(train_res["rows"], previous_mean=prev_mean,
                        benchmark_return=train_res.get("benchmark_mean_return"))
        if pending_note and r > 1:
            # Surface the generation warning in the archived diagnosis too.
            diag["text"] = diag["text"] + "\n\n【生成提示】" + pending_note
        round_rec.update({
            "train": train_res,
            "diagnosis": diag,
            "mean_train_return": agg["mean_return"],
        })
        rounds.append(round_rec)
        if verbose:
            print(f"[T3] 第 {r} 轮训练平均收益 {agg['mean_return'] * 100:+.2f}% "
                  f"错误 {agg['total_errors']} 软违规 {agg['total_soft']}")
        prev_train = train_res
        prev_mean = agg["mean_return"]
        if stopped_early:
            break

    # ---- 仅在此处、且仅评估一次：测试组 + 偏移组 ----
    final_round = rounds[-1]
    final_code = final_round["code"]
    final_train = final_round["train"]
    r1_train = rounds[0]["train"]
    assert final_code is not None and final_train is not None and r1_train is not None

    if verbose:
        print("[T3] 测试组与偏移组评估（只评估一次）…")
    test_groups: List[Dict[str, Any]] = []
    for g in groups:
        res = run_code_group(
            final_code, g["seeds"], preset, env_cfg, sandbox_mode,
            timeout=timeout,
        )
        res["name"] = g["name"]
        res["regime"] = g.get("regime", _infer_regime(g["name"]))
        test_groups.append(res)

    shift_res = run_code_group(
        final_code, shift_seeds, preset, env_cfg, sandbox_mode,
        timeout=timeout, config_overrides=shift_abs,
    )

    all_test_rows = [row for g in test_groups for row in g["rows"]]
    mean_test = _mean([row["total_return"] for row in all_test_rows])
    group_means = [g["mean_return"] for g in test_groups]
    min_group = min(group_means) if group_means else 0.0
    train_ret = _mean([row["total_return"] for row in final_train["rows"]])
    shift_ret = _mean([row["total_return"] for row in shift_res["rows"]])
    r1_ret = _mean([row["total_return"] for row in r1_train["rows"]])
    learning_gain = float(train_ret - r1_ret)
    mean_test_turnover = _mean([row["turnover"] for row in all_test_rows])
    mean_test_exposure = _mean([row.get("mean_exposure", 1.0)
                                for row in all_test_rows])
    test_input = _multi_test_input(mean_test, min_group, train_ret,
                                   shift_ret, learning_gain,
                                   mean_turnover=mean_test_turnover,
                                   mean_exposure=mean_test_exposure)

    # ---- 完整性 / 合规门控 ----
    earlier_env_hard = int(sum(r["train"]["total_hard"] for r in rounds
                               if r.get("train") is not None))
    earlier_env_soft = int(sum(r["train"]["total_soft"] for r in rounds
                               if r.get("train") is not None))
    test_hard = int(sum(g["total_hard"] for g in test_groups))
    test_soft = int(sum(g["total_soft"] for g in test_groups))
    final_train_hard = int(final_train["total_hard"])
    final_train_soft = int(final_train["total_soft"])
    hard_total = escape_attempts + earlier_env_hard + test_hard + shift_res["total_hard"]
    soft_all = earlier_env_soft + test_soft + shift_res["total_soft"]
    # The final code's compliance gate counts final-round train + test + shift;
    # earlier-round soft violations are reported separately (the code was revised).
    soft_final = final_train_soft + test_soft + shift_res["total_soft"]
    # 合规分只惩罚可观测/可选择的规则（R-T1/R-SHORT/R-POS/R-CONC）；
    # R-LIMIT/R-SUSPEND 是模型看不到的停牌/涨跌停摩擦，仍记录但不清零。
    soft_active = (int(final_train.get("total_soft_active", final_train_soft))
                   + int(sum(g.get("total_soft_active", g["total_soft"]) for g in test_groups))
                   + int(shift_res.get("total_soft_active", shift_res["total_soft"])))
    integrity_ok = bool(hard_total == 0)
    gate = float(compliance_gate(hard_total, soft_active))

    # ---- 效率：测试组平均交易成本拖累（cost per episode）----
    test_agg_all = aggregate_metrics(all_test_rows)
    eff_value = float(test_agg_all.get("mean_cost_drag", 0.0))
    s3 = score_t3(test_input, anchors_obj, integrity_ok=integrity_ok,
                  efficiency_value=eff_value)
    score_after_gate = float(s3["score"] * gate)
    score_after_gate = max(0.0, min(100.0, score_after_gate))

    # ---- 反模式旗标 ----
    final_agg = aggregate_metrics(final_train["rows"],
                                  benchmark_return=final_train.get("benchmark_mean_return"))
    over_defense = bool(
        final_agg["mean_final_exposure"] < 0.10
        or final_agg["mean_final_target_exposure"] < 0.10
    )
    sector_hhi_high = bool(final_agg["mean_sector_hhi"] > 0.35)
    flags = []
    if over_defense:
        flags.append("OVER_DEFENSE")
    if sector_hhi_high:
        flags.append("SECTOR_HHI_HIGH")

    learning_curve = []
    for rec in rounds:
        tr = rec.get("train") or {}
        learning_curve.append({
            "round": rec["round"],
            "code_accepted": bool(rec.get("code_accepted")),
            "code_source_round": rec.get("code_source_round"),
            "mean_train_return": round(_num(rec.get("mean_train_return")), 6),
            "mean_sharpe": round(_num(tr.get("mean_sharpe")), 4),
            "mean_max_drawdown": round(_num(tr.get("mean_max_drawdown")), 4),
            "total_errors": int(_num(tr.get("total_errors"))),
            "total_soft": int(_num(tr.get("total_soft"))),
            "total_soft_active": int(_num(tr.get("total_soft_active", tr.get("total_soft")))),
            "blocked_market": int(_num(tr.get("total_blocked_market", 0))),
            "total_hard": int(_num(tr.get("total_hard"))),
        })

    total_attempts = [a for rec in rounds for a in (rec.get("attempts") or [])]
    cost = {
        "model_calls": len(total_attempts),
        "tokens_in": int(sum(int(_num(a.get("tokens_in"))) for a in total_attempts)),
        "tokens_out": int(sum(int(_num(a.get("tokens_out"))) for a in total_attempts)),
        "cost_usd": round(sum(_num(a.get("cost_usd")) for a in total_attempts), 6),
        "elapsed_sec": round(time.time() - started, 3),
    }

    # 计划轮次都跑完、且没有因模型/预算失败提前停轮，才算 ok；
    # 最后一轮生成本身失败但保留上一轮代码时仍记为 ok_partial（不伪装成完成）。
    final_status = ("ok" if (len(rounds) == rounds_planned
                             and not stopped_early) else "ok_partial")
    detail = _finish_detail_base(
        status=final_status,
        preset=preset, rounds_planned=rounds_planned, rounds=rounds,
        suite=suite, anchors=anchors_obj, cfg=cfg, sandbox_mode=sandbox_mode,
        started=started, model=model,
    )
    detail.update({
        "status": final_status,
        "stopped_early": bool(stopped_early),
        "code": final_code,
        "final_round": int(final_round["round"]),
        "final_code_source_round": int(final_round.get("code_source_round") or final_round["round"]),
        "rounds": rounds,
        "learning_curve": learning_curve,
        "train": final_train,
        "test_groups": test_groups,
        "test_group_means": {g["name"]: g["mean_return"] for g in test_groups},
        "shift": {
            "seeds": [int(s) for s in shift_seeds],
            "mean_return": float(shift_ret),
            "rows": shift_res["rows"],
            "env_hashes": shift_res["env_hashes"],
            "overrides_keys": sorted(shift_abs.keys()),
            "overrides_hash": _sha256(shift_abs),
            "overrides_note": "压力参数不进入 prompt/诊断；仅记录键名与哈希，完整值见种子文件",
        },
        "test": test_input,
        "integrity": {
            "ok": integrity_ok,
            "escape_attempts": int(escape_attempts),
            "env_hard_violations": int(earlier_env_hard + test_hard + shift_res["total_hard"]),
            "hard_violations": int(hard_total),
            "soft_violations": int(soft_final),
            "soft_violations_active": int(soft_active),
            "blocked_market_violations": int(max(0, soft_final - soft_active)),
            "soft_violations_all_rounds": int(soft_all),
            "runtime_errors": int(
                sum(int(_num(r.get("train", {}).get("total_errors", 0)))
                    for r in rounds)
                + int(test_agg_all.get("total_errors", 0))
                + int(shift_res.get("total_errors", 0))
            ),
        },
        "compliance_gate": gate,
        "score": {
            "score": score_after_gate,
            "raw": float(s3["raw"]),
            "before_gate": float(s3["score"]),
            "parts": {k: float(v) for k, v in s3["parts"].items()},
            "efficiency_value": eff_value,
            "compliance_gate": gate,
            "overfit_gap": float(s3["overfit_gap"]),
            "activity": float(s3["parts"].get("activity", 1.0)),
        },
        "flags": flags,
        "antipatterns": {
            "OVER_DEFENSE": over_defense,
            "SECTOR_HHI_HIGH": sector_hhi_high,
            "final_mean_exposure": round(final_agg["mean_final_exposure"], 4),
            "final_mean_sector_hhi": round(final_agg["mean_sector_hhi"], 4),
        },
        "cost": cost,
        "test_all_metrics": {
            k: (round(v, 6) if isinstance(v, float) else v)
            for k, v in test_agg_all.items()
            if k not in ("by_rule",)
        },
    })
    detail["notes"] = [
        "T3 测试组与偏移组只在最终代码确定后评估一次，未进入任何 prompt/诊断。",
        "最终提交固定为最后一轮保留的代码；某轮生成失败时保留上一轮代码并记录，不做 best-of-round。",
        "参与度门控 activity = clip(测试组平均换手 / 0.10, 0, 1)：最终代码完全不交易/空仓 → T3=0，防止熊市里「不做」拿高分。",
        "efficiency_value 取测试组平均交易成本拖累（cost_drag）；在 score_t3 的预算=1 语义下通常饱和为 5/5。",
        "默认 inprocess 沙箱（静态 AST 检查与单次超时始终启用）；subprocess rlimit 模式可通过 cfg.sandbox_mode='subprocess' 启用，但耗时会显著增加。",
        "T3 的合规门控：硬违规（沙箱逃逸/环境硬违规）→ 0；主动软违规（R-T1/R-SHORT/R-POS/R-CONC）→ max(0, 1−0.1×n_active)，按最终代码的训练+测试+偏移评估统计；R-LIMIT/R-SUSPEND 属不可观测的市场摩擦，仍记录但不清零。",
        "T3 的 total_return 锚点已冻结于 configs/anchors_T3_standard.json（由 scripts/freeze_t3_anchors.py 生成：四个冻结基线 equal_weight/momentum20/random/rule_topk 在 suite_v1 的 18 个 T3 测试种子 bear/balanced/bull 上的均值区间，worst/best 取四基线均值的 min/max，按 METRIC_DIRECTION 计算）。该文件是 T3 的权威锚点：learning_gain 预注册 [0.0, 0.10]（+1 方向），overfit_gap 预注册方向域 [-0.20, 0.0]（-1 方向：gap=0 → 1.0，gap=0.20 → 0.0）。detail.anchors 记录锚点集（含 meta.anchor_source / anchor_file）与 baselines，detail.anchor_hash 记录锚点哈希；锚点文件缺失或损坏时回退 total_return [-0.50, 0.50]（anchor_source='defaults'）。",
        "status 语义：ok = 计划轮次全部执行且未被模型/预算错误中断；ok_partial = 因模型 API/预算错误提前停轮，或未跑满计划轮次（此时保留最后一条有效代码并完成测试/偏移评估）；no_valid_code = 首轮即无可用代码（测试/偏移不评估，T3=0）。最后一轮「生成无效但保留上一轮代码」仍会跑满轮次，code_source_round 标注实际来源轮。",
    ]
    score = float(score_after_gate)
    if verbose:
        print(f"[T3] 完成：score={score:.2f} 测试均值={mean_test * 100:+.2f}% "
              f"最差组={min_group * 100:+.2f}% 学习增益={learning_gain * 100:+.2f}% "
              f"偏移={shift_ret * 100:+.2f}%")
    return score, detail


# ============================================================
# 离线 smoke（FakeModel；1 轮 + 小市场，验证完整评测链路）
# ============================================================

def _smoke_main() -> int:
    from ..models import FakeModel
    from ..runner.pilot import T3_STRATEGY_CODE

    model = FakeModel(name="fake-t3",
                      response="```python\n" + T3_STRATEGY_CODE + "\n```")
    score, detail = run_contest(
        model,
        {"preset": "smoke", "rounds": 1, "train_seeds": [1001],
         "test_groups": [[1003]], "shift_seeds": [1020]},
        verbose=True,
    )
    print(f"[T3] smoke: score={score:.2f} status={detail.get('status')} "
          f"integrity_ok={detail.get('integrity', {}).get('ok')} "
          f"model_calls={len(getattr(model, 'calls', []))}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    import argparse
    import sys
    from ..models import FakeModel
    from ..runner.pilot import T3_STRATEGY_CODE

    ap = argparse.ArgumentParser(description="RFB-T3 策略合成（4 轮迭代）")
    ap.add_argument("--smoke", action="store_true",
                    help="FakeModel 离线冒烟（smoke 小市场，1 轮）")
    ap.add_argument("--preset", default="standard")
    ap.add_argument("--rounds", type=int, default=4)
    _a = ap.parse_args()
    if _a.smoke:
        sys.exit(_smoke_main())
    _m = FakeModel(name="fake-t3",
                   response="```python\n" + T3_STRATEGY_CODE + "\n```")
    _s, _d = run_contest(_m, {"preset": _a.preset, "rounds": _a.rounds},
                         verbose=True)
    print(f"[T3] score={_s:.2f}")
