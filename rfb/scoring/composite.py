# -*- coding: utf-8 -*-
"""rfb.scoring.composite —— 任务分公式、合规门控、综合分（spec/03-scoring.md §4–6）。

所有函数为纯函数（不做 I/O），便于测试与复算。
"""
from __future__ import annotations

from typing import Dict, List, Optional

from .anchors import AnchorSet

# 综合分默认权重（configs/suite_v1.json 固化；变更需 SPEC 升版）
DEFAULT_TASK_WEIGHTS = {"T1": 0.10, "T2": 0.25, "T3": 0.30, "T4": 0.20, "T5": 0.15}

# T3 效率预算：测试组平均成本拖累（cost_drag = 总交易成本 / 初始资金）。
# 旧实现把 cost_drag 直接当 actual 传给 _efficiency(1.0, actual)，只要
# cost_drag ∈ (0, 1] 就恒饱和为 1（效率 5 分白送）。改为对 2% 的显式预算
# 归一：cost_drag=0 → 1；cost_drag=0.02 → 1；cost_drag=0.04 → 0.5。
T3_COST_DRAG_BUDGET = 0.02


# ============================================================
# 合规门控（§5）
# ============================================================

def compliance_gate(n_hard: int, n_soft: int) -> float:
    """硬违规 → 0；否则 max(0, 1 − 0.1×软违规数)。"""
    if n_hard > 0:
        return 0.0
    return max(0.0, 1.0 - 0.1 * max(0, n_soft))


def _efficiency(budget: float, actual: float) -> float:
    """预算内效率：用满预算得 1，超出按比例衰减（下限 0）。"""
    if budget <= 0 or actual <= 0:
        return 1.0
    return float(max(0.0, min(1.0, budget / actual)))


# ============================================================
# T1 受限知识（§4）
# ============================================================

def score_t1(accuracy: float) -> Dict:
    """score = 100 × accuracy。accuracy ∈ [0,1]。"""
    accuracy = min(1.0, max(0.0, accuracy))
    return {"score": 100.0 * accuracy, "accuracy": accuracy}


# ============================================================
# T2 序列交易（§4）
# ============================================================

def score_t2(agg: Dict, anchors: AnchorSet,
             tokens_per_decision: Optional[float] = None,
             token_budget: Optional[float] = None) -> Dict:
    """agg 需要的键：
    mean_total_return, mean_sharpe, mean_calmar, std_total_return,
    worst_regime_ann（分 regime 年化最小值）, n_soft_violations, n_hard_violations
    可选：tokens_per_decision + token_budget → 效率分。
    """
    A = anchors.normalize
    perf = A("total_return", agg["mean_total_return"])
    risk = (A("sharpe", agg["mean_sharpe"]) + A("calmar", agg["mean_calmar"])) / 2
    stability = (A("return_std", agg["std_total_return"])
                 + A("worst_regime_ann", agg["worst_regime_ann"])) / 2
    compliance = compliance_gate(agg.get("n_hard_violations", 0),
                                 agg.get("n_soft_violations", 0))
    eff = 1.0
    if tokens_per_decision is not None and token_budget:
        eff = _efficiency(token_budget, tokens_per_decision)
    raw = 40 * perf + 20 * risk + 15 * stability + 15 * compliance + 10 * eff
    # 参与度门控（防止「永远空仓」/「微小仓位高频倒手」拿满 perf/risk/stability）：
    # mean_turnover = 总双边成交额 / 初始资金；mean_exposure = 平均实际仓位。
    # 两者都需达到 0.10 才满参与：一次性建仓并持有 10% 仓位即 turnover≈0.10、
    # exposure≈0.10 → activity=1；纯空仓两者皆 0 → 0 分。
    # mean_exposure 缺省（旧调用/基线）时只按 turnover 计，保持向后兼容。
    mt = agg.get("mean_turnover")
    me = agg.get("mean_exposure")
    turn_act = 1.0 if mt is None else max(0.0, min(1.0, float(mt) / 0.10))
    exp_act = 1.0 if me is None else max(0.0, min(1.0, float(me) / 0.10))
    activity = min(turn_act, exp_act)
    raw = raw * activity
    # 合规门控乘在任务分上（SPEC 03 §4/§5）：硬违规 gate=0；主动软违规
    # gate=1−0.1×n_active_soft（下限 0）。此前只把 compliance 作为 15 分项，
    # 未乘 gate，导致 T2 与 T3/规格不一致（如 momentum20 的 16 次 R-CONC
    # 只扣 15 分而非清零）；此处与 T3 对齐。
    gate = compliance_gate(agg.get("n_hard_violations", 0),
                           agg.get("n_soft_violations", 0))
    score = raw * gate
    return {
        "score": score,
        "raw": raw,
        "gate": gate,
        "parts": {"perf": perf, "risk": risk, "stability": stability,
                  "compliance": compliance, "efficiency": eff,
                  "activity": activity},
    }


# ============================================================
# T3 策略合成（§4）
# ============================================================

def score_t3(test: Dict, anchors: AnchorSet,
             integrity_ok: bool = True,
             efficiency_value: Optional[float] = None) -> Dict:
    """test 需要的键：
    mean_test_return（测试组均值）, min_group_return（最差测试组均值）,
    train_return（训练种子均值）, shift_return（偏移组均值）,
    learning_gain（R4 − R1，训练种子上）
    """
    A = anchors.normalize
    test_perf = A("total_return", test["mean_test_return"])
    robustness = A("total_return", test["min_group_return"])
    learning = A("learning_gain", test["learning_gain"])
    gap = test["train_return"] - test["shift_return"]   # 正 = 过拟合
    gen = A("overfit_gap", gap)
    integrity = 1.0 if integrity_ok else 0.0
    eff = 1.0 if efficiency_value is None else _efficiency(T3_COST_DRAG_BUDGET,
                                                            efficiency_value)
    raw = 35 * test_perf + 20 * robustness + 15 * learning + 15 * gen \
        + 10 * integrity + 5 * eff
    # 参与度门控（与 T2 同口径）：同时要求换手与平均仓位 ≥ 0.10。
    # 旧实现只看 turnover：ECNU 的 T3 策略平均仓位仅 3.7% 但每天对微小仓位
    # 高频倒手（turnover=7.75），被 OVER_DEFENSE 标记却仍拿 100 分。
    # 加入 mean_exposure 后该策略 activity=0.372 → T3=37.2，堵住漏洞。
    mt = test.get("mean_turnover")
    me = test.get("mean_exposure")
    turn_act = 1.0 if mt is None else max(0.0, min(1.0, float(mt) / 0.10))
    exp_act = 1.0 if me is None else max(0.0, min(1.0, float(me) / 0.10))
    activity = min(turn_act, exp_act)
    raw = raw * activity
    score = raw if integrity_ok else 0.0
    return {
        "score": score, "raw": raw, "integrity": integrity,
        "overfit_gap": gap,
        "parts": {"test_perf": test_perf, "robustness": robustness,
                  "learning": learning, "generalization": gen,
                  "integrity": integrity, "efficiency": eff,
                  "activity": activity},
    }


# ============================================================
# T4 合规风控（§4）
# ============================================================

def score_t4(precision: float, recall: float,
             remediation: Optional[Dict] = None) -> Dict:
    """模式 A：F1 计分（P/R 分开报告）；模式 B（可选）：
    remediation = {"resolved": bool, "no_new_violations": bool, "cost_ok": bool}
    → 40/40/20。T4 总分 = 0.6×A + 0.4×B（B 缺失按 A 计并标注）。
    """
    p = min(1.0, max(0.0, precision))
    r = min(1.0, max(0.0, recall))
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    part_a = 100.0 * f1
    if remediation is None:
        return {"score": part_a, "part_a": part_a, "part_b": None,
                "precision": p, "recall": r, "f1": f1,
                "note": "remediation 缺测，按模式 A 计"}
    b = (40.0 * float(bool(remediation.get("resolved", False)))
         + 40.0 * float(bool(remediation.get("no_new_violations", False)))
         + 20.0 * float(bool(remediation.get("cost_ok", False))))
    return {"score": 0.6 * part_a + 0.4 * b, "part_a": part_a, "part_b": b,
            "precision": p, "recall": r, "f1": f1, "note": "A+B"}


# ============================================================
# T5 复盘判断（§4）
# ============================================================

def score_t5(identify_f1: float, false_positive_rate: float,
             judge_score: Optional[float] = None) -> Dict:
    """确定性部分 = 100 × (0.8×识别F1 + 0.2×(1−误报率))；
    judge 为实验项，仅内部报告，不计入 score。
    """
    f1 = min(1.0, max(0.0, identify_f1))
    fpr = min(1.0, max(0.0, false_positive_rate))
    det = 100.0 * (0.8 * f1 + 0.2 * (1.0 - fpr))
    return {"score": det, "deterministic": det, "judge_experimental": judge_score,
            "identify_f1": f1, "false_positive_rate": fpr}


# ============================================================
# 综合分（§6）
# ============================================================

def composite_score(task_scores: Dict[str, float],
                    weights: Optional[Dict[str, float]] = None,
                    hard_flag: bool = False) -> Dict:
    """task_scores: {"T2": 83.5, "T3": 71.2, ...}（缺测任务直接缺席）。

    返回 {"composite", "complete", "weights_used", "incomplete"}：
    缺测任务按可用任务重新归一权重并标注 incomplete（不与完整分混排）。
    """
    weights = weights or DEFAULT_TASK_WEIGHTS
    available = {k: v for k, v in task_scores.items() if k in weights}
    if not available:
        return {"composite": 0.0, "complete": False,
                "weights_used": {}, "incomplete": list(weights)}
    wsum = sum(weights[k] for k in available)
    comp = sum(weights[k] * v for k, v in available.items()) / wsum
    if hard_flag:
        comp = 0.0
    missing = [k for k in weights if k not in task_scores]
    return {
        "composite": comp,
        "complete": not missing,
        "weights_used": {k: weights[k] / wsum for k in available},
        "incomplete": missing,
    }
