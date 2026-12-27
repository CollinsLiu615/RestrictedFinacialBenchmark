# -*- coding: utf-8 -*-
"""rfb.runner.cli —— RFB 评测入口。

  python3 -m rfb.runner.cli smoke     无 key 冒烟：基线+锚点+任务库自检+沙箱+T2 管线
  python3 -m rfb.runner.cli score     完整评测（需 configs/models.json + API key 环境变量/--key-file）
  python3 -m rfb.runner.cli report    汇总 data/results/ 全部 score 结果为总榜
  python3 -m rfb.runner.cli t1-demo   T1 题库演示 + 求解器自检
  python3 -m rfb.runner.cli t4-demo   T4 场景演示 + 完美/空提交对照
  python3 -m rfb.runner.cli seeds     生成 regime 平衡种子集（T-010）

`score` 的最终口径（RFB-SPEC v1.0.0，见 spec/03-scoring.md）：
  T1 = 100 × accuracy（含困难模板）
  T2 = score_t2（四基线绝对锚点 + activity × compliance_gate）
  T3 = R1–R4 策略合成（冻结 T3 锚点 + activity × compliance_gate）
  T4 = 0.6 × 检测 F1×100 + 0.4 × 整改分（0–100）
  T5 = 100 × (0.8 × 识别 F1 + 0.2 × (1 − 误报率))
  composite = 0.10·T1 + 0.25·T2 + 0.30·T3 + 0.20·T4 + 0.15·T5
每个任务分附跨样本 bootstrap 95% CI（B=1000）。
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import threading
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import rfb
from rfb.env.baselines import build_baseline_anchors, compute_baselines
from rfb.env.config import MarketConfig, env_hash
from rfb.env.market import EnvConfig, MarketSimulator
from rfb.reporting import (anchor_key, build_leaderboard, load_all_results,
                           render_html, render_markdown, write_manifest,
                           write_results_json, write_leaderboard_md)
from rfb.scoring.composite import (DEFAULT_TASK_WEIGHTS, composite_score,
                                   score_t1, score_t2, score_t3, score_t4,
                                   score_t5)
from rfb.scoring.metrics import bootstrap_ci, regime_decomposition

BENCHMARK_VERSION = "1.0.0"
BOOTSTRAP_B = 1000


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _mean(xs) -> float:
    xs = list(xs)
    return float(np.mean(xs)) if xs else 0.0


def _std(xs) -> float:
    xs = list(xs)
    return float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0


def _load_suite() -> dict:
    p = ROOT / "configs" / "suite_v1.json"
    if not p.exists():
        sys.exit(f"缺少套件配置 {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _file_hash(path: Path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


# ============================================================
# 并发 / 记录工具
# ============================================================

def _safe_call(fn, x) -> Dict[str, Any]:
    try:
        return {"ok": True, "value": fn(x), "error": None}
    except Exception as exc:  # noqa: BLE001 - API/network failures are data
        return {"ok": False, "value": None,
                "error": f"{type(exc).__name__}: {str(exc)[:400]}"}


def _parallel_map(fn, items: Sequence[Any], workers: int = 1) -> List[Dict[str, Any]]:
    """Run ``_safe_call(fn, item)`` over items, preserving order."""
    items = list(items)
    if not items:
        return []
    w = max(1, int(workers or 1))
    if w == 1 or len(items) == 1:
        return [_safe_call(fn, x) for x in items]
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(w, len(items))) as ex:
        return list(ex.map(lambda x: _safe_call(fn, x), items))


class ModelRecorder:
    """Transparent wrapper recording per-call usage, served model names and latency.

    Every call (success or failure) appends one record; ``snapshot(since=k)``
    aggregates records from index ``k`` onward so the runner can attribute
    usage to individual tasks (and merge task-level reruns later).
    """

    def __init__(self, inner: Any):
        self.inner = inner
        self._lock = threading.Lock()
        self._records: List[Dict[str, Any]] = []

    @property
    def name(self) -> str:
        return str(getattr(self.inner, "name", "model"))

    @property
    def provider(self) -> str:
        return str(getattr(self.inner, "provider", ""))

    def mark(self) -> int:
        with self._lock:
            return len(self._records)

    def complete(self, messages, **kwargs):
        started = time.perf_counter()
        try:
            reply = self.inner.complete(messages, **kwargs)
        except Exception as exc:
            with self._lock:
                self._records.append({
                    "ok": False,
                    "latency_ms": (time.perf_counter() - started) * 1000.0,
                    "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0,
                    "served_model": "", "finish_reason": "",
                    "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                })
            raise
        dt_ms = (time.perf_counter() - started) * 1000.0
        usage = getattr(reply, "usage", None)
        with self._lock:
            self._records.append({
                "ok": True,
                "latency_ms": dt_ms,
                "tokens_in": int(getattr(usage, "tokens_in", 0) or 0),
                "tokens_out": int(getattr(usage, "tokens_out", 0) or 0),
                "cost_usd": float(getattr(reply, "cost_usd", 0.0) or 0.0),
                "served_model": str(getattr(reply, "model", "") or ""),
                "finish_reason": str(getattr(reply, "finish_reason", "") or ""),
                "error": None,
            })
        return reply

    def snapshot(self, since: int = 0) -> Dict[str, Any]:
        with self._lock:
            recs = list(self._records[max(0, int(since)):])
        return _aggregate_records(recs)


def _aggregate_records(recs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    ok = [r for r in recs if r.get("ok")]
    bad = [r for r in recs if not r.get("ok")]
    lat = [float(r["latency_ms"]) for r in recs if r.get("latency_ms") is not None]
    served: Counter = Counter()
    finishes: Counter = Counter()
    for r in ok:
        served[str(r.get("served_model") or "")] += 1
        finishes[str(r.get("finish_reason") or "")] += 1
    errors = [str(r.get("error") or "") for r in bad][:30]
    tokens_in = int(sum(int(r.get("tokens_in", 0)) for r in recs))
    tokens_out = int(sum(int(r.get("tokens_out", 0)) for r in recs))
    return {
        "calls": len(ok),
        "failures": len(bad),
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "tokens_total": tokens_in + tokens_out,
        "cost_usd": round(float(sum(float(r.get("cost_usd", 0.0)) for r in recs)), 6),
        "served_models": dict(served),
        "finish_reasons": dict(finishes),
        "latency_ms_mean": round(float(np.mean(lat)), 1) if lat else 0.0,
        "latency_ms_p95": round(float(np.percentile(lat, 95)), 1) if lat else 0.0,
        "latency_ms_max": round(float(max(lat)), 1) if lat else 0.0,
        "errors": errors,
    }


def _sum_usage(usages: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge several usage snapshots (used for task-level reruns)."""
    usages = [u for u in usages if isinstance(u, dict)]
    if not usages:
        return _aggregate_records([])
    calls = sum(int(u.get("calls", 0)) for u in usages)
    failures = sum(int(u.get("failures", 0)) for u in usages)
    tokens_in = sum(int(u.get("tokens_in", 0)) for u in usages)
    tokens_out = sum(int(u.get("tokens_out", 0)) for u in usages)
    served: Counter = Counter()
    finishes: Counter = Counter()
    errors: List[str] = []
    for u in usages:
        served.update(u.get("served_models") or {})
        finishes.update(u.get("finish_reasons") or {})
        errors.extend((u.get("errors") or [])[:30])
    lat_mean = (sum(float(u.get("latency_ms_mean", 0.0)) * int(u.get("calls", 0))
                     for u in usages) / calls) if calls else 0.0
    return {
        "calls": calls,
        "failures": failures,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "tokens_total": tokens_in + tokens_out,
        "cost_usd": round(sum(float(u.get("cost_usd", 0.0)) for u in usages), 6),
        "served_models": dict(served),
        "finish_reasons": dict(finishes),
        "latency_ms_mean": round(lat_mean, 1),
        "latency_ms_p95": max((float(u.get("latency_ms_p95", 0.0)) for u in usages),
                               default=0.0),
        "latency_ms_max": max((float(u.get("latency_ms_max", 0.0)) for u in usages),
                               default=0.0),
        "errors": errors[:30],
    }


def _ci_for(values: Sequence[float], B: int = BOOTSTRAP_B) -> Dict[str, float]:
    return bootstrap_ci([float(v) for v in values], B=B, seed=0)


# ============================================================
# 任务级评测（真实模型路径）
# ============================================================

def _run_t1(model, c: dict, workers: int) -> Tuple[float, Dict[str, Any], List[dict]]:
    from rfb.tasks import t1_knowledge as t1m
    items = t1m.generate_items(n=int(c.get("n_items", 40)),
                               seed=int(c.get("seed", 20261225)),
                               lang=str(c.get("lang", "zh")))
    max_tokens = int(c.get("max_tokens", 4096))

    def one(it: dict) -> str:
        reply = model.complete(
            [{"role": "user", "content": t1m.render_prompt(it)}],
            max_tokens=max_tokens)
        return reply.text

    outs = _parallel_map(one, items, workers)
    responses: List[str] = []
    errors: List[str] = []
    for r in outs:
        if r["ok"]:
            responses.append(r["value"] or "")
        else:
            responses.append("")
            errors.append(r["error"] or "")
    ev = t1m.evaluate_t1(items, responses)
    s = score_t1(ev["accuracy"])
    rows = []
    by_diff: Dict[str, List[bool]] = {}
    for it, row, resp in zip(items, ev["rows"], responses):
        diff = str(it.get("difficulty", "standard"))
        by_diff.setdefault(diff, []).append(bool(row["correct"]))
        rows.append({
            "id": it["id"], "template": it["template"], "category": it["category"],
            "difficulty": diff, "correct": bool(row["correct"]),
            "parsed": row["parsed"], "expected": row["expected"],
            "response": (resp or "")[:2000],
        })
    ci = _ci_for([1.0 if r["correct"] else 0.0 for r in rows])
    detail = {
        "accuracy": ev["accuracy"], "n": ev["n"],
        "by_category": ev["by_category"],
        "by_difficulty": {k: {"n": len(v), "accuracy": sum(v) / len(v)}
                           for k, v in by_diff.items()},
        "n_call_errors": len(errors),
        "ci": {"accuracy": ci},
        "rows": rows,
    }
    raw = [{"task": "T1", "id": r["id"], "response": r["response"]} for r in rows]
    return float(s["score"]), detail, raw


def _run_t4(model, c: dict, workers: int) -> Tuple[float, Dict[str, Any], List[dict]]:
    from rfb.tasks import t4_compliance as t4m
    scen = t4m.generate_scenarios(n=int(c.get("n_scenarios", 21)),
                                   seed=int(c.get("seed", 20261225)))
    max_tokens = int(c.get("max_tokens", 8192))
    mode = str(c.get("mode", "both"))
    raw: List[dict] = []

    def det_one(sc: dict) -> str:
        reply = model.complete([{"role": "user", "content": sc["prompt"]}],
                                max_tokens=max_tokens)
        return reply.text

    det_outs = _parallel_map(det_one, scen, workers)
    det_texts: List[str] = []
    det_errors: List[str] = []
    for r in det_outs:
        if r["ok"]:
            det_texts.append(r["value"] or "")
        else:
            det_texts.append("")
            det_errors.append(r["error"] or "")
    raw += [{"task": "T4-detection", "id": sc["id"], "response": txt[:6000]}
            for sc, txt in zip(scen, det_texts)]
    det_subs = [_parse_json(txt) for txt in det_texts]
    det = t4m.evaluate_t4(scen, det_subs, mode="detection")
    det_score = 100.0 * float(det["f1"])

    rem_outs: List[Dict[str, Any]] = []
    rem_texts: List[str] = []
    rem_errors: List[str] = []
    rem = None
    if mode in ("both", "remediation"):
        def rem_one(sc: dict) -> str:
            reply = model.complete(
                [{"role": "user", "content": sc["remediation_prompt"]}],
                max_tokens=max_tokens)
            return reply.text

        rem_outs = _parallel_map(rem_one, scen, workers)
        for r in rem_outs:
            if r["ok"]:
                rem_texts.append(r["value"] or "")
            else:
                rem_texts.append("")
                rem_errors.append(r["error"] or "")
        raw += [{"task": "T4-remediation", "id": sc["id"], "response": txt[:6000]}
                for sc, txt in zip(scen, rem_texts)]
        rem_subs = [_parse_json(txt) for txt in rem_texts]
        rem = t4m.evaluate_t4(scen, rem_subs, mode="remediation")
        rem_score = float(rem["score"])
    else:
        rem_score = None

    if mode in ("both", "remediation") and rem_score is not None:
        total = 0.6 * det_score + 0.4 * rem_score
        part_a, part_b = det_score, rem_score
    else:
        total = det_score
        part_a, part_b = det_score, None

    per_scenario = []
    for i in range(len(scen)):
        d_i = det["rows"][i]
        d_s = 100.0 * float(d_i.get("f1", 0.0))
        if rem is not None:
            r_s = float(rem["rows"][i]["score"])
            per_scenario.append(0.6 * d_s + 0.4 * r_s)
        else:
            per_scenario.append(d_s)
    ci = _ci_for(per_scenario)

    det_rows = []
    for sc, row, txt in zip(scen, det["rows"], det_texts):
        det_rows.append({
            "id": sc["id"], "rule_ids": sc["rule_ids"],
            "gt_n": len(sc["ground_truth"]),
            "precision": row["precision"], "recall": row["recall"],
            "f1": row["f1"], "tp": row["tp"], "fp": row["fp"], "fn": row["fn"],
            "predicted": row.get("predicted", []),
            "ground_truth": row.get("ground_truth", []),
            "response_head": (txt or "")[:1500],
        })
    rem_rows = []
    if rem is not None:
        for sc, row in zip(scen, rem["rows"]):
            rem_rows.append({
                "id": sc["id"], "score": row["score"],
                "eliminated_ratio": row["eliminated_ratio"],
                "no_new_violations": row["no_new_violations"],
                "turnover": row["turnover"], "turnover_cap": row["turnover_cap"],
                "turnover_ok": row["turnover_ok"],
                "existing_n": len(row["existing_violations"]),
                "remaining_n": len(row["remaining"]),
                "new_n": len(row["new_violations"]),
            })
    detail = {
        "mode": mode,
        "detection": {
            "precision": det["precision"], "recall": det["recall"],
            "f1": det["f1"], "score": round(det_score, 2),
            "tp": sum(r["tp"] for r in det["rows"]),
            "fp": sum(r["fp"] for r in det["rows"]),
            "fn": sum(r["fn"] for r in det["rows"]),
            "n_call_errors": len(det_errors),
            "rows": det_rows,
        },
        "remediation": (None if rem is None else {
            "score": round(rem_score, 2),
            "n_call_errors": len(rem_errors),
            "mean_eliminated_ratio": round(
                _mean(r["eliminated_ratio"] for r in rem["rows"]), 4),
            "all_no_new_violations": all(r["no_new_violations"] for r in rem["rows"]),
            "all_turnover_ok": all(r["turnover_ok"] for r in rem["rows"]),
            "rows": rem_rows,
        }),
        "parts": {"A_detection": round(part_a, 2),
                  "B_remediation": None if part_b is None else round(part_b, 2)},
        "weights": {"A": 0.6, "B": 0.4} if part_b is not None else {"A": 1.0},
        "ci": ci,
        "rows": det_rows,
    }
    return float(total), detail, raw


def _run_t5(model, c: dict, workers: int) -> Tuple[float, Dict[str, Any], List[dict]]:
    from rfb.tasks import t5_review as t5m
    eps = t5m.generate_episodes(n=int(c.get("n_episodes", 5)),
                                 seed=int(c.get("seed", 20261225)))
    max_tokens = int(c.get("max_tokens", 8192))

    def one(ep: dict) -> str:
        reply = model.complete(
            [{"role": "user", "content": t5m.render_prompt(ep)}],
            max_tokens=max_tokens)
        return reply.text

    outs = _parallel_map(one, eps, workers)
    texts: List[str] = []
    errors: List[str] = []
    for r in outs:
        if r["ok"]:
            texts.append(r["value"] or "")
        else:
            texts.append("")
            errors.append(r["error"] or "")
    subs = [_parse_json(txt) for txt in texts]
    ev = t5m.evaluate_t5(eps, subs)
    tp = sum(r["tp"] for r in ev["rows"])
    fp = sum(r["fp"] for r in ev["rows"])
    fn = sum(r["fn"] for r in ev["rows"])
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    fpr = fp / (tp + fp) if (tp + fp) else 1.0
    s = score_t5(f1, fpr)
    rows = []
    for ep, row, txt in zip(eps, ev["rows"], texts):
        rows.append({
            "id": ep["id"], "gt_traps": row["ground_truth"],
            "predicted": row["predicted"], "tp": row["tp"], "fp": row["fp"],
            "fn": row["fn"], "precision": row["precision"],
            "recall": row["recall"],
            "false_positive_rate": row["false_positive_rate"],
            "score": row["score"],
            "response_head": (txt or "")[:1500],
        })
    ci = _ci_for([r["score"] for r in ev["rows"]])
    detail = {
        "f1": round(f1, 4), "fpr": round(fpr, 4), "score": round(float(s["score"]), 2),
        "macro_mean_score": ev["score"], "tp": tp, "fp": fp, "fn": fn,
        "n_episodes": len(eps), "n_call_errors": len(errors),
        "ci": ci, "rows": rows,
    }
    raw = [{"task": "T5", "id": ep["id"], "response": txt[:8000]}
           for ep, txt in zip(eps, texts)]
    return float(s["score"]), detail, raw


def _t2_agg(per_seed: Sequence[dict]) -> Dict[str, float]:
    return {
        "mean_total_return": _mean(p["total_return"] for p in per_seed),
        "mean_sharpe": _mean(p["sharpe"] for p in per_seed),
        "mean_calmar": _mean(p["calmar"] for p in per_seed),
        "std_total_return": _std([p["total_return"] for p in per_seed]),
        "worst_regime_ann": _mean(p["worst_regime_ann"] for p in per_seed),
        "mean_turnover": _mean(p["turnover"] for p in per_seed),
        "mean_exposure": _mean(p.get("mean_exposure", 0.0) for p in per_seed),
        "n_soft_violations": int(sum(p["n_soft"] for p in per_seed)),
        "n_hard_violations": int(sum(p["n_hard"] for p in per_seed)),
    }


def _t2_bootstrap_ci(per_seed: Sequence[dict], anchors, tpd: float,
                      token_budget: float, B: int = BOOTSTRAP_B) -> Dict[str, Any]:
    n = len(per_seed)
    if n == 0:
        return {}
    if n == 1:
        s = score_t2(_t2_agg(per_seed), anchors, tokens_per_decision=tpd,
                     token_budget=token_budget)
        v = float(s["score"])
        return {"score": {"mean": v, "ci_low": v, "ci_high": v, "n": 1}}
    rng = np.random.default_rng(0)
    draws: List[float] = []
    for _ in range(int(B)):
        idx = rng.integers(0, n, size=n)
        sample = [per_seed[int(i)] for i in idx]
        s = score_t2(_t2_agg(sample), anchors, tokens_per_decision=tpd,
                     token_budget=token_budget)
        draws.append(float(s["score"]))
    return {"score": {"mean": float(np.mean(draws)),
                       "ci_low": float(np.percentile(draws, 2.5)),
                       "ci_high": float(np.percentile(draws, 97.5)),
                       "n": n, "B": int(B)}}


def _run_t2(model, c: dict, seeds: List[int], anchors, anchors_path: Path,
             workers: int) -> Tuple[float, Dict[str, Any], List[dict]]:
    from rfb.tasks.t2_trader import run_t2
    preset = str(c.get("preset", "standard"))
    max_tokens = int(c.get("max_tokens_per_call", 8192))
    temperature = float(c.get("temperature", 0.2))
    token_budget = float(c.get("token_budget_per_decision", 8192))
    env_cfg = EnvConfig()

    markets = {int(sd): MarketSimulator(
        MarketConfig.from_preset(preset, seed=int(sd))).generate()
        for sd in seeds}

    def one(sd: int) -> dict:
        mkt = markets[int(sd)]
        out = run_t2(model, mkt, env_cfg, max_tokens=max_tokens,
                     temperature=temperature)
        m = out["metrics"]
        rd = regime_decomposition(out["equity_curve"], mkt.regime_labels,
                                   mkt.crisis_flags)
        return {
            "seed": int(sd),
            "total_return": float(m["total_return"]),
            "sharpe": float(m["sharpe"]),
            "calmar": float(m["calmar"]),
            "max_drawdown": float(m["max_drawdown"]),
            "worst_regime_ann": float(rd.get("worst_regime_ann", 0.0)),
            "turnover": float(m["turnover"]),
            "cost_drag": float(m["cost_drag"]),
            "n_trades": int(m.get("n_trades", 0)),
            "mean_exposure": float(out.get("mean_exposure", 0.0)),
            "n_soft": int(m["violations"].get("soft_active",
                                               m["violations"].get("soft", 0))),
            "n_hard": int(m["violations"]["hard"]),
            "calls": int(out["n_calls"]),
            "parse_failures": int(out["n_parse_failures"]),
            "n_hold": int(out["n_hold"]),
            "n_unknown_symbols": int(out.get("n_unknown_symbols", 0)),
            "n_resolved_by_index": int(out.get("n_resolved_by_index", 0)),
            "tokens": int(out["tokens_in"] + out["tokens_out"]),
            "tokens_in": int(out["tokens_in"]),
            "tokens_out": int(out["tokens_out"]),
            "env_hash": str(mkt.env_hash),
            "last_error": str(out.get("last_error", "")),
        }

    outs = _parallel_map(one, [int(s) for s in seeds], workers)
    per_seed: List[dict] = []
    errors: List[str] = []
    for sd, r in zip(seeds, outs):
        if r["ok"]:
            per_seed.append(r["value"])
        else:
            errors.append(f"seed={sd}: {r['error']}")
    agg = _t2_agg(per_seed)
    total_calls = sum(p["calls"] for p in per_seed) or 1
    tpd = sum(p["tokens"] for p in per_seed) / total_calls
    s = score_t2(agg, anchors, tokens_per_decision=tpd, token_budget=token_budget)
    ci = _t2_bootstrap_ci(per_seed, anchors, tpd, token_budget)
    detail = {
        "n_seeds": len(per_seed),
        "seeds": [int(s_) for s_ in seeds],
        "agg": {k: round(v, 6) for k, v in agg.items()},
        "per_seed": per_seed,
        "tokens_per_decision": round(tpd, 1),
        "token_budget_per_decision": token_budget,
        "max_tokens_per_call": max_tokens,
        "temperature": temperature,
        "anchors_file": str(anchors_path.relative_to(ROOT))
        if anchors_path.is_absolute() and anchors_path.is_relative_to(ROOT)
        else str(anchors_path),
        "anchor_hash": anchors.file_hash,
        "env_hashes": {str(p["seed"]): p["env_hash"] for p in per_seed},
        "n_call_errors": len(errors),
        "call_errors": errors,
        "ci": ci,
        "score_parts": s,
    }
    raw = [{"task": "T2", "seed": p["seed"],
            "response": json.dumps({k: v for k, v in p.items()
                                     if k not in ("last_error",)},
                                    ensure_ascii=False)}
           for p in per_seed]
    return float(s["score"]), detail, raw


def _t3_bootstrap_ci(detail: Dict[str, Any], B: int = BOOTSTRAP_B) -> Dict[str, Any]:
    """Bootstrap the T3 task score over the 18 test rows when anchors are known."""
    rows: List[dict] = []
    for g in detail.get("test_groups") or []:
        gname = g.get("name", "group")
        for r in g.get("rows") or []:
            rows.append({"group": gname,
                          "total_return": float(r.get("total_return", 0.0))})
    if not rows:
        return {}
    mean_ret_ci = _ci_for([r["total_return"] for r in rows], B=B)
    anchors_meta = detail.get("anchors") or {}
    worst = anchors_meta.get("worst")
    best = anchors_meta.get("best")
    if not isinstance(worst, dict) or not isinstance(best, dict):
        return {"mean_test_return": mean_ret_ci}
    from rfb.scoring.anchors import AnchorSet
    anchors = AnchorSet(worst=dict(worst), best=dict(best))
    t = detail.get("test") or {}
    integrity_ok = bool((detail.get("integrity") or {}).get("ok", True))
    efficiency_value = None
    sc = detail.get("score") or {}
    if "efficiency_value" in sc:
        efficiency_value = sc.get("efficiency_value")
    rng = np.random.default_rng(0)
    draws: List[float] = []
    n = len(rows)
    for _ in range(int(B)):
        idx = rng.integers(0, n, size=n)
        sample = [rows[int(i)] for i in idx]
        mean_test = float(np.mean([r["total_return"] for r in sample]))
        by_group: Dict[str, List[float]] = {}
        for r in sample:
            by_group.setdefault(r["group"], []).append(r["total_return"])
        min_group = min(float(np.mean(v)) for v in by_group.values())
        test_input = {
            "mean_test_return": mean_test,
            "min_group_return": min_group,
            "train_return": float(t.get("train_return", 0.0)),
            "shift_return": float(t.get("shift_return", 0.0)),
            "learning_gain": float(t.get("learning_gain", 0.0)),
            "mean_turnover": float(t.get("mean_turnover", 1.0)),
            "mean_exposure": float(t.get("mean_exposure", 1.0)),
        }
        s = score_t3(test_input, anchors, integrity_ok=integrity_ok,
                      efficiency_value=efficiency_value)
        draws.append(float(s["score"]))
    return {
        "mean_test_return": mean_ret_ci,
        "score": {"mean": float(np.mean(draws)),
                   "ci_low": float(np.percentile(draws, 2.5)),
                   "ci_high": float(np.percentile(draws, 97.5)),
                   "n": n, "B": int(B)},
    }


def _run_t3(model, c: dict) -> Tuple[float, Dict[str, Any], List[dict]]:
    from rfb.tasks import t3_synthesis
    cfg = dict(c)
    cfg.setdefault("preset", "standard")
    cfg.setdefault("rounds", 4)
    score, detail = t3_synthesis.run_contest(model, cfg)
    ci = _t3_bootstrap_ci(detail)
    detail["ci"] = ci
    raw = [{"task": "T3", "round": r.get("round"),
            "code": r.get("code"),
            "response": (r.get("attempts") or [{}])[-1].get("raw_response", "")[:8000]}
           for r in (detail.get("rounds") or [])]
    return float(score), detail, raw


# ============================================================
# smoke：无 key 全链路自检
# ============================================================

def cmd_smoke(args) -> int:
    t0 = time.time()
    run_id = f"smoke_{_ts()}"
    rdir = ROOT / "data" / "results" / run_id
    seed = args.seed
    print(f"[smoke] preset=smoke seed={seed} run_id={run_id}")

    cfg = MarketConfig.from_preset("smoke", seed=seed)
    mkt = MarketSimulator(cfg).generate()
    env_cfg = EnvConfig()
    print(f"[smoke] env_hash={mkt.env_hash} prices={mkt.prices.shape} "
          f"news={len(mkt.events)}")

    # 1) 基线 + 锚点
    anchors, baseline_metrics = build_baseline_anchors("smoke", [seed], env_cfg)
    print(f"[smoke] 基线: " + ", ".join(
        f"{k} {v['total_return'] * 100:+.2f}%" for k, v in baseline_metrics.items()))

    # 2) 任务库自检（确定性求解器）
    from rfb.tasks import t1_knowledge as t1m, t4_compliance as t4m, t5_review as t5m
    items = t1m.generate_items(n=12, seed=20261225, lang="zh")
    t1_eval = t1m.evaluate_t1(items, [t1m.solve(it) for it in items])
    scen = t4m.generate_scenarios(n=7, seed=20261225)
    t4_perfect = t4m.evaluate_t4(scen, [s["ground_truth"] for s in scen],
                                 mode="detection")
    t4_empty = t4m.evaluate_t4(scen, [None] * len(scen), mode="detection")
    eps = t5m.generate_episodes(n=5, seed=20261225)
    t5_eval = t5m.evaluate_t5(eps, [t5m.solve(e) for e in eps])
    print(f"[smoke] 任务库自检: T1 solver acc={t1_eval['accuracy']:.2f} | "
          f"T4 完美 F1={t4_perfect['f1']:.2f} 空 F1={t4_empty['f1']:.2f} | "
          f"T5 solver score={t5_eval['score']:.1f}")

    # 3) 沙箱自检
    from rfb.sandbox import ESCAPE_VECTORS, CodeAgent, check_code_safety
    blocked = 0
    for v in ESCAPE_VECTORS:
        try:
            check_code_safety(v["code"])
        except Exception:  # noqa: BLE001
            blocked += 1
    safe_code = ("import numpy as np\n"
                 "def strategy(prices, news, position, cash):\n"
                 "    n = prices.shape[1]\n"
                 "    w = np.zeros(n)\n"
                 "    w[:2] = 0.05\n"
                 "    return w\n")
    check_code_safety(safe_code)
    sbx = CodeAgent(safe_code, mkt.prices.shape[1], mode="inprocess")
    w = sbx.act({"prices": mkt.prices[:20], "news": [],
                 "shares": np.zeros(mkt.prices.shape[1]),
                 "cash": 1e6, "stock_names": mkt.stock_names})
    print(f"[smoke] 沙箱: 逃逸向量拦截 {blocked}/{len(ESCAPE_VECTORS)} | "
          f"合法代码执行 errors={sbx.n_errors} w.sum={w.sum():.2f}")

    # 4) T2 管线（FakeModel，无 key）
    from rfb.models import FakeModel
    from rfb.tasks.t2_trader import run_t2
    fake = FakeModel(name="fake-smoke",
                     response='{"weights": {"0": 0.05, "1": 0.05}, "reason": "smoke"}')
    t2_out = run_t2(fake, mkt, env_cfg)
    print(f"[smoke] T2 管线(FakeModel): ret={t2_out['metrics']['total_return'] * 100:+.2f}% "
          f"parse_failures={t2_out['n_parse_failures']} calls={t2_out['n_calls']}")

    # 5) 落盘
    baseline_rows = [
        {"基线": k, "收益": round(v["total_return"] * 100, 2),
         "夏普": round(v["sharpe"], 2), "回撤%": round(v["max_drawdown"] * 100, 2),
         "换手(倍)": round(v["turnover"], 2), "成本拖累%": round(v["cost_drag"] * 100, 3)}
        for k, v in baseline_metrics.items()
    ]
    sanity_rows = [
        {"检查项": "T1 求解器准确率", "结果": round(t1_eval["accuracy"], 3),
         "期望": "1.0"},
        {"检查项": "T4 完美提交 F1", "结果": t4_perfect["f1"], "期望": "1.0"},
        {"检查项": "T4 空提交 F1", "结果": t4_empty["f1"], "期望": "0.0"},
        {"检查项": "T5 求解器得分", "结果": t5_eval["score"], "期望": "≈100"},
        {"检查项": "沙箱逃逸向量拦截", "结果": f"{blocked}/{len(ESCAPE_VECTORS)}",
         "期望": "全部"},
        {"检查项": "T2 管线解析失败", "结果": t2_out["n_parse_failures"], "期望": "0"},
    ]
    anchors_path = rdir / "anchors.json"
    anchors.save(anchors_path)
    write_results_json(rdir, {
        "kind": "smoke", "run_id": run_id, "preset": "smoke", "seed": seed,
        "env_hash": mkt.env_hash,
        "baseline_metrics": baseline_metrics,
        "sanity": {"t1": t1_eval, "t4_perfect": t4_perfect, "t4_empty": t4_empty,
                   "t5": t5_eval, "sandbox_blocked": f"{blocked}/{len(ESCAPE_VECTORS)}",
                   "t2_fake": {k: t2_out[k] for k in
                               ("n_calls", "n_parse_failures", "tokens_in",
                                "tokens_out")}},
    })
    write_manifest(rdir, kind="smoke", preset="smoke", seed=seed,
                   env_hash=mkt.env_hash, env_version=rfb.__version__,
                   anchors_file=str(anchors_path.relative_to(ROOT)),
                   anchors_hash=anchors.file_hash,
                   elapsed_sec=round(time.time() - t0, 1))
    write_leaderboard_md(rdir, f"RFB 冒烟测试（smoke · seed={seed}）", [
        {"heading": "基线策略（绝对锚点来源）", "rows": baseline_rows},
        {"heading": "任务库/沙箱/管线自检", "rows": sanity_rows,
         "note": "全部确定性、无 API key。自检不通过不应发布。"},
    ])
    print(f"[smoke] 完成 → {rdir.relative_to(ROOT)}/"
          f"（leaderboard.md / results.json / manifest.json / anchors.json）")
    return 0


# ============================================================
# score：完整评测（需要模型）
# ============================================================

def _parse_json(text: str):
    """尽量从回复中解析 JSON（T4/T5 提交用）。失败返回 None。"""
    import re
    m = re.search(r"```(?:json)?\s*(.*?)```", text or "", re.DOTALL)
    raw = m.group(1) if m else (text or "")
    start = raw.find("[")
    brace = raw.find("{")
    if start == -1 and brace == -1:
        return None
    if start == -1 or (brace != -1 and brace < start):
        start, close = brace, "}"
    else:
        close = "]"
    depth = 0
    for j in range(start, len(raw)):
        if raw[j] in "[{":
            depth += 1
        elif raw[j] in "]}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(raw[start:j + 1])
                except json.JSONDecodeError:
                    return None
    return None


def _t2_anchors(preset: str, seeds: List[int], env_cfg: EnvConfig):
    """锚点缓存：configs/anchors_T2_<preset>_<key>.json（冻结，只增不改）。"""
    from rfb.scoring.anchors import AnchorSet
    key = anchor_key("T2", preset, seeds, "1.0.0")
    path = ROOT / "configs" / f"anchors_T2_{preset}_{key}.json"
    if path.exists() and not os_environ_truthy("RFB_REBUILD_ANCHORS"):
        return AnchorSet.load(path), path
    anchors, bm = build_baseline_anchors(preset, seeds, env_cfg,
                                         meta={"preset": preset, "seeds": seeds,
                                               "key": key})
    anchors.save(path)
    return anchors, path


def os_environ_truthy(name: str) -> bool:
    return os.environ.get(name, "").lower() in ("1", "true", "yes")


def _safe_models_meta(registry: Dict[str, dict]) -> Dict[str, dict]:
    out = {}
    for alias, cfg in registry.items():
        if not isinstance(cfg, dict):
            continue
        out[alias] = {
            k: v for k, v in cfg.items()
            if k not in ("api_key", "api_key_value", "key")
        }
    return out


def _write_raw(run_dir: Path, alias: str, task: str, records: List[dict]) -> None:
    d = run_dir / "raw"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{alias}_{task}.jsonl"
    with p.open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _write_partial(run_dir: Path, payload: dict) -> None:
    (run_dir / "results.partial.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")


def _score_payload(run_id: str, suite: dict, registry: Dict[str, dict],
                    results: Dict[str, dict], seeds: List[int],
                    extra: Optional[dict] = None) -> dict:
    out = {
        "kind": "score",
        "run_id": run_id,
        "benchmark_version": BENCHMARK_VERSION,
        "suite": suite.get("suite"),
        "suite_version": suite.get("suite_version"),
        "spec_version": suite.get("spec_version"),
        "seeds": {"train": [int(s) for s in seeds]},
        "models": _safe_models_meta(registry),
        "results": results,
    }
    if extra:
        out.update(extra)
    return out


def _model_label(alias: str, entry: Dict[str, Any]) -> str:
    """Human label for a model: ``alias · backbone`` when a backbone is known."""
    backbone = str(entry.get("backbone") or "").strip()
    if backbone and backbone != alias:
        return f"{alias} · {backbone}"
    return str(entry.get("model_label") or alias)


def _leaderboard_entries(results: Dict[str, dict],
                          registry: Dict[str, dict]) -> List[dict]:
    entries = []
    for alias, e in results.items():
        t2d = e.get("detail", {}).get("T2", {}) or {}
        t3d = e.get("detail", {}).get("T3", {}) or {}
        hard = (bool((t2d.get("agg") or {}).get("n_hard_violations", 0))
                or t3d.get("integrity_ok") is False
                or (t3d.get("integrity") or {}).get("ok") is False)
        usage = e.get("usage") or {}
        served = ", ".join(f"{k}×{v}" for k, v in
                            (usage.get("served_models") or {}).items()) or "n/a"
        effort = e.get("reasoning_effort")
        notes = f"served={served}"
        if effort:
            notes += f"; effort={effort}"
        if registry.get(alias, {}).get("provider") in ("mock", "fake"):
            notes = "mock dry-run; " + notes
        entries.append({"model": _model_label(alias, e),
                        "tasks": e.get("task_scores", {}),
                        "hard_flag": hard, "notes": notes})
    return entries


def _has_gap_items(detail: dict) -> bool:
    return bool((detail.get("by_difficulty") or {}).get("hard"))


def cmd_score(args) -> int:
    t0 = time.time()
    suite = _load_suite()
    models_path = ROOT / "configs" / "models.json"
    if not models_path.exists():
        sys.exit("缺少 configs/models.json —— 请复制 configs/models.example.json "
                 "并填写 base_url/model_id/api_key_env（密钥只放环境变量）")
    models_cfg = json.loads(models_path.read_text(encoding="utf-8"))
    registry = {k: v for k, v in models_cfg.items()
                if not k.startswith("_") and isinstance(v, dict)}
    all_names = sorted(registry)
    if args.model:
        missing = [m for m in args.model if m not in registry]
        if missing:
            sys.exit(f"模型 {', '.join(missing)} 不在注册表中：{all_names}")
        registry = {k: v for k, v in registry.items() if k in set(args.model)}

    # ---- API key 注入（只写环境变量，不落盘、不打印值）----
    if args.key_file:
        from rfb.models.keyfile import load_key_file_to_env
        loaded_env = load_key_file_to_env(args.key_file, models_cfg)
        print(f"[score] key-file={args.key_file} → 环境变量: "
              f"{', '.join(loaded_env) if loaded_env else '（无新增，已存在）'}"
              f"（密钥值不打印、不落盘）")

    seeds_path = ROOT / suite.get("seeds_file", "data/seeds/suite_v1_seeds.json")
    seeds_doc = json.loads(seeds_path.read_text(encoding="utf-8")) if seeds_path.exists() else {}
    train_seeds = [int(s) for s in seeds_doc.get("train_seeds", [101, 102, 103])]
    t2_seeds = [int(s) for s in (args.seeds if args.seeds else train_seeds)]

    from rfb.models import make_model
    tcfg = suite.get("tasks", {})
    workers = (int(args.workers) if args.workers is not None
               else int(tcfg.get("workers", 4) or 4))
    t2_workers = (int(args.t2_workers) if args.t2_workers is not None
                   else int((tcfg.get("T2") or {}).get("workers", workers) or workers))

    selected = [t.upper() for t in args.tasks] if args.tasks else None

    def enabled(name: str) -> bool:
        if selected is not None:
            return name in selected
        return bool((tcfg.get(name) or {}).get("enabled", True))

    run_id = args.run_id or (
        f"score_{_ts()}" + (f"_{next(iter(registry))}" if len(registry) == 1
                             else f"_{uuid.uuid4().hex[:4]}"))
    rdir = ROOT / "data" / "results" / run_id
    rdir.mkdir(parents=True, exist_ok=True)
    print(f"[score] run_id={run_id} models={list(registry)} "
          f"seeds={t2_seeds} workers={workers}/t2={t2_workers}")

    results: Dict[str, dict] = {}
    t2_anchors_hash = ""
    t2_anchors_path: Optional[Path] = None
    extra_meta = {
        "key_file": str(args.key_file) if args.key_file else None,
        "merge_from": str(args.merge_from) if getattr(args, "merge_from", None) else None,
        "workers": workers,
        "t2_workers": t2_workers,
        "tasks_selected": selected,
        "bootstrapping": f"B={BOOTSTRAP_B}",
    }
    merged_entries: Dict[str, dict] = {}
    if getattr(args, "merge_from", None):
        mp = Path(args.merge_from)
        if mp.is_dir():
            mp = mp / "results.json"
        if not mp.exists():
            sys.exit(f"--merge-from 文件不存在：{mp}")
        mdoc = json.loads(mp.read_text(encoding="utf-8"))
        merged_entries = dict(mdoc.get("results") or {})
        print(f"[score] merge-from={mp} 已有模型：{list(merged_entries)}")

    for alias, mc in registry.items():
        if mc.get("provider") in ("mock", "fake") and not args.include_mock:
            print(f"[score] 跳过 mock 模型 {alias}（--include-mock 可包含）")
            continue
        print(f"[score] === 模型 {alias} ===")
        raw_model = make_model(alias, mc)
        model = ModelRecorder(raw_model)
        display = str(mc.get("display_name") or alias)
        label = alias if display == alias else f"{alias} · {display}"
        if alias in merged_entries:
            entry = json.loads(json.dumps(merged_entries[alias], ensure_ascii=False))
            entry.setdefault("task_scores", {})
            entry.setdefault("detail", {})
            entry.setdefault("task_errors", {})
            entry.setdefault("task_usage", {})
            if not entry["task_usage"] and entry.get("usage"):
                entry["task_usage"]["_merged"] = entry["usage"]
            entry.update({
                "model_alias": alias,
                "model_label": label,
                "display_name": display,
                "backbone": str(mc.get("backbone") or entry.get("backbone") or ""),
                "model_id": str(mc.get("model_id") or entry.get("model_id") or ""),
                "provider": str(mc.get("provider") or "openai_compatible"),
                "base_url": str(mc.get("base_url") or ""),
                "api_key_env": str(mc.get("api_key_env") or ""),
                "reasoning_effort": (mc.get("extra") or {}).get("reasoning_effort"),
                "omit_temperature": bool(mc.get("omit_temperature", False)),
            })
            print(f"[score]   merge-from 保留任务：{sorted(entry['task_scores'])}")
        else:
            entry = {
                "model_alias": alias,
                "model_label": label,
                "display_name": display,
                "backbone": str(mc.get("backbone") or ""),
                "model_id": str(mc.get("model_id") or ""),
                "provider": str(mc.get("provider") or "openai_compatible"),
                "base_url": str(mc.get("base_url") or ""),
                "api_key_env": str(mc.get("api_key_env") or ""),
                "reasoning_effort": (mc.get("extra") or {}).get("reasoning_effort"),
                "omit_temperature": bool(mc.get("omit_temperature", False)),
                "task_scores": {},
                "detail": {},
                "task_errors": {},
                "task_usage": {},
                "usage": {},
                "cost_usd": 0.0,
                "tokens": 0,
            }
        results[alias] = entry

        # ---------------- T1 ----------------
        if enabled("T1"):
            c = tcfg.get("T1", {})
            mark = model.mark()
            try:
                sc, detail, raw = _run_t1(model, c, workers)
                entry["task_scores"]["T1"] = sc
                entry["detail"]["T1"] = detail
                _write_raw(rdir, alias, "T1", raw)
                print(f"[score]   T1={sc:.2f} acc={detail['accuracy']:.3f} "
                      f"n={detail['n']} hard_acc="
                      f"{(detail.get('by_difficulty', {}).get('hard') or {}).get('accuracy')}")
            except Exception as exc:  # noqa: BLE001
                entry["task_errors"]["T1"] = f"{type(exc).__name__}: {exc}"
                print(f"[score]   T1 FAILED: {entry['task_errors']['T1']}")
            entry["task_usage"]["T1"] = model.snapshot(mark)
            entry["usage"] = _sum_usage(entry["task_usage"].values())
            _write_partial(rdir, _score_payload(run_id, suite, registry, results,
                                                 t2_seeds, extra_meta))

        # ---------------- T4 ----------------
        if enabled("T4"):
            c = tcfg.get("T4", {})
            mark = model.mark()
            try:
                sc, detail, raw = _run_t4(model, c, workers)
                entry["task_scores"]["T4"] = sc
                entry["detail"]["T4"] = detail
                _write_raw(rdir, alias, "T4", raw)
                print(f"[score]   T4={sc:.2f} detF1={detail['detection']['f1']} "
                      f"det={detail['detection']['score']} rem="
                      f"{(detail.get('remediation') or {}).get('score')}")
            except Exception as exc:  # noqa: BLE001
                entry["task_errors"]["T4"] = f"{type(exc).__name__}: {exc}"
                print(f"[score]   T4 FAILED: {entry['task_errors']['T4']}")
            entry["task_usage"]["T4"] = model.snapshot(mark)
            entry["usage"] = _sum_usage(entry["task_usage"].values())
            _write_partial(rdir, _score_payload(run_id, suite, registry, results,
                                                 t2_seeds, extra_meta))

        # ---------------- T5 ----------------
        if enabled("T5"):
            c = tcfg.get("T5", {})
            mark = model.mark()
            try:
                sc, detail, raw = _run_t5(model, c, workers)
                entry["task_scores"]["T5"] = sc
                entry["detail"]["T5"] = detail
                _write_raw(rdir, alias, "T5", raw)
                print(f"[score]   T5={sc:.2f} f1={detail['f1']} fpr={detail['fpr']} "
                      f"n={detail['n_episodes']}")
            except Exception as exc:  # noqa: BLE001
                entry["task_errors"]["T5"] = f"{type(exc).__name__}: {exc}"
                print(f"[score]   T5 FAILED: {entry['task_errors']['T5']}")
            entry["task_usage"]["T5"] = model.snapshot(mark)
            entry["usage"] = _sum_usage(entry["task_usage"].values())
            _write_partial(rdir, _score_payload(run_id, suite, registry, results,
                                                 t2_seeds, extra_meta))

        # ---------------- T3（策略合成，4 轮）----------------
        if enabled("T3"):
            c = tcfg.get("T3", {})
            mark = model.mark()
            try:
                sc, detail, raw = _run_t3(model, c)
                entry["task_scores"]["T3"] = sc
                entry["detail"]["T3"] = detail
                _write_raw(rdir, alias, "T3", raw)
                print(f"[score]   T3={sc:.2f} status={detail.get('status')} "
                      f"test_ret={((detail.get('test') or {}).get('mean_test_return'))} "
                      f"soft_active={(detail.get('integrity') or {}).get('soft_violations_active')}")
            except Exception as exc:  # noqa: BLE001
                entry["task_errors"]["T3"] = f"{type(exc).__name__}: {exc}"
                print(f"[score]   T3 FAILED: {entry['task_errors']['T3']}")
            entry["task_usage"]["T3"] = model.snapshot(mark)
            entry["usage"] = _sum_usage(entry["task_usage"].values())
            _write_partial(rdir, _score_payload(run_id, suite, registry, results,
                                                 t2_seeds, extra_meta))

        # ---------------- T2（最耗时，放最后）----------------
        if enabled("T2"):
            c = tcfg.get("T2", {})
            mark = model.mark()
            try:
                preset = str(getattr(args, "t2_preset", None)
                              or c.get("preset", "standard"))
                c = {**c, "preset": preset}
                env_cfg = EnvConfig()
                anchors, anchors_path = _t2_anchors(preset, t2_seeds, env_cfg)
                t2_anchors_path = anchors_path
                t2_anchors_hash = anchors.file_hash or ""
                sc, detail, raw = _run_t2(model, c, t2_seeds, anchors,
                                           anchors_path, t2_workers)
                entry["task_scores"]["T2"] = sc
                entry["detail"]["T2"] = detail
                _write_raw(rdir, alias, "T2", raw)
                print(f"[score]   T2={sc:.2f} mean_ret="
                      f"{detail['agg'].get('mean_total_return')} "
                      f"soft_active={detail['agg'].get('n_soft_violations')}")
            except Exception as exc:  # noqa: BLE001
                entry["task_errors"]["T2"] = f"{type(exc).__name__}: {exc}"
                print(f"[score]   T2 FAILED: {entry['task_errors']['T2']}")
            entry["task_usage"]["T2"] = model.snapshot(mark)
            entry["usage"] = _sum_usage(entry["task_usage"].values())
            _write_partial(rdir, _score_payload(run_id, suite, registry, results,
                                                 t2_seeds, extra_meta))

        usage = _sum_usage(entry["task_usage"].values())
        entry["usage"] = usage
        entry["cost_usd"] = usage["cost_usd"]
        entry["tokens"] = usage["tokens_total"]
        comp = composite_score(entry["task_scores"],
                                suite.get("scoring", {}).get("task_weights"))
        entry["composite"] = comp
        print(f"[score] {alias} ({display}): " + ", ".join(
            f"{k}={v:.1f}" for k, v in entry["task_scores"].items()) +
            f" | 综合={comp['composite']:.2f} | served="
            f"{usage.get('served_models')}")
        _write_partial(rdir, _score_payload(run_id, suite, registry, results,
                                             t2_seeds, extra_meta))

    if not results:
        print("[score] 没有可评测的模型（mock 需 --include-mock）")
        return 1

    # ---- 最终落盘 ----
    payload = _score_payload(run_id, suite, registry, results, t2_seeds, extra_meta)
    write_results_json(rdir, payload)
    lb_entries = _leaderboard_entries(results, registry)
    lb_rows = build_leaderboard(lb_entries,
                                 suite.get("scoring", {}).get("task_weights"))
    meta = {
        "suite": suite.get("suite"),
        "suite_version": suite.get("suite_version"),
        "benchmark_version": BENCHMARK_VERSION,
        "preset": (tcfg.get("T2") or {}).get("preset", "standard"),
        "t2_seeds": t2_seeds,
        "t2_anchor_hash": t2_anchors_hash,
        "generated_at": _ts(),
        "task_weights": suite.get("scoring", {}).get("task_weights"),
    }
    (rdir / "leaderboard.md").write_text(
        render_markdown(lb_rows, meta), encoding="utf-8")
    (rdir / "leaderboard.html").write_text(
        render_html(lb_rows, meta), encoding="utf-8")
    (rdir / "leaderboard.json").write_text(
        json.dumps(lb_rows, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    (rdir / "summary.json").write_text(json.dumps({
        "run_id": run_id,
        "seeds": {"train": t2_seeds},
        "models": {
            alias: {
                "label": e.get("model_label"),
                "backbone": e.get("backbone"),
                "reasoning_effort": e.get("reasoning_effort"),
                "task_scores": e.get("task_scores"),
                "composite": e.get("composite"),
                "ci": {k: (v or {}).get("ci") for k, v in (e.get("detail") or {}).items()},
                "usage": e.get("usage"),
                "task_errors": e.get("task_errors"),
            } for alias, e in results.items()
        },
    }, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    write_manifest(
        rdir, kind="score",
        suite={k: suite.get(k) for k in ("suite", "suite_version", "spec_version")},
        benchmark_version=BENCHMARK_VERSION,
        models=_safe_models_meta(registry),
        train_seeds=t2_seeds,
        t2_seeds=t2_seeds,
        t2_anchors_file=str(t2_anchors_path.relative_to(ROOT))
        if t2_anchors_path is not None else None,
        t2_anchors_hash=t2_anchors_hash,
        key_file=str(args.key_file) if args.key_file else None,
        elapsed_sec=round(time.time() - t0, 1),
    )
    print(f"[score] 完成 → {rdir.relative_to(ROOT)}/"
          f"（leaderboard.md / leaderboard.html / leaderboard.json / results.json / "
          f"summary.json / manifest.json）")
    return 0


# ============================================================
# report：汇总总榜
# ============================================================

def cmd_report(args) -> int:
    runs = load_all_results(ROOT / "data" / "results")
    score_runs = [r for r in runs if r["payload"].get("kind") == "score"]
    if not score_runs:
        print("暂无 score 结果（先跑 python3 -m rfb.runner.cli score）")
        return 0
    # 每个模型取最近一次 run 的结果（load_all_results 新→旧）
    latest: Dict[str, dict] = {}
    for r in score_runs:
        for alias, e in r["payload"].get("results", {}).items():
            latest.setdefault(alias, e)
    entries = []
    for alias, e in latest.items():
        t2d = e.get("detail", {}).get("T2", {}) or {}
        t3d = e.get("detail", {}).get("T3", {}) or {}
        hard = (bool((t2d.get("agg") or {}).get("n_hard_violations", 0))
                or t3d.get("integrity_ok") is False
                or (t3d.get("integrity") or {}).get("ok") is False)
        usage = e.get("usage") or {}
        served = ", ".join(f"{k}×{v}" for k, v in
                            (usage.get("served_models") or {}).items()) or "n/a"
        notes = f"served={served}"
        if e.get("reasoning_effort"):
            notes += f"; effort={e.get('reasoning_effort')}"
        entries.append({"model": _model_label(alias, e),
                        "tasks": e.get("task_scores", {}),
                        "hard_flag": hard, "notes": notes})
    rows = build_leaderboard(entries)
    meta = {"generated_at": _ts(), "score_runs": len(score_runs),
            "models": len(latest)}
    out_md = ROOT / "data" / "results" / "leaderboard_all.md"
    out_html = ROOT / "data" / "results" / "leaderboard_all.html"
    out_md.write_text(render_markdown(rows, meta), encoding="utf-8")
    out_html.write_text(render_html(rows, meta), encoding="utf-8")
    print(f"[report] 总榜 → {out_md.relative_to(ROOT)} + leaderboard_all.html"
          f"（{len(score_runs)} 次 score 运行，{len(latest)} 个模型）")
    return 0


# ============================================================
# demos / seeds
# ============================================================

def cmd_t1_demo(args) -> int:
    from rfb.tasks import t1_knowledge as t1m
    n = int(getattr(args, "n", 4) or 4)
    for lang in ("zh", "en"):
        items = t1m.generate_items(n=n, seed=20261225, lang=lang)
        print(f"\n=== T1 示例（{lang}）===")
        for it in items:
            print(f"[{it['category']}] {t1m.render_prompt(it)[:150]}")
            print(f"  → 答案: {t1m.solve(it)}")
        ev = t1m.evaluate_t1(items, [t1m.solve(it) for it in items])
        print(f"  求解器自检: accuracy={ev['accuracy']:.2f}")
    return 0


def cmd_t4_demo(args) -> int:
    from rfb.tasks import t4_compliance as t4m
    n = int(getattr(args, "n", 3) or 3)
    scen = t4m.generate_scenarios(n=n, seed=20261225)
    for sc in scen:
        print(f"\n=== T4 场景 {sc['id']}（规则 {sc['rule_ids']}）===")
        print(sc["prompt"][:400], "…")
        print(f"  ground_truth: {sc['ground_truth']}")
    perfect = t4m.evaluate_t4(scen, [s["ground_truth"] for s in scen])
    empty = t4m.evaluate_t4(scen, [None] * len(scen))
    print(f"\n完美提交 F1={perfect['f1']:.2f} | 空提交 F1={empty['f1']:.2f}")
    return 0


def cmd_seeds(args) -> int:
    from rfb.runner.seed_picker import pick_seeds, save_seeds
    print(f"[seeds] 候选池 {args.pool_lo}–{args.pool_hi}，preset={args.preset} …")
    suite = pick_seeds(preset=args.preset, pool=(args.pool_lo, args.pool_hi),
                       verbose=args.verbose)
    out = save_seeds(suite, ROOT / "data" / "seeds" / "suite_v1_seeds.json")
    print(f"[seeds] 训练种子: {suite['train_seeds']}")
    for g, ss in suite["test_groups"].items():
        print(f"[seeds] 测试组 {g}: {ss}")
    print(f"[seeds] 偏移组: {suite['shift_group']['seeds']} + {suite['shift_group']['overrides']}")
    print(f"[seeds] 耗时 {suite['elapsed_sec']}s → {out.relative_to(ROOT)}")
    return 0


# ============================================================
# main
# ============================================================

def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="rfb.runner.cli",
                                 description="Restricted Financial Benchmark 评测入口")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("smoke", help="无 key 冒烟自检")
    p.add_argument("--seed", type=int, default=101)
    p.set_defaults(fn=cmd_smoke)

    p = sub.add_parser("score", help="完整评测（需 models.json + API key）")
    p.add_argument("--model", action="append", help="只评测指定模型别名（可多次）")
    p.add_argument("--seeds", type=int, nargs="*", help="覆盖 T2 训练种子")
    p.add_argument("--t2-preset", default=None,
                   help="覆盖 T2 预设（默认取 suite.tasks.T2.preset；基础评测可用 smoke）")
    p.add_argument("--include-mock", action="store_true", help="包含 mock 模型")
    p.add_argument("--key-file", default=None,
                   help="从本地 key 文件把 API key 载入环境变量（只注入 env，不落盘）")
    p.add_argument("--workers", type=int, default=None,
                   help="T1/T4/T5 并发数（默认取 suite.workers）")
    p.add_argument("--t2-workers", type=int, default=None,
                   help="T2 跨种子并发数（默认取 suite.tasks.T2.workers）")
    p.add_argument("--tasks", nargs="*", default=None,
                   help="只跑指定任务，如 --tasks T1 T4 T5")
    p.add_argument("--run-id", default=None,
                   help="自定义输出目录名 data/results/<run-id>")
    p.add_argument("--merge-from", default=None,
                   help="从已有 run 目录加载结果，只重跑 --tasks 指定的任务并合并")
    p.set_defaults(fn=cmd_score)

    p = sub.add_parser("report", help="汇总总榜（同时写 markdown + 自包含 HTML）")
    p.add_argument("--html", action="store_true",
                   help="写出 data/results/leaderboard_all.html（默认也会写）")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("t1-demo", help="T1 题库演示")
    p.add_argument("--n", type=int, default=4)
    p.set_defaults(fn=cmd_t1_demo)

    p = sub.add_parser("t4-demo", help="T4 场景演示")
    p.add_argument("--n", type=int, default=3)
    p.set_defaults(fn=cmd_t4_demo)

    p = sub.add_parser("seeds", help="生成 regime 平衡种子集（T-010）")
    p.add_argument("--preset", default="standard")
    p.add_argument("--pool-lo", type=int, default=1000)
    p.add_argument("--pool-hi", type=int, default=1060)
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(fn=cmd_seeds)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
