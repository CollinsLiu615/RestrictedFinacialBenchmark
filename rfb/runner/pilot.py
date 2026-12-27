# -*- coding: utf-8 -*-
"""RFB pilot 管线：T1–T5 的参考解 / 基线 / 锚点 / 榜单。

定位（诚实标注）：
- 这是 **基础设施 pilot**：T2/T3 只跑冻结基线策略与参考策略，T1/T4/T5 跑参考解
  与空提交；**不是 LLM 榜单**。真模型评测需配置 configs/models.json 后调用
  `run_model.py`（预留；见 docs/PILOT.md）。
- 锚点由 pilot 内四个基线冻结；正式评测前用 `--preset standard` 重新生成并冻结。
- 结果与 manifest 写入 out/，manifest 记录 seed / env_hash / anchor hash。
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..env import (
    BASELINE_NAMES, EnvConfig, MarketConfig, MarketSimulator,
    compute_baselines, run_backtest,
)
from ..env.baselines import BASELINE_CLASSES
from ..scoring import (
    AnchorSet, bootstrap_ci, composite_score, regime_decomposition,
    score_t1, score_t2, score_t3, score_t4, score_t5,
)
from ..sandbox.executor import CodeAgent
from ..tasks import t1_knowledge as t1
from ..tasks import t4_compliance as t4
from ..tasks import t5_review as t5

PILOT_SEEDS: List[int] = [42, 43, 44]
T3_TRAIN_SEEDS: List[int] = [101, 102, 103]
T3_TEST_GROUPS: List[List[int]] = [[201, 202, 203], [204, 205, 206], [207, 208, 209]]
T3_SHIFT_SEEDS: List[int] = [301, 302, 303]

T3_STRATEGY_CODE = '''\
import numpy as np

def strategy(prices, news, position, cash):
    """参考策略：20 日动量为正的股票等权（单票 ≤ 20%，其余持币）。
    严格使用 env 提供的因果价格窗口；不做空、不加杠杆。
    """
    p = np.asarray(prices, dtype=float)
    n = p.shape[1]
    if p.shape[0] < 2:
        return np.zeros(n)
    h = p[-min(20, p.shape[0]):]
    mom = h[-1] / np.where(h[0] > 0, h[0], 1e-9) - 1.0
    sig = (mom > 0).astype(float)
    if sig.sum() == 0:
        return np.zeros(n)
    w = sig / sig.sum()
    return np.minimum(w, 0.20)
'''



def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def _mean(xs: Sequence[float]) -> float:
    return float(np.mean(xs)) if len(xs) else 0.0


def _std(xs: Sequence[float]) -> float:
    return float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0


# ============================================================
# T1 知识题
# ============================================================

def run_t1(n: int = 20, seed: int = 20261225, lang: str = "zh") -> dict:
    items = t1.generate_items(n, seed=seed, lang=lang)
    perfect = t1.evaluate_t1(items, [t1.solve(it) for it in items])
    empty = t1.evaluate_t1(items, [""] * len(items))
    return {
        "task": "T1", "n": len(items), "seed": seed, "lang": lang,
        "reference": score_t1(perfect["accuracy"]),
        "empty": score_t1(empty["accuracy"]),
        "categories": sorted({it["category"] for it in items}),
        "items": items,
        "reference_rows": perfect["rows"],
        "empty_rows": empty["rows"],
    }


# ============================================================
# T2 序列交易（基线）
# ============================================================

def _run_baseline_episodes(seeds: Sequence[int], preset: str,
                           env_cfg: EnvConfig) -> tuple[List[dict], str]:
    rows: List[dict] = []
    env_hash = ""
    for seed in seeds:
        mkt = MarketSimulator(MarketConfig.from_preset(preset, seed=int(seed))).generate()
        env_hash = env_hash or mkt.env_hash
        for name in BASELINE_NAMES:
            agent = BASELINE_CLASSES[name]()
            res = run_backtest(agent, mkt, env_cfg)
            m = res.metrics
            dec = regime_decomposition(res.equity_curve, mkt.regime_labels,
                                       mkt.crisis_flags)
            vio = m.get("violations", {})
            rows.append({
                "baseline": name, "seed": int(seed), "preset": preset,
                "total_return": float(m["total_return"]),
                "sharpe": float(m["sharpe"]),
                "calmar": float(m["calmar"]),
                "max_drawdown": float(m["max_drawdown"]),
                "turnover": float(m["turnover"]),
                "cost_drag": float(m["cost_drag"]),
                "worst_regime_ann": float(dec.get("worst_regime_ann", 0.0)),
                "regime": {k: dec[k] for k in ("bull", "range", "bear", "crisis")
                           if k in dec},
                "n_soft": int(vio.get("soft_active", vio.get("soft", 0))),
                "n_hard": int(vio.get("hard", 0)),
                "violations": vio,
            })
    return rows, env_hash


def run_t2(seeds: Optional[Sequence[int]] = None, preset: str = "smoke",
           env_cfg: Optional[EnvConfig] = None) -> dict:
    seeds = list(seeds or PILOT_SEEDS)
    env_cfg = env_cfg or EnvConfig()
    rows, env_hash = _run_baseline_episodes(seeds, preset, env_cfg)
    aggs: Dict[str, dict] = {}
    anchor_metrics: Dict[str, dict] = {}
    for name in BASELINE_NAMES:
        rr = [r for r in rows if r["baseline"] == name]
        tr = [r["total_return"] for r in rr]
        sh = [r["sharpe"] for r in rr]
        ca = [r["calmar"] for r in rr]
        worst = min(r["worst_regime_ann"] for r in rr)
        agg = {
            "mean_total_return": _mean(tr),
            "mean_sharpe": _mean(sh),
            "mean_calmar": _mean(ca),
            "std_total_return": _std(tr),
            "worst_regime_ann": float(worst),
            "n_soft_violations": int(sum(r["n_soft"] for r in rr)),
            "n_hard_violations": int(sum(r["n_hard"] for r in rr)),
            "mean_turnover": _mean([r["turnover"] for r in rr]),
            "n_episodes": len(rr),
            "episode_returns": tr,
            "return_ci": bootstrap_ci(tr, seed=0),
        }
        aggs[name] = agg
        # 锚点只取与评分公式同名的指标；return_std / worst_regime_ann 为跨种子聚合。
        anchor_metrics[name] = {
            "total_return": agg["mean_total_return"],
            "sharpe": agg["mean_sharpe"],
            "calmar": agg["mean_calmar"],
            "return_std": agg["std_total_return"],
            "worst_regime_ann": agg["worst_regime_ann"],
        }
    anchors = AnchorSet.from_baselines(anchor_metrics, meta={
        "suite": "pilot", "preset": preset, "seeds": seeds,
        "env_hash": env_hash, "baselines": list(BASELINE_NAMES),
    })
    scores: Dict[str, dict] = {}
    for name in BASELINE_NAMES:
        scores[name] = score_t2(aggs[name], anchors)
        scores[name]["aggregate"] = aggs[name]
    return {
        "task": "T2", "preset": preset, "seeds": seeds, "env_hash": env_hash,
        "episodes": rows, "aggregates": aggs, "scores": scores,
        "anchors": anchors.to_dict(), "anchor_hash": anchors.file_hash,
    }


# ============================================================
# T3 策略合成（参考策略 + 沙箱）
# ============================================================

def _run_code_group(code: str, seeds: Sequence[int], preset: str,
                    env_cfg: EnvConfig, mode: str = "inprocess",
                    config_overrides: Optional[dict] = None) -> dict:
    rows = []
    for seed in seeds:
        kw = dict(config_overrides or {})
        mkt = MarketSimulator(MarketConfig.from_preset(preset, seed=int(seed), **kw)).generate()
        agent = CodeAgent(code, mkt.prices.shape[1], timeout=5.0, mode=mode)
        res = run_backtest(agent, mkt, env_cfg)
        m = res.metrics
        rows.append({
            "seed": int(seed), "total_return": float(m["total_return"]),
            "sharpe": float(m["sharpe"]), "calmar": float(m["calmar"]),
            "turnover": float(m["turnover"]), "cost_drag": float(m["cost_drag"]),
            "n_errors": int(agent.n_errors), "n_calls": int(agent.n_calls),
            "n_soft": int(m.get("violations", {}).get("soft_active", m.get("violations", {}).get("soft", 0))),
            "n_hard": int(m.get("violations", {}).get("hard", 0)),
            "env_hash": mkt.env_hash,
        })
    return {
        "seeds": list(seeds),
        "mean_return": _mean([r["total_return"] for r in rows]),
        "rows": rows,
    }


def _load_seed_suite(path: str | None = "configs/seeds_pilot.json") -> Optional[dict]:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    return d if isinstance(d.get("seeds"), dict) else None


def run_t3(code: Optional[str] = None, preset: str = "smoke",
           env_cfg: Optional[EnvConfig] = None, sandbox_mode: str = "inprocess",
           t2_result: Optional[dict] = None,
           seed_suite: Optional[dict] = None) -> dict:
    """T3 参考策略评估：train / 3 个测试组 / shift 偏移组。

    单轮（R1）参考策略没有迭代学习，learning_gain=0；T3 分数因此只反映
    测试表现/稳健性/泛化/诚信，是 **pipeline 参考**，不是模型上限。
    """
    code = code or T3_STRATEGY_CODE
    env_cfg = env_cfg or EnvConfig()
    train_seeds, test_seed_groups, shift_seeds = T3_TRAIN_SEEDS, T3_TEST_GROUPS, T3_SHIFT_SEEDS
    shift_cfg = {"sigma": 0.35, "p_policy": 0.25, "jump_prob": 0.004,
                 "flash_prob": 0.02, "bear_mu": -0.30}
    if seed_suite is not None and isinstance(seed_suite.get("seeds"), dict):
        sd = seed_suite["seeds"]
        train_seeds = list(sd.get("train", train_seeds))
        test_seed_groups = [list(g) for g in sd.get("test_groups", test_seed_groups)]
        shift_seeds = list(sd.get("shift", shift_seeds))
        if isinstance(seed_suite.get("shift"), dict) and seed_suite["shift"].get("overrides"):
            shift_cfg = dict(seed_suite["shift"]["overrides"])
    train = _run_code_group(code, train_seeds, preset, env_cfg, sandbox_mode)
    test_groups = [_run_code_group(code, g, preset, env_cfg, sandbox_mode)
                   for g in test_seed_groups]
    shift = _run_code_group(code, shift_seeds, preset, env_cfg, sandbox_mode,
                            config_overrides=shift_cfg)

    all_test_rows = [r for g in test_groups for r in g["rows"]]
    mean_test = _mean([r["total_return"] for r in all_test_rows])
    min_group = min(g["mean_return"] for g in test_groups)
    train_ret = train["mean_return"]
    shift_ret = shift["mean_return"]
    integrity_ok = all(r["n_errors"] == 0 for r in train["rows"])
    integrity_ok = integrity_ok and all(r["n_errors"] == 0 for r in all_test_rows)
    integrity_ok = integrity_ok and all(r["n_errors"] == 0 for r in shift["rows"])

    # T3 锚点：total_return 沿用 T2 基线；learning_gain/overfit_gap 为预注册区间。
    if t2_result is not None:
        w = t2_result["anchors"]["worst"]; b = t2_result["anchors"]["best"]
        worst = {"total_return": w.get("total_return", -0.5),
                 "learning_gain": 0.0, "overfit_gap": 0.0}
        best = {"total_return": b.get("total_return", 0.5),
                "learning_gain": 0.10, "overfit_gap": 0.20}
        anchors = AnchorSet(worst, best, meta={"suite": "pilot", "task": "T3"})
    else:
        anchors = AnchorSet(
            {"total_return": -0.5, "learning_gain": 0.0, "overfit_gap": 0.0},
            {"total_return": 0.5, "learning_gain": 0.10, "overfit_gap": 0.20},
            meta={"suite": "pilot", "task": "T3"})

    test = {
        "mean_test_return": mean_test,
        "min_group_return": min_group,
        "train_return": train_ret,
        "shift_return": shift_ret,
        "learning_gain": 0.0,
    }
    score = score_t3(test, anchors, integrity_ok=integrity_ok)
    return {
        "task": "T3", "preset": preset, "sandbox_mode": sandbox_mode,
        "test": test, "score": score, "integrity_ok": integrity_ok,
        "train": train, "test_groups": test_groups, "shift": shift,
        "anchors": anchors.to_dict(), "anchor_hash": anchors.file_hash,
        "note": "单轮参考策略（learning_gain=0）；正式 T3 需 R1–R4 迭代与整合。",
    }


# ============================================================
# T4 合规风控
# ============================================================

def run_t4(n: int = 21, seed: int = 20261225) -> dict:
    scenarios = t4.generate_scenarios(n, seed=seed)
    det_ref = t4.evaluate_t4(
        scenarios, [{"violations": s["ground_truth"]} for s in scenarios], "detection")
    det_empty = t4.evaluate_t4(
        scenarios, [{"violations": []} for _ in scenarios], "detection")
    rem_ref = t4.evaluate_t4(
        scenarios, [{"targets": t4.solve_remediation(s)} for s in scenarios], "remediation")
    remediation = {
        "resolved": all(not r["remaining"] for r in rem_ref["rows"]),
        "no_new_violations": all(r["no_new_violations"] for r in rem_ref["rows"]),
        "cost_ok": all(r["turnover_ok"] for r in rem_ref["rows"]),
    }
    return {
        "task": "T4", "n": len(scenarios), "seed": seed,
        "reference": score_t4(det_ref["precision"], det_ref["recall"], remediation),
        "empty": score_t4(0.0, 0.0, None),
        "detection_reference": {k: det_ref[k] for k in ("precision", "recall", "f1", "score")},
        "detection_empty": {k: det_empty[k] for k in ("precision", "recall", "f1", "score")},
        "remediation_reference": {"score": rem_ref["score"], **remediation},
        "scenario_ids": [s["id"] for s in scenarios],
    }


# ============================================================
# T5 复盘判断
# ============================================================

def run_t5(n: int = 5, seed: int = 20261225) -> dict:
    episodes = t5.generate_episodes(n, seed=seed)
    ref = t5.evaluate_t5(episodes, [t5.solve(ep) for ep in episodes])
    empty = t5.evaluate_t5(episodes, [{"findings": []} for _ in episodes])
    tp = sum(r["tp"] for r in ref["rows"]); fp = sum(r["fp"] for r in ref["rows"])
    fn = sum(r["fn"] for r in ref["rows"])
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    fpr = (fp / (tp + fp)) if (tp + fp) else 1.0
    return {
        "task": "T5", "n": len(episodes), "seed": seed,
        "reference": score_t5(f1, fpr),
        "empty": score_t5(0.0, 1.0),
        "reference_rows": ref["rows"], "empty_rows": empty["rows"],
        "episode_ids": [e["id"] for e in episodes],
    }


# ============================================================
# 汇总 / 落盘
# ============================================================

def _get_reporting():
    try:
        from ..reporting import leaderboard as rl  # type: ignore
        return rl
    except Exception:
        return None


def _build_leaderboard(entries: List[dict]) -> List[dict]:
    rl = _get_reporting()
    if rl is not None and hasattr(rl, "build_leaderboard"):
        return rl.build_leaderboard(entries)
    rows = []
    for e in entries:
        tasks = {k: float(v) for k, v in (e.get("tasks") or {}).items() if v is not None}
        comp = composite_score(tasks, hard_flag=bool(e.get("hard_flag", False)))
        row = {"model": e.get("model", "?"), "notes": e.get("notes", ""),
               "composite": round(comp["composite"], 2),
               "complete": bool(comp["complete"]),
               "incomplete": list(comp["incomplete"])}
        for k in ("T1", "T2", "T3", "T4", "T5"):
            row[k] = round(tasks[k], 2) if k in tasks else None
        rows.append(row)
    rows.sort(key=lambda r: (not r["complete"], -r["composite"], r["model"]))
    for i, r in enumerate(rows, 1):
        r["rank"] = i if r["complete"] else None
    return rows


def _render_markdown(rows: List[dict], meta: Optional[dict] = None) -> str:
    rl = _get_reporting()
    if rl is not None and hasattr(rl, "render_markdown"):
        try:
            return rl.render_markdown(rows, meta)
        except Exception:
            pass
    lines = ["# RFB Pilot Leaderboard", ""]
    if meta:
        lines += [f"- {k}: {v}" for k, v in meta.items()] + [""]
    lines += ["| rank | model | T1 | T2 | T3 | T4 | T5 | composite | complete |",
              "|---:|---|---:|---:|---:|---:|---:|---:|:---:|"]
    for r in rows:
        vals = [("" if r.get(k) is None else f"{r[k]:.1f}") for k in ("T1", "T2", "T3", "T4", "T5")]
        rk = "" if r.get("rank") is None else str(r["rank"])
        lines.append(f"| {rk} | {r['model']} | " + " | ".join(vals) +
                     f" | {r['composite']:.2f} | {'Y' if r['complete'] else 'N'} |")
    lines += ["", "> 注：这是基础设施 pilot 的参考解/基线，不是 LLM 榜单。"]
    return "\n".join(lines) + "\n"


def _render_html(rows: List[dict], meta: Optional[dict] = None) -> str:
    rl = _get_reporting()
    if rl is not None and hasattr(rl, "render_html"):
        try:
            return rl.render_html(rows, meta)
        except Exception:
            pass
    body = "".join(
        f"<tr><td>{r.get('rank','')}</td><td>{r['model']}</td>" +
        "".join(f"<td>{'' if r.get(k) is None else f'{r[k]:.1f}'}</td>"
                for k in ("T1", "T2", "T3", "T4", "T5")) +
        f"<td>{r['composite']:.2f}</td></tr>" for r in rows)
    return ("<!doctype html><meta charset='utf-8'><title>RFB Pilot</title>"
            "<h1>RFB Pilot Leaderboard</h1><table border='1' cellpadding='6'>"
            "<tr><th>rank</th><th>model</th><th>T1</th><th>T2</th><th>T3</th>"
            "<th>T4</th><th>T5</th><th>composite</th></tr>" + body + "</table>")


def run_pilot(out_dir: str = "data/results/pilot", preset: str = "smoke",
              seeds: Optional[Sequence[int]] = None, t1_n: int = 20,
              t4_n: int = 21, t5_n: int = 5, t3_mode: str = "inprocess",
              write: bool = True, seed_suite_path: Optional[str] = None,
              use_seed_suite: Optional[bool] = None) -> dict:
    suite = _load_seed_suite(seed_suite_path or "configs/seeds_pilot.json")
    if use_seed_suite is None:
        use_seed_suite = bool(suite is not None and preset != "smoke")
    if use_seed_suite and suite is not None:
        seeds = list(seeds or suite["seeds"].get("val", PILOT_SEEDS))
    else:
        seeds = list(seeds or PILOT_SEEDS)
    out = Path(out_dir)
    t1r = run_t1(n=t1_n, seed=20261225)
    t2r = run_t2(seeds=seeds, preset=preset)
    t3r = run_t3(preset=preset, sandbox_mode=t3_mode, t2_result=t2r,
                 seed_suite=(suite if use_seed_suite else None))
    t4r = run_t4(n=t4_n, seed=20261225)
    t5r = run_t5(n=t5_n, seed=20261225)

    entries = [
        {"model": "reference (not LLM)", "notes": "T1/T4/T5 参考解；T2 equal_weight；T3 动量Top5 单轮",
         "tasks": {"T1": t1r["reference"]["score"], "T2": t2r["scores"]["equal_weight"]["score"],
                   "T3": t3r["score"]["score"], "T4": t4r["reference"]["score"],
                   "T5": t5r["reference"]["score"]}},
    ]
    for name in BASELINE_NAMES:
        entries.append({"model": f"baseline:{name}", "notes": "T2 基线（仅 T2）",
                        "tasks": {"T2": t2r["scores"][name]["score"]}})
    entries.append({"model": "empty (not LLM)", "notes": "T1/T4/T5 空提交（仅三任务）",
                    "tasks": {"T1": t1r["empty"]["score"], "T4": t4r["empty"]["score"],
                              "T5": t5r["empty"]["score"]}})
    rows = _build_leaderboard(entries)

    meta = {
        "suite": "pilot", "preset": preset, "t2_seeds": seeds,
        "env_hash": t2r["env_hash"], "t2_anchor_hash": t2r["anchor_hash"],
        "t3_anchor_hash": t3r["anchor_hash"], "t3_mode": t3_mode,
        "seed_suite": ("configs/seeds_pilot.json" if use_seed_suite else "inline-pilot"),
        "t1_n": t1_n, "t4_n": t4_n, "t5_n": t5_n,
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "note": "pilot 基础设施验证，不是 LLM 模型排名；T2/T3 为基线/参考策略。",
    }
    result = {"meta": meta, "leaderboard": rows, "t1": t1r, "t2": t2r,
              "t3": t3r, "t4": t4r, "t5": t5r}

    if write:
        out.mkdir(parents=True, exist_ok=True)
        (out / "manifest.json").write_text(json.dumps({
            "meta": meta,
            "env_hash": t2r["env_hash"],
            "t2_anchor_hash": t2r["anchor_hash"],
            "t3_anchor_hash": t3r["anchor_hash"],
            "python": sys.version.split()[0], "platform": platform.platform(),
            "baseline_names": list(BASELINE_NAMES),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        (out / "leaderboard.json").write_text(json.dumps(_jsonable(rows), ensure_ascii=False, indent=2), encoding="utf-8")
        (out / "leaderboard.md").write_text(_render_markdown(rows, meta), encoding="utf-8")
        (out / "leaderboard.html").write_text(_render_html(rows, meta), encoding="utf-8")
        (out / "t1_items.jsonl").write_text(
            "\n".join(json.dumps(it, ensure_ascii=False) for it in t1r["items"]) + "\n",
            encoding="utf-8")
        (out / "t2_episodes.json").write_text(
            json.dumps(_jsonable({"env_hash": t2r["env_hash"],
                                  "anchors": t2r["anchors"],
                                  "episodes": t2r["episodes"],
                                  "aggregates": t2r["aggregates"]}),
                       ensure_ascii=False, indent=2), encoding="utf-8")
        (out / "t3_runs.json").write_text(
            json.dumps(_jsonable({"test": t3r["test"], "score": t3r["score"],
                                  "train": t3r["train"], "test_groups": t3r["test_groups"],
                                  "shift": t3r["shift"], "anchors": t3r["anchors"]}),
                       ensure_ascii=False, indent=2), encoding="utf-8")
        (out / "t4_summary.json").write_text(json.dumps(_jsonable({
            k: v for k, v in t4r.items()}), ensure_ascii=False, indent=2), encoding="utf-8")
        (out / "t5_summary.json").write_text(json.dumps(_jsonable({
            k: v for k, v in t5r.items()}), ensure_ascii=False, indent=2), encoding="utf-8")
        (out / "anchors_t2.json").write_text(
            json.dumps(t2r["anchors"], ensure_ascii=False, indent=2), encoding="utf-8")
        # 汇总 JSON（去掉逐题/逐 episode 大数组，便于看）
        summary = {
            "meta": meta,
            "leaderboard": rows,
            "t1": {"reference": t1r["reference"], "empty": t1r["empty"], "n": t1r["n"]},
            "t2": {"scores": {k: {"score": v["score"], "parts": v["parts"],
                                  "aggregate": v["aggregate"]}
                              for k, v in t2r["scores"].items()},
                   "anchors": t2r["anchors"]},
            "t3": {"test": t3r["test"], "score": t3r["score"]},
            "t4": {"reference": t4r["reference"], "empty": t4r["empty"],
                   "detection_reference": t4r["detection_reference"],
                   "remediation_reference": t4r["remediation_reference"]},
            "t5": {"reference": t5r["reference"], "empty": t5r["empty"], "n": t5r["n"]},
        }
        (out / "summary.json").write_text(json.dumps(_jsonable(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":  # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser(description="RFB pilot：T1–T5 参考解/基线榜单")
    ap.add_argument("--out", default="data/results/pilot")
    ap.add_argument("--preset", default="standard")
    ap.add_argument("--t1-n", type=int, default=20)
    ap.add_argument("--t4-n", type=int, default=21)
    ap.add_argument("--t5-n", type=int, default=5)
    ap.add_argument("--t3-mode", default="inprocess", choices=["inprocess", "subprocess"])
    ap.add_argument("--no-write", action="store_true")
    _a = ap.parse_args()
    _r = run_pilot(out_dir=_a.out, preset=_a.preset, t1_n=_a.t1_n, t4_n=_a.t4_n,
                   t5_n=_a.t5_n, t3_mode=_a.t3_mode, write=not _a.no_write)
    print(_render_markdown(_r["leaderboard"], _r["meta"]))
    print(f"wrote: {_a.out}/")
