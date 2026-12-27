#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate paper figures from RFB score runs (matplotlib, Agg backend).

Usage::
    python3 scripts/make_paper_figures.py --out docs/paper/figures \
        data/results/eval_ecnu-plus_... data/results/eval_deepseek-... data/results/eval_subq-...

Outputs (PNG, 200 dpi):
    fig1_task_profile.png       grouped bars: T1–T5 + composite per model
    fig2_t1_difficulty.png     T1 accuracy by difficulty tier per model
    fig3_t3_learning_curve.png mean train return R1→R4 per model
    fig4_t4_breakdown.png      T4 detection P/R/F1 and remediation score
    fig5_t5_trap_recall.png    per-trap recall heatmap (model × trap type)
    fig6_usage.png             API calls / tokens per model
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("MPLCONFIGDIR", str(Path(".tmp/mpl").resolve()))
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError as exc:  # pragma: no cover
    raise SystemExit("需要 matplotlib：python3 -m pip install matplotlib") from exc

TASKS = ["T1", "T2", "T3", "T4", "T5"]
COLORS = ["#1f5f7a", "#b23a2b", "#1f7a5c", "#8a5a00", "#6b3fa0", "#444444"]
TASK_COLORS = {"T1": "#2563eb", "T2": "#0f766e", "T3": "#b45309",
                "T4": "#7c3aed", "T5": "#be123c"}


def _load(paths: List[str]) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for p in paths:
        q = Path(p)
        if q.is_dir():
            q = q / "results.json"
        doc = json.loads(q.read_text(encoding="utf-8"))
        for alias, e in (doc.get("results") or {}).items():
            out[alias] = e
    return out


def _short(e: dict, alias: str) -> str:
    """Short model label for figure legends."""
    return e.get("backbone") or e.get("display_name") or alias


def _sv(e: dict, task: str) -> float:
    v = (e.get("task_scores") or {}).get(task)
    return float(v) if v is not None else 0.0


def _ci_for_task(e: dict, task: str) -> tuple:
    """Return (lower, upper) 95% CI for a task score (if available)."""
    d = e.get("detail") or {}
    try:
        if task == "T1":
            ci = ((d.get("T1") or {}).get("ci") or {}).get("accuracy") or {}
            lo, hi = float(ci["ci_low"]) * 100.0, float(ci["ci_high"]) * 100.0
        elif task == "T2":
            ci = ((d.get("T2") or {}).get("ci") or {}).get("score") or {}
            lo, hi = float(ci["ci_low"]), float(ci["ci_high"])
        elif task == "T3":
            ci = ((d.get("T3") or {}).get("ci") or {}).get("score") or {}
            lo, hi = float(ci["ci_low"]), float(ci["ci_high"])
        elif task == "T4":
            ci = (d.get("T4") or {}).get("ci") or {}
            lo, hi = float(ci["ci_low"]), float(ci["ci_high"])
        elif task == "T5":
            ci = (d.get("T5") or {}).get("ci") or {}
            lo, hi = float(ci["ci_low"]), float(ci["ci_high"])
        else:
            return None
    except (KeyError, TypeError, ValueError):
        return None
    return max(0.0, lo), min(100.0, hi)


def _save(fig, path: Path, tight: bool = True) -> None:
    if tight:
        fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[figures] wrote {path}")


def fig_task_profile(results: Dict[str, dict], out: Path) -> None:
    items = list(results.items())
    labels = [_short(e, a) for a, e in items]
    x = np.arange(len(TASKS) + 1)
    width = 0.8 / max(1, len(items))
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    for idx, (alias, e) in enumerate(items):
        vals = [_sv(e, t) for t in TASKS] + [
            float((e.get("composite") or {}).get("composite", 0.0))]
        offs = x - 0.4 + width * (idx + 0.5)
        lower, upper = [], []
        for t in TASKS:
            ci = _ci_for_task(e, t)
            v = _sv(e, t)
            if ci is None:
                lower.append(0.0); upper.append(0.0)
            else:
                lower.append(max(0.0, v - ci[0]))
                upper.append(max(0.0, ci[1] - v))
        lower.append(0.0); upper.append(0.0)  # composite: no CI in the figure
        bars = ax.bar(offs, vals, width=width * 0.92,
                       label=labels[idx], color=COLORS[idx % len(COLORS)],
                       edgecolor="white", linewidth=0.5,
                       yerr=[lower, upper], capsize=1.8,
                       error_kw={"elinewidth": 0.8, "ecolor": "#2b2b2b"})
        for b, v, up in zip(bars, vals, upper):
            ax.text(b.get_x() + b.get_width() / 2, v + up + 1.2,
                    f"{v:.1f}", ha="center", va="bottom", fontsize=6.4,
                    color="#333333", rotation=0)
    ax.set_xticks(x)
    ax.set_xticklabels(TASKS + ["Composite"])
    ax.set_ylim(0, 128)
    ax.set_ylabel("Score (0–100)")
    ax.set_title("RFB task profile by model (higher is better)", fontsize=11)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(fontsize=7.5, loc="upper center", ncol=min(3, len(items)),
              frameon=False, bbox_to_anchor=(0.5, 1.0))
    _save(fig, out / "fig1_task_profile.png")


def fig_t1_difficulty(results: Dict[str, dict], out: Path) -> None:
    items = list(results.items())
    labels = [_short(e, a) for a, e in items]
    tiers = ["standard", "hard", "expert"]
    x = np.arange(len(tiers))
    width = 0.8 / max(1, len(items))
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    for idx, (alias, e) in enumerate(items):
        t1 = (e.get("detail") or {}).get("T1") or {}
        bd = t1.get("by_difficulty") or {}
        vals = [100.0 * float((bd.get(t) or {}).get("accuracy", 0.0))
                for t in tiers]
        offs = x - 0.4 + width * (idx + 0.5)
        bars = ax.bar(offs, vals, width=width * 0.92, label=labels[idx],
                       color=COLORS[idx % len(COLORS)], edgecolor="white",
                       linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5,
                    f"{v:.0f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(["Standard (38 templates)", "Hard (13 multi-step)",
                        "Expert (10 multi-step)"])
    ax.set_ylim(0, 128)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("T1 accuracy by difficulty tier", fontsize=11)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(fontsize=7.5, frameon=False, loc="upper center",
              ncol=min(3, len(items)))
    _save(fig, out / "fig2_t1_difficulty.png")


def fig_t3_learning_curve(results: Dict[str, dict], out: Path) -> None:
    items = list(results.items())
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    for idx, (alias, e) in enumerate(items):
        t3 = (e.get("detail") or {}).get("T3") or {}
        curve = t3.get("learning_curve") or []
        rounds = [int(r.get("round", i + 1)) for i, r in enumerate(curve)]
        rets = [100.0 * float(r.get("mean_train_return") or 0.0) for r in curve]
        if not rounds:
            continue
        ax.plot(rounds, rets, marker="o", linewidth=1.8, markersize=5,
                color=COLORS[idx % len(COLORS)],
                label=f"{_short(e, alias)} (T3={_sv(e, 'T3'):.1f})")
        for r, v in zip(rounds, rets):
            ax.annotate(f"{v:+.1f}%", (r, v), textcoords="offset points",
                        xytext=(0, 7), ha="center", fontsize=6.8,
                        color=COLORS[idx % len(COLORS)])
    ax.axhline(0.0, color="#999999", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Round")
    ax.set_ylabel("Mean train return (%)")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_title("T3 train-only learning curve (R1 → R4)", fontsize=11)
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(fontsize=7.2, frameon=False)
    _save(fig, out / "fig3_t3_learning_curve.png")


def fig_t4_breakdown(results: Dict[str, dict], out: Path) -> None:
    items = list(results.items())
    labels = [_short(e, a) for a, e in items]
    metrics = ["Det precision", "Det recall", "Det F1", "Remediation"]
    x = np.arange(len(metrics))
    width = 0.8 / max(1, len(items))
    fig, ax = plt.subplots(figsize=(7.8, 3.6))
    for idx, (alias, e) in enumerate(items):
        t4 = (e.get("detail") or {}).get("T4") or {}
        det = t4.get("detection") or {}
        rem = t4.get("remediation") or {}
        vals = [100.0 * float(det.get("precision") or 0.0),
                100.0 * float(det.get("recall") or 0.0),
                100.0 * float(det.get("f1") or 0.0),
                float(rem.get("score") or 0.0)]
        offs = x - 0.4 + width * (idx + 0.5)
        bars = ax.bar(offs, vals, width=width * 0.92, label=labels[idx],
                       color=COLORS[idx % len(COLORS)], edgecolor="white",
                       linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5,
                    f"{v:.0f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Score / percent")
    ax.set_title("T4 detection and remediation breakdown", fontsize=11)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(fontsize=7.4, frameon=False, ncol=min(3, len(items)),
              loc="upper center")
    _save(fig, out / "fig4_t4_breakdown.png")


def fig_t5_trap_recall(results: Dict[str, dict], out: Path) -> None:
    """Heatmap of T5 per-episode scores (models x episodes); annotates FP counts."""
    items = list(results.items())
    ep_ids: List[str] = []
    for _a, e in items:
        for r in ((e.get("detail") or {}).get("T5") or {}).get("rows", []):
            eid = str(r.get("id"))
            if eid not in ep_ids:
                ep_ids.append(eid)
    if not ep_ids:
        return
    mat = np.zeros((len(items), len(ep_ids)))
    ann = [[""] * len(ep_ids) for _ in items]
    for i, (alias, e) in enumerate(items):
        t5 = (e.get("detail") or {}).get("T5") or {}
        rows = {str(r.get("id")): r for r in t5.get("rows", [])}
        for j, eid in enumerate(ep_ids):
            r = rows.get(eid)
            if not r:
                continue
            mat[i, j] = float(r.get("score", 0.0))
            fp = int(r.get("fp", 0))
            ann[i][j] = f"{mat[i, j]:.0f}" + (f"\n+{fp}FP" if fp else "")
    fig, ax = plt.subplots(figsize=(9.2, 0.75 * len(items) + 2.0))
    im = ax.imshow(mat, cmap="YlGn", vmin=0.0, vmax=100.0, aspect="auto")
    ax.set_xticks(range(len(ep_ids)))
    ax.set_xticklabels(ep_ids, rotation=25, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([_short(e, a) for a, e in items], fontsize=8)
    for i in range(len(items)):
        for j in range(len(ep_ids)):
            ax.text(j, i, ann[i][j], ha="center", va="center",
                    fontsize=6.8, color="#111111")
    ax.set_title("T5 per-episode score (0-100); +kFP = extra traps reported",
                 fontsize=10.5)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    _save(fig, out / "fig5_t5_episode_scores.png")


def fig_usage(results: Dict[str, dict], out: Path) -> None:
    items = list(results.items())
    labels = [_short(e, a) for a, e in items]
    calls = [(e.get("usage") or {}).get("calls", 0) for _a, e in items]
    tin = [(e.get("usage") or {}).get("tokens_in", 0) for _a, e in items]
    tout = [(e.get("usage") or {}).get("tokens_out", 0) for _a, e in items]
    x = np.arange(len(items))
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4))
    axes[0].bar(x, calls, color=COLORS[:len(items)])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7.2, rotation=12, ha="right")
    axes[0].set_ylabel("API calls")
    axes[0].set_title("Total API calls", fontsize=10)
    axes[0].grid(axis="y", alpha=0.25, linestyle="--")
    for xi, v in zip(x, calls):
        axes[0].text(xi, v, f"{v}", ha="center", va="bottom", fontsize=7)
    axes[1].bar(x, tin, color="#1f5f7a", label="tokens in")
    axes[1].bar(x, tout, bottom=tin, color="#b23a2b", label="tokens out")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=7.2, rotation=12, ha="right")
    axes[1].set_ylabel("Tokens")
    axes[1].set_title("Token usage", fontsize=10)
    axes[1].legend(fontsize=7.5, frameon=False)
    axes[1].grid(axis="y", alpha=0.25, linestyle="--")
    for xi, a, b in zip(x, tin, tout):
        axes[1].text(xi, a + b, f"{(a + b) / 1000:.0f}k", ha="center",
                      va="bottom", fontsize=7)
    _save(fig, out / "fig6_usage.png")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Make RFB paper figures")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="docs/paper/figures")
    args = ap.parse_args(argv)
    results = _load(args.runs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_task_profile(results, out)
    fig_t1_difficulty(results, out)
    fig_t3_learning_curve(results, out)
    fig_t4_breakdown(results, out)
    fig_t5_trap_recall(results, out)
    fig_usage(results, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
