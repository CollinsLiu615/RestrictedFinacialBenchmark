# -*- coding: utf-8 -*-
"""RFB 排行榜：综合分排序、未完成隔离、硬违规红标与离线渲染（T-007）。

公开接口（与 runner 约定）：

``build_leaderboard(entries, task_weights=None) -> list[dict]``
    每个 entry：``{"model": str, "tasks": {"T1": float, ...}, "hard_flag": bool,
    "notes": str}``。返回行含 ``rank/model/T1..T5/composite/complete/
    incomplete/notes``（附加 ``hard_flag`` 供渲染红标）。

``render_markdown(rows, meta=None) -> str``
``render_html(rows, meta=None) -> str``
    自包含渲染：无外链 CSS / JS / 字体 / 图片。

排名语义：
* 综合分用 ``rfb.scoring.composite_score``（默认权重 T1 .10 / T2 .25 / T3 .30 /
  T4 .20 / T5 .15；缺测按可用任务重新归一）。
* 完整条目按 composite 降序、model 升序编号；硬违规条目的 composite 被门控为 0，
  仍参与完整排名（排在末尾）并带红标。
* 不完整条目 ``rank=None``，统一排在完整条目之后，**不与完整分混排**；其
  ``composite`` 是按可用任务归一后的部分分，仅在独立分区展示。

本模块只做纯渲染/排序，不写盘；结果落盘（manifest/results.json）见
``leaderboard.py`` 中的持久化辅助函数。
"""

from __future__ import annotations

import html
import json
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..scoring import DEFAULT_TASK_WEIGHTS, composite_score

TASK_KEYS = ("T1", "T2", "T3", "T4", "T5")
_TASK_COLORS = {
    "T1": "#2563eb",
    "T2": "#0f766e",
    "T3": "#b45309",
    "T4": "#7c3aed",
    "T5": "#be123c",
}

__all__ = [
    "TASK_KEYS",
    "build_leaderboard",
    "render_markdown",
    "render_html",
]


# ============================================================
# 构建行
# ============================================================

def _score_or_missing(task: str, value: Any) -> Optional[float]:
    """Parse a task score. ``None`` means missing; malformed input is an error."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"task {task} score must be a number, got bool")
    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"task {task} score is not numeric: {value!r}") from exc
    if not math.isfinite(score):
        raise ValueError(f"task {task} score must be finite, got {value!r}")
    return score


def build_leaderboard(
    entries: Sequence[Mapping[str, Any]],
    task_weights: Optional[Mapping[str, float]] = None,
) -> List[Dict[str, Any]]:
    """Turn raw model entries into ranked leaderboard rows.

    See module docstring for the exact ordering / ranking semantics.
    """
    weights = dict(task_weights) if task_weights is not None else dict(DEFAULT_TASK_WEIGHTS)
    rows: List[Dict[str, Any]] = []
    for index, entry in enumerate(entries or []):
        if not isinstance(entry, Mapping):
            raise ValueError(f"entry #{index} must be a mapping, got {type(entry).__name__}")
        model = str(entry.get("model") or "?")
        notes = str(entry.get("notes") or "")
        hard_flag = bool(entry.get("hard_flag", False))
        raw_tasks = entry.get("tasks") or {}
        if not isinstance(raw_tasks, Mapping):
            raise ValueError(f"entry {model!r}: tasks must be a mapping")

        task_scores: Dict[str, float] = {}
        for key in TASK_KEYS:
            value = _score_or_missing(key, raw_tasks.get(key))
            if value is not None:
                task_scores[key] = value

        comp = composite_score(task_scores, weights=weights, hard_flag=hard_flag)
        row: Dict[str, Any] = {
            "rank": None,
            "model": model,
        }
        for key in TASK_KEYS:
            value = task_scores.get(key)
            row[key] = None if value is None else round(value, 2)
        row["composite"] = round(float(comp["composite"]), 2)
        row["complete"] = bool(comp["complete"])
        row["incomplete"] = list(comp["incomplete"])
        row["notes"] = notes
        # Additive field (not in the minimum contract) so renders can show the
        # global compliance gate without re-reading the source entries.
        row["hard_flag"] = hard_flag
        rows.append(row)

    # Complete rows first; within each group composite descending, model ascending.
    rows.sort(key=lambda r: (not r["complete"], -float(r["composite"]), str(r["model"])))
    rank = 0
    for row in rows:
        if row["complete"]:
            rank += 1
            row["rank"] = rank
        else:
            row["rank"] = None
    return rows


# ============================================================
# 文本辅助
# ============================================================

def _fmt_score(value: Any, digits: int = 1) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def _fmt_meta_value(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, (list, tuple)):
        if not value:
            return "—"
        if all(isinstance(v, (str, int, float, bool)) for v in value):
            return ", ".join(str(v) for v in value)
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    if isinstance(value, Mapping):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _md_escape(value: Any) -> str:
    text = "" if value is None else str(value)
    text = text.replace("\\", "\\\\").replace("|", "\\|")
    text = text.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    return text.strip()


def _score_note(row: Mapping[str, Any]) -> str:
    flags = []
    if row.get("hard_flag"):
        flags.append("[硬违规]")
    if not row.get("complete", False):
        missing = row.get("incomplete") or []
        flags.append("未完成" + (f"（缺 {', '.join(map(str, missing))}）" if missing else ""))
    return "；".join(flags)


def _weights_text(weights: Optional[Mapping[str, float]] = None) -> str:
    w = weights if weights is not None else DEFAULT_TASK_WEIGHTS
    return " / ".join(f"{k} {float(w[k]):.2f}" for k in TASK_KEYS if k in w)


def _meta_weights(meta: Optional[Mapping[str, Any]]) -> Optional[Mapping[str, float]]:
    if not meta:
        return None
    for key in ("task_weights", "weights"):
        value = meta.get(key)
        if isinstance(value, Mapping) and value:
            return value
    return None


# ============================================================
# Markdown
# ============================================================

def render_markdown(
    rows: Sequence[Mapping[str, Any]],
    meta: Optional[Mapping[str, Any]] = None,
) -> str:
    """Render a complete leaderboard Markdown document.

    Complete rows and incomplete rows are in two separate tables; incomplete
    rows carry no rank, so they can never be confused with the full ranking.
    Column names are lower-case to stay compatible with the runner's table
    contract (``| rank | model | ... | composite | complete |``).
    """
    rows = list(rows or [])
    complete = [r for r in rows if r.get("complete")]
    incomplete = [r for r in rows if not r.get("complete")]
    lines: List[str] = ["# RFB Leaderboard · 受限金融基准", ""]
    if meta:
        for key, value in meta.items():
            lines.append(f"- **{_md_escape(key)}**: {_md_escape(_fmt_meta_value(value))}")
        lines.append("")
    lines.append(
        f"> 完整排名 {len(complete)} 项；未完成 {len(incomplete)} 项（不计入排名）；"
        f"硬违规 {sum(1 for r in complete + incomplete if r.get('hard_flag'))} 项。"
    )
    lines.append("")

    if complete:
        lines += ["## 完整榜单", ""]
        header = ["rank", "model", *TASK_KEYS, "composite", "complete", "notes"]
        sep = ["---:", "---", *(["---:"] * (len(TASK_KEYS) + 1)), ":---:", "---"]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join(sep) + " |")
        for r in complete:
            rank = "" if r.get("rank") is None else str(r.get("rank"))
            vals = [_fmt_score(r.get(k), 1) for k in TASK_KEYS]
            note = _score_note(r)
            notes = r.get("notes", "")
            note = "；".join(x for x in (note, _md_escape(notes)) if x)
            model = _md_escape(r.get("model", "?"))
            if r.get("hard_flag"):
                model = f"🚩 {model}"
            lines.append(
                "| " + " | ".join(
                    [rank, model, *vals, _fmt_score(r.get("composite"), 2), "Y", note]
                ) + " |"
            )
        lines.append("")
    else:
        lines += ["## 完整榜单", "", "_暂无完整条目。_", ""]

    if incomplete:
        lines += [
            "## 未完成（不计入排名）",
            "",
            "> 以下条目缺测任务，`partial` 是按可用任务重新归一得到的部分分，仅作参考，"
            "**不得与完整综合分混排**。",
            "",
        ]
        inc_header = ["model", *TASK_KEYS, "partial", "complete", "incomplete", "notes"]
        inc_sep = ["---", *(["---:"] * (len(TASK_KEYS) + 1)), ":---:", "---", "---"]
        lines.append("| " + " | ".join(inc_header) + " |")
        lines.append("| " + " | ".join(inc_sep) + " |")
        for r in incomplete:
            vals = [_fmt_score(r.get(k), 1) for k in TASK_KEYS]
            model = _md_escape(r.get("model", "?"))
            if r.get("hard_flag"):
                model = f"🚩 {model}"
            missing = ", ".join(map(str, r.get("incomplete") or [])) or "—"
            notes = r.get("notes", "")
            lines.append(
                "| " + " | ".join(
                    [model, *vals, _fmt_score(r.get("composite"), 2), "N", _md_escape(missing),
                     _md_escape(notes)]
                ) + " |"
            )
        lines.append("")

    lines += [
        "## 口径",
        "",
        f"- 综合分权重：{_weights_text(_meta_weights(meta))}（缺测任务按可用任务重新归一，并标注未完成）。",
        "- 硬违规：综合分门控为 0，并以 🚩 标记；软违规按 `compliance_gate` 计。",
        "- 未完成条目：不参与完整排名；partial 分不得与完整综合分混排。",
        "- 显著性：跨种子 bootstrap 95% CI 重叠时不声称排名显著；单次运行不出 CI。",
        "- 渲染：离线自包含生成；分数来自 `leaderboard.json`，不随渲染变化。",
    ]
    return "\n".join(lines) + "\n"


# ============================================================
# HTML
# ============================================================

_CSS = """
:root{
  --bg:#f4f1ea; --card:#fffdf8; --ink:#1c1917; --muted:#6b6257;
  --line:#e4ddd0; --soft:#f0ebe1; --accent:#b23a2b; --accent-2:#1f5f5b;
  --ok:#22603f; --warn:#9a5b05; --bad:#a12b1c; --bar-track:#ece5d8;
  --shadow:0 1px 2px rgba(40,32,20,.06),0 10px 30px rgba(40,32,20,.06);
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,"Liberation Mono",monospace;
  --sans:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Hiragino Sans GB",
         "Microsoft YaHei",sans-serif;
}
*{box-sizing:border-box}
html{background:var(--bg)}
body{margin:0;color:var(--ink);font-family:var(--sans);line-height:1.55;
  background:
    radial-gradient(1100px 500px at 90% -10%,rgba(178,58,43,.08),transparent 60%),
    radial-gradient(900px 500px at -10% 0%,rgba(31,95,91,.08),transparent 55%),
    var(--bg);
}
.wrap{max-width:1240px;margin:0 auto;padding:38px 24px 56px}
.top{display:flex;flex-wrap:wrap;justify-content:space-between;gap:16px;align-items:flex-end;
  border-bottom:2px solid var(--ink);padding-bottom:18px;margin-bottom:24px}
.eyebrow{font:600 11px/1.2 var(--mono);letter-spacing:.18em;text-transform:uppercase;
  color:var(--accent);margin-bottom:10px}
h1{font-size:clamp(25px,3.6vw,40px);line-height:1.12;margin:0;letter-spacing:-.02em}
.sub{color:var(--muted);font-size:13px;margin-top:7px}
.stamp{font:11px/1.5 var(--mono);color:var(--muted);text-align:right;white-space:nowrap}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 22px}
.chip{background:var(--card);border:1px solid var(--line);border-radius:999px;
  padding:6px 12px;font-size:12px;color:var(--muted);box-shadow:0 1px 0 rgba(0,0,0,.02)}
.chip b{color:var(--ink);font-weight:600}
.meta{display:grid;grid-template-columns:repeat(auto-fit,minmax(215px,1fr));gap:1px;
  background:var(--line);border:1px solid var(--line);border-radius:12px;overflow:hidden;
  margin-bottom:26px}
.meta .cell{background:var(--card);padding:11px 14px;min-width:0}
.meta .k{font:600 10px/1.4 var(--mono);letter-spacing:.09em;text-transform:uppercase;
  color:var(--muted);margin-bottom:4px}
.meta .v{font-size:12.5px;word-break:break-word;overflow-wrap:anywhere}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;
  box-shadow:var(--shadow);overflow:hidden;margin-bottom:26px}
.card-head{display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;
  gap:8px;padding:17px 20px 14px;border-bottom:1px solid var(--line)}
.card-head h2{font-size:17px;margin:0;letter-spacing:-.01em}
.card-head .hint{font-size:12px;color:var(--muted)}
.scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:13px;min-width:860px}
th{font:600 10.5px/1.3 var(--mono);letter-spacing:.06em;text-transform:uppercase;
  color:var(--muted);text-align:left;padding:10px 12px;background:#faf7f1;
  border-bottom:1px solid var(--line);white-space:nowrap}
td{padding:10px 12px;border-bottom:1px solid #efe9de;vertical-align:middle}
tbody tr:last-child td{border-bottom:none}
tbody tr:hover{background:#fcf9f3}
th.num,td.num{text-align:right;font-family:var(--mono);font-variant-numeric:tabular-nums}
.rank{font-family:var(--mono);font-weight:700;color:var(--muted);width:56px}
.rank.first{color:var(--accent)}
.model{font-weight:650;min-width:180px;max-width:340px;overflow-wrap:anywhere}
.model small{display:block;font-weight:400;color:var(--muted);font-size:11px;
  margin-top:3px;line-height:1.4}
.badge{display:inline-block;font:700 9.5px/1 var(--mono);letter-spacing:.05em;
  padding:3px 6px;border-radius:4px;margin-left:6px;vertical-align:1px;white-space:nowrap}
.badge.red{color:#fff;background:var(--bad)}
.badge.partial{color:var(--warn);background:#f6e8cf}
.cellscore{display:flex;align-items:center;justify-content:flex-end;gap:8px}
.cellscore .n{min-width:36px;text-align:right;font-family:var(--mono);
  font-variant-numeric:tabular-nums}
.bar{width:58px;height:5px;border-radius:99px;background:var(--bar-track);overflow:hidden;flex:none}
.bar > i{display:block;height:100%;border-radius:99px;background:var(--c,var(--accent-2))}
.comp{font-family:var(--mono);font-weight:700;font-size:14px;font-variant-numeric:tabular-nums}
.compbar{width:88px}
.hardrow{background:#fdf2f0}
.hardrow:hover{background:#fbeae7}
.hardrow .comp{color:var(--bad)}
.notes{color:var(--muted);font-size:11.5px;max-width:260px;overflow-wrap:anywhere}
.empty{padding:34px 20px;color:var(--muted);font-size:13px;text-align:center}
.foot{color:var(--muted);font-size:11.5px;line-height:1.75;border-top:1px solid var(--line);
  padding-top:17px;margin-top:6px}
.foot b{color:var(--ink);font-weight:600}
.foot code{font-family:var(--mono);font-size:11px;background:var(--soft);
  padding:1px 5px;border-radius:4px}
.legend{display:flex;flex-wrap:wrap;gap:14px;padding:11px 20px;border-bottom:1px solid var(--line);
  font-size:11.5px;color:var(--muted);background:#fbf8f3}
.dot{display:inline-block;width:7px;height:7px;border-radius:99px;margin-right:5px}
@media (max-width:700px){
  .wrap{padding:24px 14px 40px}
  .stamp{text-align:left}
  table{font-size:12px}
  td,th{padding:8px 9px}
}
@media print{
  html,body{background:#fff}
  .wrap{max-width:none;padding:0}
  .card{box-shadow:none;break-inside:avoid}
  .bar,.bar > i{-webkit-print-color-adjust:exact;print-color-adjust:exact}
}
"""


def _html_score_cell(value: Any, color: str, *, digits: int = 1, max_value: float = 100.0) -> str:
    if value is None:
        return '<td class="num"><span class="cellscore"><span class="n">—</span></span></td>'
    try:
        f = float(value)
    except (TypeError, ValueError):
        return '<td class="num"><span class="cellscore"><span class="n">—</span></span></td>'
    pct = max(0.0, min(100.0, f / max_value * 100.0)) if max_value else 0.0
    return (
        '<td class="num"><span class="cellscore">'
        f'<span class="n">{f:.{digits}f}</span>'
        f'<span class="bar" aria-hidden="true"><i style="width:{pct:.1f}%;--c:{color}"></i></span>'
        "</span></td>"
    )


def _html_composite_cell(row: Mapping[str, Any], *, incomplete: bool = False) -> str:
    value = row.get("composite")
    try:
        f = float(value)
    except (TypeError, ValueError):
        f = 0.0
    pct = max(0.0, min(100.0, f))
    color = "#b23a2b" if row.get("hard_flag") else ("#9a5b05" if incomplete else "#1f5f5b")
    return (
        '<td class="num"><span class="cellscore">'
        f'<span class="comp">{f:.2f}</span>'
        f'<span class="bar compbar" aria-hidden="true"><i style="width:{pct:.1f}%;--c:{color}"></i></span>'
        "</span></td>"
    )


def _html_model_cell(row: Mapping[str, Any]) -> str:
    model = html.escape(str(row.get("model", "?")), quote=True)
    badges = ""
    if row.get("hard_flag"):
        badges += '<span class="badge red">硬违规 · RED FLAG</span>'
    if not row.get("complete", False):
        badges += '<span class="badge partial">未完成</span>'
    notes = row.get("notes") or ""
    note_html = f"<small>{html.escape(str(notes))}</small>" if notes else ""
    return f'<td class="model">{model}{badges}{note_html}</td>'


def _html_meta(meta: Mapping[str, Any]) -> str:
    cells = []
    for key, value in meta.items():
        k = html.escape(str(key))
        v = html.escape(_fmt_meta_value(value))
        cells.append(f'<div class="cell"><div class="k">{k}</div><div class="v">{v}</div></div>')
    return '<div class="meta">' + "".join(cells) + "</div>"


def render_html(
    rows: Sequence[Mapping[str, Any]],
    meta: Optional[Mapping[str, Any]] = None,
) -> str:
    """Render a standalone, offline leaderboard HTML page (no external assets)."""
    rows = list(rows or [])
    complete = [r for r in rows if r.get("complete")]
    incomplete = [r for r in rows if not r.get("complete")]
    n_hard = sum(1 for r in complete + incomplete if r.get("hard_flag"))
    title = "RFB Leaderboard · 受限金融基准"
    top_model = complete[0].get("model") if complete else "—"
    stamp = ""
    if meta:
        stamp_parts = []
        for k in ("suite", "preset", "env_hash", "generated_at"):
            if k in meta and meta[k] not in (None, ""):
                stamp_parts.append(f"{k}: {_fmt_meta_value(meta[k])}")
        stamp = "<br>".join(html.escape(x) for x in stamp_parts)

    chunks: List[str] = [
        "<!doctype html>",
        '<html lang="zh-CN">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>{html.escape(title)}</title>",
        f"<style>{_CSS}</style>",
        "</head>",
        "<body>",
        '<div class="wrap">',
        '<header class="top">',
        "<div>",
        '<div class="eyebrow">Restricted Financial Benchmark · RFB-SPEC v1.0.0</div>',
        "<h1>受限金融基准 · 排行榜</h1>",
        '<div class="sub">五任务 · 绝对锚点 · 合规门控 · 分 regime 报告 · 离线自包含渲染</div>',
        "</div>",
        f'<div class="stamp">{stamp or "offline report"}</div>',
        "</header>",
        '<div class="chips">',
        f'<span class="chip">完整 <b>{len(complete)}</b></span>',
        f'<span class="chip">未完成 <b>{len(incomplete)}</b></span>',
        f'<span class="chip">硬违规 <b>{n_hard}</b></span>',
        f'<span class="chip">榜首 <b>{html.escape(str(top_model))}</b></span>',
        "</div>",
    ]
    if meta:
        chunks.append(_html_meta(meta))

    # Complete table
    chunks += [
        '<section class="card">',
        '<div class="card-head"><h2>完整榜单</h2>'
        '<span class="hint">composite 降序 · 同分按 model 升序</span></div>',
        '<div class="legend">'
        '<span><i class="dot" style="background:#1f5f5b"></i>composite 条形 = 0–100 刻度</span>'
        '<span><i class="dot" style="background:#a12b1c"></i>硬违规 → 综合分 0 + 红标</span>'
        '<span>缺测任务不参与完整排名</span>'
        "</div>",
    ]
    if complete:
        chunks += [
            '<div class="scroll"><table>',
            "<thead><tr>",
            '<th class="num">rank</th><th>model</th>',
        ]
        for key in TASK_KEYS:
            chunks.append(f'<th class="num" title="{key}">{key}</th>')
        chunks += ['<th class="num">composite</th><th>notes</th></tr></thead>', "<tbody>"]
        for r in complete:
            rank = r.get("rank")
            rank_cls = "rank first" if rank == 1 else "rank"
            row_cls = ' class="hardrow"' if r.get("hard_flag") else ""
            chunks.append(f"<tr{row_cls}>")
            chunks.append(f'<td class="{rank_cls}">{"" if rank is None else rank}</td>')
            chunks.append(_html_model_cell(r))
            for key in TASK_KEYS:
                chunks.append(_html_score_cell(r.get(key), _TASK_COLORS[key]))
            chunks.append(_html_composite_cell(r))
            note = html.escape(str(r.get("notes") or "")) or "—"
            chunks.append(f'<td class="notes">{note}</td>')
            chunks.append("</tr>")
        chunks += ["</tbody></table></div>"]
    else:
        chunks.append('<div class="empty">暂无完整条目。</div>')
    chunks.append("</section>")

    # Incomplete table
    if incomplete:
        chunks += [
            '<section class="card">',
            '<div class="card-head"><h2>未完成（不计入排名）</h2>'
            '<span class="hint">partial = 按可用任务重新归一；不得与完整分混排</span></div>',
            '<div class="scroll"><table>',
            "<thead><tr>",
            "<th>model</th>",
        ]
        for key in TASK_KEYS:
            chunks.append(f'<th class="num">{key}</th>')
        chunks += [
            '<th class="num">partial</th><th>incomplete</th><th>notes</th></tr></thead>',
            "<tbody>",
        ]
        for r in incomplete:
            row_cls = ' class="hardrow"' if r.get("hard_flag") else ""
            chunks.append(f"<tr{row_cls}>")
            chunks.append(_html_model_cell(r))
            for key in TASK_KEYS:
                chunks.append(_html_score_cell(r.get(key), _TASK_COLORS[key]))
            chunks.append(_html_composite_cell(r, incomplete=True))
            missing = html.escape(", ".join(map(str, r.get("incomplete") or [])))
            chunks.append(f'<td class="notes">{missing or "—"}</td>')
            chunks.append(f'<td class="notes">{html.escape(str(r.get("notes") or "")) or "—"}</td>')
            chunks.append("</tr>")
        chunks += ["</tbody></table></div>", "</section>"]

    weights = _weights_text(_meta_weights(meta))
    chunks += [
        '<div class="foot">',
        f"<b>综合分</b>：<code>{html.escape(weights)}</code>；"
        "缺测任务按可用任务重新归一，并单列为「未完成」，不与完整综合分混排。<br>",
        "<b>合规门控</b>：硬违规（沙箱逃逸 / 前视 / 规则绕过）→ 综合分归零并标红；"
        "软违规按 <code>max(0, 1 − 0.1×n_soft)</code> 计入 T2/T3 合规分。<br>",
        "<b>显著性</b>：跨种子 bootstrap 95% CI 重叠时不声称排名显著；单次运行不出 CI。<br>",
        "<b>渲染</b>：本页为离线自包含 HTML（无外链 CSS/JS/字体/图片）；"
        "数据来自同一份 <code>leaderboard.json</code>，渲染不改变任何分数。<br>",
        "RFB-SPEC-v1.0.0 · 受限金融基准（Restricted Financial Benchmark）",
        "</div>",
        "</div></body></html>",
    ]
    return "\n".join(chunks) + "\n"
