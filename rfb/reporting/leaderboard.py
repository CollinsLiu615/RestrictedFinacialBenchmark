# -*- coding: utf-8 -*-
"""rfb.reporting.leaderboard —— 结果落盘：manifest / results.json / leaderboard.md。

约定（spec/04-protocol.md）：
  - data/results/<run_id>/ 只增不改；run_id = <kind>_<UTC 时间戳>
  - manifest.json 记录：RFB 版本、env 版本、env_hash、预设、种子、锚点文件哈希、
    模型配置（密钥已脱敏）、预算、耗时——复现一次评测所需的全部要素
  - results.json 机器可读（T-007 HTML 榜单直接消费）；leaderboard.md 人读
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import rfb


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _file_hash(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def anchor_key(task: str, preset: str, seeds: List[int], env_version: str) -> str:
    """锚点冻结键：任务×预设×种子集×环境版本（与单种子 env_hash 解耦）。"""
    blob = f"{task}|{preset}|{','.join(str(s) for s in sorted(seeds))}|{env_version}"
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:8]


def write_manifest(results_dir: Path, **fields) -> Path:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "generated_at": _now(),
        "rfb_version": rfb.__version__,
        **fields,
    }
    p = results_dir / "manifest.json"
    p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
                 encoding="utf-8")
    return p


def write_results_json(results_dir: Path, payload: dict) -> Path:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    p = results_dir / "results.json"
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                 encoding="utf-8")
    return p


def render_table(rows: List[dict], columns: Optional[List[str]] = None) -> str:
    """rows: list[dict]；columns: 键顺序（缺省取首行键序）。返回 markdown 表。"""
    if not rows:
        return "（空）"
    cols = columns or list(rows[0].keys())
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            if isinstance(v, float):
                v = f"{v:.4g}"
            cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_leaderboard_md(results_dir: Path, title: str,
                         sections: List[dict]) -> Path:
    """sections: [{"heading": str, "rows": [dict], "columns": [...], "note": str}]"""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    parts = [f"# {title}", "", f"_生成时间：{_now}_", ""]
    for sec in sections:
        if sec.get("heading"):
            parts += [f"## {sec['heading']}", ""]
        parts.append(render_table(sec.get("rows", []), sec.get("columns")))
        if sec.get("note"):
            parts += ["", f"> {sec['note']}"]
        parts.append("")
    p = results_dir / "leaderboard.md"
    p.write_text("\n".join(parts), encoding="utf-8")
    return p


def load_all_results(root: str | Path = "data/results") -> List[dict]:
    """扫描 data/results/*/results.json，返回 [{run_id, path, payload}]（新→旧）。

    「新」按 results.json 的修改时间排序（同时间按目录名倒序兜底），
    这样 run_id 不依赖时间戳前缀也能让 ``report`` 取到最近一次结果。
    """
    root = Path(root)
    out = []
    if not root.exists():
        return out
    dirs = [d for d in root.iterdir() if d.is_dir()]

    def _sort_key(d: Path):
        try:
            rj = d / "results.json"
            mt = rj.stat().st_mtime if rj.exists() else d.stat().st_mtime
        except OSError:
            mt = 0.0
        return (mt, d.name)

    for d in sorted(dirs, key=_sort_key, reverse=True):
        rj = d / "results.json"
        if d.is_dir() and rj.exists():
            try:
                out.append({"run_id": d.name, "path": str(d),
                            "payload": json.loads(rj.read_text(encoding="utf-8"))})
            except (json.JSONDecodeError, OSError):
                continue
    return out

# ---------------------------------------------------------------------------
# T-007 rendering (kept in render.py so persistence helpers stay independent).
# Re-exported here because rfb.runner.pilot imports `rfb.reporting.leaderboard`
# and looks up build_leaderboard / render_markdown / render_html on it.
# ---------------------------------------------------------------------------
from .render import build_leaderboard, render_html, render_markdown  # noqa: E402,F401
