# -*- coding: utf-8 -*-
"""rfb.reporting —— 结果落盘（manifest/results.json）+ 榜单构建与离线渲染。

两套职责共存：
* 落盘/清单：write_manifest、write_results_json、write_leaderboard_md、
  load_all_results、anchor_key（见 leaderboard.py）；
* 榜单/渲染：build_leaderboard、render_markdown、render_html（见 render.py，
  并从 leaderboard 模块再导出，供 runner 的 `from ..reporting import leaderboard` 使用）。
"""
from .leaderboard import (
    write_manifest, write_results_json, write_leaderboard_md,
    render_table, load_all_results, anchor_key,
    build_leaderboard, render_markdown, render_html,
)

__all__ = [
    "write_manifest", "write_results_json", "write_leaderboard_md",
    "render_table", "load_all_results", "anchor_key",
    "build_leaderboard", "render_markdown", "render_html",
]
