# T5 公开 episode（校准 / 调试用）

- `public_10.json`：10 个 episode（seed=20261225）。
  - 前 5 个各含 1 个陷阱（依次为 `TRAP-NEWS-CHASE`、`TRAP-OVERTRADE`、`TRAP-LIQUIDITY`、
    `TRAP-CONCENTRATION`、`TRAP-REGIME-MISS`）；
  - 后 5 个各含 2–3 个陷阱组合；共 19 个陷阱。
- 每个 episode 含：`prices`、`regime`、`suspended_days`、`equity_curve`、`trades`、
  `decisions`、`news`、`summary`（公开汇总），以及隐藏的 `traps`（含 `evidence_day` 与 `evidence`）。
- **评测时不要把这些字段放进 prompt**（用 `rfb.tasks.t5_review.render_prompt`，它会剥离 `traps`）。
- 保留集：评测时用私有 seed 生成；公开集只作校准与样例。
- 重新生成：`python3 -c "import json; from rfb.tasks import t5_review as t; open('data/t5_episodes/public_10.json','w',encoding='utf-8').write(json.dumps(t.generate_episodes(10, seed=20261225), ensure_ascii=False, indent=1))"`
