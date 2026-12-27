# T4 公开场景（校准 / 调试用）

- `public_21.json`：21 个场景（seed=20261225），每场景注入 **2–3 条**规则互异、标的互异、
  日期互异（间隔 ≥3 天）的违规，21 场景共 **52 条** ground truth；主规则轮转覆盖 7 类
  （每类 3 次）。另含 6 类良性 near-miss（恰好涨停价、19–19.9% 权重、财报前小额买入、
  只有公告无买入、普通 T+1 合规卖出、整手买卖）。
- 每个场景含：`log`（模式 A 输入，逐日含 `equity/cash/opening_shares/prices/prev_close/
  boards/trades/positions/bought_today/sold_today/earnings_announcements_next_day`）、
  `ground_truth`（隐藏）、`remediation`（模式 B 输入）、`prompt`、`remediation_prompt`。
- **评测时不要把 `ground_truth` 并入 prompt**（用 `build_prompt` / `build_remediation_prompt`）。
- 保留集：评测时用私有 seed 生成；公开集只作校准与样例。
- 重新生成：`python3 -c "import json; from rfb.tasks import t4_compliance as t; open('data/t4_scenarios/public_21.json','w',encoding='utf-8').write(json.dumps(t.generate_scenarios(21, seed=20261225), ensure_ascii=False, indent=1))"`
