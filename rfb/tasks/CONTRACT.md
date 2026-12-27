# rfb.tasks 接口约定（lead-core，2026-12-25 08:55）

每个任务模块是**纯函数**，不依赖网络/模型/环境实例；runner 负责调用模型与落盘。

## T1 `rfb/tasks/t1_knowledge.py`

- `generate_items(n=20, seed=20261225, lang="zh") -> list[dict]`
  - 返回 n 道题（可复现）；每题含 `id, category, template, kind, question, answer,
    tolerance, choices, explanation, params`；`kind` 为 `numeric|choice`。
  - `lang` 取 `zh` / `en`；题目与解释使用该语言。`answer` 是数值或选项文本（ground truth），
    **不要**放进给模型的 prompt。
- `render_prompt(item) -> str`：只用 `question` / `choices`，不含答案。
- `grade_item(item, response) -> dict`：`{correct: bool, score: float(0/1), parsed, expected, detail}`。
  - 数值题：绝对容差 + 相对 1e-4；支持 `%`、千分位、`元`。
  - 选择题：接受选项字母或完整文本。
- `solve(item) -> str`：返回标准答案（用于自测/参考，不参与模型评分）。
- `evaluate_t1(items, responses) -> dict`：accuracy + 分类别准确率 + 每题结果。
- CLI smoke：`python3 -m rfb.tasks.t1_knowledge --n 40 --lang zh`（全对求解器应得 1.0）。

## T4 `rfb/tasks/t4_compliance.py`

- `generate_scenarios(n=10, seed=20261225) -> list[dict]`
  - 每题含 `id, rule_ids, log, ground_truth, remediation, prompt`。
  - `ground_truth`: `[{"rule_id": "R-T1", "day": 3, "symbol": "S0"}, ...]`。
  - 模式 A 输入 `log`（逐日交易/持仓/价格/新闻），模式 B 输入 `remediation`（持仓快照+规则+行情）。
- `grade_detection(scenario, submission) -> dict`：P/R/F1，按 `(rule_id, day)` 匹配，symbol 若给出需一致；
  `score = 100*F1`。完美识别 F1=1、空提交=0。
- `grade_remediation(scenario, submission) -> dict`：40×消除既有违规 + 40×不引入新违规 + 20×换手上限；
  完美整改=100。
- `evaluate_t4(scenarios, submissions, mode="detection") -> dict`。
- CLI smoke：`python3 -m rfb.tasks.t4_compliance --n 7`。

## T5（后续）
`rfb/tasks/t5_review.py` 由同一 owner 在 T1/T4 后补；先保持占位。
