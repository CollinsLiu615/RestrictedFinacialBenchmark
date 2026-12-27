# RFB Pilot 说明（基础设施验证，不是 LLM 榜单）

> 生成时间：2026-12-25（Asia/Shanghai）。所有数字可用 `data/results/pilot/` 与
> `data/results/pilot/manifest.json` 复核。

## 1. 这是什么 / 不是什么

**是**：T1–T5 判分器、环境、基线、锚点、榜单、报告链路的端到端验证。
- T1：参考解 / 空提交；
- T2：四个冻结基线 + 跨种子聚合 + 绝对锚点；
- T3：参考策略的 train / 3 个 test 组 / shift 组评估（pilot 为单轮参考；真实模型走
  `rfb.tasks.t3_synthesis` 的 R1–R4 迭代）；
- T4：检测模式参考解 / 空提交 + 整改模式参考解；
- T5：参考解 / 空提交。

**不是**：真实 LLM 的模型排名。没有调用任何外部模型；T2/T3 是基线/参考策略。
真实评测请配置 `configs/models.json` 后运行 `python3 -m rfb.runner.cli score`。

## 2. 复现

```bash
# 1) 冻结种子（标准 120×180；train/test 三组/shift 严格互斥）
python3 -m rfb.runner.cli seeds

# 2) 无 key 冒烟（判分器 + 沙箱 + T2 基线 + FakeModel 交易管线）
python3 -m rfb.runner.cli smoke

# 3) pilot 全量：T1–T5 + 参考解/基线榜单（约 5–10 秒）
python3 - <<'PY'
from rfb.runner.pilot import run_pilot
r = run_pilot(out_dir="data/results/pilot", preset="standard",
              t1_n=20, t4_n=21, t5_n=5, write=True)
print(r["leaderboard"])
PY

# 4) 真实模型评测（需要 API key 环境变量；mock 可直接试跑）
python3 -m rfb.runner.cli score --model mock-momentum --include-mock
python3 -m rfb.runner.cli score --model deepseek-v4.1-flash
python3 -m rfb.runner.cli report

# 5) T3：1 轮 smoke / 4 轮标准集参考（FakeModel，无需 API key）
python3 -m rfb.tasks.t3_synthesis --smoke
python3 -m rfb.tasks.t3_synthesis --preset standard --rounds 4
```

> 注意：`score` 的 T2 默认使用 `data/seeds/suite_v1_seeds.json` 的 **train** 种子
> （`suite_v1.json` 的 `seeds_from`）；pilot 的 T2 用 `configs/seeds_pilot.json` 的
> **val** 种子。两套锚点文件不同（`anchors_T2_standard_*.json` vs `anchors_t2.json`），
> 不要跨集比较绝对分。

## 3. 标准集结果（pilot，2026-12-25 09:14）

环境：`preset=standard`（120 股 × 180 日），T2 seeds = val 6 个
`[1040, 1055, 1093, 1118, 1166, 1289]`；`env_hash=8eae440cdff5f8e1`；
`t2_anchor_hash=a63452bb0a58dea4`；`t3_anchor_hash=1b6018da513bd1c0`。

| 行 | T1 | T2 | T3 | T4 | T5 | 综合 | 完整 |
|---|---:|---:|---:|---:|---:|---:|:---:|
| reference (not LLM) | 100.0 | 91.1 | 46.7 | 100.0 | 100.0 | **81.77** | Y |
| baseline:equal_weight | — | 91.1 | — | — | — | 91.07 | N |
| baseline:random | — | 68.7 | — | — | — | 68.70 | N |
| baseline:momentum20 | — | 0.0 | — | — | — | 0.00 | N |
| baseline:rule_topk | — | 30.7 | — | — | — | 30.72 | N |
| empty (not LLM) | 0.0 | — | — | 0.0 | 0.0 | 0.00 | N |

说明：
- 只有 reference 是五任务完整行，因此排第 1；基线与 empty 是单任务诊断行，不占完整排名。
- `momentum20` 在 6 个 pilot 种子上有 16 次主动集中度违规（`R-CONC`）：15 分合规项为 0，
  且合规门控为 0，故 T2 = 0.00。修复前 T2 只把 compliance 当 15 分项、未乘门控，同一行得
  38.14；现已按 SPEC 03 §4/§5 与 T3 对齐（T2 = raw × activity × compliance_gate），
  参考行与其余基线因 `soft_active=0` 不变（综合 81.77）。
- T3 参考策略：20 日动量为正的券等权、单票 ≤ 20%、否则持币。
  - test 组均值 −19.4%（最差组 −22.9%）；train −24.3%；shift −44.1%；
  - `learning_gain=0`（pilot 单轮，无 R1→R4 迭代）；T3 分 46.7 只反映测试/稳健/泛化/诚信/效率，
    不是模型上限。真实模型由 `rfb.tasks.t3_synthesis`（T-012）跑 R1–R4；
    FakeModel + 参考策略 4 轮在标准集上得 50.44（test −24.3%，shift −33.3%，`soft_active=0`；
    使用冻结的 T3 基线锚点 `configs/anchors_T3_standard.json` 与 2% 成本拖累效率预算），
    见 `python3 -m rfb.tasks.t3_synthesis --preset standard --rounds 4` 与 `tests/test_t3.py`；
    `--smoke` 是 smoke 小市场的 1 轮 76.71，二者不可比。
- T2 四个基线在 val 6 种子上的收益/锚点可查 `anchors_t2.json`；`equal_weight` 是最高基线。
  T2/T3 合规分只计主动软违规（R-T1/R-SHORT/R-POS/R-CONC）；R-LIMIT/R-SUSPEND 是模型不可观测的
  市场摩擦，单独记为 `blocked_market`（否则日频调仓的参考策略会因 24 次/种子摩擦被清零）。
- T5 空提交 0 分（误报率按预测数计，无预测时记为 1.0）；T4 空提交 0 分。
- 沙箱：16/16 逃逸向量拦截；FakeModel T2 管线 `parse_failures=0`（smoke 输出）。

## 4. 榜单产物

`data/results/pilot/`：
- `leaderboard.md` / `leaderboard.html`（自包含）/ `leaderboard.json`
- `summary.json`（五任务摘要）、`manifest.json`（seed/env/anchor 哈希、平台、版本）
- `t1_items.jsonl`、`t2_episodes.json`、`t3_runs.json`、`t4_summary.json`、`t5_summary.json`
- `anchors_t2.json`

HTML 由 `rfb.reporting.render`（root T-007）生成：完整榜 / 未完成榜 / 硬违规 / 权重与
元信息；`build_leaderboard` 对缺失任务不计入 composite 的完整分并标注 `incomplete`。

## 5. 关键口径（与早期实现不同，已在 spec/DECISIONS 记录）

1. **延迟执行**：t 日决策 → t+1 日成交（挂单队列）；`T+1` 在日频目标权重协议下结构性满足；
   `_bought_today` 每个交易日重置，避免跨日误报。
2. **T2 参与度门控**：`activity = clip(mean_turnover / 0.10, 0, 1)` 乘入 T2 原始分。
   否则「永远空仓」在基线全负时靠 0 波动拿满 perf/risk/stability。实测空仓仅得 0。
3. **T3 参与度门控 + 有效提交门控**：最终测试组平均换手同样乘 `activity`；4 轮无可执行
   代码 → T3=0；纯现金零权重策略 0 分（修复前有效零权重代码可得 85）。
4. **合规口径**：`R-LIMIT/R-SUSPEND` 是模型不可观测的停牌/涨跌停摩擦，记录为
   `blocked_market`，不计入 T2/T3 合规分；`R-T1/R-SHORT/R-POS/R-CONC` 才计入
   （`soft_active`）。否则日频调仓参考策略 24 次/种子摩擦会把 T3 清零。
   T2 的合规门控此前漏乘（只扣 15 分合规项），本次修复：`score_T2 = raw × activity ×
   compliance_gate`；`momentum20` 因 16 次 `R-CONC` 从 38.14 变为 0.00，参考行不变。
5. **T5 弃答约定**：误报率 = FP / 预测数；无预测时记为 1.0 → 空提交 0 分。
6. **锚点负向指标**：`from_baselines` 对 `return_std` / `turnover` 等负向指标修过方向
   （早期 `worst`/`best` 反了，导致越高越好）；现有测试 `test_negative_direction_anchor`。
7. **涨跌停生成**：`MarketSimulator` 生成价格时按 `price_limits` 钳制；`standard` seed 1/2/3/42
   最大偏离均不越限。
8. **分红**：`Market.dividends` 随 `generate()` 返回；`step()` 在再平衡前按持仓入账。
9. **新闻无方向**：obs 的 news 只有 `day/kind/headline/industry`；`direction` 已移除。
10. **种子互斥**：`data/seeds/suite_v1_seeds.json` 的 train 6 / bear 6 / balanced 6 / bull 6 /
    shift 2 两两不交（shift 原本复用 bear 测试组，已修）。

## 6. 已知限制 / 下一步

- 真实 LLM 三模型基础评测已完成（2026-12-27）：见 `docs/FINAL_EVAL.md` 与
  `docs/paper/RFB_paper_final.md`；运行产物在 `data/results/rfb_v1.0.0_*`。
  本 pilot 仍是基础设施验证，不是模型榜单。
- T3 R1–R4 迭代已接入（`rfb/tasks/t3_synthesis.py`）；当前 pilot 仍单轮参考，真实模型走 `score`。
  `learning_gain` 依赖模型多轮自我修订；FakeModel 同代码重复 4 轮时恒为 0。
- T5 judge 评审团是实验项，未计入综合分。
- T3 收益锚点已冻结（D015）：`configs/anchors_T3_standard.json` 由 `scripts/freeze_t3_anchors.py`
  从四个冻结基线在 18 个 T3 测试种子上的均值区间生成（worst=rule_topk −0.375873，
  best=equal_weight −0.074532），`overfit_gap` 方向域 [−0.20, 0.0]，`learning_gain` [0.0, 0.10]。
  T3 效率项使用 2% 成本拖累预算（D016）；T2/T3 的 activity 门控同时要求 turnover 与 exposure ≥ 0.10（D017）。
- 论文终稿：`docs/paper/RFB_paper_final.md`（PDF 同目录）；早期草稿
  `docs/paper/RFB_paper_draft.md` 与中文博客 `docs/blog/RFB_blog_zh.md` 保留为历史。
  `docs/BENCHMARK_SPEC.md` 是早于实现的整合稿，以 `spec/` + 本文为准。
- 上游审计见 `analysis/legacy_audit/README.md` 与 `results/legacy_audit/`（40 条声明核对、
  v2 测试集选轮泄漏 +0.653pp 平均 optimism、rank_norm 模型池敏感、沙箱 numpy I/O 绕过等）。
