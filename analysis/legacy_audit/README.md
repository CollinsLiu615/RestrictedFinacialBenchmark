# Legacy LLM-Quant 独立审计

对象（只读）：`drafts/llm-quant-trading`（v1，AI 当交易员）与 `drafts/llm-quant-trading-v2`（v2，AI 写策略代码）。
目的：不修改两个旧仓库，复算关键数字、检查评测协议、核对报告/README 的声明，并复现安全沙箱与结果可复现性。

## 交付与复跑

| 文件 | 作用 |
|---|---|
| `analysis/legacy_audit/audit.py` | 主审计：stdlib+numpy，确定性；读旧仓库、写 `results/legacy_audit/audit.json` |
| `analysis/legacy_audit/claims.json` | 40 条报告/README 声明及状态、证据键、说明 |
| `analysis/legacy_audit/replay_check.py` | 选 6 个测试轮 + 2 个训练轮，用当前代码重放，写 `results/legacy_audit/replay.json` |
| `analysis/legacy_audit/timeout_probe.py` | 对 Qwen R4 以 5s/60s 超时各重放一次，写 `results/legacy_audit/timeout_probe.json` |
| `results/legacy_audit/audit.json` | 审计结果（含 `v2`、`v1`、`claims_check`） |
| `results/legacy_audit/replay.json` | 重放明细（审计自动并入 `v2.reproducibility`） |
| `results/legacy_audit/timeout_probe.json` | 超时敏感性探测（审计并入 `v2.reproducibility.timeout_probe`） |

```bash
python3 analysis/legacy_audit/audit.py            # 约 20 秒（含重生成 24 个市场）
python3 analysis/legacy_audit/audit.py --skip-regimes   # 约 2 秒（跳过市场重生成）
python3 analysis/legacy_audit/replay_check.py     # 约 5 分钟，可选
python3 analysis/legacy_audit/timeout_probe.py    # 约 1 分钟，可选
```

`audit.py` 不向旧仓库写入；沙箱复现只在 `tempfile.TemporaryDirectory()` 内写文件。所有收益在 JSON 中以小数表示（×100 为 %）。

## 结论摘要

1. **v2 的 0.0 不是“0% 收益”**：48 个模型×轮次格中，34 格独立有效、2 格为 R2 复制（GPT R3/R4）、2 格未测（Grok R3/R4）、**14 格为 0.0**（10 格运行时报错、4 格主动空仓）。其中空仓格 `n_trades=0,n_errors=0`；报错格 `n_errors=250/251`。GLM-4-9B 的 4 轮代码都在归档里，因每天 `ValueError: shapes (5,5300) (6,5300)` 必崩（`n_errors=251`），不是“从未生成可执行代码”。
2. **v2 用测试集选“最佳轮次”**：`final_summary.py:67` 在 `multi_round_summary.json` 的**测试均值**里取 max，且先排除 `abs(avg)<=1e-4`（`:55`）。这解释了 R4 的“退化”观感，也构成选择泄漏。相对预先固定的 last-valid 规则，11 个 stable 的平均 optimism 为 **+0.653pp**，seed 最大 **+4.67pp**（-7.29% vs -11.96%，把亏损缩小 39.1%）；raw return 冠军由 Seed 变为 Claude；综合分在 last-valid 下 Claude +5.0、Seed -7.0、Grok +2.0、GLM-FlashX -1.0，Grok/GLM-FlashX 互换第 4/5。
3. **v2 复合分可精确复算，但强烈依赖模型池**：`final_scores.json` 11 个分数与公布值最大差 0.0。留一法每个被删模型造成平均 |Δ|=2.64、最大 |Δ|=8.11（删 R1-8B/TeleChat）；加一个合成“全指标最差”模型使 Claude 87.0→88.18（+1.18）、平均值 +4.55；加“全指标最好”使 Claude 87.0→79.09（-7.91）。综合分与原始收益排序 Spearman=0.982，但把 Seed（收益第 1）压到第 2、把 Claude（收益第 2）抬到第 1。
4. **v2“R4 超过一半模型不如 R3”不成立**：R3、R4 均为独立有效收益的只有 6 个模型，其中仅 Qwen、Seed 的 R4 更差（2/6）。报告点名的 GLM-FlashX、Xing、DS-V4.1 的 R4 是空仓（无收益可比）；TeleChat、GLM-4-9B 的 R4 是报错。R4 为最佳轮的其实有 3 个（DS-V4-Flash、DS-V4-Pro、Claude）。
5. **v2 测试集确实偏熊（中位 -15.44%）但不是全熊**：18 个种子中 14 个中位为负、4 个为正（327/621/268/1091，最高 +15.67%），等权市场均值平均 -12.63%；没有专门牛市对照/分层。在这 4 个正种子中，11 个 stable 模型的平均收益仍有 3 个为负（仅 268 为 +0.30%）。报告附录列的测试种子（2513…）与实际 `contest_seeds.json`（120…）**交集为 0**。
6. **v1 证据强度远低于措辞**：5 个模型 2 轮、Claude 1 轮；每轮 179 条决策（180 个价格点）。95% CI（t(1)=12.706）对 5 个两轮模型全部包含 0，也全部包含动量基线 -4.52%；Claude 无 CI。因此“全部跑赢随机/动量、产生显著 alpha、具备真实 alpha 能力”只有点估计支持，不能作显著性结论；v1 也没有训练/测试划分。
7. **v1 文档/数据对不上**：README “6 模型 × 358 条决策”实际 1969 行 = 5×358+179（6×358=2148）；报告表内逐轮/均值可由日志精确复算，但报告标准差用的是总体标准差（ddof=0，非样本标准差）；Claude 的 1 轮运行日志（`run_cc_full.log`）给出 +9.62%、随机 -14.98%、动量 -19.76%，与报告 Claude 行 +7.35% 及报告基线 -14.81%/-4.52% 来自不同运行。
8. **v2 安全沙箱可被 numpy 文件 I/O 绕过**：`open` 被 AST 拦住，但 `np.loadtxt/np.save/np.load/np.savetxt`（含 `from numpy import savetxt`）均通过静态检查并在 `CodeAgent` 内成功读写文件；见 `src/code_agent.py:25-92`。
9. **v2 存档结果不可完全复现**：当前检出重放 Qwen R4 -23.98%（存 -24.12%，最大种子差 1.40pp）、Claude R4 -9.77%（存 -10.68%，最大种子差 6.90pp）、Seed R3 -5.75%（存 -7.29%，仅轮均值可比）、训练 Claude R4 -10.65%（存 -11.99%）；而 Grok R2、GPT R2 18/18 种子完全一致，DS-V4-Pro R4 13/18 一致（最大差 0.0147pp）。Qwen R4 在 5s 与 60s 超时下 18/18 种子逐位相同、`n_errors=0`，排除超时。原因无法从仓库判定（无旧版本历史），可能是数值库版本差异或结果生成后代码被改。R4/R3 的存档值有 6/12 与最佳轮次不一致（`test.json` 是 R4 产物，`final_summary` 是重跑产物）。

## v2：逐轮收益与选择偏差

`scripts/multi_round_test.py:19-57` 在 18 个测试种子上算每轮均值并写入 `multi_round_summary.json`；`final_summary.py:52-67` 选 best。选出的 best 再在测试集上重跑完整指标（`:74-94`），`avg_return` 与选择值在 11 个 stable 中全部一致（Grok/GPT 用硬编码四舍五入值，差 ≤0.0023pp）。

| 模型 | best轮 | best均值 | last-valid轮 | last均值 | optimism | R4状态 |
|---|---|---|---|---|---|---|
| Qwen3.8-27B | R3 | -21.61% | R4 | -24.12% | +2.507pp | valid |
| DeepSeek-V4-Flash-0731 | R4 | -19.19% | R4 | -19.19% | +0.000pp | valid |
| glm-5.3-flashx | R3 | -15.86% | R3 | -15.86% | +0.000pp | empty_cash |
| Xing4.0-29B-A4B | R3 | -10.43% | R3 | -10.43% | +0.000pp | empty_cash |
| TeleChat3-438B-A24B | R1 | -32.20% | R2 | -32.20% | +0.006pp | runtime_error |
| GLM-4-9B | — | — | — | — | — | runtime_error |
| DeepSeek-R1-8B | R2 | -27.31% | R4 | -27.31% | +0.000pp | valid |
| deepseek-v4.1-flash | R3 | -18.90% | R3 | -18.90% | +0.000pp | empty_cash |
| deepseek-v4-pro | R4 | -12.22% | R4 | -12.22% | +0.000pp | valid |
| claude-opus-5 | R4 | -10.68% | R4 | -10.68% | +0.000pp | valid |
| grok-4.7 | R2 | -15.14% | R2 | -15.14% | +0.000pp | not_evaluated |
| gpt-5.6-sol | R2 | -16.61% | R4 | -16.61% | +0.000pp | copied_previous |
| seed-2.1-turbo | R3 | -7.29% | R4 | -11.96% | +4.671pp | valid |

- best-round 分布（11 stable）：R1=1、R2=3、R3=4（36%，不是“一半”）、R4=3。
- R4 细分：独立有效 6（Qwen、DS-V4-Flash、R1-8B、V4-Pro、Claude、Seed）、复制 1（GPT）、未测 1（Grok）、空仓 3、报错 2。
- 0.0 的 14 格：运行时报错 10（DS-V4-Flash R1、Xing R1/R2、TeleChat R3/R4、R1-8B R1、GLM-4-9B R1-R4）、空仓 4（GLM-FlashX R4、Xing R4、DS-V4.1 R2/R4）。全审计未见真正的 0% 收益格。
- 报告 13 个参与模型 = final_summary 12 + 归档 GLM-4-9B；但 `models_v4.py` 配置 15 个 endpoint，`glm-5.3-flash` 与 `GLM-Z1-9B` 有 2 轮策略文件却无结果/无报告行，`MODELS_ORDERED` 只跑 12 个。

## v2：复合分与模型池敏感性

权重 `ret 50 / sharpe 20 / dd 15 / turnover 10 / variance 5`（`final_score.py:51`），每项在 **11 个 stable 模型**内做 `(n-1-pos)/(n-1)` 排名归一（`:15-24`）。报告第 126 行写“12 个稳定模型”，第 133 行写“11 个稳定模型”，实测 11——文档自相矛盾。

| 模型 | 收益 | 夏普 | 最大回撤 | 换手 | 综合分 | 收益名次→综合名次 |
|---|---|---|---|---|---|---|
| claude-opus-5 | -10.68% | -0.91 | -29.36% | 1.82亿 | 87.0 | 2→1 |
| seed-2.1-turbo | -7.29% | -0.58 | -31.57% | 9.79亿 | 82.5 | 1→2 |
| deepseek-v4-pro | -12.22% | -1.78 | -24.70% | 3.77亿 | 73.0 | 3→3 |
| glm-5.3-flashx | -15.86% | -1.56 | -27.57% | 4.92亿 | 63.5 | 5→4 |
| grok-4.7 | -15.14% | -1.05 | -39.00% | 4.25亿 | 61.5 | 4→5 |
| gpt-5.6-sol | -16.61% | -1.32 | -35.11% | 3.82亿 | 56.0 | 6→6 |
| deepseek-v4.1-flash | -18.90% | -1.41 | -35.60% | 6.82亿 | 46.0 | 7→7 |
| DeepSeek-V4-Flash-0731 | -19.19% | -1.63 | -33.15% | 7.03亿 | 40.5 | 8→8 |
| Qwen3.8-27B | -21.61% | -1.75 | -36.39% | 8.18亿 | 27.0 | 9→9 |
| DeepSeek-R1-8B | -27.31% | -1.86 | -58.27% | 14.67亿 | 8.0 | 10→10 |
| TeleChat3-438B-A24B | -32.20% | -2.24 | -49.74% | 13.29亿 | 5.0 | 11→11 |

- 留一法：每个被删模型的 10 个剩余分数，平均 |Δ|=2.64，最大 |Δ|=8.11（删 R1-8B 或 TeleChat）；删 Claude 时 9/10 个名次变化、Seed 升到第 1（最高分 83.89）；删 Seed 时 Claude 升到 93.33。
- 合成模型：加全指标最差者，Claude +1.18、全体平均 +4.55；加全指标最好者，Claude -7.91、Seed -7.50、全体平均 -4.55。分数是相对量，不应跨模型池比较。
- `test.json` 与 best-round：6/12 个有 best 的模型一致（DS-V4-Flash、R1-8B、V4-Pro、Claude、Grok、GPT），6 个不一致（Qwen、GLM-FlashX、Xing、TeleChat、DS-V4.1、Seed）；GLM-4-9B 无 best。`test.json` 是 R4 的测试产物，`final_summary` 是 best-round 重跑产物。

## v2：种子、市场与报告附录

- `contest_seeds.json`：train 6（407, 499, 527, 1020, 1196, 1437）；test 18 分 3 组（120, 761, 766, 880, 1165, 1362 / 122, 327, 621, 746, 776, 1428 / 268, 271, 1091, 1310, 1319, 1461）；交集 0。
- 用当前模拟器重生成（5300 股 × 252 日）：测试市场中位收益的中位数 **-15.44%**，14/18 为负，4/18 为正（327 +11.0%、621 +1.4%、268 +6.6%、1091 +15.7%）；等权均值平均 -12.63%。train 6 个种子 2 正 4 负。
- 组层面：组 1 全负（中位 -23.04%）；组 2、组 3 各含 2 个正种子（中位 -6.85%、-11.75%）。没有按牛/熊分层或单独牛市对照。
- 报告 §10.3（`:383-387`）的测试种子是另一组旧数据（2513, 3519, …），与实际种子交集为 0；训练种子对得上。`contest_seeds.json` 的 note 写“覆盖牛熊全光谱”，但 `pick_seeds_balanced.py` 只对 train 做了分位分层，test 是随机抽取，且实际 18 个种子偏熊。

## v2：安全沙箱与复现性

- 沙箱：`src/code_agent.py:50-92` 仅 import 白名单 `numpy/math`、禁用名称（`open` 等）与双下划线属性；**未限制 numpy 的文件 I/O**。在临时目录中：`np.loadtxt` 读任意本地文件并作为权重返回；`np.save` 写 `.npy`；`from numpy import savetxt` 写文本；`np.load` 读回；静态检查全部通过、`CodeAgent` 实际执行成功（`n_errors=0`）。控制用例 `open()` 被拦（`SecurityError: 禁止调用: open`）。网络未单独测试（`socket/urllib` 等 import 被白名单挡住）。
- 重放（`replay_check.py`，当前代码、默认 5s 超时）：Qwen R4 -23.98%（存 -24.12%，18 个种子中 0 个完全一致、最大差 1.40pp）、Claude R4 -9.77%（存 -10.68%，最大差 6.90pp）、Seed R3 -5.75%（存 -7.29%，该轮无逐种子存档）；Grok R2、GPT R2 18/18 种子完全一致（delta 0.0）；DS-V4-Pro R4 13/18 完全一致、最大差 0.0147pp。训练集重放 Claude R4 -10.65%（存 -11.99%）、Qwen R4 -26.57%（存 -26.51%）。`timeout_probe.py` 对 Qwen R4 在 5s/60s 下重放：18/18 种子逐位相同、0 报错，故超时不是原因。

## v1：样本、统计与文档核对

- 日志：6 个模型，5 个 2 轮、Claude 1 轮；每轮 179 条决策（`t=0..178`）；总行数 **1969**。README `:24` 的 6×358 应为 2148，错误；Claude 只有 179 行。
- 报告表（`:84-94`）逐轮/均值与日志精确匹配；标准差是总体标准差（ddof=0）：DS 16.68（样本 23.59）、GLM-FlashX 12.77（18.06）、ecnu-max 1.60（2.26）、ecnu-plus 1.40（1.99）、GLM 3.60（5.09）。
- 95% CI（n=2，t=12.706）：DS [-189.6, 234.3]、GLM-FlashX [-150.5, 174.1]、ecnu-max [-12.3, 28.4]、ecnu-plus [-11.5, 24.2]、GLM [-41.6, 49.8]；Claude n=1 无 CI。5/5 包含 0，5/5 包含动量基线 -4.52%。基线自身：Random -14.81 ±0.24（CI [-17.86, -11.76]），Momentum -4.52 ±21.55（CI [-278.33, 269.29]）。
- 报告与日志映射按逐轮收益自动匹配（6/6 唯一）：`ecnu-max`=DeepSeek-V4-Flash-0731，`ecnu-plus`=Qwen3.8-27B，`CC-Claude-Sonnet-5`=Claude-Sonnet-5；与报告 §2.4 的说明一致。
- 基线只在控制台日志里：`run_ds2.log`/`run_ecnu.log` 是 2 轮（-14.81/-4.52），`run_cc_full.log` 是 1 轮（-14.98/-19.76，Claude +9.62%）。报告 Claude 行 +7.35% 来自 `data/logs`，其基线与 1 轮日志不一致；没有逐轮基线数据，无法配对检验。
- “Claude 调仓约 60 次、成本 3.9%、占收益 53%”：无逐笔交易/成本数据，**无法核验**。用每日 weights 的 `sum|Δw|/2` 代理，Claude 37.16 倍资金，排第 3（Qwen 59.25、DS-V4-Flash 48.31 更高）；Claude 有 157/158 天权重变化 >1e-6，和“约 60 次”不符（除非只数大幅调仓）。
- 两轮差异：DS +5.65% vs +39.01%（33.36pp）；均值-标准差（n=5，ddof=0）Pearson 0.891、Spearman 0.700；第一/第六 22.33/4.07=5.49；DeepSeek 22.33/8.05=2.77≈2.8 倍。

## 声明核对（claims.json）

40 条：**supported 12、partly supported 17、unsupported 8、unverifiable 3**。`audit.py` 会校验每条 `evidence_keys` 都能在 `audit.json` 中解析（`claims_check.all_evidence_keys_resolve`）。重点 unsupported：
- “12 个稳定模型”（实为 11；报告自相矛盾）；“13 个模型配置”（`models_v4.py` 实为 15 个 endpoint）；“GLM-4-9B 从未生成可执行代码”；“超过一半 R4 不如 R3”；附录测试种子；沙箱“禁止文件读写”；v1“显著 alpha / 真实 alpha”；v1 “6×358 条决策”。

## 局限

- 未做逐日持仓/行业分布分析（无法核验“12/13 重仓半导体”）；未读取 API 调用日志（Grok 超时/GPT 额度只按文件与结果判断）。
- 市场重生成用当前 `stock_sim_v4.py` 与 `news_library.json`；存档结果当年的环境不可得。重放差异已如实列出，不据此重排完整榜单。
- v1 的种子 1000/1001 是从 `benchmark()` 源码推断（`stock_sim_v3.py:899-906`），日志不记录 seed。
- “last-valid” 是本审计为量化选择偏差而设的反事实规则，不是原作者预注册的规则；其中 TeleChat 从 R1 改到 R2，但 R2 完整夏普/回撤/换手/方差未落盘，借用了 R1 的这四项（收益差 0.006pp），已在该节 `metrics_source` 标注。
- 本次审计不评价两个项目是否达到“RFB”整体目标，仅审计旧仓库数据的内部一致性与声明。
