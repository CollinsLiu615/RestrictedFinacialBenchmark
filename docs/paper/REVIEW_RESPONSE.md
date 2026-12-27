> **版本说明（2026-12-27）**：对外论文与代码已统一为 **RFB v1.0.0**，不再与早期内部版本对比。本文档是内部评审处理记录，为说明改动来源保留了当时的版本号与对比；对外论文见 `docs/paper/RFB_paper_final.{md,pdf}`。

# 评审意见处理记录（2026-12-27）

输入：`AI's review/GLM's Review.md`、`AI's review/Minimax's Review.md`、`AI's review/Qwen's Review.md`，以及追加的 `RFB_论文审阅与评分复核.pdf`（§4）。
处理原则：能本地复算/修正的直接修；不能靠重跑模型验证的（用户已说明额度紧张）如实降级为局限并给出敏感性数字；评审中不准确的数字用代码/结果复核后纠偏。

## 1. 结构性修改（用户明确要求）

| 要求 | 处理 |
|---|---|
| 模型 ECNU 改回实际模型名 | 全部对外文档/论文/表格/图统一为 **Qwen-4-35B-A3B**；仅在模型卡/复现区保留 `ecnu-plus` 作为 API 别名，并列出实际 served model id（`qwen4`、1 次 `qwen4-35b-a3b`） |
| 论文改为标准技术论文格式 | 重构 `docs/paper/RFB_paper_final.template.md`：标题/作者/单位/摘要/关键词 → 1 Introduction → 2 Related Work → 3 Benchmark Design → 4 Upstream Audit → 5 Hardening → 6 Three-Model Evaluation → 7 Sensitivity/Ablation → 8 Pilot → 9 Discussion → 10 Limitations → 11 Conclusion → References → Appendices A–E；表格/图编号、表注、参考文献扩展至 23 条；细节表移到附录 E |
| 作者署名 | `Yinchen Liu`（首页作者行；2026-12-27 10:45 用户最终确认，见 D022） |
| 处理其他 AI 评审 | 本文件 + 论文 §7（敏感性/消融/退化策略）+ §10（按严重度排序的 limitations）+ 多处数字/表述修正 |

## 2. 评审意见逐条处理

### 2.1 高优先级（影响结论）

| 意见（来源） | 复核结论 | 处理 |
|---|---|---|
| 排名完全取决于 T3 的 activity gate；去掉 exposure gate 后 Qwen-4-35B-A3B 会第一（GLM #1、Qwen #1） | **属实**。旧 turnover-only 门控下 Qwen T3=100.00、composite=87.38 第一 | 新增 §7.2 leave-one-task-out 与 §7.3 阈值敏感性表（turnover-only、τ=0.05/0.10/0.20/0.30/0.40）；摘要/引言/结论/§6.10 明确说明排名对 T3 与门控的依赖；§7.3 给出完整数值 |
| 10% 仓位/低仓位被动策略可拿高分（Minimax S1） | **方向属实**。探针：实际仓位 14.6%/27.8% 的被动等权 T3=70.00；实际仓位 12.3% 的 T2=52.52 | 新增 §7.4 被动策略探针表（实际用 harness 回测，无 API 调用）；结论：不推翻 DeepSeek 第一（94.36 > 70.00），但 0.10 门槛确实过松；给出 4 条缓解方案（τ→0.30、现金锚点/尺度不变收益、榜单加被动参考行、exposure 门槛）；§10 列为第 5 条 threat。注：评审估计的「10% 仓位 T3≈85」是理论上限；实测 10% 目标因 100 股整手约束实际仓位只有 4.1%，得 28.58；30% 目标（实际 14.6%）得 70.00 |
| 每模型只跑一次，无 composite CI，头条排名不成立（Minimax S2、Qwen #3） | **属实** | 新增 paired bootstrap（B=2000）composite 95% CI：DeepSeek [79.71, 91.86]、SubQ [59.38, 68.82]、Qwen [53.21, 64.62]；两两配对差值：DeepSeek−SubQ +20.99 [18.40, 24.51]、DeepSeek−Qwen +25.44 [22.27, 28.61]、SubQ−Qwen +4.45 [0.43, 8.57]。§7.1 + §10 明确：CI 只反映本次运行内采样不确定性，不覆盖 run-to-run 方差；排名表述降级为 “in this run”。多轮重跑需要 API 额度，用户已说明额度紧张，未执行 |
| 基准在被测模型上调过（Minimax S3、Qwen #4） | **属实** | §7.5 “Calibration disclosure” + §10 第 3 条明确：v1.1.0 的 expert T1、T4 多违规、T5 多陷阱、T3 锚点、exposure 门控均用三个被测模型的输出来校准；需用未参与校准的模型做 hold-out 验证。未重跑（额度限制） |
| CI 重叠 ⇒ 不显著是错误推断；应做配对 bootstrap（Minimax S4） | **形式正确** | §3.4/§7.1 改为「CI 重叠不是正式等价性检验」，并给出配对 bootstrap 差值 CI；T2 三种比较、T3 三种比较的差值 CI 均列出 |
| T2 用 smoke 预设却占 0.25 权重（Minimax S5） | **属实** | 标题行、摘要、§3.8、§6.2、§10 第 2 条均标注 RFB-Basic / smoke preset；`--t2-preset` 默认仍是 standard |
| T3 收益锚点全负 ⇒ 奖励「少下注」；learning gain 奖励弱 R1（Minimax S1/§2、Qwen #2） | **属实** | §6.6 明确 DeepSeek −10.33% 仍低于 equal_weight −7.45% 却得 94.36 的原因；§7.4 量化被动策略；§10 第 6 条讨论 loss-avoidance、sandbagging 激励及替代方案（exposure-normalized return、cash anchor、过程分/结果分拆） |
| T1/T4 接近饱和、T5 recall 饱和（多份） | **属实** | §6.4/§6.7/§6.8 明确标注饱和；§10 第 9 条；T1/T4 需进一步加难 |
| SubQ temperature=1 与 0.0 的公平性（Minimax S6） | **属实，无法重跑** | §6.1、§10 第 8 条明确披露；T1 两个失分点均为 expert 计算题，采样温度可能是混杂因素；未做重跑（额度限制） |
| T2 的 8192 token 预算与 max_tokens=32768 关系（Minimax S7） | **属实** | §3.4 明确 8,192 是效率**计分预算**（prompt+reasoning+answer），32,768 是请求上限；§6.9 披露 SubQ 12 次达到 32,768 上限；§10 第 8 条说明其 confounding |
| T2 为何用 train seeds、与 T3 训练集同源（Qwen #5） | **属实** | §6.2 解释：`suite_v1.json` 绑定 `T2.seeds_from=train_seeds`，T2 无自身 train/test 划分，T3 反馈不包含 T2 市场数据；§10 第 7 条列为 limitation |
| T5 的 “FPR” 实为 1−precision（FDR）（Qwen #5） | **属实** | §3.4、§6.8、§10 第 10 条改称 FDR（结果文件字段仍名 `false_positive_rate`，已注明），并说明 F1 已含 precision、0.2 项重复计罚 precision |

### 2.2 数字/文字错误（全部修正）

| 意见 | 复核 | 修正 |
|---|---|---|
| 「三个模型都只赢过 rule_topk（27.98）」但 SubQ T2=27.87（GLM 小错误、Minimax §3.1） | **属实**：SubQ 27.87 < 27.98，一个基线都没赢 | §6.5 / `make_paper_vars.py` 改为「Qwen 与 DeepSeek 仅胜过 rule_topk；SubQ 低于它」 |
| T2 效率项缺公式（GLM） | 属实 | §3.4 与附录 A 加入 `clip(8192 / tokens_per_decision, 0, 1)` |
| T3 成本拖累未列出（GLM） | 属实 | §6.6 补 Qwen 0.06%、DeepSeek 1.56%、SubQ 3.18% |
| §6.9 正文「8 of 234」与表格 `{"length": 12}` 矛盾（Minimax §3.2、Qwen §3） | 属实 | 全文统一为 12（SubQ T2） |
| §6.9 「T3 输出 token 最贵」与 T2 总量矛盾（Qwen §3） | 属实 | 改为「T3 每次调用最贵；T2 总量最大」 |
| §8 Cost「661k–970k tokens」与实际总量不符（Qwen §3） | 属实 | §9 改为 1.71M / 2.34M / 4.51M |
| p95 列不可能（Qwen §3） | **属实**：总 p95 取的是各任务 p95 的最大值（T3 最大），不是全体调用的真实 p95 | §6.9 与 Table 8 列名改为「p95 upper bound」；精确分任务 p95 见 Table E.6 |
| §1 finding 7「order of magnitude」（Qwen §3） | 属实（输出 token 3.57×、T3 延迟 4.1×） | 改为给出具体数值 |
| DeepSeek T3「R2 generation failed twice」与「All 7 model calls succeeded」冲突（Minimax §3.3） | 属实：7 次 API 调用均成功，但 R1/R2/R4 中多次因代码 >250 行被沙箱拒绝 | §6.6 逐轮说明 269/296/263/274 行被拒、R2 保留 R1 代码；SubQ 6 次调用（R3/R4 各 1 次 366/309 行重试） |
| 并发度不一致：protocol 写 6 workers，Qwen T2 用 5（Minimax §3.4） | 属实 | §6.2 改为 Qwen 5 workers（ECNU 网关并发上限 5），DeepSeek/SubQ 6 workers |
| 表格文字断行、Figure 3 标签重叠（Minimax §3.6） | 部分属实 | `scripts/md_to_pdf.py` 改为按内容自适应列宽与字号；表格中模型名不再被拆；Figure 3 标注已调整（`-0.2%` 仍靠近顶部但未与图例重叠）；Table 2 表头重排 |
| 371 tests vs 371 tests 1 skip（Qwen §3） | 属实 | 统一为「371 tests: 370 passed, 1 skipped on macOS」 |
| “independent audit” 易误解（Minimax §5、Qwen §3） | 属实 | 摘要/§4/C5 改为「read-only, reproducible audit」，并明确「这是 RFB 项目对上游原型的自审，不是外部审计」 |
| Related work 太薄、缺评测方法学文献（Minimax §5） | 属实 | §2 扩展为 6 个小节，新增 10 条参考文献（Miller 2024、Biderman et al. 2024、HELM、BIG-bench、FinRL/FinRL-Meta、FinGPT、FinEval、CFBenchmark、FinBERT、LLM-as-a-Judge 等） |
| 正文仓库路径/命令太多，像技术报告（GLM、Minimax §5） | 属实 | 正文压缩为论文化叙述；详细复现命令集中在附录 C；逐种子/分类/学习曲线/规则矩阵/陷阱矩阵/分任务用量移到附录 E |
| 首页信息太像 changelog（Minimax §5） | 属实 | 首页改为标题 + 作者 + 单位 + Preprint 行 + Abstract + Keywords；Reproducibility note 移入 §6.2/附录 |

### 2.3 未采纳或只部分采纳的建议（原因）

| 建议 | 原因 |
|---|---|
| 每模型 ≥3 次独立运行、冻结 v1.2、用未参与校准模型做 hold-out | 需要大量额外 API 调用；用户已说明额度紧张。已在 §7.5、§10 明确列为威胁与下一步，并先用配对 bootstrap 给出本次运行内的不确定性 |
| 完整标准 T2（120×180×6） | 预计 >3 小时/模型；用户要求不要重跑数据。代码/锚点/命令已就绪（默认即为 standard），论文明确标注 RFB-Basic |
| 修改评分公式（现金锚点、尺度不变收益、τ=0.30） | 会改变所有已保存的最终结果，需要新的冻结版本与重跑；论文 §7.3/§7.4 给出了量化影响与建议，当前结果保持与 `data/results/` 一致 |
| T5 证据评分 / 人工标注一致性 / 与 FinanceBench 等外部基准的相关性 | 需要额外人工标注或模型调用，超出本次可执行范围；§10 第 10 条与 §11 roadmap 列出 |
| 沙箱改 subprocess 默认 | 不影响本次 LLM 调用结果，但会大幅增加本地回测时间；已作为 roadmap 保留 |


## 4. 追加评审：`RFB_论文审阅与评分复核.pdf`（3 页，2026-12-27 追加）

| 意见 | 处理 |
|---|---|
| 排名完全来自 T3，去掉仓位要求后 Qwen 第一 | 已在论文 §7.3（activity 阈值敏感性）与 §7.4（被动策略探针）量化；特别修正：旧 turnover-only 门控下 Qwen 综合分 87.38 第一（见 §7.3 Table 13） |
| 基准在被测模型上校准 | §7.5 “Calibration disclosure” + §10 第 3 条；`docs/paper/REVIEW_RESPONSE.md` 本文件同步记录 |
| T3 第一名策略测试收益 −10.33%，低于等权 −7.45% | §6.6 anchor context 明确写出；§10 第 6 条讨论 loss-avoidance 与 sandbagging |
| 应补 StockBench、Quant-Arena、ReguSim 等同类工作与 FinBen 的交易任务差异 | §2.3/§2.5/§2.6 已补 3 篇（已联网核对 arXiv 信息：StockBench arXiv:2510.02209、Quant-Arena arXiv:2610.30113、ReguSim arXiv:2608.19974），References 同步新增 |
| SubQ 按收益高于 rule_topk 但按 T2 得分低于 rule_topk | §6.5 已明确：SubQ 27.87 < rule_topk 27.98，未胜过任何基线（收益 −7.74% vs −8.32% 的差异已在正文说明为不同指标） |
| SubQ 截断次数 12 vs 8 | 统一为 12 次（§6.9、Table E.6） |
| 总用量/最耗费输出的任务 | §6.9 改为：T3 单次调用输出最贵；T2 总输出最多；总 token 1.71M/2.34M/4.51M |
| 总体 p95 与分任务最大值不相容 | 已确认：总体 p95 是各任务 p95 的最大值（上界），并非全体调用真实 p95；Table 8 列名改为 “p95 upper bound (s)”，精确分任务 p95 在 Table E.6，正文加说明 |
| T5 的 FPR 名称错误 | 改为 FDR（=1−precision），并写明有预测时等价于 `100×(0.8×F1+0.2×precision)`，无预测时为 0（§3.4、附录 A） |
| 最终运行目录不统一 | 最终运行目录整理为 `data/results/rfb_v1.0.0_ecnu-plus/`、`data/results/rfb_v1.0.0_deepseek-v4.1-flash/`、`data/results/rfb_v1.0.0_subq-savant-1.5/`；旧运行归档于 `archive/pre_final_results/` |
| 论文像技术报告 | 已重构为标准论文（见 §1 本文件） |
| 相关链接/版本号 | 首页给出 RFB v1.0.0 / suite v1.0.0 / spec v1.0.0 / 日期；附录 B 给出 artifact 清单；未虚构公开 URL，写明仓库即 artifact |
| 复算与重跑分开交付 | `scripts/collect_results.py`、`scripts/sensitivity_analysis.py`、`scripts/make_paper_vars.py` 均为离线脚本，只读 `data/results/`，不调用模型 |

其余建议（多轮独立运行、完整标准 T2、T5 证据评分、人工标注一致性、与外部基准相关性、沙箱默认 subprocess）因需额外 API 额度或人工标注，已写入论文 §10/§11 的威胁与 roadmap，本次不执行（用户已说明额度紧张）。

## 3. 验证证据

- 论文：`docs/paper/RFB_paper_final.md` / `docs/paper/RFB_paper_final.pdf`（31 页，模板 `RFB_paper_final.template.md`）
- 敏感性：`scripts/sensitivity_analysis.py` → `docs/paper/tables/sensitivity_*.md`、`composite_ci.md`
- 评审原文：`AI's review/*.md`（只读，未修改）
- 测试：`python3 tests/run_all.py` → 371 tests, OK (skipped=1)
- 全部无 API 调用（除既有最终运行结果外）。
