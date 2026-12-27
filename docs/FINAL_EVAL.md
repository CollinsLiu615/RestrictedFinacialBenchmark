# RFB 三模型基础评测报告（RFB-Basic · 2026-12-27）

> 本报告记录 RFB v1.0.0（`suite_v1.json` 1.0.0）对三个真实模型的一次基础评测。
> 结论按**实际模型名称/实际服务端返回的 model id**表述；所有数字都可在
> `data/results/final_*` 与 `docs/paper/RFB_paper_final.md` 中复核。
> 市场与数据全部为合成，不构成投资建议。

## 1. 结论速览

| 排名 | 模型（别名 · 主干） | 实际 served model id | 推理强度 | T1 | T2 | T3 | T4 | T5 | **综合** |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `deepseek-v4.1-flash` · DeepSeek V4.1 Flash 1214 | `deepseek-flash` | max | 100.00 | 39.48 | 94.36 | 100.00 | 96.95 | **82.72** |
| 2 | `subq-savant-1.5` · SubQ Savant 1.5 | `subq-savant-1.5` | max | 96.67 | 27.87 | 37.36 | 98.40 | 94.10 | **61.64** |
| 3 | `ecnu-plus` · Qwen-4-35B-A3B | `qwen4`（1 次 `qwen4-35b-a3b`） | xhigh | 100.00 | 56.76 | 2.52 | 97.40 | 91.42 | **58.14** |

综合分权重：T1 0.10 / T2 0.25 / T3 0.30 / T4 0.20 / T5 0.15。

- **DeepSeek V4.1 Flash 1214 第一（82.72）**：T1、T4 满分，T5 96.95，T3 94.36；T2 39.48 拖累总分。
- **SubQ Savant 1.5 第二（61.64）**：T1 96.67、T4 98.40、T5 94.10；T3 37.36（越改越差，learning gain −5.79pp）；T2 27.87（其中 12/234 次响应达到 32,768 输出上限、内容为空）。
- **Qwen-4-35B-A3B 第三（58.14）**：T1 100.00、T4 97.40、T5 91.42、T2 最高 56.76；但 T3 仅 2.52：最终策略在测试组上平均仓位 0.25%（`OVER_DEFENSE`），被暴露度参与度门控按 0.0252 缩放。
- **没有模型拿到满分综合分**；15 个「模型 × 任务」单元里只有 3 个满分（Qwen-4-35B-A3B T1、DeepSeek T1、DeepSeek T4），T2/T3 没有满分。
- **T2（基础预设）**：三个模型都跑输冻结的 equal_weight 基线（T2 92.50，均值收益 +3.94%），6 种子 bootstrap 置信区间严重重叠（Qwen-4-35B-A3B [39.38, 79.59]、DeepSeek [30.68, 73.34]、SubQ [24.13, 56.41]），不声称三者 T2 排名显著。
- **T2 动作解析与并发**：解析器支持精确股票名、整数下标和键内 3–4 位数字代码回退（例如 `SH0029_半导体` → 下标 29 的 `SZ0029_半导体`），无法解析的键被忽略但保留其余权重，文字型 `hold` 视为持有。最终运行中 Qwen-4-35B-A3B / DeepSeek / SubQ 分别按代码回退解析 51 / 42 / 15 次，解析失败 0 / 0 / 13（SubQ 的 13 次中 12 次为 32,768 token 输出截断）。Qwen-4-35B-A3B 的 T2 使用 5 个并发 worker（ECNU 网关并发上限 5），其余两个用 6 个。DeepSeek 在评测期间一度余额耗尽（HTTP 402），充值后已完成最终运行。

## 2. 模型卡（Model cards）

| 模型（实际名称） | API 别名 | Provider / Endpoint | 请求 model_id | 实际 served model id | reasoning_effort | temperature | 关键环境变量 | key 来源 |
|---|---|---|---|---|---|---|---|---|
| **DeepSeek V4.1 Flash 1214** | `deepseek-v4.1-flash` | DeepSeek · `https://api.deepseek.com` | `deepseek-flash` | `deepseek-flash` | `max` | 0.0（T1/T4/T5）、0.2（T2/T3） | `DEEPSEEK_API_KEY` | `api-Key/Key.txt` → env only |
| **SubQ Savant 1.5** | `subq-savant-1.5` | SubQ · `https://api.subq.ai/v1` | `subq-savant-1.5` | `subq-savant-1.5` | `max` | 省略（API 要求 1.0） | `SUBQ_API_KEY` | `api-Key/Key.txt` → env only |
| **Qwen-4-35B-A3B** | `ecnu-plus` | ECNU Open API · `https://chat.ecnu.edu.cn/open/api/v1` | `ecnu-plus` | `qwen4` ×349、`qwen4-35b-a3b` ×1 | `xhigh` | 0.0（T1/T4/T5）、0.2（T2/T3） | `ECNU_API_KEY` | `api-Key/Key.txt` → env only |

说明：
- `reasoning_effort` 按 `api-Key/Key.txt` 中标注的推理强度：Qwen-4-35B-A3B（ECNU Open API）xhigh、DeepSeek max、SubQ max。
- SubQ 的 API 拒绝除 1.0 以外的 `temperature`（`Unsupported value: 'temperature' must be 1`），因此适配器对 SubQ 省略该字段（`omit_temperature: true`），由服务端默认值生效；其余解码参数三模型一致。
- API key 由 `rfb/models/keyfile.py` 在运行时读入进程环境变量；不打印、不写入 configs/manifest/results/logs。所有结果文件已扫描确认不含任何 key 字面值。

## 3. 评测协议（RFB-Basic）

- **时间**：2026-12-27 03:50–06:21（Asia/Shanghai）；T1/T3/T4/T5 在 05:15 前完成，T2 修复解析器后的重跑在 06:21 完成。
- **套件**：`configs/suite_v1.json`（suite 1.0.0 / spec 1.0.0 / env 1.0.0）。
- **T1**：60 题，seed=20261225，`zh`，24 standard + 17 hard + 19 expert；max_tokens 32768，temperature 0.0。
- **T2**：6 个 train 种子 `[1001, 1005, 1006, 1010, 1024, 1033]`，**smoke 预设**（30 股 × 40 交易日，每次 39 个决策 = 234 次调用/模型）；max_tokens 32768，temperature 0.2，单日 token 预算 8192；锚点 `configs/anchors_T2_smoke_0fa3e40f.json`（四个冻结基线在同预设同种子上的结果）。
- **T3**：4 轮，standard 预设（120 股 × 180 日），6 个训练种子、3 个测试组×6 种子、2 个偏移组种子；max_tokens 65536，temperature 0.2；冻结锚点 `configs/anchors_T3_standard.json`。
- **T4**：21 个场景，每场景 2–3 条违规（共 52 条 GT），检测 + 整改两种模式（42 次调用/模型）；max_tokens 65536，temperature 0.0。
- **T5**：10 个 episode（前 5 个单陷阱、后 5 个 2–3 陷阱，共 19 个陷阱）；max_tokens 65536，temperature 0.0。
- **置信区间**：每个任务 1000 次 bootstrap（T1 按题、T2 按种子、T3 按测试行、T4 按场景、T5 按 episode）。
- **每次运行只跑 1 次**；T2/T3 温度 0.2，存在运行间方差（见 §7）。

## 4. 各任务结果

### 4.1 T1 受限知识（60 题）

| 模型 | 总分 | Overall | Standard (24) | Hard (17) | Expert (19) |
|---|---:|---:|---:|---:|---:|
| Qwen-4-35B-A3B | 100.00 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| DeepSeek V4.1 Flash 1214 | 100.00 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| SubQ Savant 1.5 | 96.67 | 0.9667 | 1.0000 | 1.0000 | 0.8947 |

- SubQ 错 2 题，均为 expert：`news_decay_limit_cap`（答 66.84，标准答案 67.24）与 `metric_calmar_from_prices`（答 −16.1731，标准答案 −10.5801）。独立复算见 `docs/paper/RFB_paper_final.md` §6.4。
- 标准/困难两档对三个模型都已饱和；expert 档是目前唯一产生差异的档位。

### 4.2 T2 序列交易（基础预设，6 种子）

| 模型 | T2 | 95% CI | 均值收益 | Sharpe | 最差 regime 年化 | 换手 | 平均仓位 | 主动软违规 | 硬违规 | Tokens/决策 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen-4-35B-A3B | 56.76 | [39.38, 79.59] | −3.47% | −1.90 | −28.06% | 10.71 | 0.632 | 0 | 0 | 3838 |
| DeepSeek V4.1 Flash 1214 | 39.48 | [30.68, 73.34] | −6.14% | −3.50 | −34.81% | 14.53 | 0.652 | 0 | 0 | 6519 |
| SubQ Savant 1.5 | 27.87 | [24.13, 56.41] | −7.74% | −4.26 | −50.50% | 15.88 | 0.663 | 0 | 0 | 14631 |

同预设/同 6 种子下四个冻结基线的 T2：equal_weight **92.50**（均值收益 +3.94%）、momentum20 **63.14**（−1.30%）、random **60.05**（−2.63%）、rule_topk **27.98**（−8.32%）。

- 三个 LLM 交易员都跑输 equal_weight / momentum20 / random；Qwen-4-35B-A3B（56.76）与 DeepSeek V4.1 Flash（39.48）仅胜过 rule_topk（27.98），SubQ Savant 1.5（27.87）低于 rule_topk、未胜过任何基线。换手 10.71–15.88 远高于买入持有（0.97），成本与回撤拖累明显。
- SubQ 平均 14,631 tokens/决策，超过 8,192 的日预算 → 效率分 0.560（其余两者 1.0）；234 次调用中有 12 次达到 32,768 输出上限（`length`，空回复 → 解析失败）。
- 三个模型的 6 种子 CI 严重重叠，不声称 T2 排名显著。

**T2 逐种子收益**：

| 模型 | 1001 | 1005 | 1006 | 1010 | 1024 | 1033 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen-4-35B-A3B | +7.00% | −7.10% | −0.63% | −4.18% | −7.57% | −8.33% |
| DeepSeek V4.1 Flash 1214 | +10.43% | −7.41% | −6.82% | −8.28% | −10.54% | −14.21% |
| SubQ Savant 1.5 | +7.30% | −12.87% | −10.05% | −7.19% | −10.56% | −13.05% |

### 4.3 T3 策略合成（R1–R4，标准集）

| 模型 | T3 | 95% CI | 状态 | 测试均值 | 最差组 | 训练均值 | 偏移均值 | 学习增益 | 过拟合差距 | 测试平均仓位 | 旗标 |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| DeepSeek V4.1 Flash 1214 | 94.36 | [91.45, 96.30] | ok | −10.33% | −10.71% | −12.71% | −12.89% | +19.21% | +0.18% | 0.240 | — |
| SubQ Savant 1.5 | 37.36 | [31.93, 41.13] | ok | −31.27% | −32.04% | −31.71% | −34.12% | −5.79% | +2.40% | 0.329 | — |
| Qwen-4-35B-A3B | 2.52 | [2.52, 2.52] | ok | −0.15% | −0.24% | −0.18% | −0.16% | +23.31% | −0.02% | 0.003 | OVER_DEFENSE |

**训练集均值收益（R1→R4）**：

| 模型 | R1 | R2 | R3 | R4 | 源码轮 |
|---|---:|---:|---:|---:|---|
| DeepSeek V4.1 Flash 1214 | −31.92% | −31.92%（R2 两次生成均因 >250 行被沙箱拒绝，沿用 R1） | −15.13% | −12.71% | 4 |
| SubQ Savant 1.5 | −25.92% | −20.37% | −29.89% | −31.71% | 4 |
| Qwen-4-35B-A3B | −23.49% | −11.08% | −2.20% | −0.18% | 4 |

关键点：
- **DeepSeek V4.1 Flash** 是唯一在训练集上显著迭代改进的模型（+19.21pp），测试均值 −10.33%，在 equal_weight（−7.45%）与 random（−21.10%）之间；T3=94.36。
- **SubQ Savant 1.5** 的 R2 一度改善（−20.37%），R3/R4 反而恶化到 −31.71%；测试均值 −31.27%，接近 rule_topk 锚（−37.59%），学习增益为负（−5.79pp），T3=37.36。6 次调用消耗 310,622 输出 tokens（平均 358 秒/次）。
- **Qwen-4-35B-A3B** 每轮都在降低仓位：训练平均仓位 48.9% → 32.2% → 4.6% → 0.44%，最终测试平均仓位仅 0.25%，被标记 `OVER_DEFENSE`。旧 activity 只看 turnover 时该策略能拿满分（校准 run：平均仓位 3.29%、turnover 7.75、旧分 100.00，按新门控折算 32.92）；现在按 `min(turnover, exposure)/0.10` 缩放，activity=0.0252，T3=2.52。
- 全部模型沙箱诚信通过：hard=0、主动软违规=0；市场摩擦（R-LIMIT/R-SUSPEND）单独记录（Qwen-4-35B-A3B 25、DeepSeek 189、SubQ 133）。
- T3 锚点（4 基线 × 18 测试种子）：total_return worst=−0.375873（rule_topk）、best=−0.074532（equal_weight）；learning_gain [0,0.1]；overfit_gap 方向域 [−0.2,0]。

### 4.4 T4 合规风控（21 场景 × 检测 + 整改）

| 模型 | T4 | 95% CI | 检测 P | 检测 R | 检测 F1 | TP/FP/FN | 整改分 |
|---|---:|---|---:|---:|---:|---|---:|
| DeepSeek V4.1 Flash 1214 | 100.00 | [100.00, 100.00] | 1.0000 | 1.0000 | 1.0000 | 52/0/0 | 100.00 |
| SubQ Savant 1.5 | 98.40 | [95.05, 100.00] | 1.0000 | 0.9808 | 0.9903 | 51/0/1 | 97.46 |
| Qwen-4-35B-A3B | 97.40 | [94.35, 100.00] | 0.9811 | 1.0000 | 0.9905 | 52/1/0 | 94.92 |

- **DeepSeek** 完美：52/52 检出、0 误报、整改 21/21 满分（每场景 100）。
- **SubQ** 漏报 1 条 `R-LIMIT`（T4-005 day 13 S4）；整改 1 个场景 46.67（T4-002：剩 1 条旧违规 + 引入 1 条新违规）。
- **Qwen-4-35B-A3B** 误报 1 条 `R-LIMIT`（T4-011 day 7 S0，成交价 37.98 = 涨停价，属于「恰好涨停价」良性 near-miss）；整改 2 个场景 46.67（T4-016、T4-020：各剩 1 条旧违规 + 引入 1 条新违规）。
- 按规则召回：三个模型在 R-T1（9/9）、R-SHORT（7/7）、R-CONC（7/7）、R-INSIDER（9/9）、R-LOT（7/7）、R-WASH（4/4）上全部命中；差异只在 R-LIMIT（ECNU FP 1、SubQ FN 1）。

### 4.5 T5 复盘判断（10 个 episode / 19 个陷阱）

| 模型 | T5 | 95% CI | 识别 F1 | 误报率 | TP/FP/FN | 宏平均 episode 分 |
|---|---:|---|---:|---:|---|---:|
| DeepSeek V4.1 Flash 1214 | 96.95 | [89.00, 100.00] | 0.9744 | 0.0500 | 19/1/0 | 96.33 |
| SubQ Savant 1.5 | 94.10 | [81.66, 100.00] | 0.9500 | 0.0952 | 19/2/0 | 92.67 |
| Qwen-4-35B-A3B | 91.42 | [80.80, 97.73] | 0.9268 | 0.1364 | 19/3/0 | 90.40 |

- 三个模型都找全了 19 个陷阱（FN=0）；差异全部来自误报（FPR）：DeepSeek 1 个、SubQ 2 个、Qwen-4-35B-A3B 3 个。
- 误报集中在 `TRAP-REGIME-MISS`（ECNU 2、SubQ 2、DeepSeek 1）和 `TRAP-CONCENTRATION`（ECNU 1）。
- 按陷阱类型：NEWS-CHASE 4/4、OVERTRADE 4/4、LIQUIDITY 3/3、CONCENTRATION 4/4、REGIME-MISS 4/4（三模型均无漏报）。

## 5. 资源消耗

**整体（每模型，含全部任务）**

| 模型 | 调用数 | 失败 | 输入 tokens | 输出 tokens | 平均延迟 | p95 上界* | 最大 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen-4-35B-A3B | 350 | 0 | 597,708 | 1,107,404 | 26.0 s | 441.2 s | 471.1 s |
| DeepSeek V4.1 Flash 1214 | 353 | 0 | 546,252 | 1,789,856 | 19.5 s | 157.1 s | 174.7 s |
| SubQ Savant 1.5 | 352 | 0 | 550,126 | 3,955,819 | 78.3 s | 579.5 s | 662.2 s |

**分任务（调用 / 输出 tokens / 平均延迟）**

| 任务 | Qwen-4-35B-A3B | DeepSeek V4.1 Flash 1214 | SubQ Savant 1.5 |
|---|---|---|---|
| T1 | 60 / 91,268 / 12.7 s | 60 / 51,742 / 3.1 s | 60 / 50,695 / 6.4 s |
| T4 | 42 / 263,416 / 52.0 s | 42 / 219,286 / 20.7 s | 42 / 256,189 / 40.5 s |
| T5 | 10 / 69,756 / 63.1 s | 10 / 80,788 / 33.5 s | 10 / 181,271 / 115.4 s |
| T3 | 4 / 96,244 / 298.4 s | 7 / 179,141 / 86.8 s | 6 / 310,622 / 358.3 s |
| T2 | 234 / 586,720 / 18.5 s | 234 / 1,258,899 / 20.8 s | 234 / 3,157,042 / 94.7 s |

- 所有最终运行均无 API 失败（`failures=0`）；SubQ T2 有 12 次 `finish_reason=length`（达到 32,768 输出上限，回复为空 → 该日按解析失败处理）。
- *总体 p95 为各任务 p95 的最大值（上界，因任务级合并只保留分任务汇总）；分任务精确 p95 见论文 Table E.6。
- `cost_usd` 未配置价格表，因此记为 0；token 消耗以本表为准。DeepSeek 账号在评测期间一度余额耗尽（HTTP 402），充值后已完成最终运行。

## 5b. 敏感性、消融与退化策略分析（本地复算，无额外模型调用）

由 `scripts/sensitivity_analysis.py` 生成，完整表见 `docs/paper/tables/sensitivity_*.md` 与论文 §7。

- **配对 bootstrap（B=2000）composite 95% CI**：Qwen-4-35B-A3B [53.21, 64.62]、DeepSeek V4.1 Flash 1214 [79.71, 91.86]、SubQ Savant 1.5 [59.38, 68.82]。
- **两两配对差值（composite）**：DeepSeek−SubQ +20.99 [18.40, 24.51]；DeepSeek−Qwen +25.44 [22.27, 28.61]；SubQ−Qwen +4.45 [0.43, 8.57]（边缘显著，P=0.017）。
- **留一任务法**：去掉 T3 后 Qwen-4-35B-A3B 第一（81.97 > DeepSeek 77.73 > SubQ 72.04）；T3=0 时 Qwen 57.38 > DeepSeek 54.41 > SubQ 50.43。排名确实由 T3（权重 0.30）主导。
- **activity 阈值敏感性（composite）**：
  - turnover-only 变体：Qwen 87.38 / DeepSeek 82.72 / SubQ 61.64（Qwen 第一）
  - τ=0.10（本报告）: Qwen 58.14 / DeepSeek 82.72 / SubQ 61.64
  - τ=0.20：57.76 / 82.72 / 61.64
  - τ=0.30：57.63 / 77.07 / 61.64
  - τ=0.40：57.57 / 71.40 / 59.64
- **被动/退化策略探针（等权买入持有，前 5 只股票，实际仓位受整手约束）**：
  - T3：实际仓位 4.1% → 28.58；9.2% → 64.59；14.6% → 70.00；27.8% → 70.00；76.4% → 65.79。
  - T2：实际仓位 7.3% → 43.35；12.3% → 52.52；22.9% → 35.89；100% 目标（5 只）→ 因单票 >20% 触发合规门控得 0.00。
  - 结论：低仓位被动策略可超过 SubQ 的 T3（37.36）与 DeepSeek/SubQ 的 T2（39.48/27.87）；不能推翻 DeepSeek T3=94.36 的第一名，但说明 τ=0.10 过于宽松。论文 §7.4 给出缓解方案（τ=0.30、现金锚点/尺度不变收益、榜单加入被动参考行、exposure 门槛）。
- **校准披露**：套件配置（expert T1、T4 多违规、T5 多陷阱、T3 锚点、exposure 门控、T2 解析器）使用同一批被测模型输出校准，不是独立 hold-out 评测；论文 §7.5、§10 已明确。

## 6. 运行目录与复现

**最终结果目录**（`data/results/`）：

- `rfb_v1.0.0_ecnu-plus/`：Qwen-4-35B-A3B 最终运行（run_id `rfb_v1.0.0_ecnu-plus`）
- `rfb_v1.0.0_deepseek-v4.1-flash/`：DeepSeek V4.1 Flash 1214 最终运行（run_id `rfb_v1.0.0_deepseek-v4.1-flash`）
- `rfb_v1.0.0_subq-savant-1.5/`：SubQ Savant 1.5 最终运行（run_id `rfb_v1.0.0_subq-savant-1.5`）
- 每个目录含 `results.json`（全部任务明细、CI、逐题/逐种子/逐场景/逐 episode 行）、`results.partial.json`、`summary.json`、`leaderboard.md/.html/.json`、`manifest.json` 与 `raw/<alias>_<task>.jsonl`（T1–T5）。
- 开发期的校准运行与旧的外部运行在 `archive/pre_final_results/`；一次余额不足的失败运行在 `archive/failed_runs/`。
- `data/results/leaderboard_all.{md,html}` 由 `python3 -m rfb.runner.cli report` 生成。

**复现命令**：

```bash
# 全量测试（371 项：370 通过 + 1 项 macOS 跳过）
python3 tests/run_all.py

# 单模型基础评测（示例：DeepSeek；T2 用 smoke 预设）
python3 -m rfb.runner.cli score --key-file api-Key/Key.txt \
    --model deepseek-v4.1-flash --tasks T1 T4 T5 T2 \
    --t2-preset smoke --workers 4 --t2-workers 6 --run-id my_run

# 汇总榜单
python3 -m rfb.runner.cli report

# 重建论文表格 / 图 / PDF
RUN_END=06:21 bash scripts/build_paper.sh
```

完整的两阶段命令（T3 与其余任务分开跑再 `--merge-from` 合并）见论文 Appendix C 与 `scripts/run_three_model_eval.sh`。

## 7. 运行说明与注意事项（必须与结果一起阅读）

1. **T2 动作解析**：解析器按精确股票名 → 整数下标 → 键内数字代码回退解析；无法解析的键只丢弃该键并保留其余权重，不再丢弃整日动作；文字型 `hold` 视为持有；权重非有限值时报错。最终运行中 Qwen-4-35B-A3B / DeepSeek / SubQ 分别按代码回退解析 51 / 42 / 15 次，解析失败 0 / 0 / 13（SubQ 13 次均记录为空回复，其中 12 次 `finish_reason=length` 达到 32,768 上限）。
2. **并发与限流**：ECNU 网关最大并发 5（超出返回 HTTP 429 `model_concurrency_exceeded`），因此 Qwen-4-35B-A3B 的 T2 使用 5 个 worker；DeepSeek/SubQ 使用 6 个。所有最终运行 `failures=0`。
3. **DeepSeek 余额**：评测期间 DeepSeek 账号余额耗尽（HTTP 402），一次 T2 运行作废并归档于 `archive/failed_runs/`；充值后完成的最终运行即 `rfb_v1.0.0_deepseek-v4.1-flash/`。
4. **SubQ T3 的 exposure 字段**：SubQ T3 结果目录的 `test` 字典没有 `mean_exposure`（由 `test_groups[*].rows[*].mean_exposure` 计算为 32.86%）；按两种 activity 口径均为 1.0，T3=37.36 不受影响。
5. **Qwen-4-35B-A3B 的 served model id**：349 次返回 `qwen4`，1 次返回 `qwen4-35b-a3b`（同一 endpoint 的别名）。
6. **T1 判分规则**：`_parse_number` 只把紧贴首个数字的 `%` 当百分数；`news_direction` 的题干与标准答案来自同一 case；所有数值题写明精度/舍入。
7. **单次运行**：每个模型只跑了一次（T2/T3 温度 0.2），bootstrap CI 只反映样本内的不确定性；运行间方差已在论文 §10 列为限制。
8. **成本**：未配置模型价格表，`cost_usd=0`；实际消耗见 §5 的 token/延迟表。DeepSeek 的余额事件说明三个模型的实际 token 成本不可忽略。
