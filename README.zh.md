# Restricted Financial Benchmark（RFB · 受限金融基准）

![CI](https://github.com/CollinsLiu615/RestrictedFinacialBenchmark/actions/workflows/ci.yml/badge.svg) ![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg) ![Version: v1.0.0](https://img.shields.io/badge/version-v1.0.0-brightgreen)

[English](README.md) · **简体中文**

> **在约束之下，才见真章。**
> 一个评测大语言模型「受限金融能力」的基准：信息受限、规则受限、执行受限、资源受限。

**作者：** Yinchen Liu · **单位：** 华东师范大学 · **实验室：** [RFB Evaluation Lab](https://collinsliu615.github.io/RestrictedFinacialBenchmark/)
**邮箱：** 10265701413@stu.ecnu.edu.cn
**版本：** RFB v1.0.0（Suite v1.0.0 / Specification v1.0.0）· 2026-12-27
**论文：** [`docs/paper/RFB_paper_final.md`](docs/paper/RFB_paper_final.md) · [`docs/paper/RFB_paper_final.pdf`](docs/paper/RFB_paper_final.pdf)
**排行榜：** [RFB-Basic 三模型排行榜](https://collinsliu615.github.io/RestrictedFinacialBenchmark/#leaderboard)
**评测报告：** [`docs/FINAL_EVAL.md`](docs/FINAL_EVAL.md) · **Pilot：** [`docs/PILOT.md`](docs/PILOT.md)

RFB 评测 LLM 在真实金融约束下做决策的能力，而不是金融知识背诵。它由本项目的两个前置原型演化而来
（一阶段「AI 交易员」→ **RFB-T2 序列交易**；二阶段「AI 量化研究员」→ **RFB-T3 策略合成**），
并在其上扩展出 **T1 受限知识**、**T4 合规风控**、**T5 复盘判断**，配套一套可复现的环境、评分、协议与治理体系。

## 三模型基础评测结果（RFB-Basic，2026-12-27）

| 排名 | 模型 | T1 | T2 | T3 | T4 | T5 | **综合** | 95% CI（配对 bootstrap） |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | **DeepSeek V4.1 Flash 1214** | 100.00 | 39.48 | 94.36 | 100.00 | 96.95 | **82.72** | [79.71, 91.86] |
| 2 | **SubQ Savant 1.5** | 96.67 | 27.87 | 37.36 | 98.40 | 94.10 | **61.64** | [59.38, 68.82] |
| 3 | **Qwen-4-35B-A3B** | 100.00 | 56.76 | 2.52 | 97.40 | 91.42 | **58.14** | [53.21, 64.62] |

综合分权重：T1 0.10 / T2 0.25 / T3 0.30 / T4 0.20 / T5 0.15。T1/T3/T4/T5 使用标准套件；T2 使用 `smoke`
预设（30 股 × 40 交易日，6 训练种子）以适配 max/xhigh 推理强度，因此 T2 分数仅在同一基础运行内可比。
完整协议、逐任务明细、敏感性/消融（活动门控阈值、留一任务、被动策略探针、配对 bootstrap）与限制见论文与
[`docs/FINAL_EVAL.md`](docs/FINAL_EVAL.md)。

## 为什么叫「受限」（Restricted）

金融 AI 的真实处境从来不是开放世界，而是**四重约束**下的决策：

1. **信息受限** —— 看不到未来；信息滞后、含噪、会被操纵；基准用合成市场 + 保留种子防污染。
2. **规则受限** —— T+1、涨跌停、ST、整手交易、佣金/印花税/过户费、禁止做空、停牌。违规不只被拦截，还要被**扣分**（合规是一等公民分数）。
3. **执行受限** —— 模型代码在 AST 白名单 + 子进程资源隔离的沙箱中运行，无网络、无文件、无逃逸。
4. **资源受限** —— 每次评测有固定的调用/令牌/时间预算；效率是计分维度，不是事后附注。

核心命题：**金融 AI 的能力 = 约束下的决策质量，而非知识背诵。**

## 任务套件一览（RFB v1.0.0）

| 任务 | 名称 | 考察 | 判分 | 规模 |
|---|---|---|---|---|
| RFB-T1 | 受限知识 | 费率/T+1/涨跌停/仓位/指标的**计算型**问答 | 确定性自动判分（100 × accuracy） | 61 模板（38 standard + 13 hard + 10 expert），60 题 |
| RFB-T2 | 序列交易 | 逐日仓位决策、分 regime 表现、合规、成本 | 多基线绝对锚点 + activity/compliance 门控 | 6 训练种子 × 180 日（标准）；基础评测为 30 股 × 40 日 |
| RFB-T3 | 策略合成 | 写策略代码、4 轮训练反馈迭代、跨 regime 泛化 | 测试组 + 偏移组 + 学习曲线 + 冻结 T3 锚点 | 4 轮；6 训练种子；3 测试组×6；2 偏移种子 |
| RFB-T4 | 合规风控 | 在交易日志中**发现违规**并给出整改方案 | 0.6×检测 F1×100 + 0.4×整改分 | 21 场景 × 2–3 违规（52 条 GT）+ 6 类 near-miss |
| RFB-T5 | 复盘判断 | 对完整交易 episode 做结构化复盘、找陷阱 | 100×(0.8×识别 F1 + 0.2×(1−FDR)) | 10 个 episode（5 单陷阱 + 5 多陷阱，19 个陷阱） |

完整定义见 [`spec/01-tasks.md`](spec/01-tasks.md)，评分公式见 [`spec/03-scoring.md`](spec/03-scoring.md)，
执行协议见 [`spec/04-protocol.md`](spec/04-protocol.md)。

## 快速开始

```bash
pip3 install numpy          # 唯一硬依赖（Python ≥ 3.10）

# 端到端冒烟：用内置基线策略（无需任何 API key）跑通 环境→回测→评分→榜单
python3 -m rfb.runner.cli smoke

# 生成 T1 知识题样例并自判分
python3 -m rfb.runner.cli t1-demo --n 10

# 生成 T4 合规场景样例并自判分
python3 -m rfb.runner.cli t4-demo --n 5

# 全量测试（unittest，无需 pytest）
python3 tests/run_all.py

# 选种子（标准 120×180；train/test 三组/shift 严格互斥）
python3 -m rfb.runner.cli seeds

# 真实模型评测（先在 configs/models.json 注册；API key 只从环境变量读，或 --key-file 注入）
python3 -m rfb.runner.cli score --model mock-momentum --include-mock   # 无 key 试跑
python3 -m rfb.runner.cli score --key-file api-Key/Key.txt \
    --model deepseek-v4.1-flash --tasks T1 T4 T5 T2 --t2-preset smoke \
    --workers 4 --t2-workers 6 --run-id my_run
python3 -m rfb.runner.cli score --model deepseek-v4.1-flash --tasks T2 \
    --merge-from data/results/my_run --run-id my_run_t2    # 只重跑 T2 并合并
python3 -m rfb.runner.cli report                         # 汇总总榜

# pilot：T1–T5 参考解/基线 + 绝对锚点 + 榜单（约 5–10 秒，无 key）
python3 -m rfb.runner.pilot --out data/results/pilot

# 论文表格 / 图 / PDF
RUN_END=06:21 bash scripts/build_paper.sh
```

`score` 默认把每个模型的结果写到 `data/results/<run_id>/`（`results.json`、`summary.json`、
`leaderboard.md/.html/.json`、`manifest.json`、`raw/<alias>_<task>.jsonl`）。`--t2-preset` 默认取
`configs/suite_v1.json` 的 `standard`（120 股 × 180 日）；`smoke` 仅用于 RFB-Basic 基础评测。
**pilot 是基础设施验证，不是 LLM 榜单**；口径见 [`docs/PILOT.md`](docs/PILOT.md)。

## 目录结构

```
.
├── README.md / README.zh.md   # 英文 / 中文说明
├── LICENSE / NOTICE            # MIT 许可与衍生声明
├── pyproject.toml              # 包元数据（仅 numpy 依赖）
├── DECISIONS.md                 # 设计决策记录（D001–D022）
├── spec/                        # 基准设计规范 v1.0.0
│   ├── 00-vision.md            # 定位、命题、与现有评测的差异
│   ├── 01-tasks.md             # 五大任务定义
│   ├── 02-environment.md       # RFB-Env v1 市场环境规范
│   ├── 03-scoring.md           # 评分、锚点、合规/参与度门控、综合分
│   ├── 04-protocol.md          # 评测执行协议（公平/复现/防作弊）
│   └── 05-governance.md        # 版本、冻结发布、榜单治理
├── rfb/                         # 核心 Python 包（仅依赖 numpy）
│   ├── env/                    # RFB-Env v1 市场模拟器 + 基线策略
│   ├── sandbox/                # AST 安全检查 + 子进程隔离执行器
│   ├── tasks/                  # T1–T5 任务实现（T3 在 t3_synthesis.py）
│   ├── scoring/                # 指标、绝对锚点、门控、综合分、bootstrap
│   ├── runner/                 # CLI / pilot / seed picker
│   ├── reporting/              # 榜单与 manifest 渲染
│   └── models/                 # 模型适配器（OpenAI 兼容 / Anthropic / Fake）+ key 文件注入
├── configs/                    # suite_v1.json、models.json、冻结锚点、seeds_pilot.json
├── data/
│   ├── seeds/                  # 冻结种子（train / bear·balanced·bull 测试组 / shift）
│   ├── t1_items/               # T1 公开题集（60 题，中英）
│   ├── t4_scenarios/           # T4 公开场景（21 个，含多违规与 near-miss）
│   ├── t5_episodes/            # T5 公开 episode（10 个，含隐藏 traps）
│   ├── results/                # 最终三模型运行产物 + leaderboard_all
│   └── news_library.json 等    # 合成新闻库
├── analysis/legacy_audit/      # 上游原型审计脚本 + claims（可复跑）
├── results/legacy_audit/       # 审计结果 JSON
├── docs/
│   ├── FINAL_EVAL.md           # 三模型基础评测报告
│   ├── PILOT.md                # pilot 结果、复现、口径与已知限制
│   ├── BENCHMARK_SPEC.md       # 早期整合稿（历史）
│   ├── paper/                  # 论文终稿（md/pdf/表格/图）+ 评审处理记录
│   └── blog/RFB_blog_zh.md     # 中文博客草稿（历史）
├── scripts/                    # 结果收集、敏感性分析、出图、论文构建、T3 锚点冻结
├── tests/                      # 371 项 unittest（python3 tests/run_all.py）
└── .github/workflows/ci.yml    # GitHub Actions：tests + smoke + pilot
```

## 当前交付状态（2026-12-27 · RFB v1.0.0）

- **可运行**：`rfb.env`（120 股×180 日，regime/分红/涨跌停/延迟执行/成交量冲击）、`rfb.sandbox`
  （AST 白名单 + 子进程 rlimit；16 个逃逸向量测试）、`rfb.tasks`（T1/T2/T3/T4/T5）、
  `rfb.scoring`（绝对锚点、exposure-aware 参与度门控、合规门控、bootstrap CI、冻结 T3 锚点）、
  `rfb.models`（OpenAI 兼容 / Anthropic / Fake + key 文件注入）、`rfb.runner`（并发/增量落盘/
  `--merge-from`）、`rfb.reporting`（manifest/榜单/自包含 HTML）。
- **测试**：`python3 tests/run_all.py` → **371 项运行：370 通过 + 1 项 macOS 跳过**（RLIMIT_AS 仅在 Linux 验证）。
- **三模型基础评测（RFB-Basic）**：见上表与 [`docs/FINAL_EVAL.md`](docs/FINAL_EVAL.md)；
  最终运行目录为 `data/results/rfb_v1.0.0_ecnu-plus/`、`data/results/rfb_v1.0.0_deepseek-v4.1-flash/`、
  `data/results/rfb_v1.0.0_subq-savant-1.5/`。
- **论文终稿**：`docs/paper/RFB_paper_final.md` / `docs/paper/RFB_paper_final.pdf`（标准技术论文格式，
  作者 Yinchen Liu）；评审处理记录见 `docs/paper/REVIEW_RESPONSE.md`。
- **已知限制**：单次运行、T2 为 smoke 预设、套件用被测模型校准、T1/T4 接近饱和、低仓位被动策略在
  T3/T2 上得分偏高 —— 论文 §10 按严重度逐条列出；完整标准 T2、多轮运行和未见模型验证列为后续工作。

## 上游审计 → RFB 的设计修正

对两个前置原型做了只读、可复跑的审计（[`analysis/legacy_audit/README.md`](analysis/legacy_audit/README.md)，
结果见 [`results/legacy_audit/`](results/legacy_audit/)）：40 条声明核对（12 supported / 17 partly supported /
8 unsupported / 3 unverifiable）。关键发现直接决定了 RFB 的设计：

| 上游问题（审计证据） | RFB 的对应设计 |
|---|---|
| v2 用**测试均值**选最佳轮次（`final_summary.py:67`），相对 last-valid optimism 平均 +0.653pp、最大 +4.67pp；冠军从 Seed 变 Claude | T3 的 R1–R4 **只用 train 反馈**；test/3 个测试组/shift **只在最后评一次**；最终提交固定最后一轮，不做 best-of-round |
| v2 综合分是 11 个模型池内的 `rank_norm`；LOO 平均 |Δ|=2.64、最大 8.11 | 改用**冻结的绝对锚点**（`configs/anchors_*.json` + 文件哈希入 manifest）；分数不随模型池变化 |
| v2 的 0.0 混了「空仓」「运行时报错」「未测」 | 每个 episode 显式记录 `n_errors` / `n_trades` / `n_soft` / `n_hard`；T2/T3 有 activity 门控，0 权重不再拿高分 |
| v2 沙箱 `open` 被 AST 拦住，但 `np.loadtxt/np.save/np.load/savetxt` 可读写文件（实测绕过成功） | AST 白名单只放行 numpy/math；子进程资源隔离 + 无文件/网络/反射/动态执行；16 个逃逸向量测试 |
| v1 5 个模型仅 2 轮、Claude 1 轮；95% CI 全部包含 0 与动量基线 | 稿中的**测试种子与实际种子交集为 0**已单独记录；v1 结论仅作历史参考，不进入 v1 榜；跨种子 bootstrap 95% CI 与均值并列报告 |

> 说明：上游两个原型仓库（MIT © CollinsLiu615）不随本仓库分发；审计脚本与结果已入库，可对其只读复跑。

## 命名说明

项目文件夹名为 `RestrictedFinacialBenchmark`（历史拼写，`Finacial` 为 `Financial` 笔误）。
对外正式名称采用正确拼写：**Restricted Financial Benchmark（RFB，受限金融基准）**。

## 许可

- 代码：MIT（见 [LICENSE](LICENSE)）。
- 衍生声明：RFB-Env v1 改编自前置项目中的 `stock_sim_v3.py` / `stock_sim_v4.py` / `code_agent.py`
  （MIT © 2026 CollinsLiu615），见 [NOTICE](NOTICE)。

## 声明

本项目仅用于学术研究与技术验证，不构成任何投资建议。
市场模拟器基于合成数据，不代表真实市场行为。
