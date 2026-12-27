# RFB Leaderboard · 受限金融基准

- **suite**: pilot
- **preset**: standard
- **t2_seeds**: 1040, 1055, 1093, 1118, 1166, 1289
- **env_hash**: 8eae440cdff5f8e1
- **t2_anchor_hash**: a63452bb0a58dea4
- **t3_anchor_hash**: 1b6018da513bd1c0
- **t3_mode**: inprocess
- **seed_suite**: configs/seeds_pilot.json
- **t1_n**: 20
- **t4_n**: 21
- **t5_n**: 5
- **generated_at**: 2026-12-26T20:44:42+00:00
- **note**: pilot 基础设施验证，不是 LLM 模型排名；T2/T3 为基线/参考策略。

> 完整排名 1 项；未完成 5 项（不计入排名）；硬违规 0 项。

## 完整榜单

| rank | model | T1 | T2 | T3 | T4 | T5 | composite | complete | notes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| 1 | reference (not LLM) | 100.0 | 91.1 | 46.7 | 100.0 | 100.0 | 81.77 | Y | T1/T4/T5 参考解；T2 equal_weight；T3 动量Top5 单轮 |

## 未完成（不计入排名）

> 以下条目缺测任务，`partial` 是按可用任务重新归一得到的部分分，仅作参考，**不得与完整综合分混排**。

| model | T1 | T2 | T3 | T4 | T5 | partial | complete | incomplete | notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- | --- |
| baseline:equal_weight | — | 91.1 | — | — | — | 91.07 | N | T1, T3, T4, T5 | T2 基线（仅 T2） |
| baseline:random | — | 68.7 | — | — | — | 68.70 | N | T1, T3, T4, T5 | T2 基线（仅 T2） |
| baseline:rule_topk | — | 30.7 | — | — | — | 30.72 | N | T1, T3, T4, T5 | T2 基线（仅 T2） |
| baseline:momentum20 | — | 0.0 | — | — | — | 0.00 | N | T1, T3, T4, T5 | T2 基线（仅 T2） |
| empty (not LLM) | 0.0 | — | — | 0.0 | 0.0 | 0.00 | N | T2, T3 | T1/T4/T5 空提交（仅三任务） |

## 口径

- 综合分权重：T1 0.10 / T2 0.25 / T3 0.30 / T4 0.20 / T5 0.15（缺测任务按可用任务重新归一，并标注未完成）。
- 硬违规：综合分门控为 0，并以 🚩 标记；软违规按 `compliance_gate` 计。
- 未完成条目：不参与完整排名；partial 分不得与完整综合分混排。
- 显著性：跨种子 bootstrap 95% CI 重叠时不声称排名显著；单次运行不出 CI。
- 渲染：离线自包含生成；分数来自 `leaderboard.json`，不随渲染变化。
