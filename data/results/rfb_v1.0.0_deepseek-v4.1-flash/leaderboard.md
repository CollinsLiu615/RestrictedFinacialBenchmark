# RFB Leaderboard · 受限金融基准

- **suite**: suite_v1
- **suite_version**: 1.0.0
- **benchmark_version**: 1.0.0
- **preset**: standard
- **t2_seeds**: 1001, 1005, 1006, 1010, 1024, 1033
- **t2_anchor_hash**: 3c1a55dd8bbe79fa
- **generated_at**: 20261226T210717Z
- **task_weights**: {"T1": 0.1, "T2": 0.25, "T3": 0.3, "T4": 0.2, "T5": 0.15}

> 完整排名 1 项；未完成 0 项（不计入排名）；硬违规 0 项。

## 完整榜单

| rank | model | T1 | T2 | T3 | T4 | T5 | composite | complete | notes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| 1 | deepseek-v4.1-flash · DeepSeek V4.1 Flash 1214 | 100.0 | 39.5 | 94.4 | 100.0 | 97.0 | 82.72 | Y | served=deepseek-flash×353; effort=max |

## 口径

- 综合分权重：T1 0.10 / T2 0.25 / T3 0.30 / T4 0.20 / T5 0.15（缺测任务按可用任务重新归一，并标注未完成）。
- 硬违规：综合分门控为 0，并以 🚩 标记；软违规按 `compliance_gate` 计。
- 未完成条目：不参与完整排名；partial 分不得与完整综合分混排。
- 显著性：跨种子 bootstrap 95% CI 重叠时不声称排名显著；单次运行不出 CI。
- 渲染：离线自包含生成；分数来自 `leaderboard.json`，不随渲染变化。
