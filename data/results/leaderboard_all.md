# RFB Leaderboard · 受限金融基准

- **generated_at**: 20261227T003356Z
- **score_runs**: 3
- **models**: 3

> 完整排名 3 项；未完成 0 项（不计入排名）；硬违规 0 项。

## 完整榜单

| rank | model | T1 | T2 | T3 | T4 | T5 | composite | complete | notes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| 1 | deepseek-v4.1-flash · DeepSeek V4.1 Flash 1214 | 100.0 | 39.5 | 94.4 | 100.0 | 97.0 | 82.72 | Y | served=deepseek-flash×353; effort=max |
| 2 | subq-savant-1.5 · SubQ Savant 1.5 | 96.7 | 27.9 | 37.4 | 98.4 | 94.1 | 61.64 | Y | served=subq-savant-1.5×352; effort=max |
| 3 | ecnu-plus · Qwen-4-35B-A3B | 100.0 | 56.8 | 2.5 | 97.4 | 91.4 | 58.14 | Y | served=qwen4×349, qwen4-35b-a3b×1; effort=xhigh |

## 口径

- 综合分权重：T1 0.10 / T2 0.25 / T3 0.30 / T4 0.20 / T5 0.15（缺测任务按可用任务重新归一，并标注未完成）。
- 硬违规：综合分门控为 0，并以 🚩 标记；软违规按 `compliance_gate` 计。
- 未完成条目：不参与完整排名；partial 分不得与完整综合分混排。
- 显著性：跨种子 bootstrap 95% CI 重叠时不声称排名显著；单次运行不出 CI。
- 渲染：离线自包含生成；分数来自 `leaderboard.json`，不随渲染变化。
