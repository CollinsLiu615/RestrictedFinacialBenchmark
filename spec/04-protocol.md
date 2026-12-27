# RFB-SPEC 04 · 评测执行协议（RFB-SPEC-v1.0.0）

公平、可复现、防作弊。实现参照：[`rfb/runner/`](../rfb/runner/)。

## 1. 公平性

1. **同一提示词模板**：所有模型收到逐字节相同的任务提示（除模型名占位符）；
   模板存于 `rfb/tasks/*/prompts`，修改需 SPEC 补丁版本。
2. **解码参数标准化**：每个模型家族固定一组解码参数（temperature/top_p/max_tokens/seed 若支持），
   公开于 `configs/models.json` 的 `decoding` 字段；禁止为某个模型私调参数。
3. **重试上限**：API 失败重试 ≤ 2 次（继承 v2），全部入日志；重试不改变提示词
   （格式错误反馈除外 —— 反馈模板固定，见 T3 `gen_code_with_retry` 语义）。
4. **预算一致**：同任务同预设下所有模型预算相同（调用次数/max_tokens/墙钟）；
   模型家族的合理差异（如 reasoning 模型需要更多输出令牌）在配置表单列并披露。
5. **信息对等**：obs 构造对所有模型相同；禁止给某模型额外上下文（如「你是 GPT-x」之外的身份信息）。

## 2. 披露与模型卡

每次榜单发布必须附模型卡矩阵：模型名、版本/快照日期、provider、解码参数、
max_tokens、实测均价（若可得）、测试日期。缺任何一行的结果不进入正式榜单（可入 draft 榜）。

## 3. 可复现性

1. **manifest**（每次运行必写，`data/results/<run_id>/manifest.json`）：

```json
{
  "run_id": "rfb-t3-20261225-a1b2c3",
  "benchmark_version": "1.0.0",
  "env_version": "1.0.0",
  "env_hash": "…",
  "preset": "standard",
  "task": "T3",
  "model": {"name": "…", "provider": "…", "snapshot": "…", "decoding": {…}},
  "seeds": {"train": […], "test_groups": [[…]], "shift": […]},
  "anchors_file": "configs/anchors_t3_standard_xxxx.json",
  "budget": {"api_calls": 0, "tokens_in": 0, "tokens_out": 0, "wall_seconds": 0},
  "logs_sha256": {"decisions.jsonl": "…", "strategies/": "…"},
  "timestamp": "…", "runner": "rfb.runner.cli@1.0.0", "git_commit": "…"
}
```

2. **append-only**：结果目录只增不改；修正 = 新 run_id + 在 manifest 写 `supersedes`。
3. **确定性验证**：CI 对每个 (预设, 种子) 重新生成市场并比对 prices 哈希
   （`tests/test_env.py` 的确定性矩阵）；不匹配 = 红色构建。
4. **代码即环境**：env 代码版本 = git tag `env-v1.0.0`；任何模拟器改动升 env 版本并重置锚点。

## 4. 日志 schema（决策日志，继承一阶段并标准化）

T2 逐日 JSONL，每行：

```json
{"t": 17, "equity": 1013245.6, "cash": 123456.7, "position_ratio": 0.87,
 "action": {"SH0001_半导体": 0.05, "...": 0.0}, "reason": "…",
 "fills": [{"stock": 3, "side": "buy", "shares": 500, "price": 21.35, "cost": 16.4}],
 "violations": [{"rule_id": "R-CONC", "detail": "…"}],
 "tokens": {"in": 1830, "out": 244}}
```

T3 每轮：策略代码原文 + 回测指标 + 反馈 prompt 原文 + 模型原始回复（全量存档）。

## 5. 防作弊（Anti-gaming）

| 向量 | 防线 |
|---|---|
| 记忆新闻库/题目 | 模板化实例生成（§02 §3.3）；保留子集评测时生成；公开子集定期轮换（治理） |
| 前视（偷看未来） | obs 结构上只含历史；沙箱内无市场对象；runner 断言 obs 键集合白名单 |
| 沙箱逃逸 | AST 白名单 + 子进程 rlimit + 逃逸即硬违规旗标（§03 §5） |
| 针对测试种子的硬编码 | 偏移组配置保留；种子不公开；泛化差距计分 |
| 应试 T4（只报高 recall） | P/R 同报，F1 计分（§03 §4） |
| 刷效率分 | 效率权重 ≤ 10%；成本轴独立报告 |
| 结果篡改 | append-only + 日志 sha256 + manifest 锚点文件哈希 |
| 多账号刷榜 | 模型卡 + 运行环境指纹（runner 版本、git commit）入 manifest；治理层去重 |

**红队条款**：lead 每季度尝试攻击当前版本（逃逸向量、提示注入 obs、锚点博弈），
攻击结果内部披露；成功攻击 → 补丁版本 + 受影响榜单重算。

## 6. 运行流程（标准评测日）

```
1. 冻结检查：git tag、env_hash、锚点文件、套件配置 —— 全部只读
2. 冒烟：rfb.runner.cli smoke（基线全绿才继续）
3. 任务执行：T1 → T4 → T2 → T3 → T5（便宜任务先行，失败早停）
4. 评分：rfb.runner.cli score（对锚点）→ 分项 + 综合 + CI
5. 榜单：rfb.runner.cli report → leaderboard.md / .html
6. 归档：data/results/<run_id>/ 全量存档；对外只发布榜单与 manifest 摘要
```

## 7. 提交外部榜单 / 论文的最低要求

- 完整 manifest + 决策日志存档（可应请求公开）；
- 至少 2 次独立运行（不同日期）的分数与 CI（检测 API 侧漂移）；
- 模型卡矩阵 + 解码参数全披露；
- 所用锚点文件版本与 env_hash 列表。
## 8. RFB-Basic 模式（初步评测 / 复核用）

在推理强度为 `max`/`xhigh` 的模型上，标准 T2（120 股 × 180 日 × 6 训练种子）的单次决策成本
可能达到 10–100 秒、整轮运行以小时计。为此 runner 支持 `score --t2-preset smoke`：
T1/T3/T4/T5 仍使用标准套件，仅 T2 改用 `smoke` 预设（30 股 × 40 交易日，6 个训练种子，
锚点由四个冻结基线在同预设同种子上生成）。该模式的结果必须标注为 **RFB-Basic**，
T2 分数**不得与 standard 预设的 T2 分数直接比较**；`--t2-preset` 默认仍取
`configs/suite_v1.json` 的 `standard`。三模型 RFB-Basic 评测记录见 `docs/FINAL_EVAL.md`。
