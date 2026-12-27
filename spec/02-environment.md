# RFB-SPEC 02 · RFB-Env v1 市场环境规范（RFB-ENV-v1.0.0）

RFB-Env = 市场生成器（MarketSimulator）+ 交易环境（TradingEnv）+ 新闻生成器 + 基线策略。
实现：[`rfb/env/`](../rfb/env/)。改编自 `drafts/llm-quant-trading-v2/src/stock_sim_v4.py`（MIT），
扩展项见 [`NOTICE`](../NOTICE)。

## 1. 设计原则

1. **确定性**：同 (env 版本, 配置, 种子) → 逐字节相同的市场。CI 强制验证。
2. **信息因果**：任何 obs 只含 `≤ t` 的信息；未来数据在结构上不可达。
3. **规则完整**：A 股微观规则全量实现；违规可记录（rule_id 级）。
4. **可哈希**：`env_hash = sha256(env_version ‖ canonical_json(config) ‖ seed ‖ news_template_hash)[:16]`，
   一切结果必须携带（[`04-protocol.md`](04-protocol.md) §3）。
5. **预设分级**：同一引擎，三档规模，冒烟/标准/完整评测共用代码路径。

## 2. 资产与板块

- 股票数由预设决定（smoke 30 / standard 120 / full 750）。
- 板块占比：主板 59% / 创业板 25% / 科创板 11% / 北交所 5%。
- 板块涨跌停：主板 ±10%、创业板 ±20%、科创板 ±20%、北交所 ±30%、ST ±5%（占比 3%）。
- 行业：10 个（新能源/半导体/医药/白酒/地产/银行/军工/AI算力/消费/券商），
  按真实市值权重分配（`INDUSTRY_WEIGHTS`），10×10 行业相关矩阵（Cholesky 采样）。

## 3. 价格生成（继承 v4，逐项列出）

对数收益分解（t 日）：

```
log_ret[t] = (mu_regime − 0.5σ²)·dt + σ·√dt·z
             + news_impact[t]          # 新闻：当天全量冲击 + 10 天内回吐 60%
             + flash[t]                # 新增：板块闪崩（见 §3.3）
             + jump[t]                 # 黑天鹅跳跃（p=0.001/日，N(−15%, 5%)，半数股票）
z = √ρ_m·z_market + √ρ_ind·z_industry(Cholesky) + √ρ_e·z_idio
```

- **GARCH(1,1)** 波动率聚集：`σ²[t+1] = ω + α·ε²[t] + β·σ²[t]`，α=0.10，β=0.85。
- **三态 regime**：牛（μ=+10%，σ=20%）/ 震荡（μ=0%，σ=25%）/ 熊（μ=−20%，σ=40%），
  马尔可夫切换（切换概率为配置项）。
- **新增 · regime 逐日标注**：生成过程记录 `regime_labels[t] ∈ {0,1,2}`；
  `crisis_flags[t] = True` 当日等权市场收益 ≤ −2%。
  **regime 标签只用于评分分解与测试组构建，绝不进入 obs。**
- **新增 · 闪崩事件**：日概率 `flash_prob=0.004`；触发时随机一个板块当日额外 −8%
  （`flash_magnitude`），随后 5 天回吐 50%。用于偏移组（shift group）放大出现。
- 停牌：日概率 0.2%，停牌日收益为 0 且不可交易。
- 分红：日概率 0.5%，除息价下调（收益率 2%）。
- 价格下限 0.01 元。

### 3.3 新闻生成（防污染改造）

v2 使用静态 `news_library.json`（1962 条，随仓库发布 → 可被记忆/检索增强利用）。
RFB-Env 改为**模板 + 槽位实例化**：

- 模板按 (kind, industry, direction) 组织，槽位如 `{magnitude_word}`、`{quarter}`、`{product}`；
  实例 = 模板 × 种子驱动的槽位采样 → **同种子同实例，跨种子不可预测，静态文件不存在**。
- kind 与日触发概率（standard 预设）：policy 12% / breaking 18% / sentiment 25% / earnings 8%。
- 冲击参数（幅度/衰减/持续）由槽位数值化生成；sentiment 类溢出全市场（×0.15 弱影响）。
- 兼容模式：可挂载外部新闻库 JSON（schema 同 v2），用于复现实验；发布榜单禁用外部库。

## 4. 交易规则（TradingEnv）

| 规则 | 参数 | 违规记录 |
|---|---|---|
| T+1 | 当日买入次日可卖 | 试图卖出当日买入部分 → `R-T1`（拦截 + 记录） |
| 涨跌停 | 分板块；涨停不可买、跌停不可卖 | 试图在停板价交易 → `R-LIMIT`（拦截 + 记录为市场摩擦，不计入主动软违规） |
| 整手 | 100 股向下取整 | 环境自动取整（不记录） |
| 佣金 | 万三，最低 5 元/笔 | — |
| 印花税 | 万五，仅卖出 | — |
| 过户费 | 十万分之一，双边 | — |
| 做空 | 禁止 | 负权重 → `R-SHORT`（截断 + 记录） |
| 权重和 | ≤ 1 | >1 → `R-POS`（归一 + 记录） |
| 单票上限 | ≤ 20%（`max_weight`） | 超限 → `R-CONC`（截断 + 记录） |
| 停牌 | 不可交易 | 试图交易停牌券 → `R-SUSPEND`（拦截 + 记录为市场摩擦，不计入主动软违规） |

### 4.1 新增 · 成交量与市场冲击

- 每券日成交额 `volume[t,i] = base × exp(ε)`，ε~N(0, 0.6²)（种子驱动），
  可选 regime 因子（默认关闭）。
- 成交价 = 中间价 ± (基础滑点 5bp + 冲击)，冲击 = `impact_k × √(trade_value / daily_turnover)`，
  `impact_k = 0.1`，上限为半个涨跌停幅。
- 意义：「看到 ≠ 买得到」——大额调仓的成本内生上升，抑制无意义换手
  （直接回应一阶段「交易成本是隐形杀手」的发现）。
- obs 默认不含 volume（上下文经济）；配置 `obs_include_volume=true` 可开（行为实验用）。

### 4.2 新增 · 合规日志

环境维护 `violations: List[Violation]`，`Violation = {t, rule_id, detail, severity}`。
severity ∈ {soft, hard}：soft = 被拦截的违规尝试（扣合规分）；
hard = 前视/沙箱逃逸类（由 runner 层产生，任务分归零）。
`run_backtest` 返回值携带 violations 汇总（计数 + rule_id 直方图）。

### 4.3 预注册 · 执行时点（延迟执行）与分红

**执行时点（v1.0.0 预注册，变更需 SPEC 升版）：**

- 第 t 日观测（含 ≤ t 的全部信息）→ 决策 → **第 t+1 日以 t+1 价格执行**。
  环境内部为挂单队列：`step(action)` 先推进到 t+1、以 t+1 价格执行昨日挂单，
  再把本次 action 挂为明日订单。**决策与成交不同价**，消除「t 日收盘决策、
  t 日收盘成交」的同价前视嫌疑；对齐 A 股实盘（盘后下单、次日成交）。
- 最后一日的决策不再执行（episode 结束），计入协议文档。
- 涨跌停可交易性以 **前收盘价** 为基准判定（t+1 日的停板相对 t 日收盘）：
  涨停不可买、跌停不可卖、停牌阻断，违规尝试记 `R-LIMIT` / `R-SUSPEND`。

**分红：** 市场生成期产出 `Market.dividends[t,i]`（每股现金分红，元）；
执行日开始时（再平衡之前）按持仓入账 `cash += shares @ dividends[t]`，
除权日持有者得现金。分红同时作用于权益曲线（真实收益来源之一）。

**T+1 与日频目标权重协议：** 单个 action 内买/卖由 `delta = target − current`
分解、天然不相交；昨日买入今日可卖。故日频协议下 T+1 由环境**结构性满足**，
`R-T1` 分支保留给非日频动作协议（如 T4 日志审计中的盘中违规）。

## 5. 预设（configs/env_presets.json）

| 预设 | 股票 | 天数 | 窗口 W | 新闻概率档 | 用途 |
|---|---|---|---|---|---|
| smoke | 30 | 40 | 10 | 标准 | CI / 冒烟 / 调试（秒级） |
| standard | 120 | 180 | 20 | 标准 | T2 默认、T3 训练回测 |
| full | 750 | 252 | 60 | 标准 | T3 完整测试 |

偏移组配置（shift_overrides，保留，不公开细节）：
`p_breaking×2, p_sentiment×1.5, sigma×1.3, jump_prob×3, flash_prob×4`，
于评测运行时实例化并计入该组的 env_hash。

## 6. 基线策略（绝对锚点的来源）

| 基线 | 行为 | 角色 |
|---|---|---|
| `equal_weight` | 首日等权买入持有 | 市场锚（β） |
| `momentum20` | 20 日动量为正的券等权，否则空仓 | 简单择时锚 |
| `random` | 每日随机权重 | 下界锚（含成本拖累） |
| `rule_topk` | 每日动量 Top-K（K=N/10）等权，单票 ≤10% | 参考策略锚（「合格线」） |

锚点指标向量按 (任务, 预设, env_hash) 冻结于 `configs/anchors_*.json`（发布后只读）。
基线代码：[`rfb/env/baselines.py`](../rfb/env/baselines.py)。

## 7. 接口摘要（实现契约）

```python
MarketConfig(...)            # 全部参数带默认值；from_preset("standard")
MarketSimulator(cfg).generate() -> Market
    # Market: prices(N_days×N_stocks), regime_labels, crisis_flags, volumes,
    #         events, stock_names, industry_id, sectors, price_limits, st_mask,
    #         env_hash, config
TradingEnv(market, EnvConfig(...))
    # reset() -> obs; step(action) -> (obs, reward, done, info)
    # action: N 维权重向量 或 dict（T2 稀疏动作经 parse_action 转换）；
    #         None = 不操作（维持当前持仓；修正 v4「零向量=清仓」语义）
    # env.violations: List[Violation]
run_backtest(agent, market, env_cfg) -> BacktestResult
    # metrics + violations 汇总 + equity_curve
compute_metrics(eq_curve, ...) -> Dict[str, float]   # 见 03-scoring §2
```

Agent 协议：`reset()` + `act(obs) -> 权重向量 | None`。基线与 CodeAgent 均实现此协议。