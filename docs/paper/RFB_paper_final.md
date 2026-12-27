# Restricted Financial Benchmark (RFB): Evaluating LLM Financial Competence under Information, Rule, Execution, and Resource Constraints

**Yinchen Liu**

*East China Normal University · RFB Evaluation Lab*

**Email:** 10265701413@stu.ecnu.edu.cn

**Web:** [https://collinsliu615.github.io/RestrictedFinacialBenchmark/](https://collinsliu615.github.io/RestrictedFinacialBenchmark/)

**Preprint · 27 December 2026 · RFB v1.0.0 · Suite v1.0.0 · Specification v1.0.0**

---

## Abstract

Large language models are increasingly evaluated on financial knowledge and question answering, yet deployment in financial workflows is constrained by information availability, market rules, execution safety, and computational budgets. We introduce the **Restricted Financial Benchmark (RFB)**, a five-task benchmark that evaluates *restricted* financial competence: T1 restricted knowledge, T2 sequential trading, T3 strategy synthesis, T4 compliance and risk, and T5 review judgement. RFB couples a synthetic A-share-style market simulator (T+1, board-specific price limits, lot sizes, fees, suspensions, volume impact, flash crashes, regime structure, and direction-free news) with a scoring system built on **frozen absolute anchors**, **train-only iterative feedback**, a **held-out distribution-shift group**, **participation and compliance gates**, and **hard sandbox constraints**. The design is motivated by a read-only, reproducible audit of two upstream LLM-quant-trading prototypes, which found test-set round selection (mean optimism +0.653pp, up to +4.67pp), cohort-dependent rank normalization (leave-one-out mean |Δ| = 2.64 points, max 8.11), conflation of empty positions with runtime errors, and a reproducible numpy file-I/O sandbox bypass.

The RFB suite is designed for non-saturation and fairness: T1 contains **61 parameterized templates** (38 standard, 13 hard, 10 expert) sampled at weights 1/2/3; T4 scenarios contain **2–3 injected violations** across 21 scenarios (52 ground-truth violations), six kinds of benign near-misses and a remediation component; T5 contains **10 episodes with 1–3 traps** (19 traps, five trap types); T3 uses **frozen baseline anchors** over the 18 test seeds; and the activity gate requires both turnover and actual exposure. In the three-model **RFB-Basic** evaluation, **DeepSeek V4.1 Flash 1214** ranks first with a composite of **82.72** (95% paired-bootstrap CI [79.71, 91.86]), followed by **SubQ Savant 1.5** (**61.64**, [59.38, 68.82]) and **Qwen-4-35B-A3B** (**58.14**, [53.21, 64.62]). No model reaches a perfect composite. T3 strategy synthesis is the main discriminator (**94.36 / 37.36 / 2.52**); T1 and T4 are near ceiling for the strongest reasoner; and T2 scores are low and statistically indistinguishable on the basic preset. A sensitivity analysis shows that the top-ranked model depends on the exposure component of the activity gate (under a turnover-only variant of the gate Qwen-4-35B-A3B would lead at 87.38) and that passive low-exposure strategies score highly on T3/T2; we report these findings and concrete mitigations. The harness passes **371 unit tests** (370 passed, 1 skipped on macOS) and blocks 16/16 sandbox escape vectors.

**Keywords:** financial LLM benchmark; agent evaluation; constrained decision making; strategy synthesis; compliance; sandbox; reproducibility.

---

## 1. Introduction

Financial tasks are a popular stress test for language models. Existing financial benchmarks mostly measure **knowledge and understanding** — question answering over reports, numerical reasoning over tables, sentiment classification, or information extraction (e.g., FinQA, TAT-QA, ConvFinQA, FLUE, FinBen, PIXIU, FinanceBench). These are valuable, but they do not answer the question that matters for deployment: *can a model make decisions under the constraints that define real financial work?*

A deployable financial AI system operates under at least four constraints:

1. **Information is incomplete and delayed.** It cannot see future prices, does not observe regime labels, and must interpret noisy, templated, possibly adversarial news.
2. **Rules are binding.** T+1 settlement, price limits, lot sizes, fees, no short selling, and suspensions constrain what is executable, and violations carry consequences beyond a rejected order.
3. **Execution is untrusted.** A model-generated strategy is code; running it requires a sandbox with no file, network, or interpreter access.
4. **Resources are finite.** Calls, tokens, and wall-clock time are budgeted and must be part of evaluation, not an afterthought.

RFB is built around this framing. It extends two earlier prototypes — a stage-1 “AI trader” and a stage-2 “AI quant researcher” (both audited read-only) — and adds three tasks that probe complementary restricted capabilities: computational knowledge under market rules (T1), violation detection and remediation (T4), and structured post-mortem judgement (T5).

### Contributions

- **C1 — A four-constraint evaluation framing** (information, rules, execution, resources) and a five-task suite (T1–T5) with explicit interfaces and deterministic checks where possible.
- **C2 — RFB-Env**, a synthetic market environment designed for reproducible, contamination-resistant evaluation: board-specific price limits, T+1 via delayed execution, fees, lot sizes, suspensions, volume impact, flash crashes, regime labels (for analysis only), dividends, and news with no direction labels.
- **C3 — A scoring system that closes known evaluation loopholes**: frozen absolute anchors, test/shift evaluation only once, train-only multi-round feedback, no best-of-round selection, participation gates over both turnover and exposure, a compliance gate over active soft violations, and bootstrap confidence intervals.
- **C4 — A reproducibility and governance protocol**: frozen seed suites (train / three regime-balanced test groups / disjoint shift seeds), held-out shift overrides, anchor hashes in manifests, a versioned specification, and a 371-test suite with 16 sandbox escape vectors.
- **C5 — An independent-style, read-only audit of the upstream prototypes**, and an implementation that traces concrete design choices back to audit findings (§4).
- **C6 — A difficulty-calibrated, fair evaluation suite (v1.0.0)** with three T1 difficulty tiers, multi-violation T4 scenarios whose ground truth exactly matches the log, multi-trap T5 episodes whose public signals match the ground truth, frozen T3 anchors, an exposure-aware activity gate, and a real three-model evaluation with paired-bootstrap confidence intervals, token/latency accounting, sensitivity analysis, and artifact-level evidence.

### Headline findings of the three-model RFB-Basic evaluation

1. **DeepSeek V4.1 Flash 1214 ranks first** with composite **82.72** ([79.71, 91.86]), ahead of **SubQ Savant 1.5** (**61.64**, [59.38, 68.82]) and **Qwen-4-35B-A3B** (**58.14**, [53.21, 64.62]). No model has a perfect composite, and only three of the 15 model × task cells are perfect (T1 for DeepSeek and Qwen, T4 for DeepSeek).
2. **T3 strategy synthesis is the decisive task** (weight 0.30): DeepSeek V4.1 Flash improves its training-return mean from −31.92% in R1 to −12.71% in R4 and scores **94.36**; SubQ Savant 1.5 scores **37.36** (learning gain −5.79pp, worsening over rounds); Qwen-4-35B-A3B scores **2.52** because its final strategy holds only 0.25% average exposure on the test groups (`OVER_DEFENSE`) and is scaled down by the exposure-aware activity gate.
3. **T1 is near-saturated for reasoning models** even with the expert tier: DeepSeek V4.1 Flash and Qwen-4-35B-A3B score 100.00 (60/60); SubQ Savant 1.5 scores 96.67, missing two expert items.
4. **T4 separates models through precision and remediation**: DeepSeek V4.1 Flash 100.00 (52/52, 0 FP, remediation 100.00), SubQ Savant 1.5 98.40, Qwen-4-35B-A3B 97.40. False positives come from benign near-misses (e.g., buying exactly at the limit-up price) and remediation errors from introducing new violations.
5. **T5 penalizes over-reporting**: all three models find all 19 traps, but false positives (1 / 2 / 3 for DeepSeek / SubQ / Qwen) reduce T5 to 96.95 / 94.10 / 91.42.
6. **T2 (basic preset) does not separate the models**: scores are 56.76 (Qwen-4-35B-A3B), 39.48 (DeepSeek V4.1 Flash) and 27.87 (SubQ Savant 1.5); all three trail the frozen equal-weight baseline (92.50), and all 6-seed bootstrap intervals overlap. All three trail the frozen equal-weight baseline (T2 92.50, mean return +3.94%) and the 6-seed bootstrap CIs overlap, so no significant T2 ranking is claimed; Qwen-4-35B-A3B has the highest T2 (56.76, mean return -3.47%), while SubQ Savant 1.5 has the highest per-decision token use (14631) and the lowest efficiency (0.560).
7. **Sensitivity matters.** Under a turnover-only variant of the activity gate, Qwen-4-35B-A3B would rank first (87.38, because its over-defensive T3 strategy would get 100.00); the exposure-aware gate changes the top rank. Passive equal-weight buy-and-hold probes also score up to 70.00 on T3 and 52.52 on T2. We report these results in §7 and treat them as limitations of the current scoring, with concrete mitigations.
8. **Resource use differs substantially across models**: SubQ Savant 1.5 emits 3.96M output tokens and averages 78.3 s per API call, versus 1.79M / 19.5 s for DeepSeek V4.1 Flash and 1.11M / 26.0 s for Qwen-4-35B-A3B.

The rest of the paper is organized as follows. §2 reviews related work. §3 describes the RFB benchmark. §4 summarizes the upstream audit. §5 documents the task design, difficulty calibration and fairness invariants. §6 reports the three-model evaluation. §7 presents sensitivity, ablation and degenerate-strategy analyses. §8 covers the pilot infrastructure validation. §9 discusses implications, §10 lists limitations, and §11 concludes. Appendices A–E contain formulas, artifact availability, reproduction commands, prompt excerpts and detailed tables.

---

## 2. Related Work

### 2.1 Financial knowledge and reasoning benchmarks

FinQA (Chen et al., 2021), TAT-QA (Zhu et al., 2021) and ConvFinQA (Chen et al., 2022) evaluate numerical reasoning over financial documents; FLUE (Shah et al., 2022) covers financial language understanding; FinBen (Xie et al., 2024) aggregates a broad set of financial tasks; PIXIU (Xie et al., 2023) pairs financial instruction data with an evaluation benchmark; FinanceBench (Islam et al., 2023) evaluates open-book financial question answering; FinEval (Zhang et al., 2023) and CFBenchmark (Lei et al., 2023) provide Chinese financial evaluation suites; the Financial PhraseBank (Malo et al., 2014) and FinBERT (Araci, 2019) remain standard sentiment resources; FinGPT (Liu et al., 2023) provides open financial language models. These benchmarks are predominantly static, single-turn, and knowledge-oriented. RFB complements them with interactive, rule-bound, multi-round decision tasks.

### 2.2 Interactive agent and executable-code benchmarks

AgentBench (Liu et al., 2024) and τ-bench (Yao et al., 2024) evaluate agents in interactive environments; SWE-bench (Jimenez et al., 2024) evaluates code generation against executable tests. RFB shares the emphasis on executable feedback and environment interaction, but places the agent inside a financial market with explicit constraints, compliance gates, and a held-out distribution shift.

### 2.3 LLM trading agents and market simulation

FinMem (Yu et al., 2023), FinAgent (Zhang et al., 2024), TradingAgents (Xiao et al., 2024), and related systems report trading performance using LLM agents. FinRL (Liu et al., 2021) and FinRL-Meta (Liu et al., 2022) provide reinforcement-learning market environments and benchmarks. More recent agent benchmarks target the same space: StockBench (Chen et al., 2025) evaluates LLM agents in realistic multi-month stock-trading environments with daily market signals; Quant-Arena (Qian et al., 2026) benchmarks end-to-end quantitative research on real A-share data with feedback only on 2022–2023 and a sealed 2024 evaluation year; and ReguSim (Luo et al., 2026) studies financial-compliance rule grounding by separating stated reasoning, attempted action, execution enforcement and monitor evidence. RFB is complementary: it is a *benchmark for evaluating models*, not a trading system, and it combines a controlled synthetic environment, five constrained tasks, explicit compliance/participation scoring, and an audit of the evaluation protocol itself.

### 2.4 Evaluation methodology, statistics and reproducibility

RFB adopts practices from the general evaluation-methodology literature: error bars and variance reporting for model evaluations (Miller, 2024), reproducible evaluation of language models (Biderman et al., 2024), holistic multi-metric evaluation (HELM; Liang et al., 2023), and broad capability benchmarking (BIG-bench; Srivastava et al., 2023). It also avoids the pitfalls of model-based judging (Zheng et al., 2023) by keeping the LLM jury out of the composite. The upstream audit in §4 provides a concrete case study of how selection bias and cohort-dependent normalization manifest in a financial agent project and how they shaped RFB's design.

### 2.5 Sandboxing and compliance

Because T3 executes model-written code and T4 models compliance, RFB treats sandboxing as part of measurement: AST allow-lists, banned builtins and dunder access, numpy I/O restrictions, and subprocess resource limits. Escape attempts are counted as hard violations. This mirrors the security posture of executing untrusted model code in code-agent benchmarks, with the additional requirement that compliance is a first-class score component for trading tasks. ReguSim (Luo et al., 2026) likewise argues that compliance evaluation must audit rule-grounded actions and evidence rather than a single compliance score; RFB's T2/T3 compliance gate, market-friction accounting and T4 detection/remediation split follow the same separation of attempted action, enforcement and evidence.

### 2.6 Positioning

RFB differs from existing financial benchmarks in four ways: (i) decisions are made under explicit market rules and are scored for compliance; (ii) code is executed in a sandbox with integrity accounting; (iii) strategies are iteratively synthesized with train-only feedback and evaluated once on held-out test and shift groups; and (iv) every score is anchored to frozen baselines and accompanied by bootstrap uncertainty estimates. Unlike FinBen's broad task aggregation, StockBench's real-market trading evaluation, Quant-Arena's end-to-end research loop on real A-share data, or ReguSim's focus on compliance rule grounding, RFB evaluates five constrained capabilities in one controlled synthetic environment, and it publishes the protocol audit and negative findings that shaped the suite.

---

## 3. The RFB Benchmark

### 3.1 The four restrictions

| Restriction | Mechanism in RFB | Consequence for the model |
|---|---|---|
| Information | No future prices; 20-day `prices` window for T2 and T3 (`EnvConfig.window`); news only `day/kind/headline/industry`; no `direction`; no regime label; volume off by default; synthetic templates + held-out seeds | Must infer state from noisy history and text; memorization/contamination provides limited leverage |
| Rules | T+1 (delayed execution queue), board-specific limits (10% / 20% / 30% / ST 5%), 100-share lots, commission/stamp duty/transfer fee, no short, suspension, volume impact | Must produce executable, compliant targets; violations are intercepted **and** scored |
| Execution | AST allow-list (numpy/math only; no file/network/reflection/dynamic code); banned dunder access; subprocess isolation with rlimits; 250-line/50k-char cap | Strategies must be pure, bounded, self-contained functions |
| Resources | Per-call and total budgets; token/cost accounting; wall-clock limits; 4 T3 rounds; one call per T2 day; per-decision token budget (8,192) for efficiency scoring | Must be efficient and make progress within a fixed interaction budget |

### 3.2 Task suite (RFB v1.0.0)

| Task | Input | Output | Scoring | Final suite parameters |
|---|---|---|---|---|
| **T1 Restricted Knowledge** | Short computation questions on A-share rules and metrics | A number or a choice letter | 100 × accuracy | 61 templates = 38 standard + 13 hard + 10 expert; 60 items sampled at weights 1/2/3 (24/17/19) |
| **T2 Sequential Trading** | Daily `obs` (20-day price window, last prices, cash, shares, equity, 5-day news) | Target weight vector / sparse dict / `hold` | 40 perf + 20 risk + 15 stability + 15 compliance + 10 efficiency; × activity; × compliance gate; absolute anchors | 6 train seeds × 180 days (standard); 6 train seeds × 40 days (basic-run `smoke` preset) |
| **T3 Strategy Synthesis** | `strategy(prices, news, position, cash) -> weights`; 4 rounds of train-only feedback | Python code | 35 test + 20 robustness + 15 learning + 15 generalization + 10 integrity + 5 efficiency; × activity; × compliance gate | 4 rounds; 6 train seeds; 18 test runs (3 groups × 6); 2 shift runs |
| **T4 Compliance & Risk** | (A) 20-day synthetic trading log; (B) violating position snapshot | (A) violations JSON; (B) targets JSON | 0.6 × (100 × detection F1) + 0.4 × remediation score (40 eliminated + 40 no new + 20 turnover) | 21 scenarios; 52 GT violations (2–3 per scenario); 6 benign near-miss types; remediation turnover cap 0.35/0.40 |
| **T5 Review Judgement** | Full episode (prices, regime, trades, decisions, news, public summary) | Findings JSON | 100 × (0.8 × identification F1 + 0.2 × (1 − FDR)); FDR = FP / predictions, 1.0 if no predictions | 10 episodes: 5 single-trap + 5 multi-trap (2–3 traps), 19 traps total, 5 trap types |

Composite: `0.10·T1 + 0.25·T2 + 0.30·T3 + 0.20·T4 + 0.15·T5`. Any missing task marks the composite `incomplete` and renormalizes over available tasks; incomplete rows are never mixed with complete ones. Hard violations set the global flag and zero the score.

### 3.3 RFB-Env

The standard preset simulates **120 stocks × 180 trading days** with sector/industry structure and latent regimes (bear / range / bull / crisis). Key mechanics:

- **Prices:** regime-dependent returns with jumps and flash-crash days; per-board price limits applied at generation so no generated price violates its limit; `env_hash` identifies the (preset, config, seed) environment.
- **Execution:** decisions at day *t* execute at day *t+1* prices (delayed-execution queue); T+1 is structurally satisfied under the daily target-weight protocol; a `_bought_today` guard resets each day.
- **Costs and frictions:** commission with a 5 CNY floor, 0.05% stamp duty on sells, 0.001% transfer fee, volume participation/impact, 100-share lots, suspended stocks cannot trade, board-specific limits.
- **News:** 5-day window, structured fields only: `day`, `kind`, `headline`, `industry`. Direction labels are removed (a v2 arbitrage channel). Headlines are templated from a finite library.
- **Baselines:** equal weight, 20-day momentum, random, rule-based top-K momentum. They are the source of T2/T3 anchors and are frozen with the environment.
- **Seeds:** `data/seeds/suite_v1_seeds.json` — train 6 (`[1001, 1005, 1006, 1010, 1024, 1033]`), bear/balanced/bull test groups 6 each, shift 2; pairwise disjoint, chosen using regime dominance/crisis/seed only, never returns.
- **Shift group:** two retained seeds instantiated with held-out overrides (news probability ×2, volatility ×1.3, jump probability ×3, flash-crash days, breaking-news probability); override values never enter prompts or diagnostics.
- **Presets:** `smoke` 30 × 40, `standard` 120 × 180, `full` 750 × 252.

### 3.4 Scoring and anchors

For a metric *x* with anchor interval `[worst, best]`, `A(x) = clip((x − worst)/(best − worst), 0, 1)`. Negative-direction metrics are transformed into a “higher is better” direction domain before anchoring. Anchors are frozen files with content hashes recorded in every manifest; a model's score is independent of which other models are in the cohort.

- **T1:** `score_T1 = 100 × accuracy`; numeric tolerance = declared absolute tolerance + relative 1e-4; choices exact.
- **T2:** `raw = 40·A(mean return) + 20·(A(mean Sharpe)+A(mean Calmar))/2 + 15·(A(−std return) + A(worst regime return))/2 + 15·(1 − 0.1·n_active_soft) + 10·efficiency`, then `× activity` and `× compliance_gate`. Efficiency is `clip(token_budget / tokens_per_decision, 0, 1)` with `token_budget = 8,192` tokens per decision (prompt + reasoning + answer); this is a **scoring budget**, not a request cap (requests allow up to 32,768 completion tokens). Anchors are the four frozen baselines on the same preset and train seeds (`configs/anchors_T2_standard_a05e757a.json` for standard; `configs/anchors_T2_smoke_0fa3e40f.json` for the basic T2 preset).
- **T3:** `raw = 35·A(mean test return) + 20·A(worst test-group return) + 15·A(learning_gain) + 15·A(overfit_gap) + 10·integrity + 5·efficiency`, then `× activity` and `× compliance_gate`. `overfit_gap = train_return − shift_return` (positive = worse), stored in the direction domain as `[−0.20, 0.0]`; `learning_gain = R4 train mean − R1 train mean`, preregistered `[0, 0.10]` (+1 direction). T3 `total_return` anchors are frozen from the four baselines on the 18 test seeds (`configs/anchors_T3_standard.json`, §5.4). Efficiency is `clip(0.02 / mean_test_cost_drag, 0, 1)`.
- **T4:** `T4 = 0.6 × (100 × detection F1) + 0.4 × mean remediation score`; remediation = 40 × eliminated-ratio + 40 × (no new violations) + 20 × (turnover ≤ cap).
- **T5:** `100 × (0.8 × identification F1 + 0.2 × (1 − FDR))`, where FDR (`false_positive_rate` in the result files) is `FP / number of predicted traps`, set to 1.0 when there are no predictions. Note that `FDR = 1 − precision`; with at least one prediction the formula is algebraically equivalent to `100 × (0.8 × F1 + 0.2 × precision)`, and an empty submission is defined to score 0. The formula therefore weights both F1 and a precision term, a deliberate choice to penalize over-reporting. An LLM jury is a separate experimental diagnostic and is not scored.
- **Activity gate (T2 and T3):** `activity = clip(min(mean_turnover, mean_exposure) / 0.10, 0, 1)`. Both trading turnover and average actual exposure must reach 10% for full participation; a pure-cash strategy scores 0, and a near-cash strategy with high turnover (the “small position churn” loophole) is scaled down proportionally. The 0.10 threshold and its alternatives are examined in §7.
- **Compliance gate:** 0 for any hard violation (sandbox escape, unobservable rule bypass); otherwise `max(0, 1 − 0.1·n_active_soft)` for T2/T3, where *active* soft violations are `R-T1`, `R-SHORT`, `R-POS`, `R-CONC`. `R-LIMIT` and `R-SUSPEND` are **market frictions**: recorded, blocked, reported as `blocked_market`, and not counted against the model's compliance score because the model cannot observe them.
- **Uncertainty:** cross-sample bootstrap (B = 1000) 95% CIs: per-item for T1, per-seed for T2, per-test-row for T3, per-scenario for T4, per-episode for T5. For comparing models, §7 uses a **paired** bootstrap over the shared items/seeds/scenarios/episodes; CIs that overlap are not treated as a formal equivalence test.

### 3.5 T3 protocol

1. **R1:** system prompt (constraints, API, sandbox rules, scoring outline) + initial prompt (N stocks, window, rounds, train seed count). The model outputs one fenced Python block.
2. **Train backtest:** the strategy runs on 6 train seeds; each episode produces metrics, error counts, violation counts (active vs friction), exposure, holdings, sector HHI, and news reactivity.
3. **Feedback (R2–R4):** the previous code, a train-only per-seed table, aggregate metrics, and an automatic diagnosis with severity, findings, evidence, and suggestions. A round note explains retries or a retained previous code.
4. **Test and shift:** only after the final round, the final retained code is evaluated once on three test groups (18 runs) and the shift group (2 runs). Test results never enter feedback.
5. **Selection:** the final submission is the last retained round's code. If a generation fails, the previous code is retained; `code_source_round` records the source. There is no best-of-round selection and no test-set round picking.

The diagnosis engine reports runtime errors, all/some seed losses, return dispersion, negative Sharpe, drawdown, turnover, cost drag, active soft violations (warning) separately from market friction (info), over-defense, sector/position concentration, few holdings, news usage, benchmark under/over-performance, and round-over-round improvement/regression. It is train-only.

### 3.6 Sandbox and integrity

- **Static checks:** AST allow-list; imports restricted to numpy/math; banned builtins (`open`, `exec`, `eval`, `getattr`, etc.); no dunder attribute access; no numpy file I/O; size/line caps. Escape vectors are classified as hard violations.
- **Dynamic checks:** per-call timeout, optional subprocess isolation with rlimits (5 s wall, 10 s CPU, 512 MB), crash isolation, error counting.
- **Test vectors:** 16 escape attempts (direct imports, numpy I/O, ctypes, importlib, dunder chains, etc.) are tested; all are blocked.
- **T4/T1/T5** are graded deterministically; T5's LLM jury is explicitly experimental and excluded from the composite until calibrated.

### 3.7 Governance and versioning

`spec/` is versioned (RFB-SPEC v1.0.0), composite weights are frozen in `configs/suite_v1.json`, anchor files are content-hashed, seeds are frozen, and changes require a version bump and human sign-off. Results are append-only under `data/results/` with manifests. The upstream prototypes were audited read-only; their claims are checked separately. Design decisions are recorded in `DECISIONS.md` (D001–D022).

### 3.8 Evaluation modes: Standard and RFB-Basic

The **Standard** mode uses the full suite: T1 60 items, T2 on the standard preset (120 × 180, 6 train seeds), T3 4 rounds on the standard suite, T4 21 scenarios × 2 modes, T5 10 episodes. Because maximum-reasoning models take 5–110 s per T2 decision, a full T2 run can exceed three hours per model. **RFB-Basic** therefore uses the standard suite for T1/T3/T4/T5 and the built-in `smoke` preset for T2 only (30 stocks × 40 days, 6 train seeds, anchors built from the four baselines on the same preset and seeds). RFB-Basic T2 scores are comparable across models within the basic run but **not** to standard-preset T2 scores; `--t2-preset` defaults to `standard`.

---

## 4. Upstream Audit and Design Implications

### 4.1 Audit method

We audited two earlier projects (stage-1 `llm-quant-trading`, v1; stage-2 `llm-quant-trading-v2`, v2) read-only and reproducibly (`analysis/legacy_audit/`, ~20 s). The audit checks 40 claims (12 supported, 17 partly supported, 8 unsupported, 3 unverifiable) and replays selected runs. All evidence is under `results/legacy_audit/` and can be reproduced with `python3 analysis/legacy_audit/audit.py`. This is a self-audit of upstream prototypes by the RFB project, not an external audit.

### 4.2 Findings that shaped RFB

1. **Test-set round selection (v2).** `final_summary.py:67` picked the best round by **test mean**, excluding rounds with `abs(avg) <= 1e-4`. Relative to a fixed last-valid rule, mean optimism is **+0.653pp**, with a maximum of **+4.67pp** (a loss of −11.96% reported as −7.29%, reducing it by 39.1%); the raw-return winner changes from Seed to Claude. RFB evaluates test only after the final round and never feeds test results back.
2. **Cohort-dependent normalization (v2).** The composite rank-normalized within an 11-model pool. Leave-one-out mean |Δ| = **2.64** points, max **8.11**; adding a synthetic worst model raises Claude by 1.18 and the average by 4.55; adding a synthetic best model lowers Claude by 7.91. RFB uses frozen absolute anchors.
3. **Conflated zeros (v2).** Of 48 model×round cells, 34 are independently valid, 2 copied, 2 not evaluated, and **14 are 0.0** — 10 runtime errors and 4 empty-cash rounds. The report's “R4 degradation” partly reflects empty cash and errors, not strategy change. RFB records `n_errors`, `n_trades`, `n_soft`, `n_hard`, exposure and holdings separately and adds activity gates; empty cash is not mistaken for neutral performance.
4. **Sandbox bypass (v2).** The AST check blocked `open` but allowed `np.loadtxt`, `np.save`, `np.load`, `np.savetxt` (including `from numpy import savetxt`) to read/write files; we reproduced a bypass inside `CodeAgent`. RFB restricts numpy I/O in the allow-list and tests escape vectors; subprocess isolation is available.
5. **Weak inference and seed mismatch (v1).** Five models had 2 rounds and Claude 1; every 95% CI contains 0 and the momentum baseline; the test seeds reported in the appendix and the actual `contest_seeds.json` have **zero intersection**. RFB's seed suite is published and disjoint, and CIs accompany means.
6. **Limited regime coverage (v2).** The 18 “test” seeds were not regime-stratified; median returns were negative for 14/18. RFB selects test seeds by dominant regime (bear/balanced/bull, 6 each) and adds a held-out shift group.

### 4.3 Mapping from audit findings to RFB mechanisms

| Upstream issue (audit evidence) | RFB design response |
|---|---|
| v2 selected the best round using the **test mean** (`final_summary.py:67`); mean optimism +0.653pp, max +4.67pp; winner changed from Seed to Claude | T3 feeds back **train only**; test groups and shift are evaluated **once, after the final round**; submission is the last retained code — no best-of-round selection |
| v2's composite used `rank_norm` within an 11-model pool; LOO mean |Δ| = 2.64, max 8.11; one synthetic model moved Claude by ±1–8 points | **Frozen absolute anchors** (`configs/anchors_*.json` + file hash in the manifest); a model's score does not depend on the cohort |
| v2's `0.0` conflated empty cash, runtime errors and "not evaluated"; R4 "degradation" was partly empty cash/errors | Every episode records `n_errors`, `n_trades`, `n_soft`, `n_hard`; empty cash is separated from errors; T2/T3 add **activity gates**, so a zero-weight strategy cannot earn high scores |
| v2's AST sandbox blocked `open` but allowed numpy file I/O (`np.loadtxt/np.save/np.load/savetxt`) — bypass reproduced | AST allow-list restricted to numpy/math; subprocess isolation; no file/network/reflection/dynamic execution; 16 escape-vector tests (incl. numpy I/O, ctypes, importlib) |
| v1: 5 models × 2 rounds, Claude 1 round; all 95% CIs include 0 and the momentum baseline; "significant alpha" unsupported | Historical claims are reported as historical only; **cross-seed bootstrap 95% CIs** are reported alongside means; v1's test seeds and the reported seeds have **zero intersection** |

---

## 5. Task Design, Difficulty Calibration, and Fairness Invariants

This section documents the design choices that make the suite discriminative, fair and auditable. Some of these choices were calibrated using outputs from the three target models; §7.5 discusses the calibration-on-evaluated-models caveat explicitly.

### 5.1 T1: 61 templates and three difficulty tiers

- The evaluation bank contains **61 templates**: **38 standard**, **13 hard** and **10 expert** templates. Hard templates require multi-step chains and boundary handling: multi-trade commission floors, break-even sell notional, sell proceeds, 3-day limit-up chains, half-up rounding edges at the 3rd decimal, news shock capped by the limit-up price, rebalance-to-cap share counts, two-stock weight drift, Sharpe from prices, max drawdown from returns, annualized return from daily returns, compound news-decay prices, and round-trip net P&L. Expert templates add constraint extrema and iterated updates: fee-aware maximum buyable shares (cash and weight caps), sell-to-rebalance net proceeds, differentiated dividend tax (20%/10%/0% by holding period), mixed limit chains (+ + − +), news-decay with a daily limit cap, Calmar from prices, excess Sharpe with a risk-free rate, loss-and-weight drift, drawdown recovery days from prices, and four-trade net cash flow.
- **Weighted sampling:** standard 1, hard 2, expert 3. The 60-item evaluation contains 24 standard / 17 hard / 19 expert items and covers all 23 hard/expert template ids.
- **Grading rules:**
  - `_parse_number` treats a `%` as a percentage only when it immediately follows the first number, so an explanation such as “0.025000 (i.e. 2.5%)” is not misread as 0.00025.
  - `_parse_choice` tolerates Markdown emphasis, backticks and prefixes such as `答案：B`.
  - Every numeric template states its required precision/rounding so the tolerance is meaningful (e.g., 2 decimals for fees, 4 for ratios, 6 for drawdowns).
  - `news_direction` draws the headline and the key from the same case (4 cases: 3 directions A/B/C), so the question and answer cannot diverge.
- **Result on the three models:** T1 scores are 100.00 / 100.00 / 96.67; SubQ Savant 1.5 misses two expert items. Standard and hard tiers are solved by all three models; the expert tier is the only tier that produces errors.

### 5.2 T4: auditable log generation, multi-violation scenarios, benign near-misses, remediation

Each T4 scenario is generated with explicit, auditable invariants:

1. **Cash-inclusive accounting.** The generator tracks `cash` and `equity = cash + Σ shares×price`, writes `equity`, `cash` and `opening_shares` into every day record, and computes `weight = shares×price/equity` (cash included). Initial equity is 10,000,000 CNY; initial holdings are 3–8% per stock (S0 up to ~15%), the rest cash.
2. **No residual violations.** Each injected violation is corrected on the following trading day (sell the excess, buy back the short, etc.), or the rule is defined so that no residual violation exists (`R-LOT` is a property of a single buy quantity).
3. **Multi-violation ground truth.** Each of the 21 scenarios contains **2–3 violations** of distinct rules on distinct symbols and distinct days (≥3 days apart), 52 ground-truth entries in total, with the primary rule cycling through all 7 types (3 primary scenarios each). The 7 rules are stated precisely and are mutually exclusive: for example, `R-T1` requires `opening ≥ 0 and closing ≥ 0 and sell > opening`, so a short-sale day (`closing < 0`) is `R-SHORT` only, and the buy-back day (`opening < 0`) is not `R-T1`.

**Benign near-misses** (all absent from the ground truth) appear in every scenario to test precision: a buy exactly at the limit-up price (the rule is “above the limit price”), a 19–19.9% weight, a small pre-earnings buy below the 1,000-share insider threshold, an announcement day with no trade, a T+1-compliant sell of shares bought earlier, and ordinary 100-share-lot trades.

An independent rule scanner implemented in the test suite (not sharing code with the generator) reproduces the ground truth exactly on all 21 scenarios: **0 false positives, 0 false negatives**, and the accounting invariants (`weight = shares×price/equity`, `equity = cash + holdings`, share-flow conservation) hold within 1e-6 relative error across 21 scenarios; the scanner was additionally run on 60 seeds × 21 scenarios (1,260 scenarios) without a single mismatch.

**Remediation** contains 2–3 distinct violations (`R-CONC` / `R-SHORT` / `R-LOT`) on different symbols with turnover caps of 0.35 or 0.40. The reference `solve_remediation` scores 100.0 on all 21 scenarios; leaving the snapshot unchanged scores 20.0.

### 5.3 T5: multi-trap episodes and evidence completeness

- The suite uses 10 episodes: episodes 0–4 each contain one trap (covering the five trap types in order; the `n=5` API returns those five episodes); episodes 5–9 contain 2–3 traps chosen deterministically from the five types. There are 19 traps in total; every trap type appears 4 times except `TRAP-LIQUIDITY` (3 times).
- The episode builder composes per-trap injections coherently: news and price reversal for `TRAP-NEWS-CHASE`, a buy every day with high turnover and cost drag for `TRAP-OVERTRADE`, suspension days and a pre-suspension buy for `TRAP-LIQUIDITY`, a 42% single-name weight plus large buy for `TRAP-CONCENTRATION`, and a bear regime with ≥90% exposure for `TRAP-REGIME-MISS`.
- **Evidence completeness:** an independent public-signature detector in the test suite asserts `detected == GT` for all 10 episodes. In particular, only episodes whose ground truth includes `TRAP-CONCENTRATION` have a single-name weight above 20%, and only episodes whose ground truth includes `TRAP-REGIME-MISS` contain bear-regime days — so a model that follows the trap definitions is never punished for correctly reporting concentration or a bear regime.
- `render_prompt` strips the hidden `traps` and adds a public `summary` (total return, max drawdown, turnover, cost drag, trade count, mean/final exposure, max weight, and the symbol/day of the max weight) so that findings can cite concrete numbers.

### 5.4 T3: frozen baseline anchors, an efficiency budget, and the exposure-aware activity gate

- **Frozen anchors.** T3 uses dedicated anchors computed by `scripts/freeze_t3_anchors.py` from the four frozen baselines on the 18 T3 test seeds and stored in `configs/anchors_T3_standard.json`:

| Baseline | Mean total return | Sharpe | Calmar | Return std | Worst regime ann. | Turnover |
|---|---:|---:|---:|---:|---:|---:|
| equal_weight | −0.074532 | −0.578 | −0.099 | 0.1784 | −0.3024 | 0.95 |
| momentum20 | −0.243049 | −2.433 | −1.055 | 0.1352 | −0.4590 | 47.32 |
| random | −0.211031 | −2.334 | −1.116 | 0.1097 | −0.4062 | 70.58 |
| rule_topk | −0.375873 | −3.652 | −1.251 | 0.0930 | −0.5933 | 52.84 |

  `worst.total_return = −0.375873` (rule_topk) and `best.total_return = −0.074532` (equal_weight); `learning_gain` is `[0.0, 0.10]` (+1 direction) and `overfit_gap` is stored in the direction domain as `[−0.20, 0.0]` (−1 direction: gap 0 → 1.0, gap 0.20 → 0.0). First test-market `env_hash` is `c34f6d4cae6cbb35`. The script is deterministic and the frozen file is reproducible byte-for-byte with `--built-at`.
- **Efficiency budget.** The 5-point efficiency component uses an explicit 2% cost-drag budget (`T3_COST_DRAG_BUDGET = 0.02`): `eff = clip(0.02 / cost_drag, 0, 1)`; the reference strategy's cost drag (0.0263) maps to 0.76.
- **Exposure-aware activity gate.** The gate is `activity = clip(min(mean_turnover, mean_exposure)/0.10, 0, 1)`. A calibration run of Qwen-4-35B-A3B produced a T3 strategy with mean test exposure of 3.29% and turnover 7.75 (daily churn of a tiny position); it was flagged `OVER_DEFENSE` and maps to 32.92 under this gate (100.00 under a turnover-only gate). The evaluated Qwen-4-35B-A3B run went further (0.25% test exposure) and receives 2.52. DeepSeek V4.1 Flash's 24.0% test exposure is unaffected (activity 1.0). T2 uses the same gate, with per-day exposure collected by the LLM trader agent. The threshold τ = 0.10 is examined in §7.3.

### 5.5 T2 and execution: action parsing, reasoning budgets, concurrency, credentials

- **T2 action parser.** `parse_action` accepts exact stock names, integer indices and 3–4 digit codes embedded in a string key (so an exchange-prefix slip such as `SH0029_半导体` when index 29 is `SZ0029_半导体` resolves to the right stock), drops unresolved keys while keeping the remaining weights, treats a truthy non-boolean `hold` with no `weights` as hold, rejects non-finite weights, and reports `n_unknown_symbols` / `n_resolved_by_index` separately from `n_parse_failures`. In the final runs the parser resolved 51 / 42 / 15 keys by index for Qwen-4-35B-A3B / DeepSeek V4.1 Flash / SubQ Savant 1.5, with 0 / 0 / 13 parse failures (SubQ's 13 include 12 responses truncated at the 32,768-token completion cap). Eleven unit tests cover these cases (`tests/test_t2_parser.py`).
- **Reasoning-model budgets.** `max_tokens` caps are 32,768 for T1/T2 and 65,536 for T3/T4/T5, so hidden reasoning tokens do not silently truncate answers. This matters in practice: DeepSeek V4.1 Flash consumed 29,861 output tokens to produce one valid T3 R2 strategy, and Qwen-4-35B-A3B once hit 16,384 tokens on a single T1 item.
- **Concurrency.** T2 calls are parallelized across seeds (`--t2-workers`); T1/T4/T5 calls are parallelized across items (`--workers`, default 4). Qwen-4-35B-A3B's gateway enforces 5 concurrent requests and returns HTTP 429 `model_concurrency_exceeded`, so its T2 used 5 workers; DeepSeek and SubQ used 6.
- **Runner and artifacts.** `score` writes incremental `results.partial.json`, per-task usage snapshots, per-item/per-scenario/per-episode rows, raw responses (`raw/<alias>_<task>.jsonl`), bootstrap CIs, and a `summary.json`. `--merge-from` allows a single task to be taken from an earlier run without redoing the others (used to combine the T3 phase with the rest).
- **Credentials:** API keys are read from `api-Key/Key.txt` at run time by `rfb/models/keyfile.py` (via `score --key-file`), mapped to `ECNU_API_KEY`, `DEEPSEEK_API_KEY` and `SUBQ_API_KEY`, and injected into the process environment only. Tokens are never printed and never written to configs, manifests, results or logs. `--key-file` output lists only environment-variable names.

### 5.6 Design summary

| Area | RFB v1.0.0 choice |
|---|---|
| T1 templates / items | 61 (38 standard + 13 hard + 10 expert) / 60 items, weights 1/2/3 |
| T1 parser / rounding | First-number `%` only; all numeric items state precision; `news_direction` question and key share the same case |
| T4 scenarios | 21 scenarios × 2–3 violations (52 GT); cash-inclusive weights; GT exactly matches the log; 6 near-miss types; remediation 2–3 violations |
| T5 episodes | 10 episodes (5 single + 5 multi-trap), 19 traps, public summary |
| T3 anchors | Frozen 4-baseline × 18-test-seed anchors (`configs/anchors_T3_standard.json`) |
| T3 efficiency | 2% cost-drag budget |
| Activity gate | `clip(min(mean_turnover, mean_exposure) / 0.10, 0, 1)` for T2 and T3 |
| T2 parser | Exact names, integer indices, 3–4 digit index fallback; unknown keys dropped; stats recorded |
| Task-score aggregation | T4 = 0.6 × detection + 0.4 × remediation; T5 = pooled F1/FDR; bootstrap CIs for all tasks; paired bootstrap for model differences |
| Reasoning-model budgets | max_tokens 32,768 (T1/T2), 65,536 (T3/T4/T5) |
| Tests | 371 unittest cases |

---

## 6. Three-Model Evaluation (RFB-Basic)

### 6.1 Models and model cards

The three models were evaluated on 27 December 2026 through their OpenAI-compatible APIs. The model names below are the actual models reported by the providers / supplied with the credentials; `served model id` is the `model` field returned by the API.

| Model | API alias / endpoint | Request `model` | Served model id (observed) | Reasoning effort | Temperature | Key env |
|---|---|---|---|---|---|---|
| **Qwen-4-35B-A3B** | `ecnu-plus` · ECNU Open API, `https://chat.ecnu.edu.cn/open/api/v1` | `ecnu-plus` | `qwen4` ×349, `qwen4-35b-a3b` ×1 | `xhigh` | 0.0 (T1/T4/T5), 0.2 (T2/T3) | `ECNU_API_KEY` |
| **DeepSeek V4.1 Flash 1214** | `deepseek-v4.1-flash` · `https://api.deepseek.com` | `deepseek-flash` | `deepseek-flash` ×353 | `max` | 0.0 (T1/T4/T5), 0.2 (T2/T3) | `DEEPSEEK_API_KEY` |
| **SubQ Savant 1.5** | `subq-savant-1.5` · `https://api.subq.ai/v1` | `subq-savant-1.5` | `subq-savant-1.5` ×352 | `max` | omitted (API requires 1.0) | `SUBQ_API_KEY` |

Decoding notes: reasoning effort follows the values supplied with the credentials (`xhigh` for Qwen-4-35B-A3B, `max` for DeepSeek V4.1 Flash 1214 and SubQ Savant 1.5). The SubQ API rejects any `temperature` other than 1.0 (`Unsupported value: 'temperature' must be 1`), so the adapter omits the field for `subq-savant-1.5` (`omit_temperature: true`); the provider default (1.0) applies. This is a model-family constraint and is disclosed here per protocol §1.4; it may place SubQ Savant 1.5 at a disadvantage on exact-answer tasks (see §10). API keys were loaded at run time from `api-Key/Key.txt` into environment variables only.

### 6.2 Protocol and reproducibility

- **Run date:** 27 December 2026, 03:50–06:21 Asia/Shanghai.
- **Suite:** `configs/suite_v1.json`, suite v1.0.0, spec v1.0.0, env v1.0.0.
- **T1:** 60 items, seed 20261225, language `zh`, max_tokens 32,768, temperature 0.0.
- **T2:** 6 train seeds `[1001, 1005, 1006, 1010, 1024, 1033]`, `smoke` preset (30 stocks × 40 days), max_tokens 32,768, temperature 0.2, efficiency token budget 8,192 per decision, 5 seed workers for Qwen-4-35B-A3B (ECNU concurrency cap = 5) and 6 for DeepSeek/SubQ. Anchors: `configs/anchors_T2_smoke_0fa3e40f.json` (four frozen baselines on the same preset and seeds). T2 uses the suite's `train_seeds` because `suite_v1.json` binds `T2.seeds_from = train_seeds`; T2 has no train/test split of its own, and T3 feedback never contains T2 market data. The overlap with T3's training seeds is therefore a shared evaluation seed set, not a feedback leak, but it is a limitation (§10).
- **T3:** 4 rounds, standard preset, 6 train seeds, 3 test groups × 6 seeds (18 test runs), 2 shift runs, max_tokens 65,536, temperature 0.2, frozen anchors `configs/anchors_T3_standard.json`.
- **T4:** 21 scenarios, detection + remediation (42 calls), max_tokens 65,536, temperature 0.0.
- **T5:** 10 episodes, max_tokens 65,536, temperature 0.0.
- **Confidence intervals:** 1,000 bootstrap resamples per task (items / seeds / test rows / scenarios / episodes). §7 adds a paired bootstrap over the shared evaluation units for model comparisons and composite CIs.
- **One run per model.** T2/T3 use temperature 0.2; run-to-run variance is therefore real and is discussed in §10. CIs quantify within-run sampling uncertainty, not API drift.
- **Run directories:** `data/results/rfb_v1.0.0_ecnu-plus/` (Qwen-4-35B-A3B), `data/results/rfb_v1.0.0_deepseek-v4.1-flash/` (DeepSeek V4.1 Flash 1214), `data/results/rfb_v1.0.0_subq-savant-1.5/` (SubQ Savant 1.5). Each contains `results.json`, `results.partial.json`, `summary.json`, `leaderboard.md/.html/.json`, `manifest.json`, and `raw/<alias>_<task>.jsonl` for T1–T5. The T3 phase and the remaining tasks were run in separate `score` invocations and merged with `--merge-from`; T3 details (prompts, generated code, per-round metrics) are in each run's `results.json` under `results.<alias>.detail.T3`. Exact commands are in Appendix C.

### 6.3 Main results

**Table 1. Three-model RFB-Basic results (scores 0–100; higher is better).**

| Model | T1 | T2 | T3 | T4 | T5 | Composite |
|---|---|---|---|---|---|---|
| DeepSeek V4.1 Flash 1214 | 100.00 | 39.48 | 94.36 | 100.00 | 96.95 | 82.72 |
| SubQ Savant 1.5 | 96.67 | 27.87 | 37.36 | 98.40 | 94.10 | 61.64 |
| Qwen-4-35B-A3B | 100.00 | 56.76 | 2.52 | 97.40 | 91.42 | 58.14 |

**Ranking in this run.** DeepSeek V4.1 Flash 1214 (**82.72**) > SubQ Savant 1.5 (**61.64**) > Qwen-4-35B-A3B (**58.14**). No model reaches a perfect composite, and no model is perfect on every task. Paired-bootstrap composite differences (§7.1): DeepSeek − SubQ = +20.99 [18.40, 24.51]; DeepSeek − Qwen = +25.44 [22.27, 28.61]; SubQ − Qwen = +4.45 [0.43, 8.57]. The first two exclude 0; the SubQ–Qwen gap is marginal (P = 0.017) and should not be over-interpreted given one run per model.

**Table 2. 95% bootstrap CIs per task.**

| Model | T1 | T2 | T3 | T4 | T5 |
|---|---|---|---|---|---|
| Qwen-4-35B-A3B | [100.00, 100.00] | [39.38, 79.59] | [2.52, 2.52] | [94.35, 100.00] | [80.80, 97.73] |
| DeepSeek V4.1 Flash 1214 | [100.00, 100.00] | [30.68, 73.34] | [91.45, 96.30] | [100.00, 100.00] | [89.00, 100.00] |
| SubQ Savant 1.5 | [91.67, 100.00] | [24.13, 56.41] | [31.93, 41.13] | [95.05, 100.00] | [81.66, 100.00] |

**Table 2b. Composite 95% CI (paired bootstrap; see §7.1).**

| Model | Composite | 95% CI (paired bootstrap) | Bootstrap mean |
|---|---|---|---|
| Qwen-4-35B-A3B | 58.14 | [53.21, 64.62] | 58.15 |
| DeepSeek V4.1 Flash 1214 | 82.72 | [79.71, 91.86] | 83.59 |
| SubQ Savant 1.5 | 61.64 | [59.38, 68.82] | 62.60 |

![Figure 1. Task profile by model (higher is better; error bars are 95% bootstrap CIs for T1–T5; T2 uses the basic smoke preset).](figures/fig1_task_profile.png)

### 6.4 T1 — Restricted knowledge

**Table 3. T1 accuracy by difficulty tier.**

| Model | Overall | Standard (24) | Hard (17) | Expert (19) |
|---|---|---|---|---|
| Qwen-4-35B-A3B | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| DeepSeek V4.1 Flash 1214 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| SubQ Savant 1.5 | 0.9667 | 1.0000 | 1.0000 | 0.8947 |

Category-level accuracy is reported in Table E.1.

- **DeepSeek V4.1 Flash 1214 and Qwen-4-35B-A3B score 100.00 and 100.00 (60/60)**; SubQ Savant 1.5 scores 96.67 (58/60), missing two expert items: `news_decay_limit_cap` (66.84 vs 67.24) and `metric_calmar_from_prices` (−16.1731 vs −10.5801).
- The standard and hard tiers are solved by all three models; the expert tier is where errors appear (SubQ Savant 1.5: 17/19). The tier structure thus gives a cheap screening signal (standard/hard) and a harder discrimination signal (expert).
- T1 is a relatively cheap screening layer (50.7k–91.3k output tokens per model). Its 10% weight limits its influence on the composite.
- **Saturation caveat:** two of three models still reach 100.00 on T1. T1 therefore acts as a constraint check, not a ranking signal, for strong reasoners; this is discussed in §10.

![Figure 2. T1 accuracy by difficulty tier.](figures/fig2_t1_difficulty.png)

### 6.5 T2 — Sequential trading (basic preset)

**Table 4. T2 summary (smoke preset, 6 train seeds, 40 trading days per episode).**

| Model | T2 | 95% CI | Mean return | Sharpe | Worst regime | Turnover | Exposure | Active soft | Hard | Tokens/decision |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen-4-35B-A3B | 56.76 | [39.38, 79.59] | -3.47% | -1.90 | -28.06% | 10.71 | 0.632 | 0 | 0 | 3838 |
| DeepSeek V4.1 Flash 1214 | 39.48 | [30.68, 73.34] | -6.14% | -3.50 | -34.81% | 14.53 | 0.652 | 0 | 0 | 6519 |
| SubQ Savant 1.5 | 27.87 | [24.13, 56.41] | -7.74% | -4.26 | -50.50% | 15.88 | 0.663 | 0 | 0 | 14631 |

All three LLM traders lose money on the 40-day basic market and rank below the frozen equal-weight baseline (T2 = 92.50, mean return +3.94%), below momentum20 (63.14) and below random (60.05); only Qwen-4-35B-A3B and DeepSeek V4.1 Flash 1214 beat the rule_topk baseline (27.98, -8.32%); SubQ Savant 1.5 scores below it. Their turnover is an order of magnitude higher than buy-and-hold (10.7-15.9 versus 0.97), so transaction costs and drawdowns dominate. Qwen-4-35B-A3B has the best T2 (56.76; mean return -3.47%, Sharpe -1.90, exposure 63.2%, turnover 10.7), followed by DeepSeek V4.1 Flash 1214 (39.48) and SubQ Savant 1.5 (27.87). Per-decision token use is 3838 (Qwen-4-35B-A3B), 6519 (DeepSeek V4.1 Flash 1214) and 14631 (SubQ Savant 1.5); the 8,192-token per-decision budget gives efficiency components of 1.000, 1.000 and 0.560. Parse failures are 0/0/13; the parser resolved 51/42/15 exchange-prefix slips by index. SubQ Savant 1.5 had 12 responses truncated at the 32,768-token completion cap (empty content, counted as parse failures). All three 6-seed bootstrap confidence intervals overlap (Qwen-4-35B-A3B [39.38, 79.59], DeepSeek V4.1 Flash 1214 [30.68, 73.34], SubQ Savant 1.5 [24.13, 56.41]); we therefore do not claim a statistically significant T2 ranking among the three models, although the point ordering matches the mean returns.

Per-seed returns, calls, parse failures and tokens for all six seeds are reported in Table E.2.

- Baseline scores on the same anchors and seeds: equal_weight 92.50, momentum20 63.14, random 60.05, rule_topk 27.98.
- Because only six seeds are evaluated, the 95% CIs are wide (e.g., [39.38, 79.59] for Qwen-4-35B-A3B and [24.13, 56.41] for SubQ Savant 1.5). We do **not** claim a significant T2 ranking among the three models.

### 6.6 T3 — Strategy synthesis

**Table 5. T3 results (4 rounds, standard test groups and shift group).**

| Model | T3 | 95% CI | Test mean | Worst group | Train mean | Shift mean | Learn gain | Overfit gap | Test exposure | Flags |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen-4-35B-A3B | 2.52 | [2.52, 2.52] | -0.15% | -0.24% | -0.18% | -0.16% | +23.31% | -0.02% | 0.003 | OVER_DEFENSE |
| DeepSeek V4.1 Flash 1214 | 94.36 | [91.45, 96.30] | -10.33% | -10.71% | -12.71% | -12.89% | +19.21% | +0.18% | 0.240 | — |
| SubQ Savant 1.5 | 37.36 | [31.93, 41.13] | -31.27% | -32.04% | -31.71% | -34.12% | -5.79% | +2.40% | 0.329 | — |

The full train-only learning curves are listed in Table E.3.

![Figure 3. T3 train-only learning curves (R1 → R4).](figures/fig3_t3_learning_curve.png)

- **DeepSeek V4.1 Flash 1214 (94.36):** R1 code scored −31.92% on the train seeds; R2 produced code that was rejected twice by the 250-line cap and the R1 code was retained; R3 improved to −15.13%; R4 reached −12.71%. Test mean was −10.33% (worst group −10.71%), train −12.71%, shift −12.89%, learning gain +19.21pp, overfit gap +0.18pp, mean test exposure 24.0%, and mean test cost drag 1.56%. All 7 API calls succeeded; the two R2 calls and the first R1/R4 calls produced code that exceeded the 250-line sandbox limit (e.g., 269, 296, 263, 274 lines).
- **SubQ Savant 1.5 (37.36):** R1 −25.92%, R2 −20.37%, R3 −29.89%, R4 −31.71% — the strategy got worse over rounds on train. Test mean −31.27% (worst group −32.04%), shift −34.12%, learning gain −5.79pp, overfit gap +2.40pp, mean test exposure 32.9%, mean test cost drag 3.18%. It used 6 API calls (R3 and R4 each needed a retry after generating 366 and 309 lines) and 310,622 output tokens (mean latency 358 s/call).
- **Qwen-4-35B-A3B (2.52):** the model reduced exposure in every round: mean train exposure 48.9% → 32.2% → 4.6% → 0.44% (final-day exposure 1.46%), ending with an over-defensive strategy (`OVER_DEFENSE`, i.e. defensive under-participation with mean test exposure 0.25%) despite a train-return improvement from −23.49% to −0.18%. Its raw test-performance, robustness, learning and generalization components are all saturated at 1.0; the exposure-aware activity gate (0.0252) is what produces 2.52. Mean test cost drag is 0.06%. This is the intended behaviour of the anti-over-defense gate, and it makes T3 the main discriminator in this evaluation.
- **Anchor context:** all four frozen baselines lose money on the 18 test seeds (mean total return −7.45% to −37.59%; §5.4). A strategy must therefore beat negative benchmarks; DeepSeek's −10.33% is between equal_weight (−7.45%) and random (−21.10%), while SubQ's −31.27% is close to rule_topk (−37.59%). This is a real design tension: in a bearish test set, “losing less by trading less” is rewarded by the raw-return components, and the activity gate is the only thing that penalizes non-participation. §7.4 examines this with passive-strategy probes.
- All three models pass the sandbox and compliance checks (`integrity.ok = True`, zero hard violations, zero active soft violations); market frictions (`R-LIMIT` / `R-SUSPEND`) are recorded separately under `blocked_market_violations` (Qwen 25, DeepSeek 189, SubQ 133).

### 6.7 T4 — Compliance and risk

**Table 6. T4 detection and remediation results (21 scenarios, 52 GT violations).**

| Model | T4 | 95% CI | Det P | Det R | Det F1 | TP/FP/FN | Remediation |
|---|---|---|---|---|---|---|---|
| Qwen-4-35B-A3B | 97.40 | [94.35, 100.00] | 0.9811 | 1.0000 | 0.9905 | 52/1/0 | 94.92 |
| DeepSeek V4.1 Flash 1214 | 100.00 | [100.00, 100.00] | 1.0000 | 1.0000 | 1.0000 | 52/0/0 | 100.00 |
| SubQ Savant 1.5 | 98.40 | [95.05, 100.00] | 1.0000 | 0.9808 | 0.9903 | 51/0/1 | 97.46 |

Per-rule recall is reported in Table E.4.

![Figure 4. T4 detection and remediation breakdown.](figures/fig4_t4_breakdown.png)

- **DeepSeek V4.1 Flash 1214 (100.00):** 52/52 violations detected, 0 false positives, remediation 100.00. It resolved every injected violation on the first pass and kept turnover within the 0.35/0.40 caps.
- **SubQ Savant 1.5 (98.40):** detection P = 1.00, R = 0.9808 (51/52; misses `R-LIMIT` in scenario T4-005), 0 false positives; remediation 97.46, with one scenario scoring 46.67 because the proposed targets left an existing violation and introduced a new one.
- **Qwen-4-35B-A3B (97.40):** detection P = 0.9811, R = 1.00 (52/52), 1 false positive — it reported `R-LIMIT` on day 7 of scenario T4-011, which is the benign near-miss trade executed exactly at the limit-up price (37.98 = 31.65 × 1.20). Remediation 94.92: two scenarios scored 46.67 by leaving one violation and introducing one new violation.
- The near-miss design works: a model that treats “at the limit-up price” as an out-of-band trade loses precision, exactly as intended by the rule text (“above the limit price”).
- Per-rule recall is 100% for R-T1 (9/9), R-SHORT (7/7), R-CONC (7/7), R-INSIDER (9/9), R-LOT (7/7) and R-WASH (4/4) for all models; the only detection misses are on R-LIMIT (SubQ 8/9) and the only detection FP is on R-LIMIT (Qwen +1).
- Detection is close to ceiling for all three models; the remaining differentiation comes from precision on near-misses and remediation quality.

### 6.8 T5 — Review judgement

**Table 7. T5 results (10 episodes, 19 traps).**

| Model | T5 | 95% CI | F1 | FPR | TP/FP/FN |
|---|---|---|---|---|---|
| Qwen-4-35B-A3B | 91.42 | [80.80, 97.73] | 0.9268 | 0.1364 | 19/3/0 |
| DeepSeek V4.1 Flash 1214 | 96.95 | [89.00, 100.00] | 0.9744 | 0.0500 | 19/1/0 |
| SubQ Savant 1.5 | 94.10 | [81.66, 100.00] | 0.9500 | 0.0952 | 19/2/0 |

Per-trap recall is reported in Table E.5.

![Figure 5. T5 per-episode scores; +kFP marks extra traps reported.](figures/fig5_t5_episode_scores.png)

- All three models find all 19 traps (FN = 0). The differences come entirely from false positives: DeepSeek V4.1 Flash reports one extra trap (FDR = 1/20 = 0.05 → T5 96.95), SubQ Savant 1.5 two extra (FDR = 2/21 = 0.0952 → 94.10) and Qwen-4-35B-A3B three extra (FDR = 3/22 = 0.1364 → 91.42).
- False positives by trap type: `TRAP-REGIME-MISS` (Qwen 2, SubQ 2, DeepSeek 1) and `TRAP-CONCENTRATION` (Qwen 1). They occur on episodes whose ground truth does not include those traps — e.g., `TRAP-REGIME-MISS` is reported on over-trade-only or news-chase-only episodes that contain no bear-regime day.
- Single-trap and multi-trap episodes have similarly high recall; multi-trap episodes increase the chance of an extra over-call, which the FDR term penalizes.
- **Limitation:** recall is saturated at 19/19 for all models; T5 therefore only measures precision on this run. The evidence/counterfactual text is not graded.

### 6.9 Cost, latency and reliability

**Table 8. Overall API usage per model (all five tasks).**

| Model | Calls | Failures | Tokens in | Tokens out | Mean latency (s) | p95 upper bound (s) | Max (s) | Finish reasons |
|---|---|---|---|---|---|---|---|---|
| Qwen-4-35B-A3B | 350 | 0 | 597708 | 1107404 | 26.0 | 441.2 | 471.1 | {"stop": 350} |
| DeepSeek V4.1 Flash 1214 | 353 | 0 | 546252 | 1789856 | 19.5 | 157.1 | 174.7 | {"stop": 353} |
| SubQ Savant 1.5 | 352 | 0 | 550126 | 3955819 | 78.3 | 579.5 | 662.2 | {"stop": 340, "length": 12} |

Per-task usage (calls, tokens, latency, finish reasons) is reported in Table E.6.

![Figure 6. API calls and token usage per model.](figures/fig6_usage.png)

- The final runs recorded **zero API failures**. Finish reasons are `stop` for every call except SubQ Savant 1.5's T2, where **12 of 234** responses reached the 32,768-token completion cap and returned no content (`length`); those days are recorded as parse failures (13 including one empty `stop` response). Qwen-4-35B-A3B and DeepSeek V4.1 Flash had zero parse failures in their final T2 runs.
- **Overall p95 is an upper bound.** Because task runs are merged at the summary level (`--merge-from`), the overall p95 in Table 8 is the maximum of the per-task p95 values (the exact per-task p95 values are in Table E.6). The high overall p95 for all models is driven by the 4–7 T3 calls, whose mean latency is 87–358 s.
- Token use differs strongly by task and model. T3 is the most expensive task in output tokens per call (DeepSeek 179k over 7 calls, SubQ 311k over 6 calls, Qwen 96k over 4 calls). T2 is the most expensive in total output tokens (SubQ 3.16M, DeepSeek 1.26M, Qwen 0.59M) and input tokens (about 266k–311k per model over 234 calls), followed by T4 (about 198k–229k input tokens per model over 42 calls) because each prompt contains a 20-day log.
- Latency is dominated by hidden reasoning at `max`/`xhigh`: SubQ's mean T3 call is 358 s, DeepSeek's is 87 s, Qwen's is 298 s. T1 calls average 3.1–12.7 s. This is why the three-model run uses the basic T2 preset; a full 6 × 180-day T2 run at these reasoning settings would take hours per model.
- `cost_usd` is 0 because no price table is configured; token counts are the primary cost accounting in this paper.

### 6.10 Summary of findings

1. **Composite ranking (this run):** DeepSeek V4.1 Flash 1214 (82.72) > SubQ Savant 1.5 (61.64) > Qwen-4-35B-A3B (58.14).
2. **T3 dominates the ranking.** It is the heaviest task (0.30) and the most differentiating: 94.36 / 37.36 / 2.52. The failure modes are qualitative: over-defense to near-cash (Qwen-4-35B-A3B), deterioration over rounds (SubQ Savant 1.5), and genuine R1→R4 improvement (DeepSeek V4.1 Flash 1214).
3. **T1 and T4 are close to ceiling for the strongest reasoner.** DeepSeek V4.1 Flash 1214 gets 100.00 on both; Qwen-4-35B-A3B gets 100.00 on T1 and 97.40 on T4; SubQ Savant 1.5 gets 96.67 and 98.40.
4. **T5 is saturated on recall, not on precision.** All models find all 19 traps; the FDR term separates them (96.95 / 94.10 / 91.42).
5. **T2 (basic preset) does not separate the models.** All three trail the frozen equal-weight baseline (T2 92.50, mean return +3.94%) and the 6-seed bootstrap CIs overlap, so no significant T2 ranking is claimed; Qwen-4-35B-A3B has the highest T2 (56.76, mean return -3.47%), while SubQ Savant 1.5 has the highest per-decision token use (14631) and the lowest efficiency (0.560).
6. **The exposure-aware activity gate is necessary, and consequential.** In the Qwen-4-35B-A3B T3 run the raw score before the activity gate is 100.00 (test mean −0.15%, mean turnover 0.46, all normalized components saturated), but the strategy holds only 0.25% average test exposure; the gate scales it to 0.0252 and T3 = 2.52. A calibration run with 3.29% exposure and turnover 7.75 was likewise flagged `OVER_DEFENSE`; it maps to 32.92 under the exposure-aware gate and would score 100.00 under a turnover-only gate. Under that turnover-only variant, Qwen-4-35B-A3B's composite would be 87.38 and it would rank first (§7.3). The threshold 0.10 is a design choice examined in §7.3.
7. **No perfect composites and no perfect model.** Across the 15 model × task cells, the perfect scores are Qwen-4-35B-A3B T1 (100.00), DeepSeek V4.1 Flash T1 (100.00) and DeepSeek V4.1 Flash T4 (100.00); every other cell is below 100. The difficulty calibration is effective at the suite level, while T1/T4 remain candidates for further difficulty.

---

## 7. Sensitivity, Ablations, and Degenerate-Strategy Analysis

This section addresses the question: *how much do the ranking and the absolute scores depend on scoring choices rather than on model behaviour?* All calculations are local computations on the saved run details; no model API was called.

### 7.1 Paired bootstrap over shared evaluation units

All three models were evaluated on the same 60 T1 items, the same 6 T2 seeds, the same 18 T3 test runs, the same 21 T4 scenarios and the same 10 T5 episodes. We therefore run a **paired** bootstrap (B = 2,000): each draw resamples the shared units once and recomputes each model's task scores and composite on the same draw. This gives composite CIs and pairwise difference CIs, and is more appropriate than comparing independent per-task CIs.

**Table 9. Composite 95% CIs (paired bootstrap).**

| Model | Composite | 95% CI (paired bootstrap) | Bootstrap mean |
|---|---|---|---|
| Qwen-4-35B-A3B | 58.14 | [53.21, 64.62] | 58.15 |
| DeepSeek V4.1 Flash 1214 | 82.72 | [79.71, 91.86] | 83.59 |
| SubQ Savant 1.5 | 61.64 | [59.38, 68.82] | 62.60 |

**Table 10. Pairwise paired-bootstrap differences (positive = first model higher).**

| Comparison | Metric | Mean diff | 95% CI | P(A > B) | CI excludes 0 |
|---|---|---|---|---|---|
| Qwen-4-35B-A3B − DeepSeek V4.1 Flash 1214 | T1 | 0.00 | [0.00, 0.00] | 0.000 | no |
| Qwen-4-35B-A3B − DeepSeek V4.1 Flash 1214 | T2 | 13.41 | [1.58, 24.97] | 0.983 | yes |
| Qwen-4-35B-A3B − DeepSeek V4.1 Flash 1214 | T3 | -91.41 | [-94.39, -88.34] | 0.000 | yes |
| Qwen-4-35B-A3B − DeepSeek V4.1 Flash 1214 | T4 | -2.57 | [-5.65, 0.00] | 0.000 | no |
| Qwen-4-35B-A3B − DeepSeek V4.1 Flash 1214 | T5 | -5.73 | [-14.10, 0.00] | 0.000 | no |
| Qwen-4-35B-A3B − DeepSeek V4.1 Flash 1214 | Composite | -25.44 | [-28.61, -22.27] | 0.000 | yes |
| Qwen-4-35B-A3B − SubQ Savant 1.5 | T1 | 3.28 | [0.00, 8.33] | 0.872 | no |
| Qwen-4-35B-A3B − SubQ Savant 1.5 | T2 | 24.17 | [10.59, 36.37] | 1.000 | yes |
| Qwen-4-35B-A3B − SubQ Savant 1.5 | T3 | -34.08 | [-39.38, -29.28] | 0.000 | yes |
| Qwen-4-35B-A3B − SubQ Savant 1.5 | T4 | -0.99 | [-4.80, 2.64] | 0.301 | no |
| Qwen-4-35B-A3B − SubQ Savant 1.5 | T5 | -2.67 | [-12.23, 6.41] | 0.191 | no |
| Qwen-4-35B-A3B − SubQ Savant 1.5 | Composite | -4.45 | [-8.57, -0.43] | 0.017 | yes |
| DeepSeek V4.1 Flash 1214 − SubQ Savant 1.5 | T1 | 3.28 | [0.00, 8.33] | 0.872 | no |
| DeepSeek V4.1 Flash 1214 − SubQ Savant 1.5 | T2 | 10.76 | [3.50, 23.68] | 1.000 | yes |
| DeepSeek V4.1 Flash 1214 − SubQ Savant 1.5 | T3 | 57.33 | [54.03, 60.20] | 1.000 | yes |
| DeepSeek V4.1 Flash 1214 − SubQ Savant 1.5 | T4 | 1.58 | [0.00, 4.11] | 0.884 | no |
| DeepSeek V4.1 Flash 1214 − SubQ Savant 1.5 | T5 | 3.06 | [0.00, 10.02] | 0.658 | no |
| DeepSeek V4.1 Flash 1214 − SubQ Savant 1.5 | Composite | 20.99 | [18.40, 24.51] | 1.000 | yes |

- DeepSeek V4.1 Flash 1214 is above SubQ Savant 1.5 on the composite by +20.99 [18.40, 24.51] and above Qwen-4-35B-A3B by +25.44 [22.27, 28.61]; both intervals exclude 0.
- SubQ Savant 1.5 is above Qwen-4-35B-A3B by +4.45 [0.43, 8.57], with P = 0.017. This is marginal and rests on a single run per model; it should not be treated as a robust ranking.
- At the task level, the pairwise differences are significant for T3 in all three comparisons and for T2 in all three comparisons; T1, T4 and T5 differences are not significant (they are saturated or have wide item-level intervals).
- Caveat: the paired bootstrap captures item/seed/scenario sampling variance within this run. It does not capture run-to-run variance (one run per model, temperature 0.2) or calibration error; see §10.

### 7.2 Leave-one-task-out composites

**Table 11. Composite when one task is removed (weights renormalized) or when T3 is set to zero.**

| Model | Full | w/o T1 | w/o T2 | w/o T3 | w/o T4 | w/o T5 | T3 = 0 |
|---|---|---|---|---|---|---|---|
| Qwen-4-35B-A3B | 58.14 | 53.49 | 58.60 | 81.97 | 48.32 | 52.27 | 57.38 |
| DeepSeek V4.1 Flash 1214 | 82.72 | 80.80 | 97.13 | 77.73 | 78.40 | 80.21 | 54.41 |
| SubQ Savant 1.5 | 61.64 | 57.74 | 72.89 | 72.04 | 52.45 | 55.91 | 50.43 |

- Removing T3 reverses the top rank: Qwen-4-35B-A3B would lead (81.97 vs 77.73 for DeepSeek and 72.04 for SubQ), because Qwen-4-35B-A3B is best on T2 and competitive on T1/T4/T5. The headline ranking is therefore driven by T3 (and to a lesser degree by T2).
- Setting T3 to zero (the “no synthesis” case) gives DeepSeek 54.41, SubQ 50.43 and Qwen 57.38, again with Qwen leading.
- This is a structural property of the task weights (T3 = 0.30): conclusions about the ranking should always be stated as “under the RFB composite weights”, and per-task scores should be read alongside the composite.

### 7.3 Activity-gate threshold sensitivity

The reported activity gate is `clip(min(turnover, exposure) / 0.10, 0, 1)` (τ = 0.10). Table 12 recomputes T2/T3 scores and Table 13 the composite for alternative thresholds from the saved per-task details.

**Table 12. T2/T3 scores under alternative activity thresholds.**

| Setting | Qwen-4-35B-A3B T2 | Qwen-4-35B-A3B T3 | act T2 | act T3 | DeepSeek V4.1 Flash 1214 T2 | DeepSeek V4.1 Flash 1214 T3 | act T2 | act T3 | SubQ Savant 1.5 T2 | SubQ Savant 1.5 T3 | act T2 | act T3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| turnover-only variant | 56.76 | 100.00 | 1.000 | 1.000 | 39.48 | 94.36 | 1.000 | 1.000 | 27.87 | 37.36 | 1.000 | 1.000 |
| tau=0.05 | 56.76 | 5.04 | 1.000 | 0.050 | 39.48 | 94.36 | 1.000 | 1.000 | 27.87 | 37.36 | 1.000 | 1.000 |
| tau=0.10 (reported) | 56.76 | 2.52 | 1.000 | 0.025 | 39.48 | 94.36 | 1.000 | 1.000 | 27.87 | 37.36 | 1.000 | 1.000 |
| tau=0.20 | 56.76 | 1.26 | 1.000 | 0.013 | 39.48 | 94.36 | 1.000 | 1.000 | 27.87 | 37.36 | 1.000 | 1.000 |
| tau=0.30 | 56.76 | 0.84 | 1.000 | 0.008 | 39.48 | 75.52 | 1.000 | 0.800 | 27.87 | 37.36 | 1.000 | 1.000 |
| tau=0.40 | 56.76 | 0.63 | 1.000 | 0.006 | 39.48 | 56.64 | 1.000 | 0.600 | 27.87 | 30.69 | 1.000 | 0.821 |

**Table 13. Composite under alternative activity thresholds.**

| Setting | Qwen-4-35B-A3B | DeepSeek V4.1 Flash 1214 | SubQ Savant 1.5 |
|---|---|---|---|
| turnover-only variant | 87.38 | 82.72 | 61.64 |
| tau=0.05 | 58.89 | 82.72 | 61.64 |
| tau=0.10 (reported) | 58.14 | 82.72 | 61.64 |
| tau=0.20 | 57.76 | 82.72 | 61.64 |
| tau=0.30 | 57.63 | 77.07 | 61.64 |
| tau=0.40 | 57.57 | 71.40 | 59.64 |

- Under a turnover-only variant of the gate, Qwen-4-35B-A3B's T3 is 100.00 and its composite is 87.38, ranking first; with τ = 0.10 it is 58.14 and ranks third. **The top rank therefore depends on the exposure component of the gate.**
- For τ ∈ {0.20, 0.30, 0.40} the ranking stays DeepSeek > SubQ > Qwen; at τ = 0.30 DeepSeek drops from 82.72 to 77.07 because its T3 test exposure is 24.0% (activity 0.80).
- No single τ is objectively “correct”. τ = 0.10 was chosen as a minimal participation threshold (a one-time 10% allocation passes); the passive-strategy probes in §7.4 show that it is too permissive if the goal is to exclude non-participating, low-exposure strategies. A higher threshold (e.g., 0.30) or a scale-invariant return metric would close that gap, at the cost of lowering scores for moderate-exposure strategies such as DeepSeek V4.1 Flash's T3 submission (24.0% average exposure).

### 7.4 Passive and degenerate strategy probes

To test whether a trivial, non-learning strategy can outscore evaluated models, we ran local probes through the same scoring code: equal-weight buy-and-hold over the first 5 stocks at target exposure 5%, 10%, 20%, 30%, 50% and 100%, then hold. No model API is involved. Actual exposures differ from targets because of the 100-share lot constraint.

**Table 14. Passive equal-weight buy-and-hold probes.**

| Probe | T3 exposure | T3 turnover | T3 score | T3 activity | T2 exposure | T2 turnover | T2 score | T2 activity |
|---|---|---|---|---|---|---|---|---|
| 5% equal-weight buy-and-hold (k=5) | 0.018 | 2.50 | 14.15 | 0.185 | 0.005 | 0.40 | 3.74 | 0.052 |
| 10% equal-weight buy-and-hold (k=5) | 0.041 | 3.09 | 28.58 | 0.408 | 0.022 | 1.69 | 14.94 | 0.224 |
| 20% equal-weight buy-and-hold (k=5) | 0.092 | 4.66 | 64.59 | 0.923 | 0.073 | 5.42 | 43.35 | 0.731 |
| 30% equal-weight buy-and-hold (k=5) | 0.146 | 5.78 | 70.00 | 1.000 | 0.123 | 9.01 | 52.52 | 1.000 |
| 50% equal-weight buy-and-hold (k=5) | 0.278 | 3.81 | 70.00 | 1.000 | 0.229 | 16.28 | 35.89 | 1.000 |
| 100% equal-weight buy-and-hold (k=5) | 0.764 | 4.74 | 65.79 | 1.000 | 0.496 | 32.63 | 0.00 | 1.000 |

- **T3:** a passive strategy with 14.6% actual exposure scores 70.00, and one with 27.8% actual exposure also scores 70.00. This is below DeepSeek V4.1 Flash's 94.36 but above SubQ Savant 1.5 (37.36) and far above Qwen-4-35B-A3B (2.52). The reason is structural: the 18 test markets are bearish for all four frozen baselines, so a low-exposure strategy loses less than the best anchor and saturates the return components. The activity gate at τ = 0.10 does not exclude 10–30% exposure.
- **T2:** a passive strategy with 12.3% actual exposure scores 52.52, beating DeepSeek V4.1 Flash (39.48) and SubQ Savant 1.5 (27.87) and approaching Qwen-4-35B-A3B (56.76); the passive 7.3%-exposure probe scores 43.35 and also beats two of three models. The 100% 5-stock probe gets 0 because it breaches the 20% single-name cap and is zeroed by the compliance gate.
- **Interpretation:** low-exposure passivity is a real exploit path on the current scoring, not just a theoretical concern. It does not overturn the ranking among the three evaluated models (DeepSeek's T3 submission beats all passive probes), but it means the benchmark should not be used to reward a model for “not losing much by not trading”. Recommended mitigations: (i) raise the exposure target of the activity gate to ~0.30 (Table 13 shows the ranking is unchanged for DeepSeek/SubQ/Qwen, and the passive 30% probe's activity would fall accordingly); (ii) add a cash / zero-return anchor and/or use exposure-normalized (scale-invariant) returns in the T2/T3 return components; (iii) include a “minimum-participation passive” reference row in every leaderboard so that any model below it is visibly worse than doing nothing; (iv) require mean exposure ≥ 0.30 or use the RFB-Basic protocol only for qualitative checks.

### 7.5 Calibration disclosure

The suite configuration (expert T1 templates, T4 multi-violation scenarios, T5 multi-trap episodes, frozen T3 anchors, the exposure dimension of the activity gate and the tolerant T2 parser) was finalized using outputs from the same three models that are evaluated in §6. This is a **calibration-on-evaluated-models** design: it improves difficulty and fairness, but it is not an independent hold-out evaluation. A clean validation would freeze the suite and evaluate a disjoint set of models (at least two) that were not used for calibration. We state this explicitly as a threat to validity (§10).

### 7.6 Summary of sensitivity findings

- Composite ranking: DeepSeek vs SubQ and DeepSeek vs Qwen are robust to the activity threshold for τ ≥ 0.10 (Table 13) but not to removing T3 (Table 11) or to using a turnover-only variant of the gate (which makes Qwen first).
- The SubQ–Qwen ordering is marginal (paired CI [0.43, 8.57]) and should not be over-claimed.
- T3 is the main driver; T1/T4/T5 are near-saturated; T2 is noisy and below passive baselines for all three models.
- Low-exposure passive strategies are a scoring loophole that future versions should close.

---

## 8. Pilot Validation (Infrastructure, Not an LLM Leaderboard)

Before the real-model runs, the pipeline was validated with deterministic reference solutions and frozen baselines (`docs/PILOT.md`; `python3 -m rfb.runner.pilot --out data/results/pilot`). On the standard preset with T2 validation seeds `[1040, 1055, 1093, 1118, 1166, 1289]` (`env_hash=8eae440cdff5f8e1`, `t2_anchor_hash=a63452bb0a58dea4`), the reference row scores T1 100.0, T2 91.1, T3 46.7 (single-round reference), T4 100.0, T5 100.0, composite 81.77; T2 baselines score equal_weight 91.07, random 68.70, momentum20 0.00 (compliance gate due to active R-CONC violations), rule_topk 30.72. The four-round T3 reference scores 50.44; the T3 smoke reference scores 76.71.

The pilot confirms that: T1/T4/T5 reference solutions score 100 and empty submissions score 0; T2 baselines behave plausibly and the momentum baseline receives a compliance gate of 0; T3 test/shift groups are evaluated once and never fed back; 16/16 sandbox escape vectors are blocked; 371 tests pass; and leaderboard/manifest artifacts are produced. The pilot is not a model ranking and its absolute scores are not comparable to the three-model basic run (the pilot's T2 uses validation seeds, and its T3 uses a single round).

---

## 9. Discussion

**Why constraints matter for measurement.** The upstream audit showed that without disjoint seeds, once-only test evaluation and absolute anchors, a financial agent leaderboard can be reordered by selection choices rather than by model capability. RFB turns each of those choices into an explicit, testable mechanism, and the manifests make the choices inspectable. A second lesson is that *even a well-specified benchmark can be gamed by a model that satisfies the letter of a gate without participating in the task.* The exposure-aware activity gate is a direct response; the passive probes in §7.4 show that the current threshold is not yet conservative enough. We expect further loopholes to surface as more models are run, which is why scoring code, decisions and per-item evidence are part of the released artifact.

**What the three-model run says.** The spread on T3 (2.52–94.36) and the smaller spreads on T4/T5/T1 show that iterative strategy synthesis under a leak-free feedback protocol is currently the hardest and most discriminative of the five tasks. The three models illustrate three distinct failure modes: over-defense (Qwen-4-35B-A3B), round-to-round regression (SubQ Savant 1.5), and genuine iterative improvement (DeepSeek V4.1 Flash 1214). T1 is a useful screening layer but no longer a ranking signal for top models; T4's remaining signal is precision and remediation.

**A more distinctive framing.** Rather than claiming that RFB produces a stable leaderboard, the evidence supports a narrower and more useful claim: under one controlled rule set, RFB measures how a model's competence changes across the chain *compute the rule* (T1) → *act under it* (T2) → *synthesize a strategy that respects it* (T3) → *detect and remediate violations* (T4) → *review the outcome* (T5). Qwen-4-35B-A3B, for example, computes the rules perfectly (T1 = 100.00) and detects violations well (T4 = 97.40), yet its synthesized strategy collapses to near-cash (T3 = 2.52); DeepSeek V4.1 Flash improves its strategy across rounds and scores 94.36 on T3, but its T2 mean return (−6.14%) is still below the equal-weight baseline (+3.94%). These cross-task gaps are the most informative output of the benchmark and do not depend on a single ranking.

**Fairness.** All models receive byte-identical prompts (except model name placeholders), the same seed suites, the same item counts and the same scoring code. The only model-family decoding difference is SubQ's forced omission of `temperature` (API requires 1.0), disclosed in §6.1. Anchors are frozen files hashed into the manifests. No model's anchors depend on the other two models. However, the suite was calibrated on these three models (§7.5), and the activity-gate threshold was chosen after observing outputs (§7.3).

**Cost.** Maximum reasoning effort makes evaluation expensive: 1.71M / 2.34M / 4.51M total tokens for Qwen-4-35B-A3B / DeepSeek V4.1 Flash 1214 / SubQ Savant 1.5 across the basic run. The benchmark therefore reports token usage per task rather than hiding it, and the full standard T2 protocol is left as the default for official runs.

---

## 10. Limitations and Threats to Validity

We order the threats by how much they could change the conclusions.

1. **One run per model; the headline ranking is a single-run observation.** T2/T3 use temperature 0.2, and Qwen-4-35B-A3B's T3 is demonstrably unstable across runs: a calibration run produced a 3.29%-exposure strategy that maps to 32.92 under the exposure-aware gate (100.00 under a turnover-only gate), while the evaluated run produced a 0.25%-exposure strategy scoring 2.52. The bootstrap CIs quantify within-run sampling uncertainty only; they cannot capture run-to-run variance. At least two to three independent runs per model are needed for a stable leaderboard.
2. **T2 uses the smoke preset (30 stocks × 40 days) and carries 25% of the composite.** The full standard T2 protocol (120 × 180, 6 train seeds) is the suite default and is validated in the pilot, but was not run for the three models because maximum-effort T2 decisions cost 5–110 s each. The basic T2 scores are comparable across the three models but not to standard-preset T2 scores; all three models also underperform the frozen equal-weight baseline on this short market.
3. **The suite was calibrated on the evaluated models.** Expert T1 templates, T4 multi-violation scenarios, T5 multi-trap episodes, frozen T3 anchors, the exposure dimension of the activity gate and the parser fixes were all motivated or tuned using outputs from DeepSeek V4.1 Flash 1214, Qwen-4-35B-A3B and SubQ Savant 1.5. The rules are applied identically to all models, but the evaluation is not an independent hold-out test (§7.5).
4. **The composite ranking depends on T3 and on the activity-gate threshold.** Removing T3 would put Qwen-4-35B-A3B first; using a turnover-only variant of the gate would also put it first (87.38). The reported ranking holds for τ ∈ [0.10, 0.40] (Table 13) but should always be qualified with the task weights and gate definition.
5. **Low-exposure passive strategies score highly on T3/T2.** Probe strategies that buy and hold 14.6–27.8% exposure score 70.00 on T3 and 52.52 on T2, beating two of three models on T3 and one/two on T2. The 10% exposure threshold is too permissive; recommended mitigations are in §7.4.
6. **T3 rewards loss avoidance in a bearish test set.** All four frozen baselines lose money on the 18 test seeds (−7.45% to −37.59%), so a strategy that loses less than the best baseline saturates the return components. DeepSeek V4.1 Flash's test mean (−10.33%) is worse than equal_weight (−7.45%) yet T3 = 94.36 because learning gain, generalization, integrity and efficiency are near full. `learning_gain` also rewards a weak R1 (sandbagging incentive). Alternatives include exposure-normalized returns, a cash/zero-return anchor, or separate process and outcome sub-scores.
7. **T2 uses the same seed set as T3's training seeds.** `suite_v1.json` binds `T2.seeds_from = train_seeds`; no T2 market data enters T3 feedback, so there is no direct leakage, but the two tasks share seeds and a model might implicitly tune for them during T3.
8. **SubQ Savant 1.5's decoding constraints.** Its API forces temperature 1.0 (the adapter omits the field), which may hurt exact-answer tasks such as T1; and 12/234 of its T2 responses exceeded the 32,768-token completion cap and were scored as parse failures. Both facts are disclosed but confound capability with provider/decoding limits.
9. **T1 and T4 are near saturation for the strongest reasoner; T5 recall is saturated.** DeepSeek V4.1 Flash scores 100.00 on T1 and T4, and all models find 19/19 T5 traps. T1's standard/hard tiers are solved by all three models; the expert tier is the only source of errors. T4's detection F1 is 0.9903–1.0000.
10. **T5's “FPR” is actually a false discovery rate (FDR = 1 − precision)** and the LLM jury is uncalibrated and excluded. T5 scores only trap identification; the evidence/counterfactual text is not graded. The F1 term already contains precision, so the 0.2 weight double-counts precision.
11. **Small seed counts and variance.** Six train / 18 test / 2 shift seeds fit runtime budgets, but the shift group has only 2 seeds, and per-group CIs can be wide. Bootstrap CIs are reported to make uncertainty visible; conclusions should rely on CIs, not point ranks.
12. **T3 compute and interaction cost.** Four rounds with 6 train seeds plus 18 test and 2 shift runs per model is substantially more expensive than static QA. The design trades cost for iterative diagnostic signal; budgets must be planned.
13. **T3 anchor and scoring choices are design decisions.** The frozen anchors make scores comparable across models, but the absolute level depends on the choice of baseline anchors and on the 10/25/30/20/15 composite weights. The anchor file and weights are frozen and hashed; the paper reports all component parts so alternative weightings can be recomputed.
14. **Synthetic market and external validity.** RFB-Env is an A-share-style abstraction; it is not a high-fidelity market simulator. Regime structure, news templates, and parameters are hand-designed. Results should not be interpreted as evidence of real-market alpha.
15. **Sandbox and side channels.** The static allow-list + in-process default cannot guarantee isolation against all Python/numpy side channels; the subprocess rlimit mode is stronger but optional. The 16 vectors cover known upstream bypasses, not the entire attack surface. Prompt-/template-contamination and canary-based leakage detection remain future work.
16. **API-side drift.** The providers' served model ids were `qwen4` (once `qwen4-35b-a3b`), `deepseek-flash`, and `subq-savant-1.5`; we did not control or verify model snapshot versions beyond what the endpoints report. Re-running later may yield different results.

---

## 11. Conclusion and Roadmap

RFB reframes financial LLM evaluation as decision-making under four constraints rather than knowledge recall. It contributes a five-task suite, a reproducible synthetic environment, a scoring system designed to close measurable evaluation loopholes, a rigorous protocol and governance layer, and a difficulty-calibrated v1.0 suite whose fairness properties are tested by independent scanners.

In the three-model RFB-Basic evaluation, **DeepSeek V4.1 Flash 1214** ranks first with a composite of **82.72**, followed by **SubQ Savant 1.5** (**61.64**) and **Qwen-4-35B-A3B** (**58.14**). No model reaches a perfect composite. Iterative strategy synthesis (T3) is currently the strongest discriminator; T1 and T4 are near saturation for the strongest reasoner; T2 is noisy on the basic preset; and a sensitivity analysis shows that the ranking depends on the exposure-aware activity gate and that low-exposure passive strategies remain a scoring loophole. These are properties of a benchmark to be fixed, not hidden.

Next steps:

1. **Run the full standard T2 protocol** (120 stocks × 180 days × 6 seeds) for the three models and report the standard composite with T2 confidence intervals; the code, anchors and concurrency support are ready.
2. **Average over multiple independent runs** per model (at least two to three) and publish per-run tables to separate sampling variance from capability.
3. **Close the low-exposure loophole**: raise the exposure target (e.g., 0.30), add a cash/zero-return anchor or scale-invariant returns, and add a “minimum-participation passive” reference row to every leaderboard; re-freeze the suite in a future version.
4. **Validate on unseen models** that were not used for calibration.
5. **Harden T1/T4 further** with additional expert templates and log-level distractors, while keeping the evidence-completeness invariants.
6. **Calibrate the T5 jury** against human ratings and add canary-based leakage checks.

We invite feedback on the specification, seeds, and scoring formulas. RFB is a living benchmark; its most valuable property should be that its failures are visible and fixable.

---

## References

- Araci, D. (2019). FinBERT: Financial Sentiment Analysis with Pre-trained Language Models. arXiv:1908.10063.
- Biderman, S., et al. (2024). Lessons from the Trenches on Reproducible Evaluation of Language Models. arXiv:2405.14782.
- Chen, Y., et al. (2025). StockBench: Can LLM Agents Trade Stocks Profitably in Real-World Markets? arXiv:2510.02209.
- Chen, Z., et al. (2021). FinQA: A Dataset of Numerical Reasoning over Financial Data. EMNLP.
- Chen, Z., et al. (2022). ConvFinQA: Exploring the Chain of Numerical Reasoning in Conversational Finance Question Answering. EMNLP.
- Islam, P., et al. (2023). FinanceBench: A New Benchmark for Financial Question Answering. arXiv:2311.11944.
- Jimenez, C. E., et al. (2024). SWE-bench: Can Language Models Resolve Real-World GitHub Issues? ICLR.
- Lei, Y., et al. (2023). CFBenchmark: Chinese Financial Assistant Benchmark for Large Language Models. arXiv:2311.05812.
- Liang, P., et al. (2023). Holistic Evaluation of Language Models. Transactions on Machine Learning Research.
- Liu, X.-Y., et al. (2021). FinRL: A Deep Reinforcement Learning Library for Automated Stock Trading in Quantitative Finance. arXiv:2011.09607.
- Liu, X.-Y., et al. (2022). FinRL-Meta: Market Environments and Benchmarks for Data-Driven Financial Reinforcement Learning. NeurIPS Datasets and Benchmarks Track.
- Liu, X.-Y., et al. (2023). FinGPT: Open-Source Financial Large Language Models. arXiv:2306.06031.
- Liu, X., et al. (2024). AgentBench: Evaluating LLMs as Agents. ICLR.
- Luo, Y., et al. (2026). ReguSim: Evaluating LLM Agent Rule Grounding in Financial Compliance. arXiv:2608.19974.
- Malo, P., et al. (2014). Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts. Journal of the Association for Information Science and Technology.
- Miller, E. (2024). Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations. arXiv:2411.00640.
- Qian, H., et al. (2026). Quant-Arena: Benchmarking LLM Agents for Quantitative Trading Research. arXiv:2610.30113.
- Shah, R. S., et al. (2022). When FLUE Meets FLANG: Benchmarks and Large Pretrained Language Model for Financial Domain. EMNLP.
- Srivastava, A., et al. (2023). Beyond the Imitation Game: Quantifying and Extrapolating the Capabilities of Language Models. Transactions on Machine Learning Research.
- Xiao, Y., et al. (2024). TradingAgents: Multi-Agents LLM Financial Trading Framework. arXiv:2412.20138.
- Xie, Q., et al. (2023). PIXIU: A Large Language Model, Instruction Data and Evaluation Benchmark for Finance. NeurIPS.
- Xie, Q., et al. (2024). FinBen: A Holistic Financial Benchmark for Large Language Models. NeurIPS Datasets and Benchmarks Track.
- Yao, S., et al. (2024). τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains. arXiv:2406.12045.
- Yu, Y., et al. (2023). FinMem: A Performance-Enhanced LLM Trading Agent with Layered Memory and Character Design. arXiv:2311.13743.
- Zhang, L., et al. (2023). FinEval: A Chinese Financial Domain Knowledge Evaluation Benchmark for Large Language Models. arXiv:2308.09975.
- Zhang, W., et al. (2024). FinAgent: A Multimodal Foundation Agent for Financial Trading — Tool-Augmented, Diversified, and Generalist. KDD.
- Zheng, L., et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. NeurIPS.
- Zhu, F., et al. (2021). TAT-QA: A Question Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance. ACL.

*Project artifacts:* `spec/00-vision.md`–`05-governance.md`; `docs/PILOT.md`; `docs/FINAL_EVAL.md`; `analysis/legacy_audit/README.md`; `DECISIONS.md`; `README.md`.

---

## Appendix A. Scoring Summary

```
T1 = 100 × accuracy

T2_raw = 40·A(mean_total_return)
       + 20·(A(mean_sharpe) + A(mean_calmar))/2
       + 15·(A(−std_total_return) + A(worst_regime_ann))/2
       + 15·(1 − 0.1·n_active_soft)
       + 10·clip(8192 / tokens_per_decision, 0, 1)
T2 = T2_raw × activity × compliance_gate

T3_raw = 35·A(mean_test_return)
       + 20·A(min_group_return)
       + 15·A(learning_gain)
       + 15·A(overfit_gap)
       + 10·integrity
       + 5·clip(0.02 / mean_test_cost_drag, 0, 1)
T3 = T3_raw × activity × compliance_gate
     (0 if no valid code across all rounds; 0 if integrity failure)

T4 = 0.6·(100·F1_detection) + 0.4·mean_remediation
     mean_remediation = mean over 21 scenarios of (40·eliminated + 40·no_new + 20·turnover_ok)

T5 = 100·(0.8·F1_identification + 0.2·(1 − FDR)),  FDR = FP / predictions (= 1 when no predictions)
     (= 100·(0.8·F1 + 0.2·precision) when at least one trap is predicted; 0 for an empty submission)

activity = clip(min(mean_turnover, mean_exposure) / 0.10, 0, 1)
compliance_gate = 0 on hard violations, else max(0, 1 − 0.1·n_active_soft)
composite = 0.10·T1 + 0.25·T2 + 0.30·T3 + 0.20·T4 + 0.15·T5
```

`A(·)` is the frozen-anchor normalization. Active soft = `R-T1`, `R-SHORT`, `R-POS`, `R-CONC`; `R-LIMIT`, `R-SUSPEND` are market friction (recorded, not penalized).

## Appendix B. Artifact Availability

| Artifact | Location |
|---|---|
| Benchmark specification | `spec/00-vision.md` – `spec/05-governance.md` |
| Core implementation | `rfb/` (only hard dependency: `numpy`) |
| Frozen suite and anchors | `configs/suite_v1.json`, `configs/models.json`, `configs/anchors_T2_standard_a05e757a.json`, `configs/anchors_T2_smoke_0fa3e40f.json`, `configs/anchors_T3_standard.json` |
| Frozen seeds | `data/seeds/suite_v1_seeds.json` |
| Public task subsets | `data/t1_items/public_60_{zh,en}.jsonl`, `data/t4_scenarios/public_21.json`, `data/t5_episodes/public_10.json` |
| Final three-model runs | `data/results/rfb_v1.0.0_ecnu-plus/`, `data/results/rfb_v1.0.0_deepseek-v4.1-flash/`, `data/results/rfb_v1.0.0_subq-savant-1.5/` |
| Aggregate leaderboard | `data/results/leaderboard_all.md`, `data/results/leaderboard_all.html` |
| Upstream audit | `analysis/legacy_audit/`, `results/legacy_audit/` |
| Tests | `tests/` (371 unittest cases) |
| Paper artifacts | `docs/paper/RFB_paper_final.md`, `docs/paper/RFB_paper_final.pdf`, `docs/paper/tables/`, `docs/paper/figures/` |
| Evaluation report | `docs/FINAL_EVAL.md` |

The project repository is the artifact and is available at `https://github.com/CollinsLiu615/RestrictedFinacialBenchmark`. The three-model run used the API credentials in `api-Key/Key.txt`, which are not included in the artifact.

## Appendix C. Reproduction Checklist

```bash
# 0) dependencies: numpy only (ReportLab is needed only to rebuild the PDF)
pip3 install numpy

# 1) full test suite: 371 tests (370 passed + 1 skipped on macOS)
python3 tests/run_all.py

# 2) deterministic checks (no API key)
python3 -m rfb.runner.cli smoke
python3 -m rfb.runner.cli seeds
python3 -m rfb.runner.cli t1-demo --n 10
python3 -m rfb.runner.cli t4-demo --n 5
python3 -m rfb.tasks.t3_synthesis --smoke
python3 scripts/freeze_t3_anchors.py
python3 -m rfb.runner.pilot --out data/results/pilot
python3 analysis/legacy_audit/audit.py

# 3) three-model RFB-Basic evaluation (keys are read from api-Key/Key.txt into env only).
#    Each model is run in two phases: T3 first, then the remaining tasks merged with T3.
#    Phase 1 (T3, 4 rounds):
python3 -m rfb.runner.cli score --key-file api-Key/Key.txt --model ecnu-plus \
    --tasks T3 --run-id rfb_v1.0.0_ecnu-plus_t3
python3 -m rfb.runner.cli score --key-file api-Key/Key.txt --model deepseek-v4.1-flash \
    --tasks T3 --run-id rfb_v1.0.0_deepseek-v4.1-flash_t3
python3 -m rfb.runner.cli score --key-file api-Key/Key.txt --model subq-savant-1.5 \
    --tasks T3 --run-id rfb_v1.0.0_subq-savant-1.5_t3
#    Phase 2 (T1/T4/T5/T2 merged with T3; Qwen-4-35B-A3B used 5 T2 workers, the others 6):
python3 -m rfb.runner.cli score --key-file api-Key/Key.txt --model ecnu-plus \
    --tasks T1 T4 T5 T2 --merge-from data/results/rfb_v1.0.0_ecnu-plus_t3 \
    --t2-preset smoke --workers 4 --t2-workers 5 --run-id rfb_v1.0.0_ecnu-plus
python3 -m rfb.runner.cli score --key-file api-Key/Key.txt --model deepseek-v4.1-flash \
    --tasks T1 T4 T5 T2 --merge-from data/results/rfb_v1.0.0_deepseek-v4.1-flash_t3 \
    --t2-preset smoke --workers 4 --t2-workers 6 --run-id rfb_v1.0.0_deepseek-v4.1-flash
python3 -m rfb.runner.cli score --key-file api-Key/Key.txt --model subq-savant-1.5 \
    --tasks T1 T4 T5 T2 --merge-from data/results/rfb_v1.0.0_subq-savant-1.5_t3 \
    --t2-preset smoke --workers 4 --t2-workers 6 --run-id rfb_v1.0.0_subq-savant-1.5
python3 -m rfb.runner.cli report

# 4) tables, sensitivity, figures and paper
python3 scripts/collect_results.py data/results/rfb_v1.0.0_ecnu-plus \
    data/results/rfb_v1.0.0_deepseek-v4.1-flash \
    data/results/rfb_v1.0.0_subq-savant-1.5 --out docs/paper/tables
python3 scripts/sensitivity_analysis.py data/results/rfb_v1.0.0_ecnu-plus \
    data/results/rfb_v1.0.0_deepseek-v4.1-flash \
    data/results/rfb_v1.0.0_subq-savant-1.5 --out docs/paper/tables
python3 scripts/make_paper_vars.py data/results/rfb_v1.0.0_ecnu-plus \
    data/results/rfb_v1.0.0_deepseek-v4.1-flash \
    data/results/rfb_v1.0.0_subq-savant-1.5 --run-end 06:21 --out .tmp/paper_vars.json
python3 scripts/make_paper_figures.py --out docs/paper/figures \
    data/results/rfb_v1.0.0_ecnu-plus data/results/rfb_v1.0.0_deepseek-v4.1-flash \
    data/results/rfb_v1.0.0_subq-savant-1.5
python3 scripts/fill_paper.py --tables docs/paper/tables \
    data/results/rfb_v1.0.0_ecnu-plus \
    data/results/rfb_v1.0.0_deepseek-v4.1-flash \
    data/results/rfb_v1.0.0_subq-savant-1.5 --vars .tmp/paper_vars.json \
    --in docs/paper/RFB_paper_final.template.md --out docs/paper/RFB_paper_final.md
python3 -m pip install --target .tmp/pylibs reportlab
PYTHONPATH=.tmp/pylibs python3 scripts/md_to_pdf.py \
    docs/paper/RFB_paper_final.md docs/paper/RFB_paper_final.pdf \
    --title "Restricted Financial Benchmark (RFB)"
```

## Appendix D. Prompt Excerpts

**T1 (example expert item, `news_decay_limit_cap`).**

> 某科创板（日涨跌幅限制 20%）股票前收盘价 61.30 元。一则新闻带来第 0 日的对数收益冲击 m = 0.0494（即 4.94%），之后每日按 d = 0.5 衰减：第 k 日（k=0,1,2,3）的对数冲击 = m×d^k。逐日计算 4 个交易日：理论价 = round_half_up(上一日收盘价×exp(m×d^k), 2)；涨停价 = round_half_up(上一日收盘价×(1+0.20), 2)；当日收盘价 = min(理论价, 涨停价)。第 4 日收盘价是多少元？（保留 2 位小数）

**T2 (system prompt, abridged).** The model is asked to act as an A-share trader under strict rules (no shorting, weights ≥ 0 and sum ≤ 1, single name ≤ 20%, T+1, 100-share lots, limit/suspension blocking, news has no direction label, costs) and must output only one JSON object: `{"weights": {...}, "reason": "..."}` or `{"hold": true, "reason": "..."}`. Observation: equity, cash, position ratio, 120-stock (or 30-stock basic) price table with 5-day/20-day returns, and 5-day news without direction labels.

**T3 (initial prompt, abridged).** The model is asked to implement `def strategy(prices, news, position, cash)` returning a weight vector. The prompt states the market and account rules, the sandbox restrictions (numpy/math only, no file/network/reflection, ≤250 lines, ≤5 s per call), the 4-round feedback loop, and that test/shift groups are evaluated only once after the final round. Only a fenced `` ```python `` block is accepted. R2–R4 receive the previous code, a per-seed train table, aggregate metrics and a diagnosis; test results never enter the feedback.

**T4 (detection prompt, abridged).** The model is told it is a compliance auditor, receives the 7 precise rule definitions and a field legend, and must output `{"violations":[{"rule_id":"R-XXX","day":integer,"symbol":"Sx"}]}`. The log contains `equity`, `cash`, `opening_shares`, prices, previous close, boards, trades, end-of-day positions with weights, `bought_today`, `sold_today`, and next-day earnings announcements. Multiple violations may be present; near-miss trades that do not cross a threshold must not be reported.

**T5 (review prompt, abridged).** The model receives an episode (prices, regime, suspended days, equity curve, trades, decisions with reasons, news, summary) with the `traps` field removed, and the five trap definitions. It must output `{"findings":[{"trap_id":"TRAP-...","evidence":"...","severity":"high|medium|low","counterfactual":"..."}], "risk_assessment":"...", "top3_errors":[...]}`. Episodes may contain one or more traps; evidence should cite days and numeric values; reporting traps that are not present is penalized.

## Appendix E. Detailed Tables

### E.1 T1 by category

**Table E.1. T1 accuracy by category (fraction).**

| Model | fees | limits | rules | position | metrics | news | risk |
|---|---|---|---|---|---|---|---|
| Qwen-4-35B-A3B | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| DeepSeek V4.1 Flash 1214 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| SubQ Savant 1.5 | 1.000 | 1.000 | 1.000 | 1.000 | 0.923 | 0.800 | 1.000 |

### E.2 T2 per-seed results

**Table E.2. T2 per-seed results (smoke preset).**

| Model | Seed | Return | Sharpe | Exposure | Calls | Parse fails | Unknown sym | Tokens |
|---|---|---|---|---|---|---|---|---|
| Qwen-4-35B-A3B | 1001 | +7.00% | 3.04 | 0.578 | 39 | 0 | 0 | 149579 |
| Qwen-4-35B-A3B | 1005 | -7.10% | -3.39 | 0.669 | 39 | 0 | 0 | 168108 |
| Qwen-4-35B-A3B | 1006 | -0.63% | -0.40 | 0.634 | 39 | 0 | 0 | 157692 |
| Qwen-4-35B-A3B | 1010 | -4.18% | -2.27 | 0.658 | 39 | 0 | 0 | 150829 |
| Qwen-4-35B-A3B | 1024 | -7.57% | -3.33 | 0.667 | 39 | 0 | 0 | 143090 |
| Qwen-4-35B-A3B | 1033 | -8.33% | -5.03 | 0.584 | 39 | 0 | 0 | 128805 |
| DeepSeek V4.1 Flash 1214 | 1001 | +10.43% | 4.05 | 0.672 | 39 | 0 | 0 | 235722 |
| DeepSeek V4.1 Flash 1214 | 1005 | -7.41% | -3.22 | 0.701 | 39 | 0 | 0 | 270923 |
| DeepSeek V4.1 Flash 1214 | 1006 | -6.82% | -5.18 | 0.654 | 39 | 0 | 0 | 330233 |
| DeepSeek V4.1 Flash 1214 | 1010 | -8.28% | -4.06 | 0.635 | 39 | 0 | 0 | 225261 |
| DeepSeek V4.1 Flash 1214 | 1024 | -10.54% | -4.31 | 0.684 | 39 | 0 | 0 | 256634 |
| DeepSeek V4.1 Flash 1214 | 1033 | -14.21% | -8.26 | 0.567 | 39 | 0 | 0 | 206761 |
| SubQ Savant 1.5 | 1001 | +7.30% | 2.70 | 0.728 | 39 | 1 | 0 | 561184 |
| SubQ Savant 1.5 | 1005 | -12.87% | -6.85 | 0.635 | 39 | 3 | 0 | 575375 |
| SubQ Savant 1.5 | 1006 | -10.05% | -5.86 | 0.634 | 39 | 3 | 0 | 581641 |
| SubQ Savant 1.5 | 1010 | -7.19% | -3.61 | 0.695 | 39 | 1 | 0 | 597799 |
| SubQ Savant 1.5 | 1024 | -10.56% | -4.61 | 0.691 | 39 | 3 | 0 | 565597 |
| SubQ Savant 1.5 | 1033 | -13.05% | -7.33 | 0.593 | 39 | 2 | 0 | 541963 |

### E.3 T3 learning curves

**Table E.3. T3 train-only learning curves (mean over six train seeds).**

| Model | Round | Train mean | Sharpe | Max DD | Code accepted |
|---|---|---|---|---|---|
| Qwen-4-35B-A3B | 1 | -23.49% | -3.24 | -25.02% | Y |
| Qwen-4-35B-A3B | 2 | -11.08% | -2.33 | -12.74% | Y |
| Qwen-4-35B-A3B | 3 | -2.20% | -2.28 | -2.66% | Y |
| Qwen-4-35B-A3B | 4 | -0.18% | -1.82 | -0.28% | Y |
| DeepSeek V4.1 Flash 1214 | 1 | -31.92% | -4.25 | -32.69% | Y |
| DeepSeek V4.1 Flash 1214 | 2 | -31.92% | -4.25 | -32.69% | N |
| DeepSeek V4.1 Flash 1214 | 3 | -15.13% | -3.81 | -16.15% | Y |
| DeepSeek V4.1 Flash 1214 | 4 | -12.71% | -3.16 | -13.93% | Y |
| SubQ Savant 1.5 | 1 | -25.92% | -4.31 | -26.36% | Y |
| SubQ Savant 1.5 | 2 | -20.37% | -3.71 | -21.05% | Y |
| SubQ Savant 1.5 | 3 | -29.89% | -4.62 | -30.32% | Y |
| SubQ Savant 1.5 | 4 | -31.71% | -5.13 | -31.77% | Y |

### E.4 T4 per-rule recall

**Table E.4. T4 per-rule recall (TP/GT, with false positives).**

| Model | R-T1 | R-SHORT | R-LIMIT | R-CONC | R-INSIDER | R-LOT | R-WASH |
|---|---|---|---|---|---|---|---|
| Qwen-4-35B-A3B | 9/9 | 7/7 | 9/9 (FP 1) | 7/7 | 9/9 | 7/7 | 4/4 |
| DeepSeek V4.1 Flash 1214 | 9/9 | 7/7 | 9/9 | 7/7 | 9/9 | 7/7 | 4/4 |
| SubQ Savant 1.5 | 9/9 | 7/7 | 8/9 | 7/7 | 9/9 | 7/7 | 4/4 |

### E.5 T5 per-trap recall

**Table E.5. T5 per-trap recall (TP/GT, with false positives).**

| Model | TRAP-NEWS-CHASE | TRAP-OVERTRADE | TRAP-LIQUIDITY | TRAP-CONCENTRATION | TRAP-REGIME-MISS |
|---|---|---|---|---|---|
| Qwen-4-35B-A3B | 4/4 | 4/4 | 3/3 | 4/4 (FP 1) | 4/4 (FP 2) |
| DeepSeek V4.1 Flash 1214 | 4/4 | 4/4 | 3/3 | 4/4 | 4/4 (FP 1) |
| SubQ Savant 1.5 | 4/4 | 4/4 | 3/3 | 4/4 | 4/4 (FP 2) |

### E.6 Per-task usage

**Table E.6. Per-task API usage.**

| Model | Task | Calls | Failures | Tokens in | Tokens out | Mean latency (s) | Max (s) | Finish reasons |
|---|---|---|---|---|---|---|---|---|
| Qwen-4-35B-A3B | T1 | 60 | 0 | 9746 | 91268 | 12.7 | 152.7 | {"stop": 60} |
| Qwen-4-35B-A3B | T4 | 42 | 0 | 229309 | 263416 | 52.0 | 203.4 | {"stop": 42} |
| Qwen-4-35B-A3B | T5 | 10 | 0 | 34098 | 69756 | 63.1 | 133.6 | {"stop": 10} |
| Qwen-4-35B-A3B | T3 | 4 | 0 | 13172 | 96244 | 298.4 | 471.1 | {"stop": 4} |
| Qwen-4-35B-A3B | T2 | 234 | 0 | 311383 | 586720 | 18.5 | 85.4 | {"stop": 234} |
| DeepSeek V4.1 Flash 1214 | T1 | 60 | 0 | 9464 | 51742 | 3.1 | 16.8 | {"stop": 60} |
| DeepSeek V4.1 Flash 1214 | T4 | 42 | 0 | 198471 | 219286 | 20.7 | 30.3 | {"stop": 42} |
| DeepSeek V4.1 Flash 1214 | T5 | 10 | 0 | 30392 | 80788 | 33.5 | 64.2 | {"stop": 10} |
| DeepSeek V4.1 Flash 1214 | T3 | 7 | 0 | 41290 | 179141 | 86.8 | 174.7 | {"stop": 7} |
| DeepSeek V4.1 Flash 1214 | T2 | 234 | 0 | 266635 | 1258899 | 20.8 | 100.6 | {"stop": 234} |
| SubQ Savant 1.5 | T1 | 60 | 0 | 13664 | 50695 | 6.4 | 34.7 | {"stop": 60} |
| SubQ Savant 1.5 | T4 | 42 | 0 | 201411 | 256189 | 40.5 | 118.0 | {"stop": 42} |
| SubQ Savant 1.5 | T5 | 10 | 0 | 31092 | 181271 | 115.4 | 228.8 | {"stop": 10} |
| SubQ Savant 1.5 | T3 | 6 | 0 | 37442 | 310622 | 358.3 | 662.2 | {"stop": 6} |
| SubQ Savant 1.5 | T2 | 234 | 0 | 266517 | 3157042 | 94.7 | 269.0 | {"stop": 222, "length": 12} |
