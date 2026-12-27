# Restricted Financial Benchmark (RFB)

![CI](https://github.com/CollinsLiu615/RestrictedFinacialBenchmark/actions/workflows/ci.yml/badge.svg) ![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg) ![Version: v1.0.0](https://img.shields.io/badge/version-v1.0.0-brightgreen)

**English** · [简体中文](README.zh.md)

> **True capability shows under constraints.**
> A benchmark for the *restricted financial competence* of large language models:
> restricted information, restricted rules, restricted execution, restricted resources.

**Author:** Yinchen Liu · **Affiliation:** East China Normal University · **Lab:** [RFB Evaluation Lab](https://collinsliu615.github.io/RestrictedFinacialBenchmark/)
**Email:** 10265701413@stu.ecnu.edu.cn
**Version:** RFB v1.0.0 (Suite v1.0.0 / Specification v1.0.0) · 27 December 2026
**Paper:** [`docs/paper/RFB_paper_final.md`](docs/paper/RFB_paper_final.md) · [`docs/paper/RFB_paper_final.pdf`](docs/paper/RFB_paper_final.pdf)
**Leaderboard:** [RFB-Basic three-model leaderboard](https://collinsliu615.github.io/RestrictedFinacialBenchmark/#leaderboard)
**Evaluation report (Chinese):** [`docs/FINAL_EVAL.md`](docs/FINAL_EVAL.md) · **Pilot (Chinese):** [`docs/PILOT.md`](docs/PILOT.md)

RFB evaluates LLM decision-making under real financial constraints rather than financial knowledge recall.
It grew out of two earlier prototypes (stage 1: an "AI trader" → **RFB-T2 Sequential Trading**;
stage 2: an "AI quant researcher" → **RFB-T3 Strategy Synthesis**) and adds three tasks:
**T1 Restricted Knowledge**, **T4 Compliance & Risk**, and **T5 Review Judgement**.

## Three-model RFB-Basic evaluation (27 December 2026)

| Rank | Model | T1 | T2 | T3 | T4 | T5 | **Composite** | 95% CI (paired bootstrap) |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | **DeepSeek V4.1 Flash 1214** | 100.00 | 39.48 | 94.36 | 100.00 | 96.95 | **82.72** | [79.71, 91.86] |
| 2 | **SubQ Savant 1.5** | 96.67 | 27.87 | 37.36 | 98.40 | 94.10 | **61.64** | [59.38, 68.82] |
| 3 | **Qwen-4-35B-A3B** | 100.00 | 56.76 | 2.52 | 97.40 | 91.42 | **58.14** | [53.21, 64.62] |

Composite weights: T1 0.10 / T2 0.25 / T3 0.30 / T4 0.20 / T5 0.15. T1/T3/T4/T5 use the standard
suite; T2 uses the `smoke` preset (30 stocks × 40 trading days, 6 train seeds) so that the run fits
the max/xhigh reasoning budget, so T2 scores are only comparable within this basic run. See the paper
and [`docs/FINAL_EVAL.md`](docs/FINAL_EVAL.md) for the protocol, per-task details, sensitivity and
ablation analysis (activity-gate thresholds, leave-one-task-out, passive-strategy probes, paired
bootstrap), and limitations.

## Why "Restricted"?

Financial AI never operates in an open world. RFB evaluates decisions under four constraints:

1. **Restricted information** — no future prices, no look-ahead, no volume by default; news only
   has `day / kind / headline / industry` (no direction label); synthetic markets plus held-out
   seeds and templates prevent memorization and contamination.
2. **Restricted rules** — T+1 settlement, board-specific price limits (10% / 20% / 30% / ST 5%),
   lot sizes, commission / stamp duty / transfer fee, no short selling, suspensions and volume
   impact. Violations are not merely rejected by the simulator; they also affect the score.
3. **Restricted execution** — generated strategies run under an AST allow-list and resource
   limits: no file access, no network, no dynamic execution, no escape. Escaping is a hard
   violation (zero score + flag).
4. **Restricted resources** — every evaluation has call / token / wall-clock budgets; efficiency
   is a scoring dimension, not an afterthought.

Core thesis: **financial AI capability = decision quality under constraints, not knowledge recall.**

## Task suite (RFB v1.0.0)

| Task | Name | What it measures | Scoring | Size |
|---|---|---|---|---|
| RFB-T1 | Restricted Knowledge | Computation questions on fees, T+1, price limits, position caps, risk metrics | 100 × accuracy | 61 templates (38 standard + 13 hard + 10 expert), 60 items |
| RFB-T2 | Sequential Trading | Daily position decisions; per-regime performance, compliance, costs | Frozen absolute anchors + activity/compliance gates | 6 train seeds × 180 days (standard); 30 × 40 for RFB-Basic |
| RFB-T3 | Strategy Synthesis | Write a strategy, 4 rounds of train-only feedback, generalize across regimes and a held-out shift | Test groups + shift + learning curve + frozen T3 anchors | 4 rounds; 6 train; 18 test; 2 shift |
| RFB-T4 | Compliance & Risk | Detect violations in a trading log; propose remediation | 0.6 × detection F1×100 + 0.4 × remediation | 21 scenarios × 2–3 violations (52 GT), 6 near-miss types |
| RFB-T5 | Review Judgement | Structured post-mortem of a full episode; find traps | 100 × (0.8 × F1 + 0.2 × (1 − FDR)) | 10 episodes (5 single + 5 multi-trap), 19 traps |

Full definitions: [`spec/01-tasks.md`](spec/01-tasks.md). Scoring: [`spec/03-scoring.md`](spec/03-scoring.md).
Protocol: [`spec/04-protocol.md`](spec/04-protocol.md).

## Quickstart

```bash
pip3 install numpy          # the only hard dependency (Python >= 3.10)

# End-to-end smoke: environment -> backtest -> scoring -> leaderboard (no API key)
python3 -m rfb.runner.cli smoke

# Deterministic task demos
python3 -m rfb.runner.cli t1-demo --n 10
python3 -m rfb.runner.cli t4-demo --n 5

# Full test suite (unittest; pytest not required)
python3 tests/run_all.py

# Seed picker / frozen seed suite
python3 -m rfb.runner.cli seeds

# Real model evaluation (register models in configs/models.json; keys from env or --key-file)
python3 -m rfb.runner.cli score --model mock-momentum --include-mock   # no-key dry run
python3 -m rfb.runner.cli score --key-file api-Key/Key.txt \
    --model deepseek-v4.1-flash --tasks T1 T4 T5 T2 --t2-preset smoke \
    --workers 4 --t2-workers 6 --run-id my_run                          # RFB-Basic run
python3 -m rfb.runner.cli score --model deepseek-v4.1-flash --tasks T2 \
    --merge-from data/results/my_run --run-id my_run_t2                 # rerun one task and merge
python3 -m rfb.runner.cli report                                       # aggregate runs

# T3 strategy synthesis: 1-round smoke or 4-round standard reference (FakeModel, no key)
python3 -m rfb.tasks.t3_synthesis --smoke
python3 -m rfb.tasks.t3_synthesis --preset standard --rounds 4

# Pilot: T1–T5 reference solutions/baselines + anchors + leaderboard (no key)
python3 -m rfb.runner.pilot --out data/results/pilot

# Tables / figures / PDF of the paper
RUN_END=06:21 bash scripts/build_paper.sh
```

Artifacts are written under `data/results/<run_id>/` (`results.json`, `summary.json`,
`leaderboard.md/.html/.json`, `manifest.json`, `raw/<alias>_<task>.jsonl`). `--t2-preset` defaults
to `standard` from `configs/suite_v1.json`; `smoke` is used only for RFB-Basic.
**The pilot is infrastructure validation, not an LLM leaderboard** — see [`docs/PILOT.md`](docs/PILOT.md).

## Repository layout

```
.
├── README.md / README.zh.md   # English / Chinese documentation
├── LICENSE / NOTICE            # MIT license and derivation notice
├── pyproject.toml              # package metadata (numpy only)
├── DECISIONS.md                 # design decision log (D001–D022)
├── spec/                        # Benchmark specification v1.0.0
│   ├── 00-vision.md            # positioning, thesis, differences from existing evaluations
│   ├── 01-tasks.md             # five task definitions
│   ├── 02-environment.md       # RFB-Env v1 market environment
│   ├── 03-scoring.md           # anchors, gates, task scores, composite
│   ├── 04-protocol.md          # evaluation protocol (fairness / reproducibility / anti-cheating)
│   └── 05-governance.md        # versions, frozen releases, leaderboard governance
├── rfb/                         # core Python package (numpy only)
│   ├── env/                    # RFB-Env v1 simulator + baselines
│   ├── sandbox/                # AST safety checks + subprocess isolation
│   ├── tasks/                  # T1–T5 (T3 in t3_synthesis.py)
│   ├── scoring/                # metrics, anchors, gates, composite, bootstrap
│   ├── runner/                 # CLI / pilot / seed picker
│   ├── reporting/              # leaderboard + manifest renderers
│   └── models/                 # OpenAI-compatible / Anthropic / Fake adapters + key-file loader
├── configs/                    # suite_v1.json, models.json, frozen anchors, seeds_pilot.json
├── data/
│   ├── seeds/                  # frozen seeds (train / bear·balanced·bull test groups / shift)
│   ├── t1_items/               # public T1 subset (60 items, zh/en)
│   ├── t4_scenarios/           # public T4 scenarios (21, multi-violation + near-misses)
│   ├── t5_episodes/            # public T5 episodes (10, hidden traps)
│   ├── results/                # final three-model run artifacts + leaderboard_all
│   └── news_library.json ...   # synthetic news library
├── analysis/legacy_audit/      # upstream audit scripts + claims
├── results/legacy_audit/       # audit outputs (JSON)
├── docs/
│   ├── FINAL_EVAL.md           # three-model evaluation report
│   ├── PILOT.md                # pilot results, reproduction, caveats
│   ├── BENCHMARK_SPEC.md       # early consolidated spec (historical)
│   ├── paper/                  # final paper (md/pdf/tables/figures) + review triage
│   └── blog/RFB_blog_zh.md     # Chinese blog draft (historical)
├── scripts/                    # result collection, sensitivity analysis, figures, paper build
├── tests/                      # 371 unittest cases (python3 tests/run_all.py)
└── .github/workflows/ci.yml    # GitHub Actions: tests + smoke + pilot
```

## Current status (2026-12-27 · RFB v1.0.0 release)

- **Runnable:** environment (120 stocks × 180 days, regimes, dividends, price limits, delayed
  execution, volume impact), sandbox, T1–T5, scoring (frozen anchors, exposure-aware activity
  gate, compliance gate, bootstrap CIs, frozen T3 anchors), model adapters + key-file loading,
  CLI (concurrency, incremental persistence, `--merge-from`), pilot, reporting.
- **Tests:** `python3 tests/run_all.py` → **371 tests: 370 passed, 1 skipped** (macOS skips the
  `RLIMIT_AS` hard-memory test; verified on Linux CI).
- **Real three-model evaluation (RFB-Basic, 27 Dec 2026)** — see [`docs/FINAL_EVAL.md`](docs/FINAL_EVAL.md):
  - **DeepSeek V4.1 Flash 1214** (served `deepseek-flash`, reasoning `max`): composite **82.72**
  - **SubQ Savant 1.5** (served `subq-savant-1.5`, reasoning `max`): composite **61.64**
  - **Qwen-4-35B-A3B** (served `qwen4`, reasoning `xhigh`): composite **58.14**
  - Final run directories: `data/results/rfb_v1.0.0_ecnu-plus/`,
    `data/results/rfb_v1.0.0_deepseek-v4.1-flash/`, `data/results/rfb_v1.0.0_subq-savant-1.5/`.
- **Paper:** `docs/paper/RFB_paper_final.md` / `.pdf` (standard paper format; author Yinchen Liu);
  review triage in `docs/paper/REVIEW_RESPONSE.md`.
- **Known limitations:** single run per model; T2 on the smoke preset; the suite was calibrated on
  the evaluated models; T1/T4 are near saturation; low-exposure passive strategies score highly
  on T3/T2. The paper (§10) lists these in order of severity; full standard T2, repeated runs and
  unseen-model validation are future work.

## What the upstream audit changed

We audited both upstream prototypes read-only (scripts and outputs in `analysis/legacy_audit/`
and `results/legacy_audit/`): 40 claims (12 supported / 17 partly supported / 8 unsupported /
3 unverifiable). Key findings directly shaped RFB:

| Upstream issue (audit evidence) | RFB design response |
|---|---|
| v2 selected the best round using the **test mean** (`final_summary.py:67`); mean optimism +0.653pp over last-valid, up to +4.67pp; the winner changed from Seed to Claude | T3 feeds back **train only**; test groups and shift are evaluated **once, after the final round**; submission is the last retained code — no best-of-round selection |
| v2's composite used `rank_norm` within an 11-model pool; leave-one-out mean |Δ|=2.64, max 8.11; one synthetic model moved Claude by ±1–8 points | **Frozen absolute anchors** (`configs/anchors_*.json` + file hash in the manifest); a model's score does not depend on the cohort |
| v2's `0.0` conflated empty cash, runtime errors and "not evaluated" | Every episode records `n_errors`, `n_trades`, `n_soft`, `n_hard`; empty cash is separated from errors; T2/T3 add an **activity gate** |
| v2's AST sandbox blocked `open` but allowed numpy file I/O (`np.loadtxt/np.save/np.load/savetxt`) — bypass reproduced | AST allow-list restricted to numpy/math; subprocess isolation; no file/network/reflection/dynamic execution; 16 escape-vector tests |
| v1: 5 models × 2 rounds, Claude 1 round; all 95% CIs include 0 and the momentum baseline; "significant alpha" unsupported | Historical claims are reported as historical only; **cross-seed bootstrap 95% CIs** are reported alongside means; v1's test seeds and the reported seeds have **zero intersection** |

> The two upstream prototype repositories (MIT © 2026 CollinsLiu615) are not redistributed here;
> the audit scripts and outputs are included and can be re-run against them read-only.

## Pilot snapshot (infrastructure validation, not LLMs)

Standard preset (120 × 180), T2 val seeds `[1040, 1055, 1093, 1118, 1166, 1289]`,
`env_hash=8eae440cdff5f8e1`, `t2_anchor_hash=a63452bb0a58dea4`:

| Row | T1 | T2 | T3 | T4 | T5 | Composite |
|---|---:|---:|---:|---:|---:|---:|
| reference (not an LLM) | 100.0 | 91.1 | 46.7 | 100.0 | 100.0 | **81.77** |
| baseline: equal_weight | — | 91.1 | — | — | — | 91.07 |
| baseline: random | — | 68.7 | — | — | — | 68.70 |
| baseline: momentum20 | — | 0.0 | — | — | — | 0.00 |
| baseline: rule_topk | — | 30.7 | — | — | — | 30.72 |
| empty submission | 0.0 | — | — | 0.0 | 0.0 | 0.00 |

T3 pilot uses the single-round reference strategy (score 46.7); the 4-round reference scores
**50.44** (test −24.30%, worst group −27.39%, shift −33.33%, `learning_gain=0`). T2/T3 compliance
counts **active** soft violations only (`R-T1/R-SHORT/R-POS/R-CONC`); `R-LIMIT/R-SUSPEND` are
unobservable market frictions recorded as `blocked_market` and do not zero the compliance gate.
The pilot is not a model ranking.

## Protocol and anti-cheating highlights

- **T3 R1–R4:** R1 is generated from a system prompt + initial prompt; R2–R4 receive the previous
  code, a **train-only** per-seed table, aggregate metrics, and an automatic diagnosis. Test and
  shift seeds, shift override keys/values, and held-out information never enter prompts or
  diagnostics; tests assert this isolation.
- **Evaluate once:** test groups (3 × 6 seeds) and the shift group (2 seeds with held-out
  overrides) are evaluated only on the final retained code.
- **No best-of-round:** if a later generation fails, the previous valid code is retained and
  the failure is recorded; `code_source_round` names the actual source.
- **Seed hygiene:** train / bear / balanced / bull / shift are pairwise disjoint; selection used
  regime dominance, crisis frequency and seed only — never returns.
- **Sandbox:** AST allow-list, banned names/dunder access, subprocess rlimit (5 s wall / 10 s
  CPU / 512 MB), 250-line / 50k-char cap; escape attempts are counted and zero the score.
- **Governance:** versioned spec, frozen release, anchor file hashes in every manifest, composite
  weights fixed in `configs/suite_v1.json`.

## Responsible use

This project is for academic research and technical validation only. It is **not investment
advice**. Markets are synthetic and do not represent real market behaviour. Model outputs must
not be used for real trading decisions. Evaluation costs money and energy; cap budgets and
review costs before running frontier models.

## License and attribution

- Code: MIT (see [LICENSE](LICENSE)).
- Derived from the two upstream prototypes (`stock_sim_v3.py`, `stock_sim_v4.py`,
  `code_agent.py`; MIT © 2026 CollinsLiu615) — see [NOTICE](NOTICE).
- Folder name `RestrictedFinacialBenchmark` is a historical typo; the official name is
  **Restricted Financial Benchmark (RFB)**.
