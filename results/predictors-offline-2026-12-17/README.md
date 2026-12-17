# Offline predictor benchmark (four consolidated designs)

This archive benchmarks all four registered predictor designs in `proxy/predictors/designs.py` (`baseline_empirical`, `session_markov`, `arg_hashed_linear`, `classic_gbdt`) across the checked-in repository benchmarks and the full-day GitHub Copilot trace replayed in the live and simulated Qwen3-8B trials.

Both `in_domain` (25% session-hash training split, 75% prequential held-out evaluation) and `cold_start` (zero offline pretraining, online prequential adaptation only) regimes are evaluated.

## Reproduction

```bash
# Checked-in BrowseComp-Plus and SWE-bench Verified turns (Qwen3-1.7B A100 thresholds)
uv run --locked python -m analysis.predictors.benchmark \
    --thresholds results/measure-first-2026-12-05/model/thresholds_a100.yaml \
    --out-dir results/predictors-offline-2026-12-17/repo

# Full-day GitHub Copilot trace (13,936 sessions, 108,082 held-out tool turns; Qwen3-8B thresholds)
uv run --locked python -m analysis.predictors.benchmark \
    --input data/traces/copilot-2026-06-02-qwen3-8b.jsonl \
    --thresholds results/copilot-vastai-8b-2026-12-05/model/thresholds.yaml \
    --out-dir results/predictors-offline-2026-12-17/copilot
```

| Path | Contents |
|---|---|
| `copilot/metrics.csv`, `copilot/summary.json` | All 5 operating points (`b=4,8,16` pull; `b=8,16` recompute) on `copilot-2026-06-02-qwen3-8b` |
| `repo/metrics.csv`, `repo/summary.json` | All 5 operating points on `repo-browsecomp-plus` and `repo-swebench-verified` |

## Results at `b = 8`, `mode = recompute`

### Full-day GitHub Copilot (`108,082` held-out tool turns, `L*_0 = 443`, base rate `42.0%`)

| Regime | Predictor | Precision | Recall | F1 | PR-AUC | ROC-AUC | Offline oracle capture | Infer p50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `in_domain` | `classic_gbdt` | 0.493 | 0.922 | **0.643** | **0.623** | **0.723** | **62.6%** | 50.2 µs |
| `in_domain` | `session_markov` | 0.459 | 0.847 | 0.595 | 0.532 | 0.620 | 53.5% | 44.2 µs |
| `in_domain` | `arg_hashed_linear` | 0.423 | 0.990 | 0.593 | 0.521 | 0.597 | 56.8% | 48.5 µs |
| `in_domain` | `baseline_empirical` | 0.421 | 0.997 | 0.592 | 0.507 | 0.591 | 56.8% | 82.5 µs |
| `cold_start` | `classic_gbdt` | 0.495 | 0.903 | **0.639** | **0.600** | **0.706** | **61.4%** | 50.4 µs |
| `cold_start` | `session_markov` | 0.459 | 0.846 | 0.595 | 0.532 | 0.620 | 53.5% | 44.3 µs |
| `cold_start` | `arg_hashed_linear` | 0.425 | 0.981 | 0.593 | 0.519 | 0.598 | 56.6% | 48.7 µs |
| `cold_start` | `baseline_empirical` | 0.422 | 0.993 | 0.592 | 0.505 | 0.589 | 56.7% | 45.6 µs |

### Checked-in repository traces (`L*_0 = 971`, Qwen3-1.7B A100 thresholds)

| Benchmark (held-out turns, base rate) | Regime | Predictor | Precision | Recall | F1 | PR-AUC | ROC-AUC | Offline oracle capture | Infer p50 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `repo-browsecomp-plus` (1,270, 4.0%) | `in_domain` | `arg_hashed_linear` | 0.911 | 1.000 | **0.953** | **1.000** | **1.000** | **96.9%** | 40.2 µs |
| `repo-browsecomp-plus` (1,270, 4.0%) | `in_domain` | `session_markov` | 0.729 | 1.000 | 0.843 | 0.965 | 0.999 | 88.4% | 46.0 µs |
| `repo-browsecomp-plus` (1,270, 4.0%) | `in_domain` | `baseline_empirical` | 0.600 | 1.000 | 0.750 | 0.999 | 1.000 | 79.2% | 4.3 µs |
| `repo-browsecomp-plus` (1,270, 4.0%) | `in_domain` | `classic_gbdt` | 0.806 | 0.569 | 0.667 | 0.542 | 0.781 | 52.6% | 43.7 µs |
| `repo-browsecomp-plus` (1,270, 4.0%) | `cold_start` | `arg_hashed_linear` | 0.927 | 0.745 | **0.826** | 0.754 | 0.746 | **72.7%** | 39.8 µs |
| `repo-browsecomp-plus` (1,270, 4.0%) | `cold_start` | `classic_gbdt` | 0.760 | 0.745 | 0.752 | 0.754 | 0.746 | 67.2% | 45.2 µs |
| `repo-browsecomp-plus` (1,270, 4.0%) | `cold_start` | `session_markov` | 0.691 | 0.745 | 0.717 | 0.722 | 0.745 | 64.1% | 46.0 µs |
| `repo-browsecomp-plus` (1,270, 4.0%) | `cold_start` | `baseline_empirical` | 0.581 | 0.706 | 0.637 | **0.808** | **0.866** | 54.7% | 4.1 µs |
| `repo-swebench-verified` (2,751, 3.6%) | `in_domain` | `session_markov` | 0.915 | 0.860 | **0.887** | **0.931** | **0.990** | **83.5%** | 45.0 µs |
| `repo-swebench-verified` (2,751, 3.6%) | `in_domain` | `arg_hashed_linear` | 0.758 | 0.690 | 0.723 | 0.787 | 0.954 | 62.1% | 39.7 µs |
| `repo-swebench-verified` (2,751, 3.6%) | `in_domain` | `baseline_empirical` | 0.731 | 0.380 | 0.500 | 0.562 | 0.947 | 33.6% | 3.4 µs |
| `repo-swebench-verified` (2,751, 3.6%) | `in_domain` | `classic_gbdt`\* | 0.000 | 0.000 | 0.000 | 0.103 | 0.500 | −0.3% | 43.7 µs |
| `repo-swebench-verified` (2,751, 3.6%) | `cold_start` | `session_markov` | 0.876 | 0.780 | **0.825** | **0.825** | **0.870** | **74.6%** | 44.7 µs |
| `repo-swebench-verified` (2,751, 3.6%) | `cold_start` | `classic_gbdt` | 0.877 | 0.710 | 0.785 | 0.742 | 0.832 | 67.9% | 44.0 µs |
| `repo-swebench-verified` (2,751, 3.6%) | `cold_start` | `arg_hashed_linear` | 0.691 | 0.670 | 0.680 | 0.718 | 0.848 | 57.6% | 38.9 µs |
| `repo-swebench-verified` (2,751, 3.6%) | `cold_start` | `baseline_empirical` | 0.507 | 0.360 | 0.421 | 0.493 | 0.882 | 25.1% | 2.8 µs |

*\*On `repo-swebench-verified` (only 26 sessions total), the deterministic 25% hash split puts 6 sessions (1,183 turns) in `train` containing only 3 turns ≥ 971 tokens; because `classic_gbdt` freezes its offline residual table without refitting on the eval stream, its `in_domain` residual distribution collapses, whereas `cold_start` refits online and reaches 0.785 F1 / 0.742 PR-AUC.*

## Connection to online serving

Paired with [sim-baselines-2026-12-17](../sim-baselines-2026-12-17/README.md), these tables quantify the gap between offline length accuracy and live staging utility:

- Offline, predictors score well at ~40–50 µs latency: `classic_gbdt` reaches **0.723 ROC-AUC / 62.6% offline utility capture** on 108k held-out Copilot turns, and `arg_hashed_linear` / `session_markov` reach **0.93–1.00 PR-AUC** on BrowseComp-Plus and SWE-bench.
- Online on the calibrated 4-A100 Qwen3-8B `1p3d` layout (`c16`, 8 seeds), `classic_gbdt` uses only **21.7%** of dispatched warm-ups (6.9 used / 31.6 dispatched per seed, 19.9k wasted tokens/seed), and even the perfect `oracle` stages only 21.2/558.4 tool calls per seed because **69.7%** of skipped above-cutoff calls fail `wait_too_short` and **30.3%** fail `p_inflight_cap`.
