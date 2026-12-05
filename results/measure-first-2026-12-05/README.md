# Measure-first results, 2026-12-05

These files back the numbers in [plan 06](../../plan/06_measure_first.md). They are a curated copy of local run outputs under `runs/`, which git ignores. Worker logs, Prometheus snapshots and per-request traces stay local.

## Contents

| Path | What it holds | Produced by |
|---|---|---|
| `a100/` | 2x A100 SXM 80GB calibration sweeps at b = 16, laid out as `calibrate.py` reads them | `scripts/run_calib.sh`, then `scripts/run_calib_rescheduled.sh` after the 5-repeat `resume` pace overran the budget |
| `a100/preflight/` | GPU topology, data-checked link probe and a 256 MB NIXL read between the GPUs | `scripts/run_calib.sh` |
| `a100/env.json` | Packages, driver, GPUs and topology of the pod | `deploy.capture_env` |
| `model/eval_turns.json` | Token counts, waits and tool categories for the 50 held-out sessions (5,257 turns). No trace text. | `scripts/export_turns.py` on the 4090 host, which has the trace tokenizer |
| `model/gap_summary.csv` | Spec-parameter replay of every policy, setup, workload, wait scale and load | `scripts/project_gap.py` |
| `model/a100_calibration.json` | Initial A100 fit before the supplemental transfer sweeps | `analysis.model.calibrate` at `6e67cfd` |
| `model/gap_calibrated.csv` | Calibrated replay, with and without handles on every D turn | `scripts/calibrated_gap.py` |
| `predictor/report_summary.json` | Predictor scores on the held-out halves, without precision-recall curves or per-category detail | `python -m analysis.predictor_eval`, summarized |
| `predictor/per_category.csv` | Per-category predictor scores | `python -m analysis.predictor_eval` |
| `a100/transfer/`, `a100/transfer_victims/`, `a100/resume_16k_4k/` | Unloaded 4k, 16k and 39k transfers, loaded 8k and 32k transfers, and the 16k/4k staged cell. The unloaded CSV also includes the original 64-token sweep. | `scripts/run_transfer.sh` for the supplemental measurements |
| `model/a100_calibration_v2.json`, `model/thresholds_a100.yaml` | Fit using the pooled A100 measurements and the routing table generated from it | `analysis.model.calibrate`, then `analysis.model.thresholds --calibration` |
| `model/gap_calibrated_v2_split25.csv` | Offline replay at b = 4 and 16 on the 25% training split, including always staging with handles | `analysis.model.project_replay run` |
| `predictor/report_split25_a100_summary.json` | Aggregate scores for the 8k pull scenario at b = 4, 8 and 16. Includes input and table hashes. | Local `analysis.predictor_eval` |
| `a40-tcp-baseline/` | RunPod A40 runs whose KV moved over TCP. A labeled baseline only; transfer-dependent numbers are inflated. | See its README |
| `a40-p2p-fault/p2p_suite.log` | Raw CUDA and NIXL peer-copy tests on a RunPod A40 host: lost writes, hung reads, GPU failure | `scripts/p2p_suite.sh` with `scripts/p2p_rw.py` and `scripts/nixl_pair.py` |
| [`reactive-oracle-d-handles-r0075.json`](reactive-oracle-d-handles-r0075.json) | Matched A100 trials with D handles. Both saturated D's KV cache; zero handle-eligible foreground turns paired. Not a speedup measurement. | `bench/reactive_oracle.sh` at the recorded source commit |

## Reproduce

- **Current fit and routing table.** Run from the repository root.

  ```bash
  uv run python -m analysis.model.calibrate results/measure-first-2026-12-05/a100 --out runs/model/a100_calibration_v2.json
  uv run python -m analysis.model.thresholds --calibration runs/model/a100_calibration_v2.json \
      --thresholds runs/model/thresholds_a100.yaml
  ```

- **25% replay and predictor evaluation.** The captures and split files are local inputs. The predictor summary records the inputs and their hashes.

  ```bash
  uv run python -m analysis.model.project_replay export \
      data/split25/swebench-verified/eval.jsonl data/split25/browsecomp-plus/eval.jsonl \
      --out runs/model/eval_turns_split25.json
  uv run python -m analysis.model.project_replay run runs/model/eval_turns_split25.json \
      --params runs/model/a100_calibration_v2.json --b 4 16 --wait-scale 1 --prediction-s 0.05 \
      --out runs/model/gap_calibrated_v2_split25.csv
  uv run python -m analysis.predictor_eval --name split25_a100 \
      --swebench-traces data/traces/swebench-verified.jsonl \
      --browsecomp-traces data/traces/browsecomp-plus.jsonl \
      --split-root data/split25 --runs-root data/predeval \
      --thresholds runs/model/thresholds_a100.yaml --max-model-len 40960 --margin-tokens 0 --filler-seed 0
  ```

- **Initial replays.** The scripts in `scripts/` produced the archived 50-session results. Set `PYTHONPATH` to the repository root.
  - `project_gap.py model/eval_turns.json OUT.csv`
  - `calibrated_gap.py project_gap.py model/eval_turns.json model/a100_calibration.json OUT.csv`, run from `scripts/` so the relative paths resolve
