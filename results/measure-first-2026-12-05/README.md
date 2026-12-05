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
| `model/a100_calibration.json` | Fitted A100 parameters, fit errors and held-out checks | `python -m analysis.model.calibrate results/measure-first-2026-12-05/a100 --out ...` |
| `model/gap_calibrated.csv` | Calibrated replay, with and without handles on every D turn | `scripts/calibrated_gap.py` |
| `predictor/report_summary.json` | Predictor scores on the held-out halves, without precision-recall curves or per-category detail | `python -m analysis.predictor_eval`, summarized |
| `predictor/per_category.csv` | Per-category predictor scores | `python -m analysis.predictor_eval` |
| `a40-tcp-baseline/` | RunPod A40 runs whose KV moved over TCP. A labeled baseline only; transfer-dependent numbers are inflated. | See its README |
| `a40-p2p-fault/p2p_suite.log` | Raw CUDA and NIXL peer-copy tests on a RunPod A40 host: lost writes, hung reads, GPU failure | `scripts/p2p_suite.sh` with `scripts/p2p_rw.py` and `scripts/nixl_pair.py` |

## Reproduce

- **Calibration.** `uv run python -m analysis.model.calibrate results/measure-first-2026-12-05/a100 --out PARAMS.json` reproduces `model/a100_calibration.json` exactly.
- **Replays.** The scripts in `scripts/` are the session versions that produced these files. Run them from the repository root with `PYTHONPATH=.`. Plan 06 lists moving them into `analysis/model/` with tests.
  - `project_gap.py model/eval_turns.json OUT.csv`
  - `calibrated_gap.py project_gap.py model/eval_turns.json model/a100_calibration.json OUT.csv`, run from `scripts/` so the relative paths resolve
