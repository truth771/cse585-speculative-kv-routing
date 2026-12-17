# Tool-output-aware routing for disaggregated agent serving

This repository replays agent sessions against one vLLM prefill server (P) and one or more decode servers (D). The proxy assigns each session to a decoder and decides where each resume runs. It tests whether staging a session's prefix on P during a tool wait speeds up long resumes.

The result is negative. Staging with a perfect predictor cut time to first token (TTFT) by tens of milliseconds on the few resumes it covered. It did not improve resumes overall in the live trials or in the simulator. The archived data is in `results/`.

## Components

| Path | Role |
|---|---|
| `proxy/` | Extended vLLM multi-turn proxy with the routing policies, staging, the output-length predictors and decode admission |
| `replayer/` | Turns session JSONL into timed token-ID requests and tool waits |
| `traces/` | Session schema and the Azure GitHub Copilot trace converter |
| `sim/` | Vidur-based simulator that runs the proxy logic without GPUs. [sim/README.md](sim/README.md) |
| `analysis/` | Per-run metrics and paired comparison (`compare`), plus the cost-model and predictor labs |
| `analysis/model/` | Spec-based cost model, routing-table generation and calibration. [analysis/model/README.md](analysis/model/README.md) |
| `analysis/predictors/` | Predictor exploration lab |
| `bench/gates/` | Hardware gates: `bringup`, `nixl_same_gpu`, `pd_correctness`, `retention`, `interference`, `link` and `staging_gain`. Each writes `results/gates/<name>.json` |
| `bench/micro/` | Microbenchmark sweeps that feed the cost-model calibration |
| `bench/link_probe.py` | GPU copy bandwidth and peer-access probe |
| `bench/reactive_oracle.sh` | Runs one `reactive`, `oracle` or `upstream_offload` trial on the Copilot trace |
| `deploy/` | Configuration, environment overlays, worker launch, run isolation and provenance |
| `plan/` | Design documents. Start with [plan/00_master_plan.md](plan/00_master_plan.md) |

Environment overlays live in `deploy/env/`. Use `--env 4090` on the RTX 4090 host, `--env runpod` on a RunPod A100 pair, `--env vastai` for four 40 GB A100s or `--env vastai-2gpu` for two, and `--env mock` for local smoke runs.

## Local development

```bash
uv sync
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

The local environment has no GPU packages. Tests use mock workers from `tests/support/`. Serving hosts use `uv sync --group serve --frozen`.

Dry runs print worker commands and plans without starting anything:

```bash
uv run python -m deploy.launch up --env vastai --deployment pd --dry-run
uv run python -m bench.micro resume --env runpod --dry-run
uv run python -m bench.gates pd_correctness --env runpod --dry-run
```

## How the archived results were produced

| Result | Where |
|---|---|
| Measure-first calibration and the model replay | [results/measure-first-2026-12-05/README.md](results/measure-first-2026-12-05/README.md) and [plan/06_measure_first.md](plan/06_measure_first.md) |
| Copilot trials, Qwen3-1.7B | [results/copilot-vastai-2026-12-05/README.md](results/copilot-vastai-2026-12-05/README.md) |
| Copilot trials, Qwen3-8B | [results/copilot-vastai-8b-2026-12-05/README.md](results/copilot-vastai-8b-2026-12-05/README.md) |
| Simulator projection across models and layouts | [results/sim-projection-2026-12-17/README.md](results/sim-projection-2026-12-17/README.md) and [sim/README.md](sim/README.md) |

Renting, bootstrapping and tearing down the A100 instances is in [deploy/vastai.md](deploy/vastai.md). The order of work, gates and decision rules are in [plan/06_measure_first.md](plan/06_measure_first.md).

### Hardware gates and microbenchmarks

Run these on a bootstrapped A100 host from the repository root. Each microbenchmark writes a CSV under `runs/micro/a100/<name>/`. `--only KEY=V1,V2` restricts a sweep to the listed grid values and can repeat. [plan/04_benchmarking.md](plan/04_benchmarking.md) defines every gate and sweep.

```bash
uv run --frozen python -m bench.gates bringup --env runpod
uv run --frozen python -m bench.gates nixl_same_gpu --env 4090
uv run --frozen python -m bench.gates pd_correctness --env runpod
uv run --frozen python -m bench.link_probe --out runs/micro/a100/link --env runpod

uv run --frozen python -m bench.micro decode --env runpod
uv run --frozen python -m bench.micro interference --env runpod
uv run --frozen python -m bench.micro prefill --env runpod
uv run --frozen python -m bench.micro transfer --env runpod
uv run --frozen python -m bench.micro resume --env runpod
uv run --frozen python -m bench.micro resume --env runpod --retention
uv run --frozen python -m bench.micro queue --env runpod

uv run --frozen python -m bench.gates retention
uv run --frozen python -m bench.gates interference
uv run --frozen python -m bench.gates link
uv run --frozen python -m bench.gates staging_gain --thresholds analysis/model/thresholds.yaml
```

The `retention`, `interference` and `link` gates read the microbenchmark output and start no workers. `staging_gain` is scored after calibration with `uv run python -m analysis.model.calibrate MICRO_DIR --out PARAMS.json`.

### Adaptive routing and oracle recompute trials

The trials replay Azure GitHub Copilot coding-agent sessions. Download the dataset's daily release into `data/external/raw/azure-copilot-agent-2026/` and convert it, capping tool and user waits at 60 seconds. Copy the output to the same path on the instance, since `data/` is not in git.

```bash
uv run --frozen python -m traces.convert_copilot "data/external/raw/azure-copilot-agent-2026/date=2026-06-02" \
    --max-wait-s 60 -o data/traces/copilot-2026-06-02.jsonl
```

The trial command takes a policy, the number of sessions in flight, and an arrival seed. It runs on the Vast.ai profile unless `BENCH_ENV` names another. Dry-run the launch plans locally before provisioning.

```bash
bash bench/reactive_oracle.sh upstream_offload 36 0 --set paths.hf_home=null --dry-run
bash bench/reactive_oracle.sh reactive 36 0 --set paths.hf_home=null --dry-run
bash bench/reactive_oracle.sh oracle 36 0 --set paths.hf_home=null --dry-run
```

On the prepared instance, omit the local override and `--dry-run`. Run the policies with the same concurrency and seed. Use 36 sessions in flight on 40 GB GPUs and 90 on 80 GB GPUs, so that the decoders are full. All trials disable D-to-P handle export and reuse. P-to-D transfer stays enabled. [Plan 06](plan/06_measure_first.md#adaptive-routing-and-oracle-recompute-comparison) defines the comparisons, warm-up and scoring windows.

```bash
uv run --frozen python -m analysis.compare runs/reactive-oracle/copilot/vastai-c36  # vastai-c90 on 80 GB GPUs
```

The same-GPU probe, the reverse-transfer P/D correctness checks, and the `transfer` and `resume` microbenchmarks enable D-to-P transfer automatically. For other handle-specific diagnostics, set `--set vllm.kv_transfer.kv_connector_extra_config.bidirectional_kv_xfer=true`.

## Decode admission

`proxy.admission` is off by default. Enable it for a deployment that serves agentic token-ID completions. Set `decode_capacity_tokens` to the decode worker's reported KV capacity and `resume_reserve_tokens` to the headroom kept for existing-session resumes.

The proxy queues resumes ahead of new starts and reserves the block-rounded prompt and generation budget until decode finishes. Before it admits a new start, it also checks live decode KV usage. Agentic requests must set a positive integer `max_tokens`. Requests that exceed their token budget receive HTTP 400. Requests that wait longer than `wait_timeout_s` (default 90 seconds) receive HTTP 503.

Only agentic completions take reservations. Send other completion traffic to a separate worker pair so that it cannot use the reserved KV.
