# Tool-output-aware routing for disaggregated agent serving

This repository replays agent sessions against one vLLM prefill server (P) and one or more decode servers (D). The proxy assigns each session to a decoder and decides where each resume runs. It tests whether staging a session's prefix on P during a tool wait speeds up long resumes.

The result is negative. Staging with a perfect predictor cut time to first token (TTFT) by tens of milliseconds on the few resumes it covered. It did not improve resumes overall in the live trials or in the simulator.

## Components

| Path | Role |
|---|---|
| `proxy/` | Extended vLLM multi-turn proxy with the routing policies, staging and the output-length predictors |
| `replayer/` | Turns session JSONL into timed token-ID requests and tool waits |
| `traces/` | Session schema and the Azure GitHub Copilot trace converter |
| `sim/` | Vidur-based simulator that runs the proxy logic without GPUs. [sim/README.md](sim/README.md) |
| `analysis/` | Per-run metrics and paired comparison (`compare`), plus the cost-model and predictor labs |
| `analysis/model/` | Spec-based cost model, routing-table generation and calibration. [analysis/model/README.md](analysis/model/README.md) |
| `analysis/predictors/` | Offline scorer and dataset loaders that benchmark the proxy predictor designs on public and local agent traces |
| `bench/micro/` | Microbenchmark sweeps that feed the cost-model calibration |
| `bench/reactive_oracle.sh` | Runs one `reactive`, `oracle` or `upstream_offload` trial on the Copilot trace |
| `deploy/` | Configuration, environment overlays, worker launch, run isolation and provenance |
| `paper/` | Paper source. [paper/README.md](paper/README.md) |

Environment overlays live in `deploy/env/`. Use `--env runpod` on a RunPod A100 pair, `--env vastai` for four 40 GB A100s on Vast.ai, and `--env mock` for local smoke runs.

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
```

## Reproducing the experiments

Renting, bootstrapping and tearing down the A100 instances is in [deploy/vastai.md](deploy/vastai.md). The simulator reference inputs live in `sim/reference/` and its workflow is documented in [sim/README.md](sim/README.md).

### Microbenchmarks

Run these on a bootstrapped A100 host from the repository root. Each microbenchmark writes a CSV under `runs/micro/a100/<name>/`. `--only KEY=V1,V2` restricts a sweep to the listed grid values and can repeat.

```bash
uv run --frozen python -m bench.micro interference --env runpod
uv run --frozen python -m bench.micro prefill --env runpod
uv run --frozen python -m bench.micro transfer --env runpod
uv run --frozen python -m bench.micro transfer --env runpod --victims
uv run --frozen python -m bench.micro resume --env runpod
uv run --frozen python -m bench.micro resume --env runpod --retention
```

`uv run python -m analysis.model.calibrate MICRO_DIR --out PARAMS.json` fits the cost model to these sweeps. [analysis/model/README.md](analysis/model/README.md) covers publishing the routing table from the fit.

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

On the prepared instance, omit the local override and `--dry-run`. Run the policies with the same concurrency and seed. Use 36 sessions in flight on 40 GB GPUs and 90 on 80 GB GPUs, so that the decoders are full. All trials disable D-to-P handle export and reuse. P-to-D transfer stays enabled.

```bash
uv run --frozen python -m analysis.compare runs/reactive-oracle/copilot/vastai-c36  # vastai-c90 on 80 GB GPUs
```

The same-GPU probe, the reverse-transfer P/D correctness checks, and the `transfer` and `resume` microbenchmarks enable D-to-P transfer automatically. For other handle-specific diagnostics, set `--set vllm.kv_transfer.kv_connector_extra_config.bidirectional_kv_xfer=true`.
