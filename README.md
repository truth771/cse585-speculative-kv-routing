# Speculative Routing for Disaggregated Agentic LLM Serving

When a coding agent calls a tool, the model pauses until the result arrives. A short result is cheap to process on the decode GPU that already holds the conversation. A long result can slow down other sessions sharing that GPU. Sending it to a separate prefill GPU avoids that slowdown, but the prefill GPU may need to rebuild part of the conversation before it can process the result.

Can we use the time spent waiting for the tool to rebuild that context? We call this **staging**. The router predicts how long the result will be and decides whether to start a warm-up on the prefill GPU. Once the tool returns, the router uses the actual result length to decide where to resume the conversation.

The experiments compare three ways to handle a tool call. The reactive baseline waits for the result before making a routing decision. The oracle knows the result length and wait time in advance, so it can start staging while the tool runs. The learned predictor estimates the result length from information available at the start of the call.

To see whether staging pays off, compare the time to first token (TTFT) for the same tool return across policies. The warm-up counts help explain the result by showing how often the router actually used the context it prepared.

## Getting started

Run the following commands from the repository root to install the local dependencies and check your setup. The tests use mock workers from `tests/support/`, so you can run them on a CPU.

```bash
uv sync
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

You can also [compare predictors and simulate routing on a CPU](#cpu-experiments) using the reference inputs in `sim/reference/`. Both the simulator and the [live trials](#live-trials) use the same Copilot trace. The [microbenchmarks](#microbenchmarks-and-calibration) are optional if you use the supplied routing table.

## Preparing the Copilot trace

Download the June 2, 2026 release of the Azure GitHub Copilot agent dataset into `data/external/raw/azure-copilot-agent-2026/date=2026-06-02/`. The converter turns the recorded token counts and timings into replay sessions and caps both tool and user waits at 60 seconds.

```bash
uv run --frozen python -m traces.convert_copilot "data/external/raw/azure-copilot-agent-2026/date=2026-06-02" \
    --max-wait-s 60 -o data/traces/copilot-2026-06-02-qwen3-8b.jsonl
```

If you plan to replay the trace on another host, copy the converted file to the same relative path there. Git excludes the `data/` directory.

## CPU experiments

### Comparing predictors

The offline benchmark evaluates how well four predictors anticipate long tool results before they arrive. It scores `baseline_empirical`, `session_markov`, `arg_hashed_linear` and `classic_gbdt` against the Qwen3-8B routing thresholds in `sim/reference/thresholds.yaml` by default.

```bash
uv run --locked python -m analysis.predictors.benchmark \
    --input data/traces/copilot-2026-06-02-qwen3-8b.jsonl \
    --out-dir runs/predictor_lab
```

For the Qwen3-1.7B cutoffs, pass `--thresholds analysis/model/thresholds.yaml`. To include public datasets, run `uv run python -m analysis.predictors.datasets download` and omit `--input` from the benchmark command. The benchmark will then search both `data/external/normalized/` and `data/traces/`.

### Simulating routing decisions

The simulator uses the proxy's routing logic to estimate how routing and staging affect latency. The baseline sweep compares six policies across eight seeds for two ways of dividing four GPUs between prefill and decode. The `1p3d` configuration assigns one GPU to prefill and three to decode, while `2p2d` splits them evenly.

```bash
uv run --locked python -m sim.baselines --out runs/sim/baselines
```

The [simulator guide](sim/README.md#projections) explains how to run the `grid`, `sensitivity` and `analyze` stages of `sim.projection` to study how the results change across model sizes from 8B to 405B parameters.

## Live trials

The live trials replay GitHub Copilot sessions with Qwen3-8B on four 40 GB A100 GPUs. One vLLM worker handles prefill and three handle decode. Each session stays with its assigned decoder, which can receive the updated context from the prefill worker after an offload. The trials disable context transfer in the reverse direction so warm-ups rebuild missing context on the prefill GPU.

On the serving host, install the GPU dependencies with `uv sync --group serve --frozen`. The deployment profiles in `deploy/env/` cover the four-GPU Vast.ai setup (`vastai`), a pair of RunPod A100s (`runpod`) and local mock workers (`mock`). You can inspect the worker commands and benchmark plan locally before launching either workload.

```bash
uv run python -m deploy.launch up --env vastai --deployment pd --dry-run
uv run python -m bench.micro resume --env runpod --dry-run
```

### Comparing the reactive baseline with the oracle

The reactive policy waits for each tool result before choosing where to process it. To measure what staging adds, run both policies with the same 16 concurrent sessions and arrival seed 0. Each trial lasts ten minutes. The comparison pairs returns from minutes three through ten, while warm-up counts cover the full run.

Run the commands below in Bash on the Vast.ai host. The shared settings allow one warm-up at a time, account for 150 ms of overhead and give real requests priority. If a real request reaches the prefill worker, it cancels the warm-up. To preview a trial locally, append `--set paths.hf_home=null --dry-run` to its `bash bench/reactive_oracle.sh` command.

```bash
trial=(
    --set deployments.pd.instances.P.serve_args.scheduling-policy=priority
    --set staging.warmup_priority=1
    --set staging.p_inflight_cap=1
    --set staging.warmup_overhead_s=0.15
    --set staging.preempt_on_p_arrival=true
)
bash bench/reactive_oracle.sh reactive 16 0 "${trial[@]}"
bash bench/reactive_oracle.sh oracle 16 0 "${trial[@]}" --set staging.preserve_reactive_routing=true
uv run --frozen python -m analysis.compare runs/reactive-oracle/copilot/vastai-c16
```

With `staging.preserve_reactive_routing=true`, the router calculates the offload threshold using only the context that would be available without warm-ups. This lets you measure whether staging speeds up requests that the reactive policy would already send to prefill.

### Replacing the oracle with a learned predictor

To evaluate staging with a learned predictor, train `classic_gbdt` on June 1 sessions and replay the June 2 trace. Using separate days keeps the evaluation sessions out of the training data.

Download the June 1 release alongside the June 2 data, then continue in the same Bash session to reuse the `trial` settings and compare the predictor with the reactive baseline.

```bash
mkdir -p data/predictors/qwen3-8b
uv run --frozen python -m traces.convert_copilot data/external/raw/azure-copilot-agent-2026/date=2026-06-01 \
    --max-wait-s 60 -o data/traces/copilot-2026-06-01-qwen3-8b.jsonl
uv run --frozen python -m proxy.predictors.pretrain --predictor classic_gbdt \
    --input data/traces/copilot-2026-06-01-qwen3-8b.jsonl \
    --out data/predictors/qwen3-8b/classic_gbdt-june01.npz
bash bench/reactive_oracle.sh predictive 16 0 "${trial[@]}" \
    --set predictor.name=classic_gbdt \
    --set predictor.checkpoint_file=data/predictors/qwen3-8b/classic_gbdt-june01.npz --set predictor.min_history=0
uv run --frozen python -m analysis.compare runs/reactive-oracle/copilot/vastai-c16
```

## Microbenchmarks and calibration

To build a routing table for your own hardware, first measure how prefill, context transfer and long tool results affect latency. The following sweeps use the RunPod A100 profile and write CSV files under `runs/micro/a100/<name>/`. You can narrow a sweep by passing `--only KEY=V1,V2` once for each parameter you want to restrict.

```bash
uv run --frozen python -m bench.micro interference --env runpod
uv run --frozen python -m bench.micro prefill --env runpod
uv run --frozen python -m bench.micro transfer --env runpod
uv run --frozen python -m bench.micro transfer --env runpod --victims
uv run --frozen python -m bench.micro resume --env runpod
uv run --frozen python -m bench.micro resume --env runpod --retention
```

The `transfer` and `resume` benchmarks automatically enable transfers from decode to prefill. For other diagnostics that need this direction, pass `--set vllm.kv_transfer.kv_connector_extra_config.bidirectional_kv_xfer=true`.

Fit the cost model with `uv run python -m analysis.model.calibrate MICRO_DIR --out PARAMS.json`, then follow the [cost model guide](analysis/model/README.md) to generate a routing table from the fitted parameters.

## Repository layout

| Directory | Purpose |
|---|---|
| `traces/` | Defines the session format and converts Copilot records into replayable traces |
| `replayer/` | Recreates requests and tool waits from recorded token counts and timings |
| `proxy/` | Assigns sessions to decoders, predicts result lengths and manages routing and staging |
| `deploy/` | Configures workers, launches trials and records the settings for each run |
| `bench/` | Runs microbenchmarks and live trials for the `upstream_offload`, `reactive`, `oracle` and `predictive` policies |
| `analysis/` | Computes per-run metrics and compares matched returns across policies |
| `analysis/model/` | Fits the cost model and generates routing thresholds |
| `analysis/predictors/` | Loads datasets and scores predictors offline |
| [`sim/`](sim/README.md) | Runs the proxy's routing logic in a Vidur-based simulator |
