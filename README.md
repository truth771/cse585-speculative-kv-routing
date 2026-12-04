# Speculative routing of tool-call output

CSE 585 (Fall 2026). This repo contains a trace replayer and an extension of vLLM's multi-turn disaggregation proxy. The proxy routes each turn between a prefill worker (P) and a decode worker (D). Staging policies warm P's prefix cache during the tool wait; the resume route still uses the actual append length.

Use the [local mock tests](#local-development) to verify routing and staging without GPUs.

## Layout

| Path | What it is |
|---|---|
| `traces/schema.py` | Session schema and validator (`python -m traces.schema check FILE`) |
| `traces/convert_base.py` | Base class for converters (one module per source) |
| `traces/stats.py` | Summary stats of a session file |
| `traces/fixtures/` | Three hand-made sessions (text, parallel calls + user turn, text-less) for tests and smoke runs |
| `replayer/tokens.py` | Token IDs from the model's own chat template; filler for text-less outputs |
| `replayer/latency.py` | Tool-wait model (recorded, else sampled); `fit` subcommand |
| `replayer/session.py` | Plans a session (all segments and waits) and truncates it to the context |
| `replayer/replay.py` | Open/closed-loop replayer, streaming client, logs, metrics snapshots |
| `proxy/server.py`, `proxy/executor.py` | Validate replay requests and events, execute P/D plans, and stream responses |
| `proxy/policies/` | Routing and staging decisions, one policy per proxy process |
| `proxy/session.py`, `proxy/staging.py` | Own session prefixes, single-use D handles and background P warm-ups |
| `proxy/predictor.py`, `proxy/cost.py` | Estimate tool output and wait distributions and read routing thresholds |
| `proxy/upstream/` | Unmodified vLLM reference proxy for parity checks |
| `analysis/predictor_split.py`, `analysis/predictor_eval.py` | Prepare training history and score the held-out predictor |
| `deploy/config.yaml` | The one config file for everything |
| `deploy/latency.yaml` | Latency model: **placeholders** the team fills in |
| `deploy/launch.py`, `launch_pd.sh`, `launch_colocated.sh` | Start/stop vLLM instances |
| `deploy/run.py`, `slurm/run.sbatch` | One command: deploy → replay → analysis |
| `deploy/capture_env.py`, `versions.lock` | Records versions, driver and GPU topology per run |
| `analysis/metrics.py`, `plots.py`, `equivalence.py` | Derived metrics, CDF plots, cross-policy output check |
| `tests/mock_vllm.py` | Mock vLLM server (P/D handshake, prefix cache, streaming) |

## Local development

```bash
uv sync          # Python 3.12 env from uv.lock
uv run pytest    # first run downloads the Qwen tokenizer files (a few MB)
```

## GPU setup

Great Lakes, once, on a login node:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone <repo> && cd <repo>
export HF_HOME=<a directory on /scratch>/hf      # also set paths.hf_home in deploy/config.yaml
uv sync --group serve                            # vllm 0.34.0, nixl 1.5.2, torch 2.14.0
```

`uv.lock` pins the full tree; `deploy/versions.lock` lists the versions that matter, and every run records mismatches in its `env.json`.

## First bring-up on a GPU node (0.5B model)

1. Get two GPUs: `srun -A engin1 -p spgpu --gres=gpu:2 --cpus-per-task=8 --mem=64G -t 01:00:00 --pty bash`
2. Start P and D and check how KV moves:
   `deploy/launch_pd.sh --set vllm.env.UCX_PROTO_INFO=y`
   KV reads should show `cuda_ipc`, not `tcp` or the `mlx5_0` NIC, in `runs/servers-pd/logs/{P,D}.log`. If not, set `vllm.env.UCX_TLS` (commented in the config). The spgpu GPUs are in Exclusive Process mode, so nothing else may touch them.
3. Smoke run on the fixtures (second shell, same node):
   ```bash
   uv run --group serve python -m deploy.run --reuse-servers --deployment pd --policy upstream_offload \
     --sessions traces/fixtures/sample_sessions.jsonl --set replay.num_sessions=3 --set replay.mode=closed \
     --set replay.latency_model=traces/fixtures/latency_smoke.yaml
   ```
4. Correctness checks before any timing run:
   - **Output equivalence:** run the policies on the same 5 sessions with `--set replay.ignore_eos=false --set replay.log_token_ids=true`, then `uv run python -m analysis.equivalence RUN_UPSTREAM RUN_DECODE_INLINE [OTHER_RUNS ...]`. The replay session and turn IDs must match across runs, and no logged request may have failed. Divergence in the first tokens of a resume is a signal to check KV placement.
   - **Prefix hits:** `analysis/summary.json` → `prefix_hit_ratio_resume` near 1. On P under `upstream_offload`, `vllm:prompt_tokens_by_source` in `prometheus_deltas` shows how much P computed locally versus loaded.
   - **TTL and failures:** `kv_load_failure_policy` is `fail`, so expired or failed pulls show up as errors in `requests.jsonl` and in `vllm:nixl_num_kv_expired_reqs`, never as silent recomputes.

## Running

```bash
# One run on its own allocation (defaults to profile dev; use --set profile=prod for timing runs)
sbatch deploy/slurm/run.sbatch --deployment pd --policy upstream_offload --sessions FILE \
  --set profile=prod --set replay.rate=0.2

# Direct replay to one plain vLLM server
uv run --group serve python -m deploy.run --deployment single --target vllm --sessions FILE --set replay.mode=closed

# Several runs on servers that stay up (prefix caches are reset between runs)
deploy/launch_pd.sh --set profile=prod            # shell 1
uv run python -m deploy.run --reuse-servers --deployment pd --policy upstream_offload --sessions FILE \
  --set profile=prod --set replay.mode=closed --set replay.latency_scale=0.5

# Check truncation and latency coverage on the fixtures without any server
uv run python -m replayer.replay --sessions traces/fixtures/sample_sessions.jsonl --plan-only \
  --set replay.num_sessions=3 --set replay.latency_model=traces/fixtures/latency_smoke.yaml

# Compare runs; the last row is the coefficient of variation
python -m analysis.metrics RUN1 RUN2 RUN3 --compare
python -m analysis.plots RUN1 RUN2 --compare -o runs/compare
```

Sweeps use `--set`: `replay.rate`, `replay.latency_scale`, `replay.seed`, `replay.mode`, `replay.concurrency`. Each run writes `runs/<run_id>/` with `config.yaml` (resolved), `run_meta.json`, `env.json`, `topo.txt`, `logs/`, `requests.jsonl`, `sessions.jsonl`, `plan_report.json`, `metrics/` and `analysis/`. Runs targeting the proxy also write `proxy.jsonl`.

## What the replayer sends

- **Requests:** `POST /v1/completions` with a token-ID `prompt`, `max_tokens` = recorded assistant length, `ignore_eos`, `temperature: 0`, `stream`, `stream_options.include_usage`, `return_token_ids`. The generated token IDs are appended as returned, so every prompt is an exact prefix of the next one.
- **Metadata:** a top-level `agentic` object identifies the session and turn and describes the append and its observations. The proxy validates it against the prompt and session state and strips it before forwarding. Direct replay to vLLM omits it.
- **Events:** `POST /agentic/tool_call` after a completion describes the upcoming observations and can include the replayed wait and append length as ground truth. The proxy logs that ground truth for evaluation; only `oracle` can use it for decisions. `POST /agentic/session_end` closes the session.
- **`new_tokens`** on a resume is the appended segment: the end-of-turn token, the tool-result wrapper and the next assistant header, plus the output. For Qwen the wrapper adds about 11 tokens per tool result, which is why the replayed and trace CDFs separate slightly at small lengths.

[`proxy/server.py`](proxy/server.py) defines the validated metadata and event contracts.

## Proxy policies

The `pd` deployment supports six routing policies: `upstream_offload` (default), `decode_inline`, `reactive`, `stage_always`, `predictive`, and `oracle`.

`deploy.run` starts the proxy automatically for `replay.target: proxy`. With workers already running, the standalone entry point is:

```bash
uv run python -m proxy.server --config deploy/config.yaml --policy upstream_offload --log proxy.jsonl --run-id local
```

`reactive`, `stage_always`, `predictive`, and `oracle` require a completion-time thresholds file at `cost.thresholds_file`. `predictive` learns online and can preload the training split with `predictor.history_file`. `oracle` uses known append lengths and waits with the staging heuristic; it is not an optimal baseline. For staging policies, set the workers' cache block size in `vllm.serve_args.block-size`.

See [`proxy/policies/base.py`](proxy/policies/base.py) for policy interfaces and route labels, and [`proxy/records.py`](proxy/records.py) for the decision log schema.

### Offline predictor evaluation

Use the original converted traces for both workloads. The offline planner uses the tokenizer declared in each trace, while live replay uses the selected profile's `model.tokenizer` (or `model.name` if unset). Use traces converted with the same tokenizer and chat template as live replay so token lengths and truncation agree.

These commands reject traces that require a tokenizer revision or template the replayer cannot honor. Before evaluating captured traces, verify that split, evaluation, and live replay use the same pinned tokenizer and template.

Before running the evaluator, obtain the completion-time thresholds YAML for the live setup. The configured default, `analysis/model/thresholds.yaml`, is not shipped with this repository. Pass the file used by `cost.thresholds_file` to `--thresholds`. Its `theta_r_tokens` must match the workers' `kv_recompute_threshold`.

Run from the repository root. This example uses a 32,768-token context and a thresholds file at the configured default path:

```bash
uv run python -m analysis.predictor_split SWE.jsonl --benchmark swebench-verified --max-model-len 32768
uv run python -m analysis.predictor_split BROWSE.jsonl --benchmark browsecomp-plus --max-model-len 32768
uv run python -m analysis.predictor_eval --name NAME \
  --swebench-traces SWE.jsonl --browsecomp-traces BROWSE.jsonl \
  --thresholds analysis/model/thresholds.yaml --max-model-len 32768
```

Set `--max-model-len` to the live model profile's `max_model_len`. Match `--margin-tokens`, `--latency-model`, `--seed`, `--filler-corpus`, and `--filler-seed` to the corresponding `replay.*` settings in both split commands and the evaluator. Match the evaluator's `--latency-scale` to `replay.latency_scale`.

Each split command writes `history.jsonl` and `split.json` under `analysis/predictor/<benchmark>/`. The evaluator verifies those artifacts against the original traces and planner inputs, then writes `report.json` and `per_category.csv` under `runs/predictor_eval/NAME/`. Precision and recall score length predictions; live staging also depends on wait, cost, and worker capacity. Offline evaluation and live replay categorize tools using `Session.source`.

For live held-out replay, add `--eval-jsonl EVAL.jsonl` to the split command for the workload, then run with `--sessions EVAL.jsonl --set replay.num_sessions=null`. To preload the same workload's training history, use `--policy predictive --set predictor.history_file=analysis/predictor/<benchmark>/history.jsonl`. Leave `predictor.history_file` null for a cold start. Match the replay export and any preload against `eval_sha256` and `history_sha256` from the same manifest. Regenerate artifacts when the trace or planner inputs change.

## Decisions (agreed 2026-11-30)

- vLLM 0.34.0. v0.33 is the first release where streamed responses carry `kv_transfer_params`.
- Qwen2.5-7B-Instruct for timing runs; Qwen2.5-0.5B-Instruct for development (same tokenizer and template).
- A40s on `spgpu`, with each job's GPU topology recorded per run.
- 32k context; sessions are truncated at the last turn that fits.
- Serving settings are identical on every server: `max_num_batched_tokens=2048`, block size 16, `--generation-config vllm`.
- Roles are `kv_producer` and `kv_consumer` (`kv_both` is deprecated), with `bidirectional_kv_xfer` on both.
- Schema: a list of observations per turn, and nullable text with filler tokens.
- Latency comes from recorded traces, else from per-tool placeholders (which can be fitted from recorded traces).
- Greedy decoding.

## Converters still to write

Each is one subclass of `traces/convert_base.Converter`.

- **SWE-bench (primary):** SWE-agent's SWE-bench Verified trajectories on the leaderboard's public S3, `s3://swe-bench-submissions/verified/20250522_sweagent_claude-4-sonnet-20250514/trajs/` (500 sessions).
  - `trajectory[i].execution_time` is the recorded tool latency.
  - `history` has structured `tool_calls`, and observations as `role: tool`.
  - This run's history is append-only (a `cache_control` processor). Other runs that elide old observations (`last_n_observations`) aren't.
- **Predictor training volume:** `nebius/SWE-rebench-openhands-trajectories` (CC-BY-4.0). OpenAI-style tool calls, no latency.
- **TraceLab** (`uw-syfi/TraceLab` release `v0.0.1`, CC-BY-4.0):
  - Lengths and latencies only: `tools[].tool_name`, `input_chars`, `result_chars`, `tool_wall_latency_ms`, `tool_internal_latency_ms`.
  - Split sessions at user messages and at compaction.
  - Convert characters to tokens with ratios measured on the SWE-bench outputs.
- **tau-bench (held out):** `historical_trajectories/*.json`, OpenAI format. Simulated-user turns become `kind: user` observations.

After conversion, the team fills in `deploy/latency.yaml` (or runs `python -m replayer.latency fit`), sets `decoder_kv_blocks_ttl` to the longest scaled tool wait plus a margin, and sets the SLO targets.
