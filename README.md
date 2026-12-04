# Speculative routing of tool-call output: Steps 1–2

CSE 585 (Fall 2026). This repo holds the trace replayer (Step 1) and the disaggregated baselines on vLLM (Step 2): `colocated`, `baseline_disagg` and `always_offload`, behind a router whose policy hooks Steps 4–5 plug into.

The replayer can run against mock vLLM servers for local tests. The agent trace pipeline captures SWE-bench Verified and BrowseComp-Plus sessions on the GPU host for replay.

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
| `router/server.py` | Async proxy: routes by policy, streams back, logs every phase |
| `router/policies/` | `base.py` (interface), `colocated.py`, `baseline_disagg.py`, `always_offload.py` |
| `deploy/config.yaml` | The one config file for everything |
| `deploy/latency.yaml` | Latency model: **placeholders** the team fills in |
| `deploy/launch.py`, `launch_pd.sh`, `launch_colocated.sh` | Start/stop vLLM instances |
| `deploy/run.py`, `slurm/run.sbatch` | One command: deploy → replay → analysis |
| `deploy/capture_env.py`, `versions.lock` | Records versions, driver and GPU topology per run |
| `analysis/metrics.py`, `plots.py`, `equivalence.py` | Derived metrics, CDF plots, cross-policy output check |
| `tests/mock_vllm.py` | Mock vLLM server (P/D handshake, prefix cache, streaming) |

## Setup

Laptop (no GPU, no vLLM):

```bash
uv sync          # Python 3.12 env from uv.lock
uv run pytest    # first run downloads the Qwen tokenizer files (a few MB)
```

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
   uv run --group serve python -m deploy.run --reuse-servers --deployment pd --policy always_offload \
     --sessions traces/fixtures/sample_sessions.jsonl --set replay.num_sessions=3 --set replay.mode=closed \
     --set replay.latency_model=traces/fixtures/latency_smoke.yaml
   ```
4. Correctness checks before any timing run (handoff §6.3):
   - **Output equivalence:** run `colocated` (on `--deployment colocated`), `baseline_disagg` and `always_offload` on 5 sessions with `--set replay.ignore_eos=false --set replay.log_token_ids=true`, then `python -m analysis.equivalence RUN_COLOCATED RUN_BASELINE RUN_OFFLOAD`. Divergence in the first tokens of a resume means misplaced KV.
   - **Prefix hits:** `analysis/summary.json` → `prefix_hit_ratio_resume` near 1. On P under `always_offload`, `vllm:prompt_tokens_by_source` in `prometheus_deltas` shows how much P computed locally versus loaded.
   - **D-block release:** rerun with `--set router.release_d_blocks=true`. `router.jsonl` should show `release` events with status 200, and D's `vllm:kv_cache_usage_perc` in `metrics/poll.jsonl` should drop after sessions end. Each release leaves one block leased on P that expires after `kv_lease_duration`, so it also counts in P's `vllm:nixl_num_kv_expired_reqs`.
   - **TTL and failures:** `kv_load_failure_policy` is `fail`, so expired or failed pulls show up as errors in `requests.jsonl` and in `vllm:nixl_num_kv_expired_reqs`, never as silent recomputes.

## Running

```bash
# One run on its own allocation (defaults to profile dev; use --set profile=prod for timing runs)
sbatch deploy/slurm/run.sbatch --deployment pd --policy baseline_disagg --sessions FILE \
  --set profile=prod --set replay.rate=0.2

# Step 1 exit check: straight to one plain server, no router
python -m deploy.run --deployment single --target vllm --sessions FILE --set replay.mode=closed

# Several runs on servers that stay up (prefix caches are reset between runs)
deploy/launch_pd.sh --set profile=prod            # shell 1
python -m deploy.run --reuse-servers --policy always_offload --sessions FILE --set replay.latency_scale=0.5   # shell 2

# Check truncation and latency coverage without any server
python -m replayer.replay --sessions FILE --plan-only

# Compare runs; the last row is the coefficient of variation (Step 2 exit: < 5%)
python -m analysis.metrics RUN1 RUN2 RUN3 --compare
python -m analysis.plots RUN1 RUN2 --compare -o runs/compare
```

Sweeps use `--set`: `replay.rate`, `replay.latency_scale`, `replay.seed`, `replay.mode`, `replay.concurrency`. Each run writes `runs/<run_id>/` with `config.yaml` (resolved), `run_meta.json`, `env.json`, `topo.txt`, `logs/`, `requests.jsonl`, `sessions.jsonl`, `router.jsonl`, `plan_report.json`, `metrics/` and `analysis/`.

## What the replayer sends

- **Requests:** `POST /v1/completions` with a token-ID `prompt`, `max_tokens` = recorded assistant length, `ignore_eos`, `temperature: 0`, `stream`, `stream_options.include_usage`, `return_token_ids`. The generated token IDs are appended as returned, so every prompt is an exact prefix of the next one.
- **Metadata:** a top-level `agentic` field (`session_id`, `turn_idx`, `request_kind`, `new_tokens`, `prompt_len`, `observations`, `tool_output_len`). The router removes it; when the replayer targets vLLM directly it isn't sent.
- **Events:** `POST /agentic/tool_call` at the end of each assistant turn. It carries the tool names and arguments, `predicted_latency_s` (the latency model's median) and an `oracle` block with the true wait and output length, for the oracle policy only. `POST /agentic/session_end` follows the last request.
- **`new_tokens`** on a resume is the appended segment: the end-of-turn token, the tool-result wrapper and the next assistant header, plus the output. For Qwen the wrapper adds about 11 tokens per tool result, which is why the replayed and trace CDFs separate slightly at small lengths.

## Adding a policy (Steps 4–5)

Subclass `router.policies.base.Policy` and register it in `router/policies/__init__.py`.
- `route()` returns a `RoutePlan`: prefill-only phases, then one generate phase. Each phase says which instance to use and which `kv_transfer_params` to attach (a dict, `None`, or `FROM_PREVIOUS`).
- `on_tool_call()` receives the event above.
- `ctx.spawn()` runs background requests, such as Step 4's warm-up.
- `ctx.release_d_blocks()` frees blocks D is holding.
- Per-session state lives in `router/state.py`, with an `extra` dict for policy data.

## Decisions (agreed 2026-11-30)

- vLLM 0.34.0. v0.33 is the first release where streamed responses carry `kv_transfer_params`.
- Qwen2.5-7B-Instruct for timing runs; Qwen2.5-0.5B-Instruct for development (same tokenizer and template).
- A40s on `spgpu`, with each job's GPU topology recorded per run.
- 32k context; sessions are truncated at the last turn that fits.
- Serving settings are identical on every server: `max_num_batched_tokens=2048`, block size 16, `--generation-config vllm`.
- Roles are `kv_producer` and `kv_consumer` (`kv_both` is deprecated), with `bidirectional_kv_xfer` on both.
- The D-block release is behind a flag until verified.
- Colocated sessions stick to the less-loaded server, chosen when the session starts.
- Metadata goes in a JSON field the router removes.
- Schema: a list of observations per turn, and nullable text with filler tokens.
- Latency comes from recorded traces, else from per-tool placeholders (which can be fitted from recorded traces).
- Greedy decoding.

## Findings while building

- **always_offload moves less KV than expected.** P's own prefix cache still holds the previous prompt, so on a resume P lacks only the tokens D generated since then. That is often fewer than `kv_recompute_threshold` (64), in which case P recomputes them instead of pulling.
  - A large pull on the critical path only happens when P's copy is gone: evicted, or the session's recent turns ran inline on D.
  - So what pre-staging has to move is "what P is missing", not "the session's prefix". This matters for the Step 3 cost curves and the Step 5 cost model.
  - Source: vLLM's scheduler code plus the mock; confirm on hardware with P's `vllm:prompt_tokens_by_source`.
- **D holds blocks.** After any request that arrived with `kv_transfer_params`, D keeps its blocks for `decoder_kv_blocks_ttl` (480 s by default) unless P reads them. Hence the release flag and the `metrics/poll.jsonl` KV-usage samples.
- **Prompt echo.** `return_token_ids` echoes the prompt IDs once per streamed request, costing a few milliseconds of JSON. The router drops it on P's prefill-only calls.

## Capture agent traces

The [capture plan](plan/02_agent_traces.md) defines the workload and acceptance
gates. Follow the [host prerequisites](plan/05_tools_and_conventions.md#host-profile-and-prerequisites)
and [exclusive-use rules](plan/05_tools_and_conventions.md#exclusive-single-task-rule).
Local archive packing needs `tar` with `--zstd` support and `zstd` on `PATH`.

From the repository root on `agent-box`, keep `HF_HOME` and `CAPTURE_ROOT`
on the root filesystem. `CAPTURE_ROOT` must match the [capture
profile](capture/profiles/linux-4090.yaml).

```bash
export CAPTURE_ROOT=/root/cse585-traces/runs
export HF_HOME=/root/.cache/huggingface

uv sync --group serve --group capture --frozen
uv run --group serve --group capture --frozen python -m capture.pins fetch
flock -n /var/lock/agent-box.lock uv run --group serve --group capture --frozen python -m capture.sandbox build

uv run --group serve --group capture --frozen python -m capture.run --profile capture/profiles/linux-4090.yaml
```

The sandbox build command takes the external host lock; the runner takes it
itself. A new run uses a UTC timestamp ID unless given `--run-id ID`. The
default goes through expansion if needed. Use `--until smoke` or `--until pilot`
for a planned stop. Continue with `--resume ID` and the same inputs, profile
and code. After an unclean stop, follow the
[host recovery and resume instructions](plan/02_agent_traces.md#ledger-and-resume)
before retrying.

Run outputs are under `$CAPTURE_ROOT/linux-4090/ID/`. Use
`accepted/<benchmark>.jsonl` as replay input and run the [independent
accepted-file check](plan/02_agent_traces.md#independent-accepted-file-check).
An accepted file can still fall short of the [coverage
gate](plan/02_agent_traces.md#coverage-and-expansion).

Check `status.json` for the capture outcome and `archive_status.json` for local
archive packing. A local archive is not a private upload or a verified registry
entry. See [private handoff](plan/02_agent_traces.md#private-handoff).

Run local capture tests with `uv run --locked --group capture pytest`.
Keep raw traces and archives private.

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
