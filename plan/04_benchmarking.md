# Benchmarking plan

This plan covers the benchmark environments, server settings, hardware gates, microbenchmarks, the replay experiment, metrics and report figures. Global decisions and the interfaces between workstreams are in [00_master_plan.md](00_master_plan.md).

Other plans own these topics:

- Cost equations, the parameter list, L* and the staging condition: [01_math_model.md](01_math_model.md).
- Trace capture, session JSONL and the live-versus-replay drift report: [02_agent_traces.md](02_agent_traces.md).
- The proxy, the policies, the predictor, the staging mechanism, the 50/50 session split and the history files: [03_policies.md](03_policies.md).

All six policies run on the P/D deployment: `upstream_offload`, `decode_inline`, `reactive`, `stage_always`, `predictive` and `oracle`.

## Components and ownership

```mermaid
flowchart LR
    subgraph bench["bench/ (04)"]
        G[gates.py] --> GS[gate_sessions.py]
        MI[micro.py]
        LP[link_probe.py]
        MX[matrix.py]
    end
    subgraph deploy["deploy/ (04)"]
        RUN[run.py] --> LA[launch.py]
        CE[capture_env.py]
        ENV[(config.yaml +<br/>env overlays)]
    end
    MX --> RUN
    G --> LA
    MI --> LA
    LA --> W[vLLM P and D, or S0]
    RUN --> PX["Proxy (03)"]
    RUN --> RP[replayer/]
    RP --> PX --> W
    MI -->|runs/micro/a40/ CSVs| CAL["calibrate.py (01)"]
    CAL --> TH[(thresholds.yaml)]
    TH --> PX
    RUN --> RUNS[(runs/)]
    RUNS --> AN[analysis/]
```

| Component | Owner | Responsibility and owned state |
|---|---|---|
| Environment layer (`deploy/`) | 04 | Launches, health-checks and stops the workers, the proxy and the replayer. Owns server settings, pins, overlays and provenance. |
| Replayer (`replayer/`) | 04 | Turns session JSONL into timed token-ID requests and tool events. Owns arrivals, seeds, session reuse and client timestamps. |
| Bench harness (`bench/`) | 04 | Gates, gate sessions, microbenchmarks, the link probe and the experiment runner. Owns the state reset between runs. |
| Analysis (`analysis/`) | 04 | Per-run metrics, paired comparisons, the SLO figure, the model comparison and report figures. |
| Proxy and policies | 03 | Routing, staging and prediction, selected with `--policy`. Writes the decision log. |
| Cost model (`analysis/model/`) | 01 | Fits parameters from `runs/micro/`, writes `analysis/model/thresholds.yaml`, makes the predictions compared here. |

## Environments

### Machine roles

| Machine | Runs | Reportable results |
|---|---|---|
| 4090 host (`agent-box`): one RTX 4090, 24 GB, sm_89 | Bring-up, the same-GPU NIXL probe and the G1 correctness checks with P and D on one GPU. Functional runs of every policy. | Gate verdicts only. No timing. |
| RunPod pod: 2x A40, 48 GB each, sm_86 | Bring-up with G1b and G1c, G2, G4, G5, every microbenchmark, the pilot and E1. | All timing. |

Both machines run the same `deploy/` code as host processes in the `uv` environment from [05_tools_and_conventions.md](05_tools_and_conventions.md). On `agent-box`, every run holds its single-task lock.

### Environment overlays

`common/config.py` gains `--env NAME`. It merges `deploy/env/NAME.yaml` over `deploy/config.yaml`, before `--set` overrides. Overlays hold only instance GPUs, ports, per-instance memory settings and paths.

| Overlay | `pd` | `single` |
|---|---|---|
| `deploy/env/4090.yaml` | P and D both on GPU 0, utilization 0.45 each | S0 on GPU 0, utilization 0.90 |
| `deploy/env/runpod.yaml` | P on GPU 0, D on GPU 1, utilization 0.90 | S0 on GPU 0, utilization 0.90 |

The `single` deployment is the plain server for G1a and the reference outputs. An instance entry may carry a `serve_args` map that overrides `vllm.serve_args`, which sets per-instance utilization.

### 4090 host (`agent-box`)

Setup:

1. Prepare `agent-box` per [05_tools_and_conventions.md](05_tools_and_conventions.md).
2. Run `uv sync --group serve --frozen`.
3. Download `Qwen/Qwen3-1.7B` at the revision in `deploy/versions.lock`.
4. Run `uv run python -m deploy.capture_env runs/env-4090`, then the bring-up check.

**Memory budget at 0.45 per instance.** Each instance targets `10.57 GiB` of the `23.49 GiB` addressable:

- weights and non-torch baseline: `3.52 GiB`;
- activations and CUDA graphs: `1.07 GiB`;
- KV cache: `6.17 GiB`, or `57,792` tokens (`1.41x` concurrency at `40,960` tokens).

Start P first and wait for `/health` to return 200 before starting D, so D's startup profiler sees P's allocation.

**Same-GPU NIXL probe.** `uv run python -m bench.gates nixl_same_gpu --env 4090` runs before any other P/D gate:

1. Start P and D in order on GPU 0 with `UCX_PROTO_INFO=y`.
2. Send one 4k-token P-to-D request and one D-to-P pull, as in G1b and G1c.
3. Pass when both transfers succeed with non-zero `vllm:nixl_bytes_transferred_sum`, zero `vllm:nixl_num_failed_transfers_total`, and output equal to the plain-server reference.
4. Record the UCX transport. Any transport passes, because the 4090 checks correctness only.

On failure, retry once with `UCX_TLS=cuda_ipc,cuda_copy,tcp`. If that fails, the G1 checks and functional runs move to RunPod. The verdict goes to `results/gates/nixl_same_gpu.json`.

### RunPod pod with 2x A40

RunPod pods are containers without Docker, so every component runs as a process in the pod.

```mermaid
flowchart LR
    subgraph pod["RunPod pod (one container)"]
        P["vLLM P :8100<br/>GPU 0, kv_producer"]
        D["vLLM D :8200<br/>GPU 1, kv_consumer"]
        VOL[("Network volume at /workspace:<br/>repo, venv, HF cache, runs")]
        subgraph cpu["CPU processes"]
            MX[bench.matrix in tmux] --> RP[replayer]
            RP --> PX["proxy :8000"]
        end
        MX -->|launch, restart| P
        MX -->|launch, restart| D
        PX --> P
        PX --> D
        P <-->|NIXL over UCX| D
        RP --> VOL
    end
    VOL -->|rsync over SSH| WS[4090 host runs/runpod/]
```

Pod and template:

- 2x A40 on Secure Cloud, with a 100 GB network volume in the same data center, mounted at `/workspace`. Container disk 50 GB.
- A host driver that supports the CUDA build of the pinned torch wheel.
- A RunPod PyTorch base image pinned by digest. It provides only the OS, SSH and Python. Serving packages come from `uv.lock`.
- Environment variables: `HF_HOME=/workspace/hf`, `UV_CACHE_DIR=/workspace/uv-cache`, `VLLM_CACHE_ROOT=/workspace/vllm-cache` (keeps the compile cache, so restarts are fast) and `BENCH_IMAGE` (the image digest, recorded in `env.json`).
- SSH over TCP only. Every service listens on 127.0.0.1.

`deploy/runpod/bootstrap.sh` sets up the pod idempotently:

1. Install `uv` under `/workspace/bin`. Clone or fetch the repo into `/workspace/repo` at the pinned commit.
2. Run `uv sync --group serve --frozen`.
3. Download `Qwen/Qwen3-1.7B` at the pinned revision.
4. Run `python -m deploy.capture_env runs/env-$RUNPOD_POD_ID`, then the bring-up check.

`capture_env` records these hardware facts once per pod and in every run's `env.json`:

- driver and CUDA versions, and the PCIe link generation and width;
- `nvidia-smi topo -m` and `nvidia-smi topo -p2p r`;
- GPU peer access, from the link probe;
- the UCX transport NIXL uses, from worker logs with `UCX_PROTO_INFO=y` (`cuda_ipc` is expected);
- `/dev/shm` size, vCPU count and memory.

Persistence:

- Every run writes to `/workspace/repo/runs/` on the network volume, which survives pod termination.
- The 4090 host pulls results with `deploy/runpod/sync_results.sh HOST` (`rsync -az --partial` over SSH) every 30 minutes during long batches and once before termination.
- Raw runs are archived to team storage as tarballs. The repo keeps only aggregated tables and figures under `results/`.

Pod time:

- Pod work runs in three sessions, each ending with termination: bring-up, gates and microbenchmarks; the pilot; E1. Everything else, including `deploy.run --dry-run --env runpod` for every planned run, happens on the 4090 host first.
- The matrix runner runs unattended in `tmux`. It skips runs that already have a complete `analysis/summary.json` and stops the pod with `runpodctl stop pod $RUNPOD_POD_ID` when its queue is empty.

### Changes to existing `deploy/` code

| Item | Change |
|---|---|
| `deploy/slurm/run.sbatch`, `deploy/launch_colocated.sh` | Delete. |
| `deploy/launch_pd.sh` | Remove the `srun` instructions from the header comment. |
| `deploy/launch.py` | Stop passing `--max-model-len`. Apply per-instance `serve_args`. Start the instances of a deployment in order, each after the previous one is healthy. Add a `restart` helper. Add a GPU telemetry poller (`nvidia-smi dmon` to `metrics/gpu.csv`). Point `start_router` at plan 03's proxy. Remove the Exclusive Process mode text. |
| `deploy/config.yaml` | One `Qwen/Qwen3-1.7B` model entry, replacing the Qwen2.5 profiles. Keep `max_model_len: 40960` only as the replayer's truncation budget. Deployments `pd` and `single`. Apply [Server settings](#server-settings). Move machine-specific values into overlays. |
| `common/config.py` | Add `--env NAME` and per-instance `serve_args`. |
| `deploy/run.py` | Add `--env`, the state reset and the experiment and workload tags in the run ID. |
| `deploy/capture_env.py` | Replace `slurm_job_id` with the env name, `RUNPOD_POD_ID`, `BENCH_IMAGE` and the hardware facts above. Parse effective vLLM settings from worker logs: block size, KV capacity, maximum model length, prefix caching, extensible KV cache, `max-num-batched-tokens` and UCX transport. |
| `README.md` | Replace the Slurm setup with 4090 host and RunPod setup that links here. |

## Server settings

Every server gets the same settings for every policy. The only per-instance difference is the utilization set by the overlay. vLLM defaults apply to everything not listed.

| Setting | Value | Reason |
|---|---|---|
| `--generation-config vllm` | Set | Sampling comes only from the request, so greedy decoding stays deterministic for output equivalence. |
| `--max-num-batched-tokens` | 2048 | Sets the chunked-prefill chunk size and so the interference magnitude. An explicit value removes vLLM's device-dependent default. |
| `--enable-prefix-caching` | Set | The design depends on prefix reuse across turns. |
| `--no-enable-extensible-kv-cache` | Set | Fixes KV capacity to the utilization, lets two instances share the 4090, and avoids CUDA VMM constraints on intra-node NIXL transfers. |
| `--gpu-memory-utilization` | 0.90 on the A40s and the 4090 `single` server; 0.45 per instance for the 4090 `pd` pair | Fixed KV capacity. On the A40, 0.90 holds about 8 full-context sequences. |
| Block size B | vLLM default (64), not overridden | `capture_env` records B, which sets plan 03's `staging.reuse_align_tokens`. |
| Maximum model length | vLLM default, not set | 40,960 tokens. The bring-up check confirms it. |
| `--kv-transfer-config` (P/D) | NixlConnector, `kv_producer` / `kv_consumer`, `kv_load_failure_policy: fail`, `kv_connector_extra_config.bidirectional_kv_xfer: true` | Required for P/D and for D-to-P pulls. `fail` makes failed or expired pulls visible instead of silently recomputing. |
| `decoder_kv_blocks_ttl` | Longest recorded tool wait in the trace subset, plus 60 s | See [D's held blocks](#ds-held-blocks). |
| `--enable-prompt-tokens-details` | Set | Per-request `cached_tokens`. |
| `--enable-per-request-metrics` | Set | Server-side queue and timing fields in the final chunk. |

`vllm.env` sets `VLLM_SERVER_DEV_MODE=1`, which enables `POST /reset_prefix_cache`.

### D's held blocks

In bidirectional mode, D keeps a finished request's blocks so P can pull them later. The proxy never releases them. They expire after `decoder_kv_blocks_ttl`.

- The TTL must cover the longest tool wait, or a later pull fails under `kv_load_failure_policy: fail`. Waits replay at scale 1, so one TTL fits every run. Plan 03 derives its handle validity from it.
- Held blocks occupy D memory under every policy, up to each session's full context, until the TTL expires.
- Each run reports D's `vllm:kv_cache_usage_perc` (time average and peak) and `vllm:nixl_num_kv_expired_reqs_total`.

## Pins

`deploy/versions.lock` pins the serving stack and the model revision. `uv.lock` holds the full tree. Trace capture uses the same vLLM version.

| Package | Pin | Basis |
|---|---|---|
| vLLM | 0.34.0 | Latest release (tag `v0.34.0`, 16 November 2026) |
| torch | 2.14.0 | Required by vLLM 0.34.0 |
| transformers | 5.22.2 | vLLM 0.34.0 requires `>=5.16.1,<5.23.0` |
| flashinfer-python | 0.7.3 | Required by vLLM 0.34.0 |
| NIXL | 1.5.2 | Latest; vLLM does not pin it. Use the `nixl-cu12` or `nixl-cu13` variant that matches torch's CUDA build. |
| Python | 3.12 | |
| `Qwen/Qwen3-1.7B` | Hugging Face commit SHA | |

### Bring-up check

`python -m bench.gates bringup` runs on each machine before any gate. It passes when:

1. vLLM 0.34.0 loads `Qwen/Qwen3-1.7B` in BF16 with every flag in [Server settings](#server-settings).
2. The startup log shows prefix caching on, the extensible KV cache off, maximum model length 40,960 and KV capacity of at least 40,960 tokens. `capture_env` records B.
3. The `nixl` wheel's bundled UCX includes `cuda_ipc`.
4. transformers 5.22.2 loads the Qwen3 tokenizer and chat template.
5. These metrics exist:
   - `vllm:prefix_cache_hits_total`, `vllm:prefix_cache_queries_total`;
   - `vllm:kv_cache_usage_perc`, `vllm:num_requests_running`, `vllm:num_requests_waiting`;
   - `vllm:nixl_bytes_transferred_sum`, `vllm:nixl_xfer_time_seconds_sum`, `vllm:nixl_num_failed_transfers_total`, `vllm:nixl_num_kv_expired_reqs_total`;
   - `vllm:prompt_tokens_by_source_total` with `source` labels `local_compute`, `local_cache_hit` and `external_kv_transfer`.
6. `POST /reset_prefix_cache` succeeds.
7. `capture_env` reports no version mismatches.

On RunPod, bring-up also runs G1b and G1c, because the cross-GPU transport differs from the 4090's. A failure of item 1 or 3 is a G1 failure.

### Per-run provenance

Each run directory holds `run_meta.json` (run ID, experiment, argv, git commit, sessions and history files with SHA-256), the resolved `config.yaml`, `env.json` (package versions, hardware facts and effective vLLM settings), `logs/` and `metrics/` (Prometheus snapshots, `poll.jsonl`, `gpu.csv`). A run with any `versions.lock` mismatch is excluded from analysis.

## Hardware gates

G3, enough long tool outputs, belongs to [02_agent_traces.md](02_agent_traces.md).

| Gate | Machine | Blocks |
|---|---|---|
| Same-GPU NIXL probe | 4090 | Where G1 runs |
| G1: standard P/D | 4090; G1b, G1c and loaded staged reuse also on RunPod | All P/D timing |
| G2: interference | RunPod | E1 |
| G4: link | RunPod | Transfer microbenchmarks and calibration |
| G5: staging gain | RunPod | How E1's `predictive` result is framed |

`bench/gate_sessions.py` writes schema-valid, text-less sessions with 4k and 16k prefixes, appends of 64 tokens, one block plus 32 tokens and 8k tokens, and 10 s tool waits. Gates drive vLLM over HTTP, except G1e and G1f, which go through plan 03's proxy. `python -m bench.gates NAME --env ENV` writes `results/gates/NAME.json` with every measured value and the verdict.

### G1: standard P/D

Run the checks in order at concurrency 1. Take Prometheus counter deltas around each request. "External count" and "local-hit count" are the `prompt_tokens_by_source` labels.

| Check | Procedure | Pass criterion |
|---|---|---|
| G1a Prefix caching across turns | `single`. Send a 4k prefix with a 64-token generation, then the resume with a one-block append. | Resume `cached_tokens` >= (prompt_len - new_tokens) - B. |
| G1b P-to-D transfer | P/D. The first request runs on P and D pulls it. | D's external count and bytes are non-zero. No failed transfers. Output equals the `single` reference. |
| G1c D-to-P transfer | P/D. Run a session's turns on D. Reset P's prefix cache. Send the resume to P with D's `kv_transfer_params`. | P's external count >= (prompt_len - new_tokens) - B. P's bytes are non-zero. No failures. Output equals the reference. |
| G1d Early-staged prefix reused | P/D. During the tool wait, send P plan 03's `pull` warm-up. After the wait, send the resume to P. | Warm-up external count >= prefix - B. On the resume, external count = 0 and local-hit count >= prefix - B. Output equals the reference. |
| G1e Output equivalence | Fixture and gate sessions with `ignore_eos=false` and `log_token_ids=true`, through plan 03's proxy for every policy. `upstream_offload` runs twice to give the noise floor. | `python -m analysis.equivalence REF OTHERS...` reports no divergence within the first 8 tokens of any turn. Late divergences are no more frequent than between the two `upstream_offload` runs. |
| G1f Functional runs | Each policy replays fixtures, then a small trace sample, through plan 03's proxy. | Zero failed requests. Every decision log record validates against plan 03's schema. `Pstaged>D` resumes show no `reuse_miss`. |
| G1g Direct-D handle probe | P/D. Run a session's first turn as `P>D`. Send the next turn straight to D in each candidate form, one fresh session per form. Test each form that returns `kv_transfer_params` with a later pull, as in G1c. | A probe, not a pass/fail check. A form works when D's output equals the reference, its params cover the whole context, and the later pull meets G1c's criteria. |

G1g's candidate forms:

- A plain request. vLLM 0.34.0 returns `kv_transfer_params: None`, which is why `m_r` exists.
- A request with `do_remote_decode: true`, `do_remote_prefill: false` and null remote fields, like upstream's placeholder params.

`results/gates/g1.json` records each form's response and pull result. The verdict goes to [03_policies.md](03_policies.md).

Staged reuse under A40 concurrency is checked by the loaded [retention microbenchmark](#microbenchmarks). It holds when P's local-hit count is at least the prefix minus B at W = 1 s and 10 s. Misses at W = 60 s are measured retention for plan 01.

**G1 failure.** Stop dependent timing work and report the failing check with its values. With the project team's sign-off:

- If only G1d fails, set plan 03's `staging.mode` to `recompute`. Results are labeled `recompute`.
- Otherwise, re-resolve the pins to a newer vLLM release whose notes cover the failing capability. Plan 02 must agree, because capture uses the same version.

### G2: measurable interference

Run the interference microbenchmark on the A40 at b = 16 and A = 8k and 16k, 5 repeats each. Pass when the victim mean inter-token gap during the append's prefill is at least 1.2x the no-append gap, and the difference exceeds 3 standard deviations of the repeat noise.

On failure, report the inflation curve to plan 01 and the project team before E1.

### G4: link bandwidth and latency

1. `bench/link_probe.py` measures GPU 0 to GPU 1 copy bandwidth and latency from 64 KB to 1 GB with torch device-to-device copies, and checks peer access. It runs before vLLM starts.
2. The transfer microbenchmark measures what NIXL achieves through vLLM in both directions.

G4 passes when both measurements exist, the UCX transport is identified, and the coefficient of variation over 10 repeats is under 10%. There is no bandwidth threshold. If UCX picks `tcp` while peer access is available, rerun with `UCX_TLS=cuda_ipc,cuda_copy,tcp` and record both.

### G5: staging gain

The `resume` microbenchmark compares the staged route with `reactive`'s pull on return, with b = 16 victims on D and a wait longer than the staging time. G5 passes when the staged route's median resume TTFT beats the reactive route's by more than 3 standard deviations of the repeat noise, at one or more append lengths above L*. `m_h` and `m_r` results are reported separately.

If G5 fails, E1 still runs. The report presents the A40 result as one measured point on plan 01's regime map, not as a headline gain.

## Microbenchmarks

All microbenchmarks run on the A40s. [01_math_model.md](01_math_model.md) owns the parameter list; this set covers it.

Common rules:

- k means 1,024 tokens. Prompt plus generated tokens stay within 40,960, so the largest prompt is 39k.
- Prefix and context lengths are multiples of B. One extra point per sweep is non-aligned, to measure the partial-block recompute.
- Inputs are random non-special token IDs with a distinct `cache_salt` per repeat.
- Each point runs 5 times; transfer points run 10 times.
- Batch points must fit D's KV capacity: b x (c + generated tokens) <= K_D.
- Output goes to `runs/micro/a40/<name>/` as CSV, with the standard provenance files.

| Benchmark | Command | Procedure | Grid |
|---|---|---|---|
| Decode | `bench.micro decode` | Start b streams with prompts of length c, `max_tokens=256` and `ignore_eos`. Record the median gap over tokens 32 to 224. | b in {1, 4, 16, 32, 64}; c in {2k, 8k, 32k} |
| Interference | `bench.micro interference` | Bring b victims (c = 4k) to steady decode. Warm a 1k prefix for one session, then send prefix + A. Record victim gaps in the append's prefill window, the mixed-iteration time per chunk, and the append's TTFT. | A in {64, 256, 1k, 4k, 8k, 16k, 32k}; b in {0, 4, 16, 32, 64} |
| Prefill | `bench.micro prefill` | Warm prefix c, then send c + L with `max_tokens=1`. Record server-side TTFT. | c in {0, 8k, 24k}; L in {256, 1k, 2k, 8k, 16k, 32k}, with c + L <= 39k |
| Transfer | `bench.micro transfer` | P-to-D: P prefills with remote decode, then D pulls. D-to-P: build the context on D, reset P's prefix cache, then send P a request with D's params. Record `nixl_xfer_time_seconds` deltas, bytes per token, and phase time minus transfer time as handshake overhead. | n in {64, 1k, 4k, 8k, 16k, 32k, 39k} |
| Transfer interference | `bench.micro transfer --victims` | Run b victims on D while a transfer runs in either direction. Record victim gaps in the transfer window. | b = 16; n in {8k, 32k} |
| Resume by route | `bench.micro resume` | With b victims on D, resume one session after W by each route: inline on D, offload with no missing prefix, pull on return (`D>P>D`), and staged. Build `m_h` from P-routed turns only, so D's handle covers it. Build `m_r` from `D`-routed turns after the last P-routed turn, so P recomputes it. A 64-token offload gives the two-hop overhead. Record resume TTFT and victim gaps. | Append in {64, 1k, 4k, 16k}; b in {0, 16}; W = 10 s; `m_h` in {0, 8k, 32k}; `m_r` in {0, 4k, 16k} with `m_h` about 1k |
| Retention | `bench.micro resume --retention` | Stage a 16k prefix on P, wait W, then resume on P. Record P's local-hit count and P's `kv_cache_usage_perc` during the wait. | W in {1, 10, 60} s; unloaded and with b = 16 victims on D |
| P queueing | `bench.micro queue` | Send a Poisson stream of prefill-only requests to P, with L from the traces' long-append distribution (log-uniform 1k to 16k before traces exist). Record queue time from per-request metrics. | Utilization 0.2 to 0.9 in steps of 0.1 |

Plan 01's `calibrate.py` reads `runs/micro/a40/` and fits every parameter. This plan also hands plan 01 B, the KV capacity and the bytes per token from G1 and G4.

## Replay

- **Append-only.** Each turn's prompt is the previous prompt plus the previous output plus the new segment. [02_agent_traces.md](02_agent_traces.md) reports the drift from live contexts.
- **Context limit.** The replayer truncates sessions to 40,960 tokens minus `replay.margin_tokens` and reports every truncated or dropped session.
- **Session reuse.** When a run needs more sessions than the evaluation half holds, the replayer reuses sessions with a distinct `cache_salt` (`replay.allow_repeat`). The report states the distinct sessions per run.
- **Tool waits.** Recorded waits replay at scale 1 (`replay.latency_scale: 1`).

## Experiment E1

| Dimension | Values |
|---|---|
| Policies | `upstream_offload`, `decode_inline`, `reactive`, `stage_always`, `predictive`, `oracle` |
| Workloads | `swe` and `bcp`. Each run replays the evaluation half from plan 03's split. |
| Load points | Two Poisson arrival rates per workload. See [Load points](#load-points). |
| Seeds | {0, 1, 2}. The seed sets session order, arrivals and request seeds. |

6 policies x 2 workloads x 2 load points x 3 seeds = 72 runs.

- `predictive` preloads plan 03's history file from the training half of the same workload. Other policies run without a history file.
- Arrival times depend only on the seed and the rate. All policies in a (workload, load point, seed) cell replay the same sessions at the same times, which the [paired comparison](#paired-comparison) relies on.
- The runner varies the policy order across seeds, so slow drift does not bias one policy.

### Load points

A load point is an arrival rate per workload, shared by every policy. The pilot sets the rates at which `upstream_offload`'s mean D decode batch is b = 4 and b = 16. The mean decode batch is the time average of the proxy's `b` from its `load` records ([03_policies.md](03_policies.md)), between the first and last session arrival. Points are labeled by rate, and every run reports its measured mean b.

Every run also checks D's capacity: peak `kv_cache_usage_perc` stays below 1.0 and D's log shows no preemptions. A run that fails the check is flagged in every figure and table.

### Pilot

The pilot runs on RunPod before E1 and replays the evaluation halves.

| Step | Runs |
|---|---|
| Rate sweep: `upstream_offload`, seed 0, up to 6 rates per workload on a geometric grid, starting at the rate that Little's law gives for b = 4. Stop once b = 16 is passed. | Up to 12 |
| Rate confirmation: one `upstream_offload` run at each interpolated rate | 4 |
| Noise check: `upstream_offload` on `swe` at the b = 16 rate, seeds 1 and 2, with seed 0 from confirmation | 2 |

Exit:

- `bench/load_points.yaml` holds both rates per workload, with the measured mean b, peak D KV usage and preemption counts.
- Each confirmation run's mean decode batch is within 10% of its target.
- Over the three noise-check seeds, p90 resume TTFT at b = 16 has a coefficient of variation under 5%.

## Metrics

`analysis/metrics.py` computes per-run metrics from the replayer's `requests.jsonl` and `sessions.jsonl`, the proxy's decision log, Prometheus snapshots and polls, and `gpu.csv`. `analysis/compare.py` computes the paired comparisons and the SLO figure.

| Metric | Definition |
|---|---|
| Resume TTFT | `t_first_token - t_tool_return` for resume requests. p50, p90 and p99, overall and by append bucket: below or at least `L*_0(b)` from `thresholds.yaml` at the load point's target b. |
| TPOT | `(t_last_token - t_first_token) / (output_len - 1)` per request. p50 and p99. |
| Victim inter-token gaps | Gaps of requests streaming from D that overlap a D-side prefill of 256 or more new tokens, from the decision log's phases. p50 and p99, and victim inflation: mean victim gap over mean non-overlapping gap. |
| Session completion time | `t_end - t_arrival` per completed session. p50 and p99. |
| Bytes transferred | `vllm:nixl_bytes_transferred` deltas per worker, split into staging and critical-path bytes by the decision log. |
| Wasted staging | Bytes of staging whose prefix no resume used, over all staging bytes. Per-event bytes are tokens times measured bytes per token, checked against the counter totals. |
| Predictor precision and recall | At each predicted tool call, positive = predicted long and actual = append >= `L*_0(b)`. Overall and per tool, plus the fraction of long resumes whose staging finished before tool return. |
| Run checks | Mean b, D's KV usage (average and peak), expiries and preemptions. |

### Paired comparison

Each policy run is compared with a reference run of the same workload, load point and seed.

| Reference | Question |
|---|---|
| `upstream_offload` | Does length-aware routing help? |
| `reactive` | Does staging during the tool wait help? (`stage_always`, `predictive`, `oracle`) |
| `stage_always` | Does prediction help beyond staging on every call? (`predictive`) |

Pairing:

- **Per resume** (resume TTFT): the difference and log ratio for each resume, keyed by (session copy, turn).
- **Per session** (completion time, TPOT): the difference and log ratio for each session.
- **Per run** (victim gaps, bytes, wasted staging): one value per seed, reported with min and max.

For per-resume and per-session metrics, `compare.py` reports the median, p90 and p99 of the paired differences and the geometric mean ratio. Each has a 95% interval from a cluster bootstrap that resamples source sessions, so all copies and turns of a session move together. The three seeds are pooled. Statistics that a reference does not produce, such as wasted staging under `reactive`, are reported as absolute values.

### SLO attainment

One secondary figure. For each (workload, load point, seed), the SLOs are k x the `upstream_offload` run's p50 resume TTFT per append bucket and k x its p50 TPOT, for k in {1.5, 2, 3}. Attainment is the fraction of resumes that meet both.

## Comparison with the cost model

`analysis/model_compare.py` calls plan 01's `analysis.model.cost` with the A40 parameters and each run's observed routes, appends, waits and staging outcomes. It reports:

- per resume, predicted versus measured resume TTFT, with median absolute percentage error per policy;
- per run, predicted versus measured victim inflation;
- per load point, the predicted versus measured ordering of policies by session completion time;
- the win region over tool wait x append length: whether `predictive` and `oracle` beat `reactive`, predicted versus measured.

## Report figures

| Figure | Content | Source |
|---|---|---|
| F1 | Win region over tool wait x append length: plan 01's prediction shaded, measured gains overlaid | E1, model comparison |
| F2 | Decode iteration time vs b; victim inflation vs A | Microbenchmarks, G2 |
| F3 | KV transfer time vs tokens in both directions, with link-probe bandwidth | Microbenchmarks, G4 |
| F4 | Resume TTFT by route vs append length, for `m_h` and `m_r` | `resume` microbenchmark, G5 |
| F5 | Paired ratios of the primary metrics against each reference, per policy and load point, per workload | E1 |
| F6 | Resume-TTFT CDF per policy at b = 16, per workload | E1 |
| F7 | Predictor precision, recall and wasted staging per workload | E1 |
| F8 | Predicted vs measured resume TTFT | Model comparison |
| F9 | SLO attainment vs load point per policy at each k | E1 |

F5 shows the cluster-bootstrap intervals. Other policy figures show min and max over seeds. `python -m analysis.report EXPERIMENT` regenerates every figure from the run directories.

## Run automation

```bash
python -m bench.gates bringup|nixl_same_gpu|g1|g2|g4|g5 --env 4090|runpod
python -m bench.micro decode|interference|prefill|transfer|resume|queue --env runpod
python -m analysis.model.calibrate && python -m analysis.model.thresholds   # plan 01
python -m bench.matrix run smoke|pilot|E1 --env 4090|runpod                 # resumable
python -m analysis.report E1
```

`bench/experiments.yaml` defines each experiment as its dimensions, sessions and history files, and fixed `--set` overrides. `bench.matrix` expands it into runs, calls `deploy.run` once per run, and writes under `runs/<experiment>/<run_id>/`. `smoke` runs every policy on fixtures, against the mock workers or on the 4090 host.

### State reset between runs

Every run starts from the same state:

1. The replayer finishes. The proxy waits up to 30 s for background staging, cancels the rest, logs the counts and stops.
2. The runner waits until P and D report no running or waiting requests.
3. The runner restarts both workers. A restart clears D's held blocks and P's leases, which a prefix-cache reset does not.
4. Once both are healthy, the runner sends three fixed warm-up requests with a unique `cache_salt`, calls `/reset_prefix_cache`, and checks that `kv_cache_usage_perc` is 0 on both.
5. A fresh proxy starts with the run's policy, and the replay starts.

## Files to create or modify

| Path | Action | Purpose |
|---|---|---|
| `bench/__init__.py`, `bench/gates.py` | Create | Bring-up, same-GPU NIXL probe, G1, G2, G4, G5 and verdict JSON |
| `bench/gate_sessions.py` | Create | Generated sessions for the gates |
| `bench/micro.py` | Create | Microbenchmark drivers |
| `bench/link_probe.py` | Create | GPU peer access, bandwidth and latency |
| `bench/matrix.py`, `bench/experiments.yaml` | Create | Experiment expansion, resumable execution, auto-stop, the pilot sweep |
| `bench/load_points.yaml` | Generated by the pilot | Rates per workload and load point, with measured b and capacity checks |
| `deploy/env/4090.yaml`, `deploy/env/runpod.yaml` | Create | Environment overlays |
| `deploy/runpod/bootstrap.sh`, `deploy/runpod/sync_results.sh` | Create | Pod setup and result pull |
| `analysis/compare.py` | Create | Pairing, cluster-bootstrap intervals, SLO attainment |
| `analysis/model_compare.py`, `analysis/report.py` | Create | Model comparison and report figures |
| `deploy/config.yaml`, `deploy/launch.py`, `deploy/run.py`, `deploy/capture_env.py`, `deploy/launch_pd.sh`, `common/config.py` | Modify | See [Changes to existing `deploy/` code](#changes-to-existing-deploy-code) |
| `deploy/versions.lock` | Modify | Add the model revision and the NIXL CUDA variant |
| `deploy/slurm/run.sbatch`, `deploy/launch_colocated.sh` | Delete | |
| `analysis/metrics.py` | Modify | Victim gaps, append buckets, bytes, wasted staging, precision and recall, run checks |
| `analysis/plots.py` | Modify | Shared figure styles |
| `analysis/equivalence.py` | Modify | Noise-floor mode comparing two runs of the same policy |
| `tests/test_bench.py`, `tests/test_metrics_ext.py` | Create | Matrix expansion, history-file selection, gate-session validity, overlay merging, metrics, pairing and intervals on mock runs |
| `README.md` | Modify | 4090 host and RunPod setup |

## Ordered steps

| Step | Where | Work | Exit check |
|---|---|---|---|
| 1 | Any | Config and pin changes, overlays, per-instance `serve_args`, `capture_env` fields, `--env`, deletions. | `uv run pytest` passes. `deploy.run --dry-run` prints the expected commands for both environments. |
| 2 | Any | Gates, gate sessions, microbenchmark drivers, link probe. | Each runs end to end against the mock workers. |
| 3 | 4090 | Bring-up, same-GPU NIXL probe, G1a to G1d, G1g. | Verdicts in `results/gates/`. G1g verdict sent to plan 03. |
| 4 | RunPod session 1 | Bootstrap, bring-up with G1b and G1c, G4, G2, G5, all microbenchmarks. | Verdicts exist, including loaded staged reuse. `runs/micro/a40/` synced. Pod terminated. |
| 5 | Any | Hand the CSVs, B, KV capacity and bytes per token to plan 01. | `analysis/model/thresholds.yaml` is committed. |
| 6 | Any | Metrics, `bench.matrix`, `analysis.report`, `model_compare`. Run `smoke` on the mock workers. | `analysis.report smoke` produces every figure. |
| 7 | 4090 | G1e and G1f with all policies. | No equivalence failures beyond the noise floor. Zero failed requests. |
| 8 | RunPod session 2 | Pilot. | Pilot exit criteria hold. `bench/load_points.yaml` is committed. |
| 9 | RunPod session 3 | E1, syncing every 30 minutes. | 72 runs complete with zero failed requests and no version mismatches. |
| 10 | Any | Figures and model comparison. | `analysis.report E1` regenerates every figure. |

## Risks

| Risk | Early signal | Response |
|---|---|---|
| NIXL fails between two instances on one GPU | Same-GPU probe | Run G1 and functional runs on RunPod. |
| D-to-P pulls or staged reuse fail on the A40s | G1c, G1d, loaded retention | [G1 failure](#g1-standard-pd) options, with sign-off. |
| Held blocks crowd D's KV cache at b = 16 | D's peak KV usage, preemptions | Flag the run. Report held-block usage per policy as a cost of bidirectional P/D. |
| Interference too small on a 1.7B model | G2 | Report to plan 01 and the project team. |
| KV transfer so cheap that staging gains little | G5 | This is a result. F1 and F4 show the smaller win region. |
| No GPU peer access, so UCX stages through the host | Link probe, `UCX_PROTO_INFO` | Use the measured link, or try another pod before E1. |
| 2x A40 unavailable | Pod creation fails | Create the network volume early in a data center with A40 stock. |
| Proxy or replayer CPU saturation distorts timing | Event-loop lag, CPU load in polls | Pin the proxy and replayer to separate cores with `taskset` and record it in `run_meta.json`. |
