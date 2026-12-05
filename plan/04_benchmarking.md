# Benchmarking plan

This plan covers the benchmark environments, server settings, hardware gates, microbenchmarks, the replay experiment, metrics and report figures. Artifact ownership across plans is in [00_master_plan.md](00_master_plan.md).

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
    MI -->|A100 measurements| CAL["Calibration (01)"]
    MX -->|confirmed baseline pilot rates| CAL
    CAL --> TH[(thresholds.yaml)]
    TH --> PX
    RUN --> RUNS[(runs/)]
    RUNS --> AN[analysis/]
```

| Component | Responsibility and owned state |
|---|---|
| Environment layer (`deploy/`) | Owns serving configuration, worker lifecycle and provenance. Prepares fresh workers, starts the proxy and replay, then drains the proxy before final counters. |
| Replayer (`replayer/`) | Turns session JSONL into timed token-ID requests and tool events. Owns arrivals, seeds, session reuse and client timestamps. |
| Bench harness (`bench/`) | Owns gates, microbenchmarks, input bundle verification and matrix expansion. Invokes the deployment runner per cell. |
| Analysis (`analysis/`) | Per-run metrics, paired comparisons, the SLO figure, the model comparison and report figures. |

## Environments

### Machine roles

| Machine | Runs | Reportable results |
|---|---|---|
| 4090 host (`agent-box`): one RTX 4090, 24 GB, sm_89 | Bring-up, the same-GPU NIXL probe and the G1 correctness checks with P and D on one GPU. Functional runs of every policy. | Pass or fail verdicts only. No timing, throughput or transfer-rate data; `bench.micro` refuses `--env 4090`. |
| RunPod pod: 2x A100 SXM4 80 GB joined by NVLink, sm_80 | Bring-up with G1b and G1c, G2, G4, G5, every microbenchmark, the pilot and E1. | All timing. |

Both machines run the same `deploy/` code as host processes in the `uv` environment from [05_tools_and_conventions.md](05_tools_and_conventions.md). On `agent-box`, every run holds its single-task lock.

### Environment overlays

`common/config.py` gains `--env NAME`. It merges `deploy/env/NAME.yaml` over `deploy/config.yaml`, before `--set` overrides. Overlays hold machine-specific GPUs, ports, per-instance memory settings and paths. Keep shared serving settings such as block size in the base configuration.

| Overlay | `pd` | `single` |
|---|---|---|
| `deploy/env/4090.yaml` | P and D both on GPU 0, utilization 0.45 each | S0 on GPU 0, utilization 0.90 |
| `deploy/env/runpod.yaml` | P on GPU 0, D on GPU 1, utilization 0.90 | S0 on GPU 0, utilization 0.90 |

The `single` deployment is the plain server for G1a and the reference outputs. An instance entry may carry a `serve_args` map that overrides `vllm.serve_args`. Overlays use it to set per-instance utilization.

### 4090 host (`agent-box`)

Setup:

1. Prepare `agent-box` per [05_tools_and_conventions.md](05_tools_and_conventions.md).
2. Run `uv sync --group serve --frozen`.
3. Download `Qwen/Qwen3-1.7B` at the revision in `deploy/versions.lock`.
4. Run `uv run python -m deploy.capture_env runs/env-4090`, then the bring-up check.

At 0.45 utilization per instance, confirm both workers have the KV capacity required by [bring-up](#bring-up-check). Start P first and wait for `/health` to return 200 before starting D, so D's startup profiler sees P's allocation.

**Same-GPU NIXL probe.** `uv run python -m bench.gates nixl_same_gpu --env 4090` runs before any other P/D gate:

1. Start P and D in order on GPU 0 with `UCX_PROTO_INFO=y`.
2. Send one 4k-token P-to-D request and one D-to-P pull, as in G1b and G1c.
3. Pass when both transfers succeed with non-zero `vllm:nixl_bytes_transferred_sum` and zero `vllm:nixl_num_failed_transfers_total`. Output is compared with the plain-server reference for information only.
4. Record the UCX transport. Any transport passes.

On failure, the G1 checks and functional runs move to RunPod. The verdict goes to `results/gates/nixl_same_gpu.json`.

### RunPod pod with 2x A100 SXM

RunPod pods are containers without Docker, so every component runs as a process in the pod.

```mermaid
flowchart LR
    subgraph pod["RunPod pod (one container)"]
        P["vLLM P :8100<br/>GPU 0, kv_producer"]
        D["vLLM D :8200<br/>GPU 1, kv_consumer"]
        VOL[("Container disk at /workspace:<br/>repo, venv, HF cache, runs")]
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
    VOL -->|copy over SSH| WS[Team result storage]
```

Pod and template:

- 2x A100 SXM4 80 GB on Secure Cloud, joined by NVLink. Container disk 50 GB, holding `/workspace`.
- A network volume is optional. A100 SXM data centers often lack high-performance volumes, and the volume's NFS path makes startup several times slower. Install the environment and model on the container disk.
- A host driver that supports the CUDA build of the pinned torch wheel.
- A RunPod PyTorch base image pinned by digest. It provides only the OS, SSH and Python. Serving packages come from `uv.lock`.
- Environment variables: `HF_HOME=/workspace/hf`, `UV_CACHE_DIR=/workspace/uv-cache`, `VLLM_CACHE_ROOT=/workspace/vllm-cache` (keeps the compile cache across restarts) and `BENCH_IMAGE` (the image digest, recorded in `env.json`).
- SSH only. Every service listens on 127.0.0.1.

`deploy/runpod/bootstrap.sh` sets up the pod idempotently:

1. Install `uv` under `/workspace/bin`. Clone or fetch the repo into `/workspace/repo` at the pinned commit.
2. Run `uv sync --group serve --frozen`.
3. Download `Qwen/Qwen3-1.7B` at the pinned revision.
4. Run `python -m deploy.capture_env runs/env-$RUNPOD_POD_ID`, then the bring-up check.

`deploy/config.yaml` sets `UCX_CUDA_IPC_ENABLE_GET_ZCOPY: "y"` in `vllm.env`. NIXL pulls KV with RMA reads, and UCX enables `cuda_ipc` reads only when it detects NVLink. Without the setting, a PCIe-only host such as the 4090 would read over TCP.

Every pod first runs a pre-flight. `nvidia-smi topo -m` must show `NV#` between GPU 0 and GPU 1, and `python -m bench.link_probe` must report valid, which includes verifying the copied bytes in both directions. Terminate a pod that fails either check.

`capture_env` records these hardware facts once per pod and in every run's `env.json`:

- driver and CUDA versions, and the PCIe link generation and width;
- `nvidia-smi topo -m` and `nvidia-smi topo -p2p r`;
- GPU peer access, from the link probe;
- the UCX transport NIXL uses, from worker logs with `UCX_PROTO_INFO=y` (`cuda_ipc` is expected);
- `/dev/shm` size, vCPU count and memory.

Persistence:

- Every run writes to `/workspace/repo/runs/`. Pod termination deletes the container disk.
- Copy results to team storage over SSH after each step and before terminating the pod. An optional network volume can hold intermediate results during unattended batches.
- Raw runs are archived to team storage as tarballs. The repo keeps only aggregated tables and figures under `results/`.

Follow the [measurement sequence](#ordered-steps). Dry-plan RunPod settings on a development machine before allocating the pod.

Cost and concurrency discipline:

- **Incremental validation:** Validate gates (`bringup`, `link_probe`, `pd_correctness`) and short runs (`bench.micro`, `pilot`) to confirm promising results before expanding to `core` or `full` matrix sweeps.
- **Single-pod concurrency before the matrix:** Run setup, gates, microbenchmarks, and the pilot with at most one active 2x A100 SXM pod (`guard.py` defaults to `--max-pods 1`) so pods never race on `/workspace/repo/.git` or `.venv`. Only fan out (up to 4 concurrent pods with `--max-pods 4`) for independent `bench.matrix` runs after `/workspace` is bootstrapped on each pod, and repeat the pilot noise check on any additional pod (each pod is a separate hardware sample).
- **Terminate when idle:** Terminate (`delete`) pods between sessions (including during the offline calibration handoff) rather than leaving them running or stopped. Run long batches under `deploy/runpod/run_guarded.sh` in `tmux` and verify the result sync before terminating.

### Changes to existing `deploy/` code

| Item | Change |
|---|---|
| `deploy/launch.py` | Apply per-instance `serve_args`. Start each worker after the previous one is healthy when they share a GPU. Reuse the worker lifecycle for fresh-run isolation. |
| `deploy/config.yaml` | Apply [server settings](#server-settings) to the `pd` and `single` deployments. Keep machine-specific values in overlays. |
| `common/config.py` | Add `--env NAME` and per-instance `serve_args`. |
| `deploy/run.py` | Add `--env` and fresh-run preparation. Take the matrix runner's resolved settings and run ID. Keep replay validation, proxy shutdown and final counters in the existing runner. |
| `deploy/capture_env.py` | Record the env name, `RUNPOD_POD_ID`, `BENCH_IMAGE` and the hardware facts above. Parse effective vLLM settings from worker logs including block size, KV capacity, maximum model length, prefix caching, extensible KV cache, `max-num-batched-tokens` and UCX transport. |

## Server settings

Every server gets the same settings under every policy. Only the utilization differs per instance, set by the overlay. vLLM defaults apply to everything not listed.

| Setting | Value | Note |
|---|---|---|
| `--generation-config vllm` | Set | Sampling comes only from the request, so greedy decoding stays deterministic for output equivalence. |
| `--max-num-batched-tokens` | 2048 | Sets the chunked-prefill chunk size. An explicit value removes vLLM's device-dependent default. |
| `--enable-prefix-caching` | Set | |
| `--no-enable-extensible-kv-cache` | Set | Fixes KV capacity to the utilization, lets two instances share the 4090, and avoids CUDA VMM constraints on intra-node NIXL transfers. |
| `--gpu-memory-utilization` | 0.90 on the A100s and the 4090 `single` server; 0.45 per instance for the 4090 `pd` pair | |
| `--block-size` (B) | 16, as set in `deploy/config.yaml` | Verify the workers use this size at bring-up. The proxy reads the same setting for staged-prefix reuse accounting. |
| Maximum model length | vLLM default (40,960 tokens), not set | The bring-up check confirms it. |
| `--kv-transfer-config` (P/D) | NixlConnector, `kv_producer` / `kv_consumer`, `kv_load_failure_policy: fail`, `kv_connector_extra_config.bidirectional_kv_xfer: true` | Bidirectional mode enables D-to-P pulls. `fail` makes failed or expired pulls visible instead of silently recomputing. |
| `decoder_kv_blocks_ttl` | At least the longest wait in the run's replay plan plus 60 s | See [D's held blocks](#ds-held-blocks). |
| `--enable-prompt-tokens-details` | Set | Per-request `cached_tokens`. |
| `--enable-per-request-metrics` | Set | Server-side queue and timing fields in the final chunk. |

`vllm.env` sets `VLLM_SERVER_DEV_MODE=1`, which enables `POST /reset_prefix_cache`.

### D's held blocks

See [plan 03's handle lifecycle](03_policies.md#d-handle-ownership) for release and expiry.

- Before launch, choose a shared worker TTL for the workload's paired runs. Check that the proxy TTL covers the longest planned wait and stays shorter than the worker TTL. A handle retained across several direct-D turns can still expire. The proxy then treats it as absent.
- Held blocks occupy D memory until consumed or expired. Usage depends on which requests export handles and which routes consume them.
- Each run reports D's `vllm:kv_cache_usage_perc` (time average and peak) and `vllm:nixl_num_kv_expired_reqs_total`.

## Pins

The [serving lock](../deploy/versions.lock) lists the pins to verify at bring-up. The [Python lock](../uv.lock) fixes the dependency tree. Record and verify the resolved NIXL CUDA variant against the installed torch CUDA build.

### Bring-up check

`python -m bench.gates bringup` runs on each machine before any gate. It passes when:

1. vLLM 0.34.0 loads `Qwen/Qwen3-1.7B` in BF16 with every flag in [Server settings](#server-settings).
2. The startup log shows the effective [server settings](#server-settings) and KV capacity of at least 40,960 tokens. `capture_env` records B and checks it against the proxy configuration.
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

Each run directory holds:

- `run_meta.json`: run ID, experiment, argv, git commit, and the applicable input digests from [replay validation](#replay);
- the resolved `config.yaml`;
- `env.json`: package versions, hardware facts and effective vLLM settings;
- `logs/`;
- `metrics/`: Prometheus snapshots and `poll.jsonl`.

A run with any `versions.lock` mismatch is excluded from analysis.

## Hardware gates

G3 belongs to [02_agent_traces.md](02_agent_traces.md).

| Gate | Machine | Blocks |
|---|---|---|
| Same-GPU NIXL probe | 4090 | Where G1 runs |
| G1: standard P/D | 4090 for local correctness. RunPod repeats G1b and G1c and checks loaded staged reuse. | P/D microbenchmark timing after the relevant transport and reuse checks. E1 also requires G1f. G1e is reported but does not block. |
| G2: interference | RunPod | E1 |
| G4: link | RunPod | Transfer microbenchmarks and calibration |
| G5: staging gain | RunPod | Nothing. E1 runs either way. |

`bench/gate_sessions.py` writes schema-valid, text-less sessions with:

- 4k and 16k prefixes;
- appends of 64 tokens, one block plus 32 tokens, and 8k tokens;
- 10 s tool waits.

Gates drive vLLM over HTTP, except G1e and G1f, which go through plan 03's proxy. `python -m bench.gates NAME --env ENV` writes `results/gates/NAME.json` with every measured value and the verdict.

### G1: standard P/D

Run the checks in order at concurrency 1. Take Prometheus counter deltas around each request. "External count" and "local-hit count" are the `prompt_tokens_by_source` labels.

| Check | Procedure | Pass criterion |
|---|---|---|
| G1a Prefix caching across turns | `single`. Send a 4k prefix with a 64-token generation, then the resume with a one-block append. | Resume `cached_tokens` >= (prompt_len - new_tokens) - B. |
| G1b P-to-D transfer | P/D. The first request runs on P and D pulls it. | D's external count and bytes are non-zero. No failed transfers. |
| G1c D-to-P transfer | P/D. Seed a session via `P>D` and capture D's handle. Reset P's prefix cache and send the matching resume with that handle. | P's external count covers the handle's reusable full blocks, with one block of tolerance. P's bytes are non-zero. No failures. |
| G1d Early-staged prefix reused | P/D. During the tool wait, send P plan 03's `pull` warm-up. After the wait, send the resume to P. | Warm-up external count >= prefix - B. On the resume, external count = 0 and local-hit count >= prefix - B. |
| G1e Output equivalence | Fixture and gate sessions with `ignore_eos=false` and `log_token_ids=true`, through plan 03's proxy for every policy. `upstream_offload` runs twice to give the noise floor. | `python -m analysis.equivalence REF OTHERS...` reports zero early first divergences. The session share whose first divergence is late stays at or below the same-policy comparison. Reported as a sanity check; it does not block E1. |
| G1f Functional runs | Each policy replays fixtures, then a small trace sample, through plan 03's proxy. | Zero failed requests. Every decision log record validates against plan 03's schema. `Pstaged>D` resumes show no `reuse_miss`. |
| G1g Direct-D handle probe | P/D. Run a session's first turn as `P>D`. Send the next turn straight to D in each candidate form, one fresh session per form. Test each form that returns `kv_transfer_params` with a later pull, as in G1c. | A probe, not a pass/fail check. A form works when its params cover the whole context and the later pull meets G1c's criteria. |

G1g's candidate forms:

- A plain request. The expected result with the serving pin is `kv_transfer_params: None`.
- A request with `do_remote_decode: true`, `do_remote_prefill: false` and null remote fields, like upstream's placeholder params.

`results/gates/g1.json` records each form's response and pull result. Each G1 check also records where P/D output first differs from the `single` reference and whether the reference's top-2 logprobs tie there. The comparison is informational: exact ties flip between deployments, and the token counts above show where the KV went. The verdict goes to [03_policies.md](03_policies.md).

The loaded [retention check](#microbenchmarks) runs with D decodes and competing P prefills during the wait. Record the competing workload and P cache occupancy. The check passes when local hits cover at least the prefix minus B at W = 1 s and 10 s. Report W = 60 s as a characterization point.

**G1 failure.** Stop dependent timing work and report the failing check with its values. With the project team's sign-off:

- If only the staged-reuse check fails, set plan 03's `staging.mode` to `recompute` and repeat the affected reuse checks for local cache hits after a recompute warm-up. Label results `recompute`.
- Otherwise, re-resolve the pins to a newer vLLM release whose notes cover the failing capability. Plan 02 must agree, because capture uses the same version.

### G2: measurable interference

Run the interference microbenchmark on the A100s at b = 16 and A = 8k and 16k, with five matched no-append controls per point. Compare equivalent steady-decode windows. Both points must meet these criteria:

- the victim mean inter-token gap during the append's prefill is at least 1.2x the no-append gap; and
- the mean paired difference exceeds 3 standard deviations of the repeated control gaps.

On failure, report the inflation curve to plan 01 and the project team before E1.

### G4: link bandwidth and latency

1. `bench/link_probe.py` measures GPU 0 to GPU 1 copy bandwidth and latency from 64 KB to 1 GB with torch device-to-device copies, and checks peer access. It runs before vLLM starts.
2. The transfer microbenchmark measures what NIXL achieves through vLLM in both directions.

G4 passes when the device-copy probe and both NIXL directions produce valid measurements, the UCX transport is identified, and transfer-time variation is below 10% of the mean over 10 repeats at each transfer point.

Check that `UCX_PROTO_INFO=y` shows `cuda_ipc` for CUDA-memory reads.

### G5: staging gain

The `resume` microbenchmark measures staged offload and unstaged offload before calibration. Use b = 16 victims on D and require the staged prefix to be ready before tool return at points used to score G5.

After calibration, use points whose append length meets the calibrated unstaged threshold for the measured prefix state. At those points, the unstaged offload is the route `reactive` would choose. G5 passes when staged offload improves median resume TTFT by more than 3 standard deviations of repeat noise at any such point. Report pull and recompute points separately. If no measured point qualifies, report insufficient coverage.

## Microbenchmarks

All microbenchmarks run on the A100 pod. They cover the parameter list in [01_math_model.md](01_math_model.md).

Common rules:

- k means 1,024 tokens. Prompt plus generated tokens stay within 40,960, so the largest prompt is 39k.
- Prefix and context lengths are multiples of B except at the points used to measure partial-block recompute.
- Inputs are random non-special token IDs with a distinct `cache_salt` per repeat.
- Each point runs 5 times. Transfer points run 10 times.
- Validate each worker's capacity and the prompt-plus-generation budget at each point. Include the appending session and held blocks in the capacity check. Report excluded points.
- Keep the target victim count active during the measured interval. For long waits, replenish streams or time the victim measurement around the transfer or append. Record achieved load.
- Output goes to `runs/micro/a100/<name>/` as CSV, with the standard provenance files.
- `--only KEY=V1,V2` restricts a sweep to grid points whose KEY has one of the listed values. Values are parsed as YAML scalars, and the option can repeat to filter several keys.

| Benchmark | Command | Procedure | Grid |
|---|---|---|---|
| Decode | `bench.micro decode` | Start b streams with prompts of length c, `max_tokens=256` and `ignore_eos`. Record the median gap over tokens 32 to 224. | b in {1, 4, 16, 32, 64}; c in {2k, 8k, 32k} |
| Interference | `bench.micro interference` | Bring b victims to steady decode. Warm the appending session's prefix X and send X + A. Record victim gaps during prefill, mixed-iteration time per chunk, and append TTFT. | G2 and long-append sweep: X = 1k, victim context 4k, A in {64, 256, 1k, 4k, 8k, 16k, 32k}, b in {0, 4, 16, 32, 64}. Mixed-fit points: add b = 1 and X in {2k, 8k, 32k}, with victim context equal to X, for A in {64, 256, 1k, 2048 - b}. |
| Prefill | `bench.micro prefill` | Warm prefix c, then send c + L with `max_tokens=1`. Record server-side TTFT. | c in {0, 8k, 24k}; L in {256, 1k, 2k, 8k, 16k, 32k}, with c + L <= 39k |
| Transfer | `bench.micro transfer` | P-to-D: P prefills with remote decode, then D pulls. D-to-P: seed the context via `P>D`, reset P's cache, then send P a request using the D handle. Record `nixl_xfer_time_seconds` deltas, bytes per token, and phase time minus transfer time as handshake overhead. | n in {64, 1k, 4k, 8k, 16k, 32k, 39k} |
| Transfer interference | `bench.micro transfer --victims` | Run b victims on D while a transfer runs in either direction. Record victim gaps in the transfer window. | b = 16; n in {8k, 32k} |
| Resume by route | `bench.micro resume` | With b victims on D, resume one session after W by each route: inline on D, offload with no missing prefix, pull on return (`D>P>D`), and staged. Seed the D handle via `P>D` and control cached or held coverage to vary `m_h`. Use later D-routed turns to vary `m_r` and verify token sources. Estimate two-hop overhead from matched tiny-append points after accounting for worker and transfer time. Record resume TTFT and victim gaps. | Append in {64, 1k, 4k, 16k}, b in {0, 16}, W = 10 s. Sweep `m_h` in {0, 8k, 32k} at `m_r = 0`, then sweep `m_r` in {4k, 16k} at `m_h` about 1k. Run only legal combinations. |
| Retention | `bench.micro resume --retention` | Stage a 16k prefix on P, wait W, then resume on P. Record P's local-hit count and P's `kv_cache_usage_perc` during the wait. | W in {1, 10, 60} s, unloaded and with b = 16 victims on D plus concurrent prefills of unique prefixes on P under separate cache salts |
| P queueing | `bench.micro queue` | Send a Poisson stream of prefill-only requests to P, with L from the traces' long-append distribution (log-uniform 1k to 16k before traces exist). Record queue time from per-request metrics. | Utilization 0.2 to 0.9 in steps of 0.1 |

Each measurement row identifies its grid point and repeat, direction or route, actual token counts, achieved load and measured times in seconds. Include control identifiers for paired measurements. Plan 04 owns these CSVs and records block size, KV capacities and measured bytes per token with them. Plan 01 validates the measurement inputs, owns the fit and publishes the calibrated table.

## Replay

After G3 passes, use the [accepted trace handoff](02_agent_traces.md#private-handoff) and [predictor split contract](03_policies.md#traineval-split) for workload runs. Generate `split.json`, `history.jsonl` and the held-out export from each verified accepted file. Keep all three artifacts in the private input bundle and name them in the experiment config.

Each workload uses every verified accepted capture run, main and supplemental. The staging comparison draws its signal from the few source sessions that contain long appends, and the cluster bootstrap counts source sessions, so more sessions give tighter intervals. Combine the exports as the handoff describes: check for duplicate task and session IDs across runs, record each source digest and the combined digest, and split the combined export.

- At matrix preflight, verify the held-out export against `eval_sha256` and any predictor preload against `history_sha256` in the same split manifest. Verify the source digest when preparing the bundle. Record the manifest, applied input files and thresholds table by SHA-256 in the run metadata.
- Replay uses the tokenizer and template recorded in the trace, the 40,960-token context limit with zero margin, and recorded waits at scale 1. Use those same replay settings for the split, model replay, predictor evaluation, pilot, and E1. The experiment seed varies session selection, arrivals and generation. Waits come from the capture. With a fixed filler seed, the seed change leaves the planned append segments unchanged.
- The [shared replay planner](../replayer/session.py) uses the recorded turn wait when present. Otherwise every observation needs a recorded latency. The planner takes the maximum for parallel observations and the sum for sequential observations. Synthetic sessions can set an explicit turn wait.
- Dry-plan the held-out export before the pilot. Require at least one planned session, zero drops, and recorded waits for all kept turns. Report truncation and the held-out counts of kept turns and long outputs using [plan 02's coverage definitions](02_agent_traces.md#coverage-and-expansion). Confirm both halves contain replayable tool turns and the eval half retains long outputs by G3's definition. For E1, report the positive count at the calibrated cutoff and how many source sessions supply them. Flag empty or sparse buckets.
- Background sessions reuse held-out sessions as copies. Give each copy a distinct `cache_salt` so it never shares cache with a tagged session or another copy. Record the count of distinct source sessions among tagged sessions.

Synthetic adaptive-policy checks can use the checked-in spec table. The `upstream_offload` workload pilot needs no routing table. Before E1, verify the calibrated table against the serving pins and effective settings. Record its digest and use it for all adaptive policies.

## Experiment E1

| Dimension | Values |
|---|---|
| Policies | `upstream_offload`, `decode_inline`, `reactive`, `stage_always`, `predictive`, `oracle`, all on the P/D deployment |
| Workloads | `swe` and `bcp`. Each run replays the evaluation half from plan 03's split. |
| Load points | Poisson arrival rates per workload, one for the core matrix and two for the full matrix. See [Load points](#load-points). |
| Seeds | {0, 1, 2}. The seed sets session order, arrivals and request seeds. |

The [core experiment](00_master_plan.md#priorities) has 5 policies, 2 workloads, the b = 16 load point and 3 seeds, for 30 runs. The full matrix adds `oracle` and b = 4, for 72 runs total.

- `predictive` preloads plan 03's history file from the training half of the same workload. Other policies run without a history file.
- Each run replays every held-out session once as a tagged session over steady background load. See [Load design](#load-design). Within a workload, load point and seed, all policies get the same tagged sessions, background sessions and arrival offsets. Later requests follow each session's actual generation and tool-wait timing. The [paired comparison](#paired-comparison) matches the same tagged sessions and turns.
- The runner varies the policy order across seeds, so slow drift does not bias one policy.

### Load design

Held-out sessions spend most of their lives in tool waits and short turns, so holding a mean decode batch of 16 takes more concurrent sessions than the held-out set supplies. Every policy run therefore measures tagged sessions over a steady background:

- **Background sessions** keep the load at the target. Each is a copy of a held-out session drawn uniformly with replacement, with its own `cache_salt`. Background sessions arrive as a Poisson process at the load point's rate for the whole run.
- **Partway starts.** A background session starts at a uniformly drawn turn of its source session. Its first request carries the source prefix up to that turn, so contexts at the start already match a running system and the warm-up lasts minutes.
- **Warm-up.** Only background sessions run until the warm-up ends. The experiment config sets its length. The pilot confirms that load is steady by then.
- **Tagged sessions** are the measured sessions: every held-out session once per seed, in seed order, from its first turn. A tagged arrival takes the place of a background arrival, so the total arrival rate stays constant.
- **Stop.** Background arrivals stop when the last tagged session ends. Open background sessions end with a session-end event, and the run drains as usual.
- **Measurement scope.** Metrics, pairing and the load window use tagged sessions only. Background requests count toward load and interference but are not reported.
- **Staging subset.** A staging-focused run may tag only the sessions with at least one long append at the calibrated cutoff. The background still draws from every held-out session. The core matrix tags all sessions.

Every tagged turn completes under every policy, so pairs are complete and session completion times are not censored.

### Load points

A load point is an arrival rate per workload, shared by every policy. The pilot sets the rates at which `upstream_offload`'s mean D decode batch reaches b = 16 for the core matrix and b = 4 for the full matrix.

The mean decode batch is the time average of the proxy's `b` from its `load` records ([03_policies.md](03_policies.md)), over the tagged window: from the first tagged arrival to the last tagged session's end. Replay records the tagged window on the run clock, so the pilot and E1 apply the same window rule. Report the full-run mean and the distribution of `b` at tagged resumes separately. Points are labeled by rate, and every run reports its measured mean b.

The arrival rate is fixed per load point for every policy. A policy that slows D raises `b` at the same offered load, so the measured mean b is part of each policy's result.

Every run checks D's capacity: peak `kv_cache_usage_perc` stays below 1.0 and D's log shows no preemptions. Flag failed capacity checks and exclude the affected runs from the primary paired comparison. Report lost pairs.

### Pilot

The pilot runs on RunPod before E1 with the [load design](#load-design). It sets the rates, checks that each load point is feasible, and estimates the statistical power of the staging comparison. Plan 01 estimates staging waste from the training halves at those rates.

| Step | Runs |
|---|---|
| Rate sweep: `upstream_offload`, seed 0, up to 6 rates per workload on a geometric grid, starting at the rate that Little's law estimates for b = 4 from D decode time per session. Stop once b = 16 is bracketed or the capacity check fails. Check that `b` is steady by the end of the warm-up. | Up to 12 |
| Rate confirmation: one `upstream_offload` run at each interpolated rate in scope | 2 core or 4 full |
| Noise check: `upstream_offload` on `swe` at the b = 16 rate, seeds 1 and 2, with seed 0 from confirmation | 2 |

Exit:

- `bench/load_points.yaml` holds each confirmed rate per workload, with replay counts, measured mean b, peak D KV usage and preemption counts.
- Each confirmed target requires mean decode load within 10% and a passing capacity check. If a workload cannot reach the target, record the highest verified rate and its actual load. Agree on any change to E1's target before running the matrix.
- Report the coefficient of variation of p90 resume TTFT over the three noise-check seeds. Above 5%, check event-loop lag, worker load and topology before E1. Report residual variation across seeds.
- Feasibility: b = 16 counts as feasible for a workload only with zero D preemptions and peak KV usage below 1.0 at the confirmed rate. Evictions change the missing prefix and confound the policy comparison. Where b = 16 is not feasible, E1 uses the highest verified rate, or b = 4 for that workload, after the project team agrees.
- Power: from the noise-check runs, estimate the minimum detectable paired change in long-bucket resume TTFT at the planned clusters and seeds. Compare it with plan 01's predicted staging gain at the confirmed load. Where the detectable change exceeds the predicted gain, the staging comparison for that workload is reported as exploratory, and the resume microbenchmark and model comparison carry the mechanism.

## Metrics

`analysis/metrics.py` computes per-run metrics from:

- the replayer's `requests.jsonl` and `sessions.jsonl`;
- the proxy's decision log;
- Prometheus snapshots and polls.

`analysis/compare.py` computes paired comparisons. SLO attainment is a report extension.

| Metric | Definition |
|---|---|
| Resume TTFT | `t_first_token - t_tool_return` for requests after an observation, including the final request. Report p50, p90 and p99 overall and in two buckets split at the calibrated `L*_0(b)` for the target load. A fixed bucket definition preserves pairing across policies. |
| TPOT | `(t_last_token - t_first_token) / (output_len - 1)` per request with at least two output tokens. Report p50 and p99. |
| Victim inter-token gaps | Join request and proxy records by run, replay session and turn. Compare observed client inter-chunk gaps overlapping an estimated D prefill of at least 256 uncached prompt tokens against other gaps from the same streams. Use distinct client timestamps when one chunk carries multiple tokens. Estimate the interval from D dispatch to the first generation-bearing chunk and report attribution coverage. The controlled interference sweep supplies the direct victim-gap measurement. |
| Session completion time | `t_end - t_arrival` per completed session. p50 and p99. |
| Bytes transferred | Measured `vllm:nixl_bytes_transferred_sum` deltas per worker. Report staging and critical-path subtotals only where measurements allow attribution. |
| Wasted staging | Report unused compute tokens from staging records. Report the fraction of transferred staging bytes that went unused only when those bytes can be attributed. See [the proxy log contract](03_policies.md#decision-log-schema). |
| Live predictor precision and recall | On tool events with a finite cutoff and known append length, use a staging record with a worker dispatch timestamp as the positive decision. Label actual appends using the cutoff logged at tool time. Report counts and scores overall and per tool, with the fraction of long resumes that reused staging completed before tool return. The [offline evaluation](03_policies.md#offline-evaluation) reports classifier scores separately. |
| Run checks | Mean b, the share of decisions above the table's maximum b, D's KV usage (average and peak), expiries and preemptions. |

### Paired comparison

Each policy run is compared with a reference run of the same workload, load point and seed.

| Reference | Compared policies |
|---|---|
| `upstream_offload` | Every other policy |
| `reactive` | `stage_always`, `predictive`, `oracle` |
| `stage_always` | `predictive` |

Pairing:

- **Per resume** (resume TTFT): the difference and log ratio for each resume, keyed by (session copy, turn).
- **Per session** (completion time, mean TPOT across eligible requests): the difference and log ratio for each session.
- **Per run** (victim gaps, bytes, wasted staging): one value per seed, with min and max.

For per-resume and per-session metrics, `compare.py` reports the median, p90 and p99 of the paired differences and the geometric mean ratio.

- Each statistic has a 95% interval from a cluster bootstrap that resamples source sessions, so all copies and turns of a session move together.
- Pool seeds within each workload and keep copies, turns and seeds of a source session in one cluster. Report per-seed results alongside pooled intervals.
- Log ratios require positive values. Report the number of eligible pairs for each statistic.
- Statistics that a reference does not produce, such as wasted staging under `reactive`, are reported as absolute values.

### Endpoints

The policies differ mostly on long appends. Most resumes are short appends after sub-second tool calls, and the threshold-based policies route those the same way. Overall resume-TTFT summaries therefore hide the differences that matter, so each claim has a declared primary endpoint. Long and short buckets use the fixed cutoff from [Metrics](#metrics).

| Claim | Comparison | Primary endpoint | Supporting evidence |
|---|---|---|---|
| Offloading short appends wastes time | `upstream_offload` against every other policy | Paired short-bucket resume TTFT | Session completion time |
| Prefilling long appends on D slows other decodes | `decode_inline` against `reactive` | Victim inter-token gaps during long D prefills, and TPOT | The controlled interference sweep and G2 |
| Staging hides the prefix refresh | `predictive`, `stage_always` and `oracle` against `reactive` | Paired long-bucket resume TTFT | Completion time of tagged sessions with long appends; the `resume` microbenchmark |
| Prediction avoids wasted staging | `predictive` against `stage_always` | Wasted staging and skipped warm-ups | Long-bucket resume TTFT, P queueing, live precision and recall |

- Report the long-bucket endpoints with each source session's share of long resumes and a leave-one-session-out interval. In the SWE-bench evaluation half, a few sessions hold most long appends.
- `stage_always` attempts a warm-up at every tool call, so `staging.p_inflight_cap` shapes its result. Report its skip rate and treat the cap as part of the policy.
- Other metrics are secondary and reported without a declared hypothesis.

### SLO attainment extension

For each (workload, load point, seed), the SLOs are k x the `upstream_offload` run's p50 resume TTFT per append bucket and k x its p50 TPOT, for k in {1.5, 2, 3}. Report the fraction of resumes with both thresholds and measurements that meet both SLOs, along with the eligible count.

## Comparison with the cost model

`analysis/model_compare.py` calls plan 01's `analysis.model.cost` with the A100 parameters and each run's observed routes, appends, waits and staging outcomes. It reports:

- per resume, predicted versus measured resume TTFT, with median absolute percentage error per policy;
- predicted versus measured victim inflation on controlled interference points, with the E1 overlap metric reported separately;
- modeled resume costs and measured session completion by policy as separate outcomes;
- predicted staging savings over tool wait and append length, with paired measured resume TTFT changes in the same buckets where E1 has coverage.

## Report figures

`python -m analysis.report EXPERIMENT` regenerates figures from the run and microbenchmark directories. The core report uses the policies and load point in scope.

| Figure | Content | Source |
|---|---|---|
| F1 | Win region over tool wait x append length: plan 01's prediction and measured gains | E1, model comparison |
| F2 | Decode iteration time vs b; victim inflation vs A | Microbenchmarks, G2 |
| F3 | KV transfer time vs tokens in both directions, with link-probe bandwidth | Microbenchmarks, G4 |
| F4 | Resume TTFT by route vs append length, for `m_h` and `m_r` | `resume` microbenchmark, G5 |
| F5 | Paired ratios with cluster-bootstrap intervals, per reference, policy, load point and workload | E1 |
| F6 | Resume-TTFT CDF per policy at b = 16, per workload | E1 |
| F7 | Live predictor precision and recall, unused compute, and attributable wasted transfer per workload | E1 |
| F8 | Predicted vs measured resume TTFT | Model comparison |
| F9 (extension) | SLO attainment vs load point per policy at each k | Full E1 |

## Run automation

Examples of the planned commands, using the environments defined above.

```bash
uv run python -m bench.gates nixl_same_gpu --env 4090
uv run python -m bench.micro resume --env runpod
uv run python -m bench.matrix run E1 --env runpod
uv run python -m analysis.report E1
```

`bench/experiments.yaml` defines the matrix and names the input bundles, pilot rates and overrides. `bench.matrix` validates these inputs and calls `deploy.run` per cell. Reuse a result only when its settings and input digests match, replay completed with zero failures, the drain and required checks passed, and the expected outputs exist. Preserve failed attempts and give retries fresh run IDs under `runs/<experiment>/`.

`smoke` runs every policy on fixtures, against the mock workers or on the 4090 host.

### State reset between runs

Each timed run launches fresh workers through `deploy.run`, clearing held D blocks and P leases. Once healthy, send the same fixed warm-up requests directly to the workers with a separate cache salt and no transfer params. Wait for idle, reset prefix caches, verify empty cache usage and take initial counters before replay.

After replay, require the current run's `proxy_drained` event and wait for both workers to report idle. Collect final counters and shut down. A failed drain or idle timeout fails the run. Reserve server reuse for functional work.

## Files to create or modify

| Path | Action | Purpose |
|---|---|---|
| `bench/__init__.py`, `bench/gates.py` | Create | Bring-up, same-GPU NIXL probe, G1, G2, G4, G5 and verdict JSON |
| `bench/gate_sessions.py` | Create | Generated sessions for the gates |
| `bench/micro.py` | Create | Microbenchmark drivers |
| `bench/link_probe.py` | Create | GPU peer access, bandwidth and latency |
| `bench/matrix.py`, `bench/experiments.yaml` | Create | Experiment expansion, verified result reuse and pilot sweep |
| `bench/load_points.yaml` | Generated by the pilot | Rates per workload and load point, with measured b and capacity checks |
| `deploy/env/4090.yaml`, `deploy/env/runpod.yaml` | Create | Environment overlays |
| `deploy/runpod/bootstrap.sh` | Create | Repeatable pod setup |
| `analysis/compare.py` | Create | Pairing on tagged sessions, cluster-bootstrap intervals and the declared endpoints |
| `analysis/model_compare.py`, `analysis/report.py` | Create | Model comparison and report figures |
| `deploy/config.yaml`, `deploy/launch.py`, `deploy/run.py`, `deploy/capture_env.py`, `common/config.py` | Modify | See [Changes to existing `deploy/` code](#changes-to-existing-deploy-code) |
| `replayer/replay.py` | Modify | Tagged sessions over Poisson background arrivals with partway starts, a warm-up, and the tagged window on the run clock |
| `analysis/metrics.py` | Modify | Victim gaps, append buckets, bytes, wasted staging, precision and recall, run checks |
| `analysis/equivalence.py` | Reuse | First-divergence counts for G1e, including the two baseline runs |
| `tests/bench/test_matrix.py`, `tests/analysis/test_metrics_ext.py` | Create | Matrix expansion, history-file selection, gate-session validity, overlay merging, metrics, pairing and intervals on mock runs |
| `README.md` | Create | 4090 host and RunPod setup |

## Ordered steps

| Step | Where | Work | Exit check |
|---|---|---|---|
| 1 | Local | Add environment overlays, worker preparation, gate and microbenchmark drivers, and experiment input validation. | Dry runs show both profiles. Mock tests cover request flows, run isolation and invalid inputs. |
| 2 | 4090 | Bring up the host. Run the same-GPU probe, G1a through G1d and G1g, then fixture-based G1e and G1f. | Record the applicable verdicts. If the same-GPU probe fails, move P/D correctness checks to RunPod before dependent work. |
| 3 | A100 | Verify bidirectional transfer and loaded reuse, then run G4, G2 and the microbenchmarks, including raw G5 points. | Record blocking verdicts and save the measured inputs for plan 01. |
| 4 | Local | Verify G3, combine every accepted capture run per workload, produce the split and dry-plan the evaluation exports. | Input digests match, no session repeats across runs, and both workloads meet the replay contract. |
| 5 | 4090 or A100 | Complete the G1f workload sample on the available P/D host. | The sample replays without failure and logs validate. |
| 6 | A100 | Run the baseline pilot as a feasibility and power study. | Save confirmed rates, achieved load, capacity checks and the power estimate. Agree on each workload's load point and on which staging comparisons are primary. |
| 7 | Local | Calibrate and validate the table using plan 01. Score G5 using its recorded sweep. Verify report generation on mock runs. | Publish the table and calibration report. Record G5 regardless of outcome. |
| 8 | A100 | Run the core E1 matrix. | All 30 cells have valid results for the planned settings and input digests. Sync before stopping the pod. |
| 9 | Local | Generate the paired report and model comparison. | The report regenerates from saved inputs and records eligibility and variation. |

## Risks

| Risk | Early signal | Response |
|---|---|---|
| No NVLink or GPU peer access, so UCX stages through the host | `nvidia-smi topo -m`, link probe, `UCX_PROTO_INFO` | Terminate the pod and try another before E1. |
| 2x A100 SXM unavailable | Pod creation fails | Try another Secure Cloud data center with A100 SXM stock. |
| Proxy or replayer CPU saturation distorts timing | Event-loop lag, CPU load in polls | Pin the proxy and replayer to separate cores with `taskset` and record it in `run_meta.json`. |
| D runs out of KV capacity at b = 16 with long SWE-bench contexts | Pilot preemptions, peak KV usage | Use the highest verified rate or b = 4 for that workload, as the pilot exit describes. |
| Long appends concentrate in a few source sessions | Per-session shares, leave-one-session-out intervals | Combine every accepted capture run, and report the staging comparison as exploratory when the power estimate requires it. |
| One pod is one hardware sample | Not measured within a single allocation | State it as a limitation. Repeat the noise check on any second pod. |
