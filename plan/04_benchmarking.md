# Benchmarking plan

This plan covers the benchmark environments, server settings, hardware gates, microbenchmarks and metrics. Artifact ownership across plans is in [00_master_plan.md](00_master_plan.md). The order of work is in [06_measure_first.md](06_measure_first.md).

## Components and ownership

```mermaid
flowchart LR
    subgraph bench["bench/ (04)"]
        G[gates] --> LA
        MI[micro]
        LP[link_probe.py]
        RO[reactive_oracle.sh]
    end
    subgraph deploy["deploy/ (04)"]
        RUN[run.py] --> LA[launch.py]
        CE[capture_env.py]
        ENV[(config.yaml +<br/>env overlays)]
    end
    RO --> RUN
    MI --> LA
    LA --> W[vLLM P and D, or S0]
    RUN --> PX["Proxy (03)"]
    RUN --> RP[replayer/]
    RP --> PX --> W
    MI -->|A100 measurements| CAL["Calibration (01)"]
    CAL --> TH[(thresholds.yaml)]
    TH --> PX
    RUN --> RUNS[(runs/)]
    RUNS --> AN[analysis/]
```

| Component | Responsibility and owned state |
|---|---|
| Environment layer (`deploy/`) | Owns serving configuration, worker lifecycle and provenance. Prepares fresh workers, starts the proxy and replay, then drains the proxy before final counters. |
| Replayer (`replayer/`) | Turns session JSONL into timed token-ID requests and tool events. Owns arrivals, seeds, session reuse and client timestamps. |
| Bench harness (`bench/`) | Owns gates, microbenchmarks, the link probe and the reactive and oracle trial script. |
| Analysis (`analysis/`) | Per-run metrics and paired comparisons. |

## Environments

### Machine roles

| Machine | Runs | Reportable results |
|---|---|---|
| 4090 host (`agent-box`): one RTX 4090, 24 GB, sm_89 | Bring-up, the same-GPU NIXL probe and the G1 correctness checks with P and D on one GPU. | Pass or fail verdicts only. No timing, throughput or transfer-rate data; `bench.micro` refuses `--env 4090`. |
| A100 hosts with NVLink, sm_80: the RunPod overlay (`runpod`) or the Vast.ai profiles (`vastai`, `vastai-2gpu`) | Bring-up with G1b and G1c, G2, G4, G5, every microbenchmark and the replay trials. | All timing. |

Every host runs the same `deploy/` code as host processes in the `uv` environment from [05_tools_and_conventions.md](05_tools_and_conventions.md). On `agent-box`, every run holds its single-task lock. The Vast.ai setup is in the [Vast.ai runbook](../deploy/vastai.md). `deploy/bootstrap.sh` sets up either provider idempotently.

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

On failure, the G1 checks move to an A100 host. The verdict goes to `results/gates/nixl_same_gpu.json`.

### A100 hosts

Both providers run P and D as processes with no Docker. The container disk holds the repository, the virtual environment, the Hugging Face cache and `runs/`. Set `HF_HOME`, `UV_CACHE_DIR` and `VLLM_CACHE_ROOT` on that disk, and `BENCH_IMAGE` to the image digest so `env.json` records it. Every service listens on 127.0.0.1.

`deploy/config.yaml` sets `UCX_CUDA_IPC_ENABLE_GET_ZCOPY: "y"` in `vllm.env`. NIXL pulls KV with RMA reads, and UCX enables `cuda_ipc` reads only when it detects NVLink. Without the setting, a PCIe-only host such as the 4090 would read over TCP.

Every host first runs a pre-flight. `nvidia-smi topo -m` must show `NV#` between GPU 0 and each decode GPU, and `python -m bench.link_probe` must report valid, which includes verifying the copied bytes in both directions. Release a host that fails either check.

`deploy.capture_env` records these hardware facts in every run's `env.json`:

- driver and CUDA versions, and the PCIe link generation and width;
- `nvidia-smi topo -m` and `nvidia-smi topo -p2p r`;
- GPU peer access, from the link probe;
- the UCX transport NIXL uses, from worker logs with `UCX_PROTO_INFO=y` (`cuda_ipc` is expected);
- `/dev/shm` size, vCPU count and memory.

Copy results off the host before releasing it, because release deletes the disk. The repository keeps only aggregated tables and figures under `results/`.

## Server settings

Every server gets the same settings under every policy. Only the utilization differs per instance, set by the overlay. vLLM defaults apply to everything not listed.

| Setting | Value | Note |
|---|---|---|
| `--generation-config vllm` | Set | Sampling comes only from the request, so greedy decoding stays deterministic for output-equivalence comparisons. |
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

On A100 hosts, bring-up also runs G1b and G1c, because the cross-GPU transport differs from the 4090's. A failure of item 1 or 3 is a G1 failure.

### Per-run provenance

Each run directory holds:

- `run_meta.json`: run ID, experiment, argv, git commit and the input digests of the replayed trace and routing table;
- the resolved `config.yaml`;
- `env.json`: package versions, hardware facts and effective vLLM settings;
- `logs/`;
- `metrics/`: Prometheus snapshots and `poll.jsonl`.

A run with any `versions.lock` mismatch is excluded from analysis.

## Hardware gates

| Gate | Machine | Blocks |
|---|---|---|
| Same-GPU NIXL probe | 4090 | Where G1 runs |
| G1: standard P/D | 4090 for local correctness. A100 hosts repeat G1b and G1c and check loaded staged reuse. | P/D microbenchmark timing after the relevant transport and reuse checks. |
| G2: interference | A100 | Interpreting decode interference |
| G4: link | A100 | Transfer microbenchmarks and calibration |
| G5: staging gain | A100 | Nothing. The verdict is reported either way. |

`python -m bench.gates NAME --env ENV` writes `results/gates/NAME.json` with every measured value and the verdict. Gates drive vLLM over HTTP. The G1d and G1g checks go through plan 03's proxy semantics.

### G1: standard P/D

Run the checks in order at concurrency 1. Take Prometheus counter deltas around each request. "External count" and "local-hit count" are the `prompt_tokens_by_source` labels.

| Check | Procedure | Pass criterion |
|---|---|---|
| G1a Prefix caching across turns | `single`. Send a 4k prefix with a 64-token generation, then the resume with a one-block append. | Resume `cached_tokens` >= (prompt_len - new_tokens) - B. |
| G1b P-to-D transfer | P/D. The first request runs on P and D pulls it. | D's external count and bytes are non-zero. No failed transfers. |
| G1c D-to-P transfer | P/D. Seed a session via `P>D` and capture D's handle. Reset P's prefix cache and send the matching resume with that handle. | P's external count covers the handle's reusable full blocks, with one block of tolerance. P's bytes are non-zero. No failures. |
| G1d Early-staged prefix reused | P/D. During the tool wait, send P plan 03's `pull` warm-up. After the wait, send the resume to P. | Warm-up external count >= prefix - B. On the resume, external count = 0 and local-hit count >= prefix - B. |
| G1g Direct-D handle probe | P/D. Run a session's first turn as `P>D`. Send the next turn straight to D in each candidate form, one fresh session per form. Test each form that returns `kv_transfer_params` with a later pull, as in G1c. | A probe, not a pass/fail check. A form works when its params cover the whole context and the later pull meets G1c's criteria. |

G1g's candidate forms:

- A plain request. The expected result with the serving pin is `kv_transfer_params: None`.
- A request with `do_remote_decode: true`, `do_remote_prefill: false` and null remote fields, like upstream's placeholder params.

`results/gates/pd_correctness.json` records each form's response and pull result. Each G1 check also records where P/D output first differs from the `single` reference and whether the reference's top-2 logprobs tie there. The comparison is informational: exact ties flip between deployments, and the token counts above show where the KV went. The verdict goes to [03_policies.md](03_policies.md).

The loaded [retention check](#microbenchmarks) runs with D decodes and competing P prefills during the wait. Record the competing workload and P cache occupancy. The check passes when local hits cover at least the prefix minus B at W = 1 s and 10 s. Report W = 60 s as a characterization point.

**G1 failure.** Stop dependent timing work and report the failing check with its values. With the project team's sign-off:

- If only the staged-reuse check fails, set plan 03's `staging.mode` to `recompute` and repeat the affected reuse checks for local cache hits after a recompute warm-up. Label results `recompute`.
- Otherwise, re-resolve the pins to a newer vLLM release whose notes cover the failing capability.

### G2: measurable interference

Run the interference microbenchmark on the A100s at b = 16 and A = 8k and 16k, with five matched no-append controls per point. Compare equivalent steady-decode windows. Both points must meet these criteria:

- the victim mean inter-token gap during the append's prefill is at least 1.2x the no-append gap; and
- the mean paired difference exceeds 3 standard deviations of the repeated control gaps.

On failure, report the inflation curve to plan 01 and the project team.

### G4: link bandwidth and latency

1. `bench/link_probe.py` measures GPU 0 to GPU 1 copy bandwidth and latency from 64 KB to 1 GB with torch device-to-device copies, and checks peer access. It runs before vLLM starts.
2. The transfer microbenchmark measures what NIXL achieves through vLLM in both directions.

G4 passes when the device-copy probe and both NIXL directions produce valid measurements, the UCX transport is identified, and transfer-time variation is below 10% of the mean over 10 repeats at each transfer point.

Check that `UCX_PROTO_INFO=y` shows `cuda_ipc` for CUDA-memory reads.

### G5: staging gain

The `resume` microbenchmark measures staged offload and unstaged offload before calibration. Use b = 16 victims on D and require the staged prefix to be ready before tool return at points used to score G5.

After calibration, use points whose append length meets the calibrated unstaged threshold for the measured prefix state. At those points, the unstaged offload is the route `reactive` would choose. G5 passes when staged offload improves median resume TTFT by more than 3 standard deviations of repeat noise at any such point. Report pull and recompute points separately. If no measured point qualifies, report insufficient coverage.

## Microbenchmarks

All microbenchmarks run on A100 hosts. They cover the parameter list in [01_math_model.md](01_math_model.md).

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

## Metrics

`analysis/metrics.py` computes per-run metrics from:

- the replayer's `requests.jsonl` and `sessions.jsonl`;
- the proxy's decision log;
- Prometheus snapshots and polls.

`analysis/compare.py` computes paired comparisons.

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

- **Per resume** (resume TTFT): the difference and log ratio for each resume, keyed by (session, turn).
- **Per session** (completion time, mean TPOT across eligible requests): the difference and log ratio for each session.
- **Per run** (victim gaps, bytes, wasted staging): one value per seed, with min and max.

For per-resume and per-session metrics, `compare.py` reports the median, p90 and p99 of the paired differences and the geometric mean ratio.

- Each statistic has a 95% interval from a cluster bootstrap that resamples source sessions, so all copies and turns of a session move together.
- Pool seeds within each workload and keep copies, turns and seeds of a source session in one cluster. Report per-seed results alongside pooled intervals.
- Log ratios require positive values. Report the number of eligible pairs for each statistic.
- Statistics that a reference does not produce, such as wasted staging under `reactive`, are reported as absolute values.

## State reset between runs

Each timed run launches fresh workers through `deploy.run`, clearing held D blocks and P leases. Once healthy, send the same fixed warm-up requests directly to the workers with a separate cache salt and no transfer params. Wait for idle, reset prefix caches, verify empty cache usage and take initial counters before replay.

After replay, require the current run's `proxy_drained` event and wait for both workers to report idle. Collect final counters and shut down. A failed drain or idle timeout fails the run. Reserve server reuse for functional checks.

## Risks

| Risk | Early signal | Response |
|---|---|---|
| No NVLink or GPU peer access, so UCX stages through the host | `nvidia-smi topo -m`, link probe, `UCX_PROTO_INFO` | Release the host and try another. |
| Proxy or replayer CPU saturation distorts timing | Event-loop lag, CPU load in polls | Pin the proxy and replayer to separate cores with `taskset` and record it in `run_meta.json`. |
| D runs out of KV capacity with long contexts | Preemptions, peak KV usage | Lower the number of sessions in flight, as [plan 06](06_measure_first.md) describes. |
| One host is one hardware sample | Not measured within a single allocation | State it as a limitation. |
