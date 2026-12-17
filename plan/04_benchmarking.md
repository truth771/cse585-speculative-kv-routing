# Benchmarking plan

This plan covers the benchmark environments, server settings, microbenchmarks and metrics. Artifact ownership across plans is in [00_master_plan.md](00_master_plan.md). The order of work is in [06_measure_first.md](06_measure_first.md).

## Components and ownership

```mermaid
flowchart LR
    subgraph bench["bench/ (04)"]
        MI[micro]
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
| Bench harness (`bench/`) | Owns the microbenchmarks and the trial script. |
| Analysis (`analysis/`) | Per-run metrics and paired comparisons. |

## Environments

Every measurement runs on A100 SXM hosts with NVLink (sm_80): the RunPod pair (`--env runpod`) for the calibration sweeps and the Vast.ai profile (`--env vastai`) for the trials. Every host runs the same `deploy/` code as host processes in the `uv` environment installed by `uv sync --group serve --frozen`. The Vast.ai setup is in the [Vast.ai runbook](../deploy/vastai.md). `deploy/bootstrap.sh` sets up a host idempotently.

### Environment overlays

`common/config.py` takes `--env NAME`. It merges `deploy/env/NAME.yaml` over `deploy/config.yaml`, before `--set` overrides. Overlays hold machine-specific GPUs, ports, per-instance memory settings and paths. Keep shared serving settings such as block size in the base configuration.

| Overlay | `pd` | `single` |
|---|---|---|
| `deploy/env/runpod.yaml` | P on GPU 0, D on GPU 1, utilization 0.90 | S0 on GPU 0, utilization 0.90 |
| `deploy/env/vastai.yaml` | P on GPU 0, decoders D, D2 and D3 on GPUs 1 to 3, utilization 0.90 | S0 on GPU 0, utilization 0.90 |
| `deploy/env/mock.yaml` | Mock P and D from `tests/support/mock_vllm.py` | Mock S0 |

The `single` deployment is one plain server with no KV transfer. An instance entry may carry a `serve_args` map that overrides `vllm.serve_args`. Overlays use it to set per-instance utilization.

### A100 hosts

Both providers run P and D as processes with no Docker. The container disk holds the repository, the virtual environment, the Hugging Face cache and `runs/`. Set `HF_HOME`, `UV_CACHE_DIR` and `VLLM_CACHE_ROOT` on that disk, and `BENCH_IMAGE` to the image digest so `env.json` records it. Every service listens on 127.0.0.1.

`deploy/config.yaml` sets `UCX_CUDA_IPC_ENABLE_GET_ZCOPY: "y"` in `vllm.env`. NIXL pulls KV with RMA reads, and UCX enables `cuda_ipc` reads only when it detects NVLink. Without the setting, a PCIe-only host would read over TCP.

Every host first runs a pre-flight: `nvidia-smi topo -m` must show `NV#` between GPU 0 and each decode GPU. Release a host that fails the check.

`deploy.capture_env` records these hardware facts in every run's `env.json`:

- driver and CUDA versions, and the PCIe link generation and width;
- `nvidia-smi topo -m` and `nvidia-smi topo -p2p r`;
- the UCX transport NIXL uses, from worker logs with `UCX_PROTO_INFO=y` (`cuda_ipc` is expected);
- `/dev/shm` size, vCPU count and memory.

Copy results off the host before releasing it, because release deletes the disk. The repository keeps only aggregated tables and figures under `results/`.

## Server settings

Every server gets the same settings under every policy. Only the utilization differs per instance, set by the overlay. vLLM defaults apply to everything not listed.

| Setting | Value | Note |
|---|---|---|
| `--generation-config vllm` | Set | Sampling comes only from the request, so greedy decoding stays deterministic. |
| `--max-num-batched-tokens` | 2048 | Sets the chunked-prefill chunk size. An explicit value removes vLLM's device-dependent default. |
| `--enable-prefix-caching` | Set | |
| `--no-enable-extensible-kv-cache` | Set | Fixes KV capacity to the utilization and avoids CUDA VMM constraints on intra-node NIXL transfers. |
| `--gpu-memory-utilization` | 0.90 | |
| `--block-size` (B) | 16, as set in `deploy/config.yaml` | The proxy reads the same setting for staged-prefix reuse accounting. |
| Maximum model length | vLLM default (40,960 tokens), not set | |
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

The [serving lock](../deploy/versions.lock) lists the serving pins. `deploy.capture_env` compares the installed versions with them for every run. The [Python lock](../uv.lock) fixes the dependency tree. Record and verify the resolved NIXL CUDA variant against the installed torch CUDA build.

### Per-run provenance

Each run directory holds:

- `run_meta.json`: run ID, experiment, argv, git commit and the input digests of the replayed trace and routing table;
- the resolved `config.yaml`;
- `env.json`: package versions, hardware facts and effective vLLM settings;
- `logs/`;
- `metrics/`: Prometheus snapshots and `poll.jsonl`.

A run with any `versions.lock` mismatch is excluded from analysis.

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
| Interference | `bench.micro interference` | Bring b victims to steady decode. Warm the appending session's prefix X and send X + A. Record victim gaps during prefill, mixed-iteration time per chunk, and append TTFT. | Long-append sweep: X = 1k, victim context 4k, A in {64, 256, 1k, 4k, 8k, 16k, 32k}, b in {0, 4, 16, 32, 64}. Mixed-fit points: add b = 1 and X in {2k, 8k, 32k}, with victim context equal to X, for A in {64, 256, 1k, 2048 - b}. |
| Prefill | `bench.micro prefill` | Warm prefix c, then send c + L with `max_tokens=1`. Record server-side TTFT. | c in {0, 8k, 24k}; L in {256, 1k, 2k, 8k, 16k, 32k}, with c + L <= 39k |
| Transfer | `bench.micro transfer` | P-to-D: P prefills with remote decode, then D pulls. D-to-P: seed the context via `P>D`, reset P's cache, then send P a request using the D handle. Record `nixl_xfer_time_seconds` deltas, bytes per token, and phase time minus transfer time as handshake overhead. | n in {64, 1k, 4k, 8k, 16k, 32k, 39k} |
| Transfer interference | `bench.micro transfer --victims` | Run b victims on D while a transfer runs in either direction. Record victim gaps in the transfer window. | b = 16; n in {8k, 32k} |
| Resume by route | `bench.micro resume` | With b victims on D, resume one session after W by each route: inline on D, offload with no missing prefix, pull on return (`D>P>D`), and staged. Seed the D handle via `P>D` and control cached or held coverage to vary `m_h`. Use later D-routed turns to vary `m_r` and verify token sources. Estimate two-hop overhead from matched tiny-append points after accounting for worker and transfer time. Record resume TTFT and victim gaps. | Append in {64, 1k, 4k, 16k}, b in {0, 16}, W = 10 s. Sweep `m_h` in {0, 8k, 32k} at `m_r = 0`, then sweep `m_r` in {4k, 16k} at `m_h` about 1k. Run only legal combinations. |
| Retention | `bench.micro resume --retention` | Stage a 16k prefix on P, wait W, then resume on P. Record P's local-hit count and P's `kv_cache_usage_perc` during the wait. | W in {1, 10, 60} s, unloaded and with b = 16 victims on D plus concurrent prefills of unique prefixes on P under separate cache salts |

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
| No NVLink or GPU peer access, so UCX stages through the host | `nvidia-smi topo -m`, `UCX_PROTO_INFO` | Release the host and try another. |
| Proxy or replayer CPU saturation distorts timing | Event-loop lag, CPU load in polls | Pin the proxy and replayer to separate cores with `taskset` and record it in `run_meta.json`. |
| D runs out of KV capacity with long contexts | Preemptions, peak KV usage | Lower the number of sessions in flight, as [plan 06](06_measure_first.md) describes. |
| One host is one hardware sample | Not measured within a single allocation | State it as a limitation. |
