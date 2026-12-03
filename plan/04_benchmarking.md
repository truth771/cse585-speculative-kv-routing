# Benchmarking plan

This plan covers the benchmark environments, server settings, the hardware correctness gates, the microbenchmarks, the replay experiment matrix, metrics, and the report figures. Global decisions and the interfaces between workstreams are in [00_master_plan.md](00_master_plan.md). This plan does not restate them.

Other plans own these topics:

- Cost equations, notation, the parameter list, L* and the staging condition: [01_math_model.md](01_math_model.md).
- Trace capture, session JSONL and the live-versus-replay drift report: [02_agent_traces.md](02_agent_traces.md).
- The proxy, policy definitions, the predictor, the staging mechanism, the 50/50 session split, predictor history files and mock tests: [03_policies.md](03_policies.md).

Policies are named here only. [03_policies.md](03_policies.md) defines `upstream_offload`, `decode_inline`, `reactive`, `predictive`, `oracle` and the `colocated` reference deployment.

## Dependencies and early work

Benchmarking needs the policies (03) and the traces (02). The following work does not wait for them:

| Work | Needs from 02 | Needs from 03 |
|---|---|---|
| `deploy/` changes, environment overlays, pins check | Nothing | Nothing |
| Bring-up, same-GPU NIXL probe and G1a to G1d on the 4090 host | Nothing; uses generated gate sessions | Nothing; drives vLLM with raw requests |
| Link probe (G4), interference gate (G2), staging-gain gate (G5) on RunPod | Nothing | Nothing; drives vLLM with raw requests |
| Microbenchmarks on both machines | Append-length percentiles for the grid (fixtures until then) | Nothing |
| Replay pipeline, metrics and figure code | Nothing; uses `traces/fixtures/` | Nothing; uses the mock workers |
| Functional runs of every policy on the 4090 host | Converted session JSONL, or fixtures | Proxy with all policies |
| Pilot and experiment matrix | Converted session JSONL | Proxy with all policies, the 50/50 split, history files |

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
    LA --> W[vLLM P, D or S0, S1]
    RUN --> PX["Proxy (03)"]
    RUN --> RP[replayer/]
    RP --> PX --> W
    MI -->|runs/micro/ CSVs| CAL["calibrate.py (01)"]
    CAL --> TH[(thresholds.yaml)]
    TH --> PX
    RUN --> RUNS[(runs/)]
    RUNS --> AN[analysis/]
```

| Component | Owner | Responsibility and owned state |
|---|---|---|
| Environment layer (`deploy/`) | 04 | Launches, health-checks and stops vLLM workers, the proxy and the replayer on both machines. Owns server settings, pins, environment overlays and per-run provenance. |
| Replayer (`replayer/`) | 04 | Turns session JSONL into timed token-ID requests and tool events. Owns arrivals, seeds, session reuse and client-side timestamps. |
| Bench harness (`bench/`) | 04 | Gate procedures, gate-session generation, microbenchmarks, the link probe and the experiment matrix runner. Owns the state-reset procedure. |
| Analysis (`analysis/`) | 04 | Metrics, SLOs, comparison with the cost model and report figures. |
| Proxy and policies | 03 | Routing, staging and prediction. Started with `--policy`. Writes the decision log. |
| Cost model (`analysis/model/`) | 01 | Parameter fitting from `runs/micro/`, L*, `analysis/model/thresholds.yaml`, predictions to compare against. |
| vLLM P and D | vLLM | Scheduling, prefix caching, KV block lifetimes, NIXL transfers. |

## Environments

### What each machine is for

| Machine | Runs | Reportable results |
|---|---|---|
| 4090 host: Linux, one RTX 4090 (24 GB, compute capability 8.9), Docker available | Correctness gates with P and D on one GPU. Functional runs of every policy. Single-instance microbenchmarks: decode, interference and prefill. | Gate verdicts. Microbenchmark CSVs labeled `rtx4090`, a second hardware point for plan 01. No P/D transfer timing and no policy timing. |
| RunPod pod with 2x A40 (48 GB each, compute capability 8.6) | Bring-up transfer checks, the link probe, G2, G5, every microbenchmark, the pilot and the experiment matrix. | All P/D transfer timing, all policy results, and microbenchmark CSVs labeled `a40`. |

Both machines run the same `deploy/` code. Every component runs as a host process in a `uv` environment. Neither machine runs serving components in containers. Benchmark runs and trace capture ([02_agent_traces.md](02_agent_traces.md)) never share the 4090 at the same time.

### Environment overlays

`common/config.py` gains `--env NAME`. It merges `deploy/env/NAME.yaml` over `deploy/config.yaml`, before `--set` overrides. Overlays hold only what differs between machines: instance GPUs, ports, per-instance memory settings and paths.

| Overlay | `pd` | `colocated` | `single` |
|---|---|---|---|
| `deploy/env/4090.yaml` | P and D both on GPU 0, utilization 0.45 each | S0 and S1 both on GPU 0, utilization 0.45 each | S0 on GPU 0, utilization 0.90 |
| `deploy/env/runpod.yaml` | P on GPU 0, D on GPU 1, utilization 0.90 | S0 on GPU 0, S1 on GPU 1, utilization 0.90 | S0 on GPU 0, utilization 0.90 |

Per-instance utilization needs one launcher change. An instance entry may carry a `serve_args` map that overrides `vllm.serve_args` for that instance. Everything else in [Server settings](#server-settings) stays identical across instances.

The 4090 `single` deployment uses 0.90 because it shares the GPU with nothing. At 0.45 the KV capacity would cut most of the decode grid.

### 4090 host

```mermaid
flowchart LR
    subgraph host["4090 host"]
        subgraph gpu["RTX 4090 (GPU 0)"]
            P["vLLM P :8100<br/>kv_producer, 0.45"]
            D["vLLM D :8200<br/>kv_consumer, 0.45"]
        end
        G[bench.gates / bench.matrix] --> RP[replayer] --> PX["proxy :8000"]
        PX --> P
        PX --> D
        G -->|raw requests| P
        G -->|raw requests| D
        P <-->|"NIXL over UCX (probe)"| D
    end
```

Setup:

1. Install the NVIDIA driver required by the CUDA build of the pinned torch wheel. Record the driver and CUDA versions.
2. Clone the repo, then run `uv sync --group serve --frozen`.
3. Download `Qwen/Qwen3-1.7B` at the revision in `deploy/versions.lock`.
4. Run `python -m deploy.capture_env runs/env-4090`, then the bring-up check.

**Memory budget per instance at 0.45.** Each instance gets 0.45 of the 4090's 24 GB, at least 10.8 GB:

- weights: about 3.4 GB in BF16;
- KV for one 40,960-token sequence: 40,960 x 112 KiB, about 4.7 GB;
- CUDA context, activations for 2,048 batched tokens and CUDA graphs: the rest, about 2.7 GB of headroom.

vLLM refuses to start when the KV cache cannot hold one sequence of the maximum model length, so startup itself checks the fit. The bring-up check also records the logged KV capacity in tokens and requires it to be at least 40,960. Start P first and wait until it is healthy before starting D, so each instance profiles memory with the other already resident.

**Same-GPU NIXL probe.** NIXL between two vLLM instances on one GPU is unverified. UCX `cuda_ipc` should work between two processes on the same device, but the NixlConnector documentation shows only P and D on separate GPUs. `python -m bench.gates nixl_same_gpu --env 4090` checks it before any other P/D gate:

1. Start P and D on GPU 0 with `UCX_PROTO_INFO=y`.
2. Send one 4k-token P-to-D request and one D-to-P pull, as in G1b and G1c.
3. Pass when both transfers succeed with non-zero `vllm:nixl_bytes_transferred`, zero `vllm:nixl_num_failed_transfers`, and output equal to the plain-server reference.
4. Record the UCX transport. Any transport passes, because the 4090 gives only correctness.

If the probe fails, retry once with `UCX_TLS=cuda_ipc,cuda_copy,tcp`. If it still fails, the fallback applies: every P/D correctness gate and the functional policy runs move to the first RunPod session. The 4090 host then runs only the single-instance microbenchmarks and plain-server checks (G1a, `colocated` functional runs). The verdict goes to `results/gates/nixl_same_gpu.json`.

### RunPod pod with 2x A40

RunPod pods are containers. They cannot run Docker, so every component runs as a process in the pod.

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
        MX -->|launch, reset| P
        MX -->|launch, reset| D
        PX --> P
        PX --> D
        P <-->|NIXL over UCX| D
        RP --> VOL
    end
    VOL -->|rsync over SSH| WS[4090 host runs/runpod/]
```

Pod selection and template:

- 2x A40 on Secure Cloud, so a network volume can be attached. The volume and the pod must be in the same data center.
- Filter hosts by a CUDA driver version that supports the CUDA build of the pinned torch wheel.
- Template image: a RunPod PyTorch base image pinned by digest (`image@sha256:...`). Serving packages come from `uv.lock`, not from the image. The image provides only the OS, SSH and Python.
- Network volume (100 GB) mounted at `/workspace`. Container disk 50 GB.
- Template environment variables:
  - `HF_HOME=/workspace/hf`
  - `UV_CACHE_DIR=/workspace/uv-cache`
  - `VLLM_CACHE_ROOT=/workspace/vllm-cache`, which keeps the compile cache so worker restarts are fast
  - `BENCH_IMAGE`, set to the image reference with digest, recorded in `env.json`
- Expose SSH over TCP only. Every service listens on 127.0.0.1.

Setup, scripted in `deploy/runpod/bootstrap.sh` and idempotent:

1. Install `uv` under `/workspace/bin` if absent. Clone or fetch the repo into `/workspace/repo` and check out the pinned commit.
2. Run `uv sync --group serve --frozen`.
3. Download `Qwen/Qwen3-1.7B` at the pinned revision.
4. Run `python -m deploy.capture_env runs/env-$RUNPOD_POD_ID`, then the bring-up check.

Hardware facts to record once per pod and in every run's `env.json`:

- Driver and CUDA versions, and the `nvidia-smi -q` PCIe link generation and width.
- `nvidia-smi topo -m` and `nvidia-smi topo -p2p r`.
- Whether GPU peer access is available: `torch.cuda.can_device_access_peer(0, 1)`, from the link probe.
- The UCX transport NIXL uses for KV reads, from worker logs with `UCX_PROTO_INFO=y`. Want `cuda_ipc`. Record `tcp` or `cuda_copy` with host staging if UCX picks it.
- `/dev/shm` size, vCPU count and memory.

Persisting results:

- Every run writes to `/workspace/repo/runs/` on the network volume. Data there survives pod stop and termination.
- The 4090 host pulls results with `deploy/runpod/sync_results.sh HOST`, which is `rsync -az --partial` over SSH. Run it every 30 minutes during long batches, and once before terminating.
- Raw runs are archived to team storage as compressed tarballs. The repo keeps only aggregated tables and figures under `results/`.

Minimizing pod time:

- Everything that does not need the A40s runs first on the 4090 host: correctness gates, functional runs of every policy, the metrics and figure code, and `deploy.run --dry-run --env runpod` for every planned run.
- Group pod work into three sessions: bring-up, gates and microbenchmarks; the pilot; the matrix. Terminate the pod after each session. A stopped pod still bills storage, and it may not get its GPUs back on restart.
- The matrix runner is resumable and unattended. It runs in `tmux` and skips runs that already have a complete `analysis/summary.json`. When its queue is empty, it stops the pod with `runpodctl stop pod $RUNPOD_POD_ID`.
- Gates use short generated sessions, not full traces.

### Changes to existing `deploy/` code

| Item | Change |
|---|---|
| `deploy/slurm/run.sbatch` | Delete. Runs start from `bench.matrix` or `deploy.run`. |
| `deploy/launch_pd.sh`, `launch_colocated.sh` | Remove the `srun` instructions from the header comments. Behavior is unchanged. |
| `deploy/launch.py` | Remove the Exclusive Process mode rationale from the docstring. Keep the no-torch rule. Stop passing `--max-model-len`. Apply per-instance `serve_args`. Start instances of one deployment in order, each after the previous is healthy. Add a `restart` helper for the reset procedure. Add a GPU telemetry poller (`nvidia-smi dmon` to `metrics/gpu.csv`). Point `start_router` at plan 03's proxy entry point. |
| `deploy/config.yaml` | Replace the Qwen2.5 `dev` and `prod` profiles with one `Qwen/Qwen3-1.7B` entry. Keep `max_model_len: 40960` in the model entry for the replayer's truncation budget only. Apply [Server settings](#server-settings). Set `decoder_kv_blocks_ttl` once traces exist. Remove the Slurm comment on `deployments`. Move machine-specific values into overlays. |
| `common/config.py` | Add `--env NAME` and per-instance `serve_args`. |
| `deploy/run.py` | Add the state-reset procedure, the `--env` flag, experiment and workload tags in the run ID, and the reset method in `run_meta.json`. |
| `deploy/capture_env.py` | Replace `slurm_job_id` with environment fields: env name, `RUNPOD_POD_ID`, `BENCH_IMAGE`, GPU name, PCIe link, `/dev/shm`, vCPUs. Remove the Exclusive Process mode note. Parse effective vLLM settings from worker logs: block size, KV capacity in tokens, maximum model length, prefix caching state, extensible KV cache state, `max-num-batched-tokens`, UCX transport. |
| `README.md` | Replace the Slurm setup with 4090 host and RunPod setup that links here. |

## Server settings

Every server in an environment gets the same settings for every policy, including the `colocated` servers. The only per-instance difference is GPU memory utilization on the 4090, set by the overlay. vLLM defaults apply to everything not listed.

| Setting | Value | Reason |
|---|---|---|
| `--generation-config vllm` | Set | Sampling comes only from the request. The model's `generation_config.json` sampling defaults would otherwise fill fields the replayer omits. Output equivalence depends on deterministic greedy decoding. No timing effect. |
| `--max-num-batched-tokens` | 2048, set explicitly | It sets the chunked-prefill chunk size and so the interference magnitude. vLLM's default depends on the device's memory class, so an explicit value keeps the 4090 and the A40 equal. |
| `--enable-prefix-caching` | Set explicitly | The design depends on prefix reuse across turns. The startup log confirms the effective state. |
| Extensible KV cache | Disabled on every server | vLLM 0.34.0 enables it by default and sizes the KV cache from memory free after warmup, with utilization 1.0. Disabling it makes KV capacity a fixed fraction, equal for P, D and `colocated`, and lets two instances share the 4090. The 0.34.0 release notes name `--no-enable-extensible-kv-cache`; the CLI reference lists `--disable-extensible-kv-cache`. Verify at the pinned release with `vllm serve --help` and use the spelling it accepts. |
| `--gpu-memory-utilization` | 0.90 on A40 servers and the 4090 `single` server; 0.45 per instance for the 4090 `pd` and `colocated` pairs | Fixed KV capacity. Without the extensible cache, vLLM's default is 0.92, so the explicit value removes a dependence on defaults. On the A40, 0.90 holds about 8 full-context sequences of KV; the startup log gives the exact capacity. |
| Block size | vLLM default, not overridden | The 0.34.0 default is 64 tokens. Prefix hits are whole blocks. `capture_env` records the effective size B from the startup log, and plan 03 reads it for `staging.reuse_align_tokens`. |
| Maximum model length | vLLM default, not set | 40,960 tokens from `max_position_embeddings`, with no rope scaling. The bring-up check confirms the server reports 40,960 in `/v1/models`. |
| `--kv-transfer-config` on P/D instances | NixlConnector, `kv_producer` / `kv_consumer`, `kv_load_failure_policy: fail`, `kv_connector_extra_config.bidirectional_kv_xfer: true` | Required for P/D and for D-to-P pulls. `fail` makes expired or failed pulls visible instead of silently recomputing. `fail` is also vLLM's default; it is set explicitly so the run config shows it. |
| `kv_recompute_threshold`, `kv_lease_duration` | vLLM defaults | No reason to change. The resolved values are recorded in the run config. |
| `decoder_kv_blocks_ttl` | The longest recorded tool wait in the trace subset, plus 60 s | See [D's held blocks](#ds-held-blocks). |
| `--enable-prompt-tokens-details` | Set | Observability: per-request `cached_tokens` in the usage block. |
| `--enable-per-request-metrics` | Set | Observability: server-side queue and timing fields in the final response chunk. |
| `max-num-seqs`, chunked prefill, attention backend | vLLM defaults | No reason to change. The effective values are recorded from the startup log. |

`vllm.env` keeps `VLLM_SERVER_DEV_MODE=1`, which enables `POST /reset_prefix_cache` for the reset procedure. The NixlConnector side-channel ports come from the instance entries.

### D's held blocks

In bidirectional mode, D keeps a finished request's blocks so P can pull them later. The proxy never releases them explicitly. They expire after `decoder_kv_blocks_ttl`.

- The TTL must cover the longest tool wait, or a pull after that wait fails under `kv_load_failure_policy: fail`. All runs replay waits at scale 1, so one value fits every run. Plan 03 derives its handle validity from this value.
- The TTL ties up D memory under every policy. Each session can hold up to its full context on D until the TTL expires, even after the session ends.
- D's held-block memory is reported per run from metrics. `vllm:kv_cache_usage_perc` on D, sampled by the replayer's poll, gives the total. `vllm:nixl_num_kv_expired_reqs` counts expiries. Verify at the pinned release whether a gauge for held blocks exists; if not, the report estimates them from the proxy's outstanding handles times the measured bytes per token.

## Pins and provenance

`deploy/versions.lock` pins the serving stack and the model revision. `uv.lock` holds the full dependency tree. Trace capture uses the same vLLM version.

| Package | Pin | Basis |
|---|---|---|
| vLLM | 0.34.0 | Latest release on PyPI and GitHub (tag `v0.34.0`, 16 November 2026) |
| torch | 2.14.0 | vLLM 0.34.0 requires `torch==2.14.0` |
| transformers | 5.22.2 | vLLM 0.34.0 requires `>=5.16.1,<5.23.0` |
| flashinfer-python | 0.7.3 | vLLM 0.34.0 requires `flashinfer-python==0.7.3` |
| NIXL | 1.5.2 | Latest on PyPI. vLLM does not pin it; vLLM 0.33.0 requires NIXL 1.5 or newer. The `nixl` package pulls `nixl-cu12` or `nixl-cu13`; use the one matching torch's CUDA build and record it. |
| Python | 3.12 | Unchanged |
| `Qwen/Qwen3-1.7B` | Hugging Face commit SHA | Added to `deploy/versions.lock` |

To re-resolve, run `uv lock --upgrade-package vllm`, take torch, transformers and flashinfer from vLLM's requirements, and record the result in `deploy/versions.lock`. Re-resolving happens only through the G1 failure options.

### Bring-up check

Run on each machine before any gate. It passes when all of these hold:

1. vLLM 0.34.0 loads `Qwen/Qwen3-1.7B` in BF16 on the GPU (sm_89 on the 4090, sm_86 on the A40) with the settings above.
2. The startup log shows prefix caching on, the extensible KV cache off, maximum model length 40,960 and KV capacity of at least 40,960 tokens. `capture_env` records B.
3. Every flag in [Server settings](#server-settings) is accepted at the pinned release.
4. The `nixl` wheel's bundled UCX includes the `cuda_ipc` transport.
5. The torch wheel's CUDA build runs on the machine's driver.
6. transformers 5.22.2 loads the Qwen3 tokenizer and chat template on the client side.
7. These metrics exist with these names:
   - `vllm:prefix_cache_hits` and `vllm:prefix_cache_queries`;
   - `vllm:kv_cache_usage_perc`, `vllm:num_requests_running`, `vllm:num_requests_waiting`;
   - `vllm:nixl_bytes_transferred`, `vllm:nixl_xfer_time_seconds`, `vllm:nixl_num_failed_transfers`, `vllm:nixl_num_kv_expired_reqs`;
   - `vllm:prompt_tokens_by_source` with local-compute, local-cache-hit and external-transfer labels. Not found in the 0.34.0 metrics documentation; verify at the pinned release. If it is missing, the gates use per-request `cached_tokens` plus the NIXL counters.
8. `POST /reset_prefix_cache` succeeds with `VLLM_SERVER_DEV_MODE=1`.
9. `capture_env` reports no version mismatches.

On RunPod, the bring-up check also runs G1b and G1c, because the cross-GPU transport differs from the 4090's. A failure of item 1, 3 or 4 is a G1 failure. Do not change the lock to work around it; follow [G1 failure options](#g1-failure-options).

### Per-run provenance

| File | Content |
|---|---|
| `run_meta.json` | Run ID, experiment, environment, argv, git commit, sessions file and history file with SHA-256, reset method, start and end times |
| `config.yaml` | Fully resolved config, including the overlay and `--set` overrides |
| `env.json` | Package versions and mismatches against `versions.lock`, model and tokenizer revision, the environment fields listed above, effective vLLM settings parsed from logs |
| `topo.txt` | `nvidia-smi topo -m` and the P2P matrix |
| `logs/` | Worker, proxy and runner logs |
| `metrics/` | Prometheus snapshots, `poll.jsonl`, `gpu.csv` |

A run with any `versions.lock` mismatch is excluded from analysis.

## Hardware correctness gates

Gate G3, enough long tool outputs in the traces, belongs to [02_agent_traces.md](02_agent_traces.md).

| Gate | Machine | Blocks |
|---|---|---|
| Same-GPU NIXL probe | 4090 | Where G1 runs |
| G1: standard P/D | 4090 (RunPod if the probe fails); G1b and G1c also on RunPod | All P/D timing |
| G2: interference | RunPod | The experiment matrix |
| G4: link | RunPod | Transfer microbenchmarks and calibration |
| G5: staging gain | RunPod | How E1's `predictive` result is framed |

Gate sessions come from `bench/gate_sessions.py`. It writes schema-valid, text-less sessions with chosen lengths, so the gates do not wait for traces:

- prefixes of 4k and 16k tokens;
- appends of 64 tokens, one block plus 32 tokens, and 8k tokens;
- tool waits of 10 s.

Gate commands drive vLLM directly over HTTP, except the functional runs, which go through plan 03's proxy. `python -m bench.gates NAME --env ENV` writes `results/gates/NAME.json` with every measured value and the verdict.

### G1: standard P/D

Let B be the effective block size from the startup log. Run the checks in order, one session at a time, at concurrency 1. Take Prometheus counter deltas around each request, so every count belongs to one request. "External count" and "local-hit count" below mean the `prompt_tokens_by_source` labels, or their fallbacks from bring-up item 7.

| Check | Procedure | Pass criterion |
|---|---|---|
| G1a Prefix caching across turns | Plain server. Send a 4k-token prefix with a 64-token generation, then the resume (prefix + output + one-block append). | Resume `cached_tokens` >= (prompt_len - new_tokens) - B. |
| G1b P-to-D transfer | P/D. The initial request runs on P and D pulls it. | D's external count and `nixl_bytes_transferred` are non-zero. `nixl_num_failed_transfers` = 0. Output IDs equal the plain-server reference. |
| G1c D-to-P transfer | P/D. Run a session's turns on D. Reset P's prefix cache. Send the resume to P with D's `kv_transfer_params`. | P's external count >= (prompt_len - new_tokens) - B. P's bytes counter is non-zero. No failures. Output equals the reference. |
| G1d Early-staged prefix reused | P/D. During the tool wait, send P the warm-up request that plan 03's staging mechanism defines, in `pull` mode. After the wait, send the resume to P. | During the warm-up, P's external count >= prefix - B. On the resume, P's external count = 0 and its local-hit count >= prefix - B. P computes only the append plus fewer than B tokens. Output equals the reference. |
| G1e Output equivalence across policies | Fixture and gate sessions with `ignore_eos=false` and `log_token_ids=true`. Run every policy through plan 03's proxy, and `colocated` twice (cold and warm cache) to measure the numerical noise floor. | `python -m analysis.equivalence REF OTHERS...` reports zero divergences within the first 8 tokens of any turn. Late divergences are no more frequent than in the colocated-versus-colocated pair. |
| G1f Functional runs | Each policy replays fixtures, then a small trace sample, through plan 03's proxy. | Zero failed requests. Every decision log record validates against plan 03's schema. `Pstaged>D` resumes show no `reuse_miss`. |

G1 also records, without a pass criterion, whether D returns `kv_transfer_params` for a request sent to D without them. Plan 03 needs this fact.

G1a to G1d use raw requests and run as soon as the machine is up. G1e and G1f need plan 03's proxy with all policies.

#### G1 failure options

On any G1 failure, stop dependent timing work and report the failing check with its measured values. Sign-off from the project team picks one option:

1. **Staging by recompute.** If only G1d fails, set plan 03's `staging.mode` to `recompute`. The warm-up recomputes the prefix on P during the wait instead of pulling it. Results are labeled `recompute`.
2. **A newer vLLM release.** If a release newer than the pin exists and its notes cover the failing capability, re-resolve the pins. This changes `deploy/versions.lock` and the capture environment, so plan 02 must agree.

### G2: measurable interference

Use the decode batch b and append size A that [01_math_model.md](01_math_model.md) predicts for the win region. Until plan 01 publishes them, use b in {16, 64} and A = the p90 long append from the traces, or 8k tokens before traces exist.

Procedure: the interference microbenchmark at those points on the A40, 5 repeats each, with b victims decoding on D and one inline append.

Pass when both hold:

- Victim mean inter-token gap during the append's prefill is at least 1.2x the no-append gap.
- The difference exceeds 3 standard deviations of the repeat-to-repeat noise.

If G2 fails, report the measured inflation curve to plan 01 and the project team. Raising the load so D's decode batch reaches a b where interference is measurable needs their sign-off.

### G4: link bandwidth and latency

1. `bench/link_probe.py` measures GPU 0 to GPU 1 copy bandwidth and latency for 64 KB to 1 GB with torch device-to-device copies, and checks peer access. It runs before vLLM starts.
2. The transfer microbenchmark measures what NIXL achieves through vLLM in both directions. Read the transport from `UCX_PROTO_INFO=y` logs.

G4 passes when both measurements exist, the transport is identified, and the coefficient of variation across 10 repeats is under 10%. There is no bandwidth threshold; the measured value feeds plan 01. If UCX picks `tcp` while peer access is available, rerun with `UCX_TLS=cuda_ipc,cuda_copy,tcp` and record both results.

### G5: staging gain

The `resume` microbenchmark compares the staged route with `reactive`'s pull-on-return route at long appends. It uses b victims on D and tool waits longer than the measured transfer time.

Pass when the staged route's median resume TTFT is lower than the reactive route's by more than 3 standard deviations of the repeat-to-repeat noise, at plan 01's predicted b and at least one append length above L*.

If G5 fails, report the measured gap to plan 01 and the project team before the matrix. The matrix still runs. The report then presents the A40 result as one measured point on plan 01's regime map, not as a headline gain.

## Microbenchmarks

[01_math_model.md](01_math_model.md) owns the parameter list and the points each fit needs. The set below covers that list; add or remove items to match it.

Common rules:

- Lengths written with k are multiples of 1,024 tokens. Every grid stays within the 40,960-token context: prompt plus generated tokens is at most 40,960. The largest prompt point is 39k (39,936 tokens).
- Prefix and context lengths are multiples of B. One extra point per sweep uses a non-aligned length to measure the partial-block recompute.
- Inputs are random non-special token IDs with a distinct `cache_salt` per repeat.
- Each grid point runs 5 times; transfer points run 10 times.
- Batch-size points are limited by the KV capacity from the startup log: b x (c + generated tokens) must fit.
- Output goes to `runs/micro/<hardware>/<name>/` as CSV, where `<hardware>` is `a40` or `rtx4090`. Each CSV also has a `hardware` column and the standard provenance files.

| Benchmark | Command | Machines | Procedure | Grid |
|---|---|---|---|---|
| Decode iteration time vs b and context c | `bench.micro decode` | A40, 4090 | Start b streams with prompts of length c on one server. Use `max_tokens=256` and `ignore_eos`. Record the median gap over tokens 32 to 224. | b in {1, 2, 4, 8, 16, 32, 64, 128}; c in {1k, 2k, 8k, 16k, 32k, 39k} |
| Mixed iteration and victim inflation vs append A and b | `bench.micro interference` | A40, 4090 | Bring b victims (c = 4k) to steady decode. Warm a 1k prefix for the injected session, then send prefix + A. Record victim gaps inside the append's prefill window, the mixed-iteration time per chunk, and the append's TTFT. | A in {64, 256, 1k, 2k, 4k, 8k, 16k, 32k, 38k}; b in {0, 4, 16, 32, 64} |
| Prefill time with a prefix hit | `bench.micro prefill` | A40, 4090 | Warm prefix c, then send c + L with `max_tokens=1`. Record server-side TTFT from per-request metrics. | c in {0, 8k, 24k}; L in {64, 256, 1k, 2k, 8k, 16k, 32k}, with c + L <= 39k |
| KV transfer time vs tokens, both directions | `bench.micro transfer` | A40 | P-to-D: P prefill with remote decode, then D pulls. D-to-P: build the context on D, reset P's prefix cache, then send P a request with D's params. Record `nixl_xfer_time_seconds` sum and count deltas, `nixl_bytes_transferred` (giving bytes per token), and phase time minus transfer time as handshake overhead. | n in {64, 1k, 4k, 8k, 16k, 32k, 39k} |
| Transfer interference on D | `bench.micro transfer` with `--victims` | A40 | Run b victims on D while P pulls from D or D pulls from P. Record victim gaps during the transfer window. | b = 16; n in {8k, 32k} |
| Resume by route | `bench.micro resume` | A40 | With b victims on D, resume one session after a wait W by each route: inline on D, offload with no missing prefix, pull on return (`D>P>D`), and staged (warm-up during W). A 64-token offload gives the two-hop overhead. Record resume TTFT and victim gaps. | Append in {64, 1k, 4k, 16k}; b in {0, 16}; W = 10 s |
| Retention of a staged prefix | `bench.micro resume` with `--retention` | A40 | Stage a prefix on P, wait W, then resume on P. Record P's local-hit count. | W in {1, 10, 60} s; prefix 16k |
| P queueing | `bench.micro queue` | A40 | Send a Poisson stream of prefill-only requests to P. Draw L from the trace's long-append distribution, or log-uniform 1k to 16k before traces exist. Record queue time from per-request metrics. | Utilization 0.2 to 0.9 in steps of 0.1 |

Fitting is not done here. Plan 01's `calibrate.py` reads `runs/micro/` and fits all parameters per hardware point. Plan 01 publishes `analysis/model/thresholds.yaml`, which plan 03's proxy reads. This plan supplies the CSVs, B, the KV capacity, and the measured bytes per token from G1 and G4.

## Replay

- **Append-only.** Each turn's prompt is the previous prompt plus the previous output plus the new segment. The replay does not model chat-template re-rendering. [02_agent_traces.md](02_agent_traces.md) reports the drift between live and replayed contexts, and the report cites it.
- **Context limit.** The replayer truncates sessions to the 40,960-token budget minus `replay.margin_tokens` and reports every truncated or dropped session.
- **Session reuse.** When a run needs more sessions than the evaluation half holds, the replayer reuses sessions with a distinct `cache_salt` (`replay.allow_repeat`). The report states the number of distinct sessions per run.
- **Tool waits.** Recorded waits replay at scale 1 (`replay.latency_scale: 1`) in every run.

## Experiment matrix

### Dimensions

| Dimension | Values |
|---|---|
| Policies | `upstream_offload`, `decode_inline`, `reactive`, `predictive`, `oracle` on the `pd` deployment; `colocated` on the `colocated` deployment |
| Workloads | SWE-bench Verified (`swe`) and BrowseComp-Plus (`bcp`). Every run replays the evaluation half of the workload from plan 03's 50/50 split. |
| Open-loop load | Poisson session arrivals at {0.25, 0.5, 0.75, 1.0} x λ_sat. λ_sat is the rate at which `upstream_offload` SLO attainment falls below 90%, measured per workload in the pilot. |
| Seeds | {0, 1, 2}. The seed sets session order, arrivals and request seeds. |
| Threshold objective | One `cost.objective` for every `reactive`, `predictive` and `oracle` run, chosen from the objectives in plan 01's thresholds file (see Open questions). |

Within each cell, the runner runs policies in a different order per seed (a Latin square), so slow drift does not bias any one policy.

### Predictor history per run

Plan 03 owns the split and the history files. Each run sets `predictor.history_file` as follows:

| Runs | History file |
|---|---|
| E1 `predictive` on workload X | Plan 03's history file from the training half of X |
| E5 `predictive` on workload X | Plan 03's history file from the training half of the other workload |
| All other policies | None |

Using the training half in both cases keeps the history size comparable between in-domain and cross-workload runs.

### Pilot

The pilot runs on RunPod before the matrix and fixes its inputs. All pilot runs replay the evaluation halves.

| Step | Runs |
|---|---|
| SLO reference: `colocated`, closed loop at concurrency 1, seed 0, one per workload | 2 |
| λ_sat search: `upstream_offload`, seed 0, bisection over the open-loop rate, at most 6 rates per workload | Up to 12 |
| Restart-versus-reset test: every policy on `swe` at the provisional 0.75 λ_sat, seed 0, once after a restart and once after a reset only (see [State reset between runs](#state-reset-between-runs)) | 12 |
| Total | Up to 26 |

Exit: `deploy/slo.yaml` is frozen, the rate grid is fixed, the reset method is chosen, and one E1 cell repeated over 3 seeds has a coefficient of variation under 5% in p90 resume TTFT.

### Experiments and run counts

| ID | Experiment | Runs |
|---|---|---|
| E1 | Open-loop load sweep: 6 policies x {swe, bcp} x 4 rates x tool-wait scale 1 x 3 seeds | 144 |
| E5 | Cross-workload `predictive` x {swe, bcp} x 0.75 λ_sat x 3 seeds. In-domain `predictive` at the same rate comes from E1. | 6 |
| Total | | 150 |

## Metrics and SLOs

All metrics come from the replayer's `requests.jsonl` and `sessions.jsonl`, the proxy's decision log (plan 03), Prometheus snapshots and polls, and `gpu.csv`. `analysis/metrics.py` computes them per run.

| Metric | Definition |
|---|---|
| Resume TTFT | `t_first_token - t_tool_return` for resume and final requests. Reported p50, p90, p99, overall and by append-length bucket (below and at or above `L*_0(b)`). |
| TPOT | `(t_last_token - t_first_token) / (output_len - 1)` per request. |
| Inter-token gaps of decodes sharing D | Consecutive-token gaps of requests streaming from D. A victim gap is one that overlaps a D-side prefill of 256 or more new tokens; prefill intervals come from the decision log's phases. Reported: p50 and p99 victim gap, overall p99 gap, and victim inflation (mean victim gap divided by mean non-overlapping gap in the same run). |
| Session completion time | `t_end - t_arrival` per completed session. Reported p50 and p99. |
| SLO attainment | Fraction of resume requests that meet both their resume-TTFT SLO and the TPOT SLO. TPOT attainment over all requests is reported separately. |
| Goodput | Highest open-loop rate with SLO attainment of at least 90%, linearly interpolated between grid points, in sessions per second. |
| Bytes transferred | Deltas of `vllm:nixl_bytes_transferred` per worker. G1 confirms which worker records each direction. Split into staging and critical-path bytes using the decision log's staging records. |
| Wasted staging | Bytes of staging transfers whose staged prefix no resume used (unused, abandoned, failed or evicted), divided by all staging bytes. Per-event bytes are token counts times measured bytes per token. They are labeled estimated and checked against the counter totals. |
| D held-block memory | D's `vllm:kv_cache_usage_perc` over time, and expiries from `vllm:nixl_num_kv_expired_reqs`. See [D's held blocks](#ds-held-blocks). |
| Predictor precision and recall (online) | At each tool call where the policy predicted, positive = predicted long, actual = append tokens >= `L*_0(b)`. Overall and per tool. Also reported: the fraction of long resumes whose staging finished before tool return. |
| GPU-hours per 1000 sessions | 2 GPUs x the run window (first send to last token), per completed session, and at goodput as `2 x 1000 / (3600 x goodput)`. |

SLO targets are set once per workload in the pilot and frozen in `deploy/slo.yaml`:

1. **Reference run:** the pilot's `colocated` run at concurrency 1. One session alone is the no-contention latency.
2. **Resume-TTFT SLO per request:** k x TTFT_ref(A), where TTFT_ref is a linear fit of the reference's resume TTFT against append length A. A fixed SLO would penalize long appends for their inherent prefill time.
3. **TPOT SLO:** k x the reference's p50 TPOT.
4. **k = 2.** Sensitivity at k = 1.5 and 3 is computed offline from the same runs.

## Comparison with the cost model

`analysis/model_compare.py` calls plan 01's `analysis.model.cost` functions with the A40 parameters and each run's observed inputs: routes, append lengths, waits and staging outcomes. It reports:

- Per resume: predicted versus measured resume TTFT, with median absolute percentage error per policy.
- Per run: predicted versus measured victim inflation, and the goodput ordering of policies.
- Win region: for each cell of tool wait x append length, using E1's recorded waits and appends, whether `predictive` and `oracle` beat `reactive`, predicted versus measured, with the agreement rate.

## Report figures

| Figure | Content | Source |
|---|---|---|
| F1 | Win-region map over tool wait x append length: plan 01's prediction shaded, measured gains overlaid, trace density contours | E1, model comparison |
| F2 | Decode iteration time vs b for several contexts; victim inflation vs A for several b. One panel set per hardware point. | Microbenchmarks (A40, 4090), G2 |
| F3 | KV transfer time vs tokens in both directions, with link-probe bandwidth | Microbenchmarks, G4 |
| F4 | Resume TTFT by route vs append length, with and without victims | `resume` microbenchmark, G5 |
| F5 | Resume-TTFT CDF per policy at 0.75 λ_sat, one panel per workload | E1 |
| F6 | SLO attainment vs load per policy, one panel per workload, with goodput marked | E1 |
| F7 | p99 victim inter-token gap vs load per policy | E1 |
| F8 | Online predictor precision, recall and wasted-staging fraction per workload, in-domain and cross-workload | E1, E5 |
| F9 | Session completion time p50 and p99 per policy | E1 |
| F10 | Predicted vs measured resume TTFT | Model comparison |
| F11 | GPU-hours per 1000 sessions at goodput per policy | E1 |

Error bars are the min and max over the 3 seeds. `python -m analysis.report EXPERIMENT` regenerates every figure from the run directories.

## Run automation

One command per task:

```bash
python -m bench.gates bringup|nixl_same_gpu|g1|g2|g4|g5 --env 4090|runpod
python -m bench.micro decode|interference|prefill --env 4090|runpod
python -m bench.micro transfer|resume|queue --env runpod
python -m analysis.model.calibrate && python -m analysis.model.regimes   # plan 01
python -m bench.matrix run pilot|E1|E5|smoke --env runpod    # resumable
python -m analysis.report E1
```

`bench/experiments.yaml` defines each experiment as its dimensions, its sessions and history files, and fixed `--set` overrides. `bench.matrix` expands the experiment into runs, calls `deploy.run` once per run, and writes under `runs/<experiment>/<run_id>/`. The `smoke` experiment runs every policy on fixtures against the mock workers, or on the 4090 host with `--env 4090`.

### State reset between runs

Every run starts from the same state through the same procedure:

1. The replayer finishes. The proxy drains background staging tasks: it waits up to 30 s, then cancels the rest and logs the counts. Then the proxy stops.
2. The runner waits until P and D report `num_requests_running = 0` and `num_requests_waiting = 0`.
3. The runner restarts both workers. A prefix-cache reset does not release D's held blocks or P's leases, so a reset alone may not give an identical state.
4. After the workers are healthy, the runner sends three fixed warm-up requests with a unique `cache_salt`, then calls `/reset_prefix_cache`. It checks that `kv_cache_usage_perc` is 0 on both workers.
5. A fresh proxy starts with the run's policy and empty session state. The replay starts.

The pilot's restart-versus-reset test compares this procedure with a reset-only procedure:

1. Call `/reset_prefix_cache` on both workers.
2. Wait until `kv_cache_usage_perc` is 0 on both. Held blocks expire only after `decoder_kv_blocks_ttl`, so this wait can be as long as the TTL.
3. Compare the next run's resume-TTFT distribution against the run after a fresh restart.

Reset-only replaces restarts only if it is faster, reaches zero KV usage for every policy, and matches the fresh-restart distribution within run-to-run noise. `run_meta.json` records which procedure ran.

## Files to create or modify

| Path | Action | Purpose |
|---|---|---|
| `bench/__init__.py`, `bench/gates.py` | Create | Bring-up check, same-GPU NIXL probe, G1, G2, G4, G5 and verdict JSON |
| `bench/gate_sessions.py` | Create | Deterministic generated sessions for the gates |
| `bench/micro.py` | Create | Microbenchmark drivers |
| `bench/link_probe.py` | Create | GPU peer access, bandwidth and latency |
| `bench/matrix.py`, `bench/experiments.yaml` | Create | Experiment expansion, ordering, resumable execution, auto-stop |
| `deploy/env/runpod.yaml`, `deploy/env/4090.yaml` | Create | Environment overlays: instance GPUs, ports, per-instance utilization, paths |
| `deploy/runpod/bootstrap.sh`, `deploy/runpod/sync_results.sh` | Create | Pod setup; result pull to the 4090 host |
| `deploy/slo.yaml` | Create (generated) | Frozen SLOs |
| `analysis/model_compare.py`, `analysis/report.py` | Create | Model comparison through plan 01's `analysis.model.cost`; report figures |
| `deploy/config.yaml`, `deploy/launch.py`, `deploy/run.py`, `deploy/capture_env.py`, `deploy/launch_pd.sh`, `deploy/launch_colocated.sh`, `common/config.py` | Modify | See [Changes to existing `deploy/` code](#changes-to-existing-deploy-code) and [Server settings](#server-settings) |
| `deploy/versions.lock` | Modify | Add the `Qwen/Qwen3-1.7B` revision and the NIXL CUDA variant |
| `deploy/slurm/run.sbatch` | Delete | No scheduler is used |
| `analysis/metrics.py` | Modify | Victim gaps, per-request SLOs, goodput, bytes, wasted staging, D held-block memory, online precision and recall, GPU-hours |
| `analysis/plots.py` | Modify | Figure styles shared by `report.py` |
| `analysis/equivalence.py` | Modify | Noise-floor mode that compares two reference runs |
| `tests/test_bench.py`, `tests/test_metrics_ext.py` | Create | Matrix expansion, history-file selection, gate-session schema validity, overlay merging, new metrics on mock runs |
| `README.md` | Modify | 4090 host and RunPod setup instructions |

## Ordered steps

| Step | Where | Work | Exit check |
|---|---|---|---|
| 1 | Any machine | Config and pin changes, overlays, per-instance `serve_args`, `capture_env` fields, `--env` support. Delete `deploy/slurm/run.sbatch`. | `uv run pytest` passes. `deploy.run --dry-run` prints the expected commands for `--env 4090` and `--env runpod`. |
| 2 | Any machine | `bench/` gates, gate sessions, microbenchmark drivers, link probe. | Gate and microbenchmark code runs end to end against the mock workers and writes its JSON and CSVs. |
| 3 | 4090 host | Bring-up check, same-GPU NIXL probe, G1a to G1d, single-instance microbenchmarks. | `results/gates/*.json` exist with verdicts. `runs/micro/rtx4090/` holds every 4090 CSV. If G1 fails: stop and report. |
| 4 | RunPod session 1 | Bootstrap, bring-up check with G1b and G1c, G4, G2, G5, all microbenchmarks. G1a to G1d as well if the same-GPU probe failed. | Gate verdicts exist. `runs/micro/a40/` is synced to the 4090 host. Pod terminated. |
| 5 | Any machine | Hand the CSVs, B, KV capacity and bytes per token to plan 01. | Plan 01's `calibrate.py` reads every CSV. `analysis/model/thresholds.yaml` is committed. |
| 6 | Any machine | Metrics extensions, `bench.matrix`, `analysis.report`, `model_compare`. Run `smoke` on the mock with plan 03's proxy. | `analysis.report smoke` produces every figure from mock data. |
| 7 | 4090 host | G1e and G1f through plan 03's proxy with all policies. | Zero equivalence failures beyond the noise floor. Every policy replays with zero failed requests. |
| 8 | RunPod session 2 | Pilot. | `deploy/slo.yaml` frozen. Rate grid fixed. Reset method chosen. The coefficient-of-variation check passes. |
| 9 | RunPod session 3 | E1 and E5. Sync results every 30 minutes. | Every run completes with zero failed requests and no version mismatches. |
| 10 | Any machine | Figures F1 to F11, model comparison. | `analysis.report` regenerates every figure from the synced runs. |

## Risks

| Risk | Early signal | Response |
|---|---|---|
| NIXL does not work between two instances on one GPU | Same-GPU NIXL probe | Fallback: P/D correctness gates run on RunPod |
| D-to-P pulls or early-staged reuse fail at vLLM 0.34.0 | G1c, G1d | [G1 failure options](#g1-failure-options), with sign-off |
| The 4090 at 0.45 per instance cannot hold one full-context sequence | Startup refuses, or logged KV capacity below 40,960 | Lower the CUDA graph capture sizes on both 4090 instances and record it, or move the correctness gates to RunPod |
| Held blocks on D, kept for the longest wait plus 60 s, crowd D's KV cache at high load | D's `kv_cache_usage_perc` near 1, preemptions in D's log | This is part of the measured cost of bidirectional P/D. Report it per policy. Keep one TTL for all runs. |
| Interference too small to matter on a 1.7B model | G2 | Report to plan 01 and the project team; options in G2 |
| KV transfer so cheap that staging gains little | G5, transfer microbenchmark | This is a result. F1 and F4 show where the win region shrinks. |
| GPU peer access disabled on the pod, so UCX falls back to host staging | Link probe; `UCX_PROTO_INFO` | Record and use the measured link. Try another pod if the matrix has not started. |
| 2x A40 not available when needed | Pod creation fails | Create the network volume early in a data center with A40 stock. Fall back to Community Cloud without a network volume, syncing results to the 4090 host more often. |
| Proxy or replayer CPU saturation distorts timing | Proxy event-loop lag, pod CPU load in polls | Pin proxy and replayer to separate cores with `taskset`. Record the change in `run_meta.json`. |
| Kernel non-determinism triggers false equivalence failures | Colocated noise-floor pair | Compare against the noise floor; run equivalence at concurrency 1 |
| Too few distinct sessions in an evaluation half for the top load points | Session reuse count per run | Report distinct sessions per run. Reuse with distinct `cache_salt`. |

## Open questions

1. **Extensible KV cache flag.** The 0.34.0 release notes name `--no-enable-extensible-kv-cache`, while the CLI reference lists `--disable-extensible-kv-cache`. The bring-up check settles which spelling the pinned release accepts.
2. **Same-GPU NIXL.** Whether NIXL transfers work between P and D on the single 4090. The probe settles it; the fallback moves the P/D gates to RunPod.
3. **Restart or reset between runs.** The pilot's test decides. Reset-only may be slow, because held blocks on D expire only after `decoder_kv_blocks_ttl`.
4. **`vllm:prompt_tokens_by_source`.** It is absent from the 0.34.0 metrics documentation. If the pinned release lacks it, the gates rely on `cached_tokens` and the NIXL counters, which cannot separate a local hit from an external load inside one request as directly.
5. **Held-block gauge.** Whether the pinned release exposes D's held blocks directly. Without it, D's held-block memory is estimated from the proxy's outstanding handles.
6. **Threshold objective.** Plan 01's thresholds file holds thresholds for total completion time (λ = 1) and for TPOT SLO attainment. This plan sets `cost.objective` for all experiments. E1 reports SLO attainment and goodput, which favors the SLO objective, but the choice is not yet made.
