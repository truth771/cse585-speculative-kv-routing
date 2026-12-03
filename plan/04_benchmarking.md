# Benchmarking plan

This plan covers the benchmark environments, server settings, the hardware correctness gates, the microbenchmarks, the replay experiment matrix, metrics, and the report figures. Global decisions and the interfaces between workstreams are in [00_master_plan.md](00_master_plan.md). This plan does not restate them.

Other plans own these topics:

- Cost equations, notation, the parameter list, L* and the staging condition: [01_math_model.md](01_math_model.md).
- Trace capture, session JSONL and the live-versus-replay drift report: [02_agent_traces.md](02_agent_traces.md).
- The proxy, policy definitions, the predictor, the staging mechanism, the 50/50 session split, predictor history files and mock tests: [03_policies.md](03_policies.md).

Policies are named here only. [03_policies.md](03_policies.md) defines `upstream_offload`, `decode_inline`, `reactive`, `predictive`, `stage_always`, `oracle` and the `colocated` reference deployment.

## Dependencies and early work

Benchmarking needs the policies (03) and the traces (02). The following work does not wait for them:

| Work | Needs from 02 | Needs from 03 |
|---|---|---|
| `deploy/` changes, environment overlays, pins check | Nothing | Nothing |
| Bring-up, same-GPU NIXL probe, G1a to G1d and G1g on the 4090 host | Nothing; uses generated gate sessions | Nothing; drives vLLM with raw requests |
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
| Analysis (`analysis/`) | 04 | Per-run metrics, paired comparisons against the reference policies, the SLO sensitivity analysis, comparison with the cost model and report figures. |
| Proxy and policies | 03 | Routing, staging and prediction. Started with `--policy`. Writes the decision log. |
| Cost model (`analysis/model/`) | 01 | Parameter fitting from `runs/micro/`, L*, `analysis/model/thresholds.yaml`, predictions to compare against. |
| vLLM P and D | vLLM | Scheduling, prefix caching, KV block lifetimes, NIXL transfers. |

## Environments

### What each machine is for

| Machine | Runs | Reportable results |
|---|---|---|
| 4090 host: Linux, one RTX 4090 (24 GB, compute capability 8.9), Docker available | Correctness gates with P and D on one GPU. Functional runs of every policy. Single-instance microbenchmarks: decode, interference and prefill. | Gate verdicts. Microbenchmark CSVs labeled `rtx4090`, a second hardware point for plan 01. No P/D transfer timing and no policy timing. |
| RunPod pod with 2x A40 (48 GB each, compute capability 8.6) | Bring-up transfer checks, the link probe, G2, G5, every microbenchmark, the pilot and the experiment matrix. | All P/D transfer timing, all policy results, and microbenchmark CSVs labeled `a40`. |

Both machines run the same `deploy/` code as host processes in the `uv` environment defined in [05_tools_and_conventions.md](05_tools_and_conventions.md). On `agent-box`, all benchmark runs obey its single-task lock.

### Environment overlays

`common/config.py` gains `--env NAME`. It merges `deploy/env/NAME.yaml` over `deploy/config.yaml`, before `--set` overrides. Overlays hold only what differs between machines: instance GPUs, ports, per-instance memory settings and paths.

| Overlay | `pd` | `colocated` | `single` |
|---|---|---|---|
| `deploy/env/4090.yaml` | P and D both on GPU 0, utilization 0.45 each | S0 and S1 both on GPU 0, utilization 0.45 each | S0 on GPU 0, utilization 0.90 |
| `deploy/env/runpod.yaml` | P on GPU 0, D on GPU 1, utilization 0.90 | S0 on GPU 0, S1 on GPU 1, utilization 0.90 | S0 on GPU 0, utilization 0.90 |

Per-instance utilization needs one launcher change. An instance entry may carry a `serve_args` map that overrides `vllm.serve_args` for that instance. Everything else in [Server settings](#server-settings) stays identical across instances.

The 4090 `single` deployment uses 0.90 because it shares the GPU with nothing. At 0.45 the KV capacity would cut most of the decode grid.

### 4090 host (`agent-box`)

```mermaid
flowchart LR
    subgraph host["4090 host (agent-box)"]
        subgraph gpu["RTX 4090 (GPU 0)"]
            P["vLLM P :8100<br/>kv_producer, 0.45"]
            D["vLLM D :8200<br/>kv_consumer, 0.45"]
        end
        G[bench.gates / bench.matrix] --> RP[replayer] --> PX["proxy :8000"]
        PX --> P
        PX --> D
        G -->|raw requests| P
        G -->|raw requests| D
        P <-->|"NIXL over UCX (tcp/eth0)"| D
    end
```

Setup:

1. Prepare `agent-box` per [05_tools_and_conventions.md](05_tools_and_conventions.md) and record the driver and CUDA versions.
2. Clone the repo and sync the `serve` group (`uv sync --group serve --frozen`).
3. Download `Qwen/Qwen3-1.7B` at the revision in `deploy/versions.lock`.
4. Run `uv run python -m deploy.capture_env runs/env-4090`, then the bring-up check.

**Memory budget per instance at 0.45.** Each instance gets 0.45 of the 4090's 24 GiB (`10.57 GiB` effective target at `23.49 GiB` addressable):

- weights and non-torch baseline: `3.52 GiB`;
- peak activations and CUDA graphs: `1.07 GiB` (`0.88 GiB` activation + `0.19 GiB` CUDAGraph);
- available KV cache: `6.17 GiB` (`57,792` tokens, `1.41x` max concurrency for `40,960` tokens).

Start P first and wait until `/health` returns 200 before starting D, so D's startup profiler sees P's resident allocation (`~12.15 GiB` free on D startup).

**Same-GPU NIXL gate.** Two `vllm==0.34.0` instances on GPU 0 transfer KV in both directions via NIXL over UCX (`tcp/eth0` under default `UCX_NET_DEVICES=all`). `uv run python -m bench.gates nixl_same_gpu --env 4090` validates this before any other P/D gate:

1. Start P and D sequentially on GPU 0 with `UCX_PROTO_INFO=y`.
2. Send one 4k-token P-to-D request and one D-to-P pull, as in G1b and G1c.
3. Pass when both transfers succeed with non-zero `vllm:nixl_bytes_transferred_sum`, zero `vllm:nixl_num_failed_transfers_total`, and output equal to the plain-server reference.
4. Record the UCX transport. Any transport passes, because the 4090 gives only correctness.

If a host fails the default probe, retry once with `UCX_TLS=cuda_ipc,cuda_copy,tcp` and once with `UCX_TLS=cuda_copy,sm,tcp,self`. If both retries fail, move the P/D correctness gates and functional policy runs to RunPod, leaving only single-instance microbenchmarks and plain-server checks on the 4090. The verdict goes to `results/gates/nixl_same_gpu.json`.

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
| `--no-enable-extensible-kv-cache` | Set explicitly (`enable-extensible-kv-cache: false`) | Disabling the extensible KV cache fixes KV capacity to `--gpu-memory-utilization` across P, D, `colocated`, and `single`, lets two instances share the 4090, and avoids CUDA VMM/IMEX constraints on intra-node NIXL transfers. |
| `--gpu-memory-utilization` | 0.90 on A40 servers and the 4090 `single` server; 0.45 per instance for the 4090 `pd` and `colocated` pairs | Fixed KV capacity. Without the extensible cache, vLLM's default is 0.92, so the explicit value removes a dependence on defaults. On the A40, 0.90 holds about 8 full-context sequences of KV; on the 4090 at 0.45, each instance holds 57,792 tokens (`1.41x` max concurrency). |
| Block size | vLLM default (`64` tokens), not overridden | Prefix hits are whole blocks. `capture_env` records B = 64 from the startup log, matching `staging.reuse_align_tokens` in plan 03. |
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
- D's held-block memory is reported per run from metrics. `vllm:kv_cache_usage_perc` on D, sampled by the replayer's poll, gives total usage, and `vllm:nixl_num_kv_expired_reqs_total` counts expiries. `vllm==0.34.0` does not expose a direct gauge for held blocks, so the report estimates held-block bytes from the proxy's outstanding handles times the measured bytes per token.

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
   - `vllm:prefix_cache_hits_total` and `vllm:prefix_cache_queries_total`;
   - `vllm:kv_cache_usage_perc`, `vllm:num_requests_running`, `vllm:num_requests_waiting`;
   - `vllm:nixl_bytes_transferred_sum`, `vllm:nixl_xfer_time_seconds_sum`, `vllm:nixl_num_failed_transfers_total`, `vllm:nixl_num_kv_expired_reqs_total`;
   - `vllm:prompt_tokens_by_source_total` with `source` labels `local_compute`, `local_cache_hit`, and `external_kv_transfer` (and `vllm:prompt_tokens_cached_by_source_total` with `device` and `p2p`).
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
| G1: standard P/D | 4090 (RunPod if the probe fails); G1b, G1c and staged reuse under load also on RunPod | All P/D timing |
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
| G1g Direct-D handle probe | P/D. Run a session's first turn as `P>D`. Send the next turn straight to D in each candidate request form, one form per fresh session. Each form that returns `kv_transfer_params` is then tested for a later pull: reset P's prefix cache and send the following turn to P with those params, as in G1c. | A probe, not a pass/fail check. A form works when D streams the full output equal to the reference, returns `kv_transfer_params` that cover the whole context, and the later pull meets G1c's criteria. |

G1g's candidate forms:

- A plain request with no `kv_transfer_params`. At `vllm==0.34.0` D returns `kv_transfer_params: None` for this form. Plan 03's default `direct_returns_handle = false` rests on this fact.
- A request that carries `kv_transfer_params` with `do_remote_decode: true` and `do_remote_prefill: false`, and null remote fields, like the placeholder params of upstream's P call.
- Any other form that the pinned NixlConnector source shows can make a `kv_consumer` hold blocks for a later read.

`results/gates/g1.json` records each form's response and pull result. The verdict goes to [03_policies.md](03_policies.md), whose `m_r` falls to 0 if a form works. Neither outcome is a G1 failure.

G1a to G1d and G1g use raw requests and run as soon as the machine is up. G1e and G1f need plan 03's proxy with all policies.

The master plan's G1 also requires early-staged reuse under A40 concurrency. The loaded runs of the [retention microbenchmark](#microbenchmarks) check it on RunPod. Reuse holds when P's local-hit count is at least the prefix minus B at W = 1 s and W = 10 s under both load conditions. Misses at W = 60 s are measured retention for plan 01, not a G1 failure.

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

The `resume` microbenchmark compares the staged route with `reactive`'s pull-on-return route at long appends. It uses b victims on D and tool waits longer than the measured transfer and recompute time. It covers both kinds of missing prefix: covered by D's handle (`m_h`) and recomputed on P (`m_r`).

G5 passes when the staged route's median resume TTFT is lower than the reactive route's by more than 3 standard deviations of the repeat-to-repeat noise. This must hold at plan 01's predicted b and at least one append length above L*. Results are reported separately for `m_h` and `m_r`.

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
| Resume by route | `bench.micro resume` | A40 | With b victims on D, resume one session after a wait W by each route: inline on D, offload with no missing prefix, pull on return (`D>P>D`), and staged (warm-up during W). The missing prefix is built two ways: by P-routed turns only, so D's handle covers it (`m_h`), and by `D`-routed turns after the last P-routed turn, so P must recompute it (`m_r`). A 64-token offload gives the two-hop overhead. Record resume TTFT and victim gaps. | Append in {64, 1k, 4k, 16k}; b in {0, 16}; W = 10 s; missing prefix in {0, 8k, 32k} as `m_h` and as `m_r` |
| Retention of a staged prefix | `bench.micro resume` with `--retention` | A40 | Stage a prefix on P, wait W, then resume on P. Record P's local-hit count. Run under three load conditions: unloaded; b = 16 victims decoding on D; and a concurrent Poisson prefill stream on P at about 0.5 utilization from the `queue` benchmark's generator. Record P's `kv_cache_usage_perc` during the wait. | W in {1, 10, 60} s; prefix 16k; load in {none, D victims, P stream} |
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
| Policies | `upstream_offload`, `decode_inline`, `reactive`, `predictive`, `stage_always`, `oracle` on the `pd` deployment; `colocated` on the `colocated` deployment |
| Workloads | SWE-bench Verified (`swe`) and BrowseComp-Plus (`bcp`). Every run replays the evaluation half of the workload from plan 03's 50/50 split. |
| Open-loop load | Poisson session arrivals at four load points per workload: b = 4, b = 16, b = 32 and the knee. See [Load points](#load-points). |
| Seeds | {0, 1, 2}. The seed sets session order, arrivals and request seeds. |
| Threshold objective | `cost.objective: completion_time`, plan 03's default, for every `reactive`, `predictive` and `oracle` run |

Within each cell, the runner runs policies in a different order per seed (a Latin square), so slow drift does not bias any one policy.

Arrival times depend only on the seed and the rate. Every policy run in a (workload, load point, seed) cell therefore replays the same sessions with the same arrival times. [Paired comparison](#paired-comparison) relies on this.

### Load points

A load point is an arrival rate per workload. The same rate applies to every policy. The pilot calibrates the rates under `upstream_offload` from measured server state:

- **b = 4, 16 and 32.** The rate at which D's mean decode batch reaches the target b. These are the b values at which [01_math_model.md](01_math_model.md) makes its predictions. D's mean decode batch is the time average of the proxy's `b` ([03_policies.md](03_policies.md)) from its `load` records, between the first and the last session arrival. The replayer's poll of `vllm:num_requests_running` on D is recorded as a cross-check.
- **b = 32 is conditional.** At typical session contexts, 32 decoding sessions plus held blocks can exceed D's KV capacity. The point runs only if it passes the capacity bound below. Otherwise it is dropped and E1 has three load points.
- **Knee.** The lowest rate at which P's queue grows without bound. The test: P's `vllm:num_requests_waiting` from the poll, averaged over the last quarter of the arrival window, is at least 1 and at least twice its average over the first quarter.

**Capacity bound.** A load point is valid only if live plus held KV on D stays below K_D, D's KV capacity in tokens from its startup log. Held blocks count, because D keeps them until `decoder_kv_blocks_ttl` expires ([D's held blocks](#ds-held-blocks)).

Before each sweep run, the pilot projects live plus held KV on D by Little's law: rate x (mean recorded session duration + `decoder_kv_blocks_ttl`) x time-averaged session context, all from the evaluation half. A rate whose projection exceeds K_D is not run. Each run then checks the bound from measured state:

- D's peak `kv_cache_usage_perc` from the poll stays below 1.0.
- D's log shows no preemptions.

A point that preempts under `upstream_offload` is dropped, or kept and flagged in every figure and table, with the project team's sign-off. Every `upstream_offload` resume issues a D handle, so its held-block load is at least that of the other P/D policies. Preemptions in any matrix run are still counted from D's log and reported per run.

The pilot writes the rates, the measured mean decode batch, the peak D KV usage, the preemption counts and the validity flags to `bench/load_points.yaml`. `bench/experiments.yaml` reads the rates from it.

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
| Rate sweep: `upstream_offload`, seed 0, at most 8 rates per workload on a geometric grid. The first rate gives an estimated b of 4 by Little's law on the evaluation half. The sweep stops once it has passed both b = 32 and the knee, or after 8 rates. Each run records D's mean decode batch, P's queue trend, D's peak KV usage and D's preemptions. | Up to 16 |
| Rate confirmation: `upstream_offload`, seed 0, one run at each b point's rate, interpolated from the sweep's mean decode batch against rate. The knee is a sweep rate and needs no confirmation. | 6 |
| Restart-versus-reset test: every policy on `swe` at the b = 16 point, seed 0, once after a restart and once after a reset only (see [State reset between runs](#state-reset-between-runs)) | 14 |
| Noise check: `upstream_offload` on `swe` at the b = 16 point, seeds 1 and 2. Seed 0 comes from the confirmation run. | 2 |
| Total | Up to 38 |

Exit:

- `bench/load_points.yaml` holds four rates per workload.
- Each unflagged b point's confirmation run has a mean decode batch within 10% of its target.
- Every load point has passed the capacity bound or carries a signed-off flag.
- A b point whose rate lies above the knee is flagged, because `upstream_offload` is unstable there. If the sweep never reaches a target b, that point takes the highest swept rate and is flagged.
- The reset method is chosen.
- Over the three noise-check seeds, p90 resume TTFT at the b = 16 point has a coefficient of variation under 5%.

### Experiments and run counts

| ID | Experiment | Runs |
|---|---|---|
| E1 | Open-loop load sweep: 7 policies x {swe, bcp} x up to 4 load points (b = 4, 16, 32 if it passes the capacity bound, knee) x 3 seeds | Up to 168 |
| E5 | Cross-workload `predictive` x {swe, bcp} x the b = 16 point x 3 seeds. In-domain `predictive` and both reference runs at the same point and seeds come from E1. | 6 |
| Total | | Up to 174 |

## Metrics

All metrics come from the replayer's `requests.jsonl` and `sessions.jsonl`, the proxy's decision log (plan 03), Prometheus snapshots and polls, and `gpu.csv`. `analysis/metrics.py` computes them per run. `analysis/compare.py` computes the paired comparisons and the SLO sensitivity from those per-run results.

### Per-run metrics

| Metric | Definition |
|---|---|
| Resume TTFT | `t_first_token - t_tool_return` for resume and final requests. Reported p50, p90, p99, overall and by append bucket. The buckets are below and at or above `L*_0(b)` from `analysis/model/thresholds.yaml`, at the load point's target b. At the knee, b is `upstream_offload`'s measured mean decode batch. Every policy at a load point uses the same buckets. |
| TPOT | `(t_last_token - t_first_token) / (output_len - 1)` per request. Reported p50 and p99. |
| Inter-token gaps of decodes sharing D | Consecutive-token gaps of requests streaming from D. A victim gap is one that overlaps a D-side prefill of 256 or more new tokens; prefill intervals come from the decision log's phases. Reported: p50 and p99 victim gap, overall p99 gap, and victim inflation (mean victim gap divided by mean non-overlapping gap in the same run). |
| Session completion time | `t_end - t_arrival` per completed session. Reported p50 and p99. |
| Bytes transferred | Deltas of `vllm:nixl_bytes_transferred` per worker. G1 confirms which worker records each direction. Split into staging and critical-path bytes using the decision log's staging records. |
| Wasted staging | Bytes of staging transfers whose staged prefix no resume used (unused, abandoned, failed or evicted), divided by all staging bytes. Per-event bytes are token counts times measured bytes per token. They are labeled estimated and checked against the counter totals. |
| D held-block memory | D's `vllm:kv_cache_usage_perc` from the poll, reported as time average and peak, plus the held-block estimate and expiries from `vllm:nixl_num_kv_expired_reqs`. See [D's held blocks](#ds-held-blocks). |
| D preemptions | Preemptions counted from D's log. Checks the [capacity bound](#load-points) in every run. |
| Predictor precision and recall (online) | At each tool call where the policy predicted, positive = predicted long, actual = append tokens >= `L*_0(b)`. Overall and per tool. Also reported: the fraction of long resumes whose staging finished before tool return. |
| GPU-hours per session | 2 GPUs x the run window (first send to last token), divided by the number of completed sessions. Reported at each load point. Both deployments use 2 GPUs. |

### Paired comparison

Primary results compare each policy run with a reference run of the same workload, load point and seed. The two runs share sessions and arrival times, so variation from the session mix and arrival bursts cancels within the pair.

| Reference | Question it answers |
|---|---|
| `upstream_offload`, vLLM's default | Does length-aware routing help? |
| `reactive` | Does staging during the tool wait help on top of routing? (`stage_always`, `predictive`, `oracle`) |
| `stage_always` | Does prediction help beyond staging on every tool call? (`predictive`) |

The primary metrics are:

- resume TTFT p50, p90 and p99, overall and by append bucket;
- p99 victim inter-token gap on D, and TPOT;
- session completion time p50 and p99;
- bytes transferred and wasted staging;
- D held-block memory;
- online predictor precision and recall;
- GPU-hours per session at each load point.

**Pairing unit.** Both runs of a pair replay the same session copies with the same arrival times, so every resume appears in both, keyed by (session copy, turn). `analysis/compare.py` pairs at that level:

- **Per-resume metrics** (resume TTFT): the paired difference `ttft_policy - ttft_ref` and the log ratio for each matched resume.
- **Per-session metrics** (session completion time, TPOT): the paired difference and log ratio for each matched session.
- **Run-level metrics** (victim gaps, bytes, held-block memory, GPU-hours per session): one difference and ratio per seed.

**Intervals.** For per-resume and per-session metrics, it reports the median and the p90 and p99 of the paired differences, and the geometric mean ratio. Each has a 95% interval from a cluster bootstrap that resamples distinct source sessions, so the copies and turns of one session move together. The three seeds are pooled in the bootstrap. Per-seed results are reported separately as a robustness check. Run-level metrics report the per-seed values with their min and max.

A statistic that is zero or undefined for a reference has no ratio. Examples are wasted staging and predictor precision and recall, which `upstream_offload` and `reactive` do not produce. Such statistics are reported as absolute values with their min and max over seeds.

### SLO sensitivity

SLO attainment and goodput are secondary results. `analysis/compare.py` computes them offline from the E1 runs. The SLOs come from the reference runs themselves, so no SLO file is stored.

1. **Reference.** The `upstream_offload` run of the same workload, load point and seed.
2. **Resume-TTFT SLO per append bucket.** k x the reference's p50 resume TTFT in that bucket.
3. **TPOT SLO.** k x the reference's p50 TPOT.
4. **k.** Each of 1.5, 2 and 3.
5. **Attainment.** The fraction of resume requests that meet both their bucket's resume-TTFT SLO and the TPOT SLO. TPOT attainment over all requests is reported separately.
6. **Goodput.** At each k, the highest rate with attainment of at least 90%, linearly interpolated between load points, in sessions per second.

## Comparison with the cost model

`analysis/model_compare.py` calls plan 01's `analysis.model.cost` functions with the A40 parameters and each run's observed inputs: routes, append lengths, waits and staging outcomes. It reports:

- Per resume: predicted versus measured resume TTFT, with median absolute percentage error per policy.
- Per run: predicted versus measured victim inflation.
- Per load point: plan 01's predictions at b = 4, 16 and 32 against the runs at the matching load point, including the ordering of policies by session completion time.
- Win region: for each cell of tool wait x append length, using E1's recorded waits and appends, whether `predictive` and `oracle` beat `reactive`, predicted versus measured, with the agreement rate.

## Report figures

| Figure | Content | Source |
|---|---|---|
| F1 | Win-region map over tool wait x append length: plan 01's prediction shaded, measured gains overlaid, trace density contours | E1, model comparison |
| F2 | Decode iteration time vs b for several contexts; victim inflation vs A for several b. One panel set per hardware point. | Microbenchmarks (A40, 4090), G2 |
| F3 | KV transfer time vs tokens in both directions, with link-probe bandwidth | Microbenchmarks, G4 |
| F4 | Resume TTFT by route vs append length, with and without victims | `resume` microbenchmark, G5 |
| F5 | Paired ratio of each primary metric versus `upstream_offload`, per policy across the load points, one panel set per workload | E1, paired comparison |
| F6 | Paired ratio of each primary metric versus `reactive`, for `stage_always`, `predictive` and `oracle`, and of `predictive` versus `stage_always`, across the load points, with cross-workload `predictive` at the b = 16 point, one panel set per workload | E1, E5, paired comparison |
| F7 | Resume-TTFT CDF per policy at the b = 16 point, one panel per workload | E1 |
| F8 | p99 victim inter-token gap vs load point per policy | E1 |
| F9 | Online predictor precision, recall and wasted-staging fraction per workload, in-domain and cross-workload | E1, E5 |
| F10 | Predicted vs measured resume TTFT | Model comparison |
| F11 | Secondary: SLO attainment vs load point per policy at k = 1.5, 2 and 3, one panel per workload, with goodput marked | E1, SLO sensitivity |

F5 and F6 show the 95% cluster-bootstrap intervals from [Paired comparison](#paired-comparison). Other policy figures show the min and max over the 3 seeds. `python -m analysis.report EXPERIMENT` regenerates every figure from the run directories.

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
| `bench/__init__.py`, `bench/gates.py` | Create | Bring-up check, same-GPU NIXL probe, G1 including the G1g direct-D handle probe, G2, G4, G5 and verdict JSON |
| `bench/gate_sessions.py` | Create | Deterministic generated sessions for the gates |
| `bench/micro.py` | Create | Microbenchmark drivers, including the retention load conditions |
| `bench/link_probe.py` | Create | GPU peer access, bandwidth and latency |
| `bench/matrix.py`, `bench/experiments.yaml` | Create | Experiment expansion, ordering, resumable execution, auto-stop, the pilot's rate sweep and confirmation |
| `bench/load_points.yaml` | Create (generated by the pilot) | Calibrated rates per workload and load point, with the capacity-bound measurements and validity flags |
| `deploy/env/runpod.yaml`, `deploy/env/4090.yaml` | Create | Environment overlays: instance GPUs, ports, per-instance utilization, paths |
| `deploy/runpod/bootstrap.sh`, `deploy/runpod/sync_results.sh` | Create | Pod setup; result pull to the 4090 host |
| `analysis/compare.py` | Create | Resume- and session-level pairing with reference runs, paired differences and ratios with cluster-bootstrap intervals, offline SLO sensitivity and goodput |
| `analysis/model_compare.py`, `analysis/report.py` | Create | Model comparison through plan 01's `analysis.model.cost`; report figures |
| `deploy/config.yaml`, `deploy/launch.py`, `deploy/run.py`, `deploy/capture_env.py`, `deploy/launch_pd.sh`, `deploy/launch_colocated.sh`, `common/config.py` | Modify | See [Changes to existing `deploy/` code](#changes-to-existing-deploy-code) and [Server settings](#server-settings) |
| `deploy/versions.lock` | Modify | Add the `Qwen/Qwen3-1.7B` revision and the NIXL CUDA variant |
| `deploy/slurm/run.sbatch` | Delete | No scheduler is used |
| `analysis/metrics.py` | Modify | Victim gaps, append buckets, bytes, wasted staging, D held-block memory, D preemptions, online precision and recall, GPU-hours per session, D's mean decode batch and P's queue trend from the poll |
| `analysis/plots.py` | Modify | Figure styles shared by `report.py` |
| `analysis/equivalence.py` | Modify | Noise-floor mode that compares two reference runs |
| `tests/test_bench.py`, `tests/test_metrics_ext.py` | Create | Matrix expansion, history-file selection, gate-session schema validity, overlay merging, new metrics, pairing and intervals on mock runs |
| `README.md` | Modify | 4090 host and RunPod setup instructions |

## Ordered steps

| Step | Where | Work | Exit check |
|---|---|---|---|
| 1 | Any machine | Config and pin changes, overlays, per-instance `serve_args`, `capture_env` fields, `--env` support. Delete `deploy/slurm/run.sbatch`. | `uv run pytest` passes. `deploy.run --dry-run` prints the expected commands for `--env 4090` and `--env runpod`. |
| 2 | Any machine | `bench/` gates, gate sessions, microbenchmark drivers, link probe. | Gate and microbenchmark code runs end to end against the mock workers and writes its JSON and CSVs. |
| 3 | 4090 host | Bring-up check, same-GPU NIXL probe, G1a to G1d, G1g, single-instance microbenchmarks. | `results/gates/*.json` exist with verdicts. The G1g verdict is sent to plan 03. `runs/micro/rtx4090/` holds every 4090 CSV. If G1 fails: stop and report. |
| 4 | RunPod session 1 | Bootstrap, bring-up check with G1b and G1c, G4, G2, G5, all microbenchmarks including the loaded retention runs. G1a to G1d and G1g as well if the same-GPU probe failed. | Gate verdicts exist, including staged reuse under load. `runs/micro/a40/` is synced to the 4090 host. Pod terminated. |
| 5 | Any machine | Hand the CSVs, B, KV capacity and bytes per token to plan 01. | Plan 01's `calibrate.py` reads every CSV. `analysis/model/thresholds.yaml` is committed. |
| 6 | Any machine | Metrics extensions, `bench.matrix`, `analysis.report`, `model_compare`. Run `smoke` on the mock with plan 03's proxy. | `analysis.report smoke` produces every figure from mock data. |
| 7 | 4090 host | G1e and G1f through plan 03's proxy with all policies. | Zero equivalence failures beyond the noise floor. Every policy replays with zero failed requests. |
| 8 | RunPod session 2 | Pilot. | Every [pilot exit criterion](#pilot) holds. `bench/load_points.yaml` is committed. |
| 9 | RunPod session 3 | E1 and E5. Sync results every 30 minutes. | Every run completes with zero failed requests and no version mismatches. |
| 10 | Any machine | Figures F1 to F11, model comparison. | `analysis.report` regenerates every figure from the synced runs. |

## Risks

| Risk | Early signal | Response |
|---|---|---|
| NIXL transfer fails between two instances on one GPU | `nixl_same_gpu` gate | Fallback: P/D correctness gates run on RunPod |
| D-to-P pulls or early-staged reuse fail on RunPod A40 | G1c, G1d, loaded retention runs | [G1 failure options](#g1-failure-options), with sign-off |
| Held blocks on D, kept for the longest wait plus 60 s, crowd D's KV cache at high load | D's `kv_cache_usage_perc` near 1, preemptions in D's log | The pilot's [capacity bound](#load-points) drops or flags load points that preempt under `upstream_offload`. Held-block memory is part of the measured cost of bidirectional P/D. Report it per policy. Keep one TTL for all runs. |
| P saturates before D's decode batch reaches b = 32 | Knee rate below the b = 32 rate in the pilot sweep | Flag the point as the [pilot](#pilot) exit criteria require. The report presents it as `upstream_offload` past its knee. |
| Interference too small to matter on a 1.7B model | G2 | Report to plan 01 and the project team; options in G2 |
| KV transfer so cheap that staging gains little | G5, transfer microbenchmark | This is a result. F1 and F4 show where the win region shrinks. |
| GPU peer access disabled on the pod, so UCX falls back to host staging | Link probe; `UCX_PROTO_INFO` | Record and use the measured link. Try another pod if the matrix has not started. |
| 2x A40 not available when needed | Pod creation fails | Create the network volume early in a data center with A40 stock. Fall back to Community Cloud without a network volume, syncing results to the 4090 host more often. |
| Proxy or replayer CPU saturation distorts timing | Proxy event-loop lag, pod CPU load in polls | Pin proxy and replayer to separate cores with `taskset`. Record the change in `run_meta.json`. |
| Kernel non-determinism triggers false equivalence failures | Colocated noise-floor pair | Compare against the noise floor; run equivalence at concurrency 1 |
| Too few distinct sessions in an evaluation half for the top load points | Session reuse count per run | Report distinct sessions per run. Reuse with distinct `cache_salt`. |

## Open questions

1. **Restart or reset between runs.** The pilot's test decides whether `/reset_prefix_cache` plus waiting for `kv_cache_usage_perc == 0` replaces worker restarts between runs. Reset-only may be slow, because held blocks on D expire only after `decoder_kv_blocks_ttl`.
