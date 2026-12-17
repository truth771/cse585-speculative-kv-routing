# 07 Simulator

This plan defines the Vidur-based simulator. It replays the same sessions as a live trial through a simulated proxy, prefill worker, decode workers and KV links, and writes the same run directory as `deploy.run`. Live and simulated runs then go through the same analysis code. [sim/README.md](../sim/README.md) covers usage.

## Goals and limits

- **Same decisions as the live proxy.** The simulated proxy calls `proxy.policies` and `proxy.cost` for routes, thresholds and staging decisions. It reimplements only the orchestration in `proxy/server.py` and `proxy/staging.py`, because that code is bound to HTTP and asyncio.
- **Same workload.** The simulated replayer uses `replayer.planning.build_plans` and `replayer.replay.arrival_offsets`. Sessions, token counts, waits, arrival times and the in-flight cap match a live run with the same configuration.
- **Same outputs.** A simulated run writes `requests.jsonl`, `sessions.jsonl`, `proxy.jsonl`, `metrics/`, `replay_summary.json`, `run_meta.json` and `run_status.json`. `analysis.metrics` and `analysis.compare` read them unchanged.
- **Engine behavior that decides staging.** Prefix caching with LRU eviction on every worker, chunked prefill under a token budget, priority scheduling, recompute preemption, warm-up cancellation, NIXL-style KV export and import, and per-link transfer queues.
- **Cached-token reporting.** Every request reports its local prefix-cache hit as cached tokens. For requests that import KV, live vLLM reports a much smaller per-request value, although its prefix-cache counters and transfer bytes show the same local reuse. The resume prefix hit ratio is therefore comparable with live runs only for routes without a transfer.
- **Not modeled.** Decode-to-prefill handles (`bidirectional_kv_xfer`), pipeline parallelism, expert parallelism, admission control, decode slowdown during transfers, background decodes, and load checkpoints. The simulator rejects configurations that enable the first three.

## Components

```mermaid
flowchart LR
    subgraph project["Project code, reused unchanged"]
        PL[replayer.planning] --> RS
        POL[proxy.policies and proxy.cost] --> SP
        REC[proxy.records] --> SP
        CAL[(Calibration JSON)] --> CFG
    end

    subgraph adapter["sim/ (project adapter)"]
        CFG[config.py] --> RUN[run.py]
        RS[replay.py] -->|completions and tool events| SP[proxy.py]
        SP -->|token times| RS
        RS --> LOG[runlog.py]
        SP --> LOG
        RUN --> RS
        RUN --> SP
    end

    subgraph vidur["sim/vidur (Vidur fork)"]
        SIM[Simulator and event queue]
        CL[Cluster] --> REP[Replica: scheduler, KV cache, predictor]
        CL --> LNK[KV links]
    end

    SP -->|submit, abort| CL
    CL -->|first token, finish, KV received| SP
    SIM --> CL
    RUN --> SIM
    LOG --> DIR[(Run directory)]
    DIR --> AN[analysis.metrics and analysis.compare]
```

| Component | Owns | Interacts with |
|---|---|---|
| `sim/vidur/vidur/simulator.py` | Simulated clock, event queue and time limit | Runs events from the cluster and the adapter |
| `sim/vidur/vidur/entities/request.py` | One engine request: prompt and output tokens, computed tokens, priority, KV export or import, token times | Created by the controller, advanced by a replica scheduler |
| `sim/vidur/vidur/scheduler/kv_cache_manager.py` | One worker's KV blocks: blocks held by requests, cached prefixes in LRU order, eviction and usage | Used by the replica scheduler |
| `sim/vidur/vidur/scheduler/replica_scheduler.py` | vLLM v1 step scheduling on one worker: running requests first, then waiting requests by policy, token budget, preemption, abort, remote KV waits | Calls the KV cache manager and the execution-time predictor |
| `sim/vidur/vidur/entities/kv_link.py` | One directed link: FIFO transfers with a fixed overhead and a byte rate | Started by a decode replica's import, ends with a `KvTransferEndEvent` |
| `sim/vidur/vidur/execution_time_predictor/` | Batch time from token counts and contexts | Called once per scheduled batch |
| `sim/vidur/vidur/scheduler/global_scheduler.py` | The controller interface: callbacks for first token, finish and KV arrival | Implemented by `sim/proxy.py` |
| `sim/config.py` | Translates the project configuration and calibration into engine settings, and rejects unsupported options | Read by `run.py` |
| `sim/proxy.py` | Session state, route execution, staging admission and settlement, decode load, decision log records | Calls the cluster and the project's policies |
| `sim/replay.py` | Session arrivals, the in-flight cap, request sequencing, tool waits and request and session rows | Sends completions and tool events to the proxy |
| `sim/runlog.py` | Run directory files and worker gauge samples | Written by the proxy, replayer and runner |
| `sim/run.py` | The command line, run identity, and the summary step | Builds and runs everything |

## Engine model

### Requests and steps

A request has `prompt_tokens`, `max_tokens` and `num_computed_tokens`. Each step schedules `prompt_tokens + len(output) - num_computed_tokens` tokens for the request, capped by the remaining step budget. When a step completes the uncomputed tokens, the request samples one output token at the step's end time. Decode is the case of one uncomputed token. Replay sets `ignore_eos`, so every request generates exactly `max_tokens` tokens.

### Scheduling

Each step follows vLLM v1 with chunked prefill and `max-num-batched-tokens` as the budget.

1. Running requests are scheduled first, in admission order. If a running request cannot get blocks, the scheduler preempts a running request: the lowest priority and latest arrival under the `priority` policy, the last admitted under `fcfs`. A preempted request frees its blocks and later resumes from its cached prefix.
2. If no request was preempted, waiting requests are admitted in policy order until the budget, the sequence limit or the KV blocks run out. Admission stops at the first request that cannot get blocks.
3. A running request keeps its place even when a waiting request has higher priority. This is why a long warm-up blocks P until the proxy cancels it.

### KV cache and prefix caching

Each worker has a fixed number of blocks. A block is held by a request, cached and free, or empty. Cached blocks are full blocks of a session's prefix, keyed by the session's cache key.

- Admission reuses the session's cached full blocks, up to the last full block before the final prompt token, as vLLM does.
- Finishing, preempting or aborting a request caches its computed full blocks. Its other blocks become empty.
- Allocation takes empty blocks first, then evicts cached blocks from the least recently released session, tail first.
- `kv_cache_usage_perc` is the share of blocks held by requests, matching vLLM's gauge.

Sessions are sequential, so each session has at most one request per worker, apart from a warm-up that the proxy settles or cancels before the resume runs.

### Disaggregated prefill and KV transfer

A prefill request with KV export keeps its blocks after it finishes, until the consumer's transfer completes. A decode request with KV import first reuses its local prefix, then allocates blocks for the rest of the prompt and waits for the transfer of those tokens. The transfer queues on the directed link from P to that decoder. It takes `transfer_overhead_s + tokens * kv_bytes_per_token / link_bytes_per_s`. When it ends, P's blocks become cached, and D recomputes the last prompt token to sample the first output token, as vLLM's NIXL connector does.

### Batch time

The roofline predictor uses the cost model's iteration equation ([01_math_model.md](01_math_model.md)), extended to batches of requests with different contexts. For scheduled tokens `n_i` on contexts `c_i`:

- compute = `(2 P_m sum(n_i) + a sum(n_i (c_i + n_i / 2))) / (eta F)`
- memory = `(S_w + kappa sum(c_i + n_i)) / B_mem`
- time = `T_ovh + max(compute, memory)`

`P_m` counts active parameters. For a mixture-of-experts model, FLOPs use the active experts only, and the weights read count each expert at least one scheduled token uses, assuming uniform routing. Weights may be stored at a different precision from KV, for example FP8. The weight matrix multiplies run at the calibration's `peak_flops_per_s` and attention at `attention_flops_per_s`, which defaults to the same rate. The roofline ignores the low efficiency of expert and FP8 kernels at small batches, so it is optimistic for those models.

A worker with vLLM's `tensor-parallel-size` set to `g` is a group of `g` GPUs. Compute and memory time divide by `g`, and each layer adds two ring all-reduces of the scheduled tokens' hidden states: `2 L (t_ar + 2 (g - 1) / g * sum(n_i) * h * bytes / B_ar)`. The all-reduce rate `B_ar` and latency `t_ar` are assumed values in `sim/defaults.yaml`, not fitted. A KV transfer between groups runs over `min(g_src, g_dst)` GPU pairs in parallel, so the link rate scales by that factor. The configured KV capacity is the whole group's.

`eta` is `eta_P` on the prefill worker and `eta_D` on decode workers. Each role has its own `T_ovh`. P uses the calibration's prefill overhead. D uses `sim.decode_overhead_s`, because a decode step's fixed cost (sampling, scheduling, output processing) is larger than the prefill fit predicts.

## Proxy model

The simulated proxy follows `proxy/server.py` step by step:

- A new session goes to the decoder with the least open context. Every later request of that session uses the same decoder. `sim.placement_from` instead replays another run's placement, so a paired comparison differs only in policy.
- The live system has one prefill worker. The simulator also accepts several, to study P/D layouts. A new session goes to the prefill worker with the least open context and keeps it, so a warm-up builds KV where the session's resume will run. The staging in-flight cap and warm-up cancellation on P arrival apply per prefill worker. Every prefill worker has its own link to every decoder.
- `b` counts the decoder's proxy streams that have produced their first token and not finished.
- The missing prefix is the committed prefix minus `p_len`, the proxy's estimate of P's coverage. It is updated after each P request and each finished warm-up. `prefill_len` tracks coverage from P requests alone; with `preserve_reactive_routing` every routing cutoff uses the miss against it, the miss `reactive` would see. Actual eviction on P shows up only as extra prefill work, as in the live system.
- Staging admission, the in-flight cap, `warmup_overhead_s`, `warmup_priority`, `preempt_on_p_arrival`, the bounded wait at resume and the warm-up dispositions match `proxy/staging.py` and `_settle_staging`.
- Every worker request arrives `request_overhead_s + request_overhead_s_per_token * prompt_tokens` after the proxy sends it. This covers HTTP, tokenization and engine input processing, which grow with prompt length.
- The calibrated offload round trip `round_trip_s` is added between P's response and D's request.

## Calibration and validation

Model shape, rates, transfer fit and `round_trip_s` come from the calibration JSON written by `analysis.model.calibrate`. Engine settings come from the run configuration: KV capacity per worker, block size, token budget and scheduling policy. `request_overhead_s` comes from the client-to-server TTFT gap of the prefill microbenchmark. The simulator's free parameters are `decode_overhead_s` and `request_overhead_s_per_token`. `sim.calibrate` fits them by grid search to resume TTFT and TPOT of one reference trial.

Validation runs the simulator with an archived trial's `config.yaml` and compares `analysis/summary.json` with the archived summary: route counts, resume TTFT quantiles, TPOT, output throughput, mean decode batch, decoder KV usage and staging dispositions. Fit the overheads on one run and check the other policies at the same load with them unchanged. [sim/README.md](../sim/README.md#validation) records the commands and the current fit.

## Projections

A projection simulates layouts and models that were never run live, to show how staging's gain changes with model size and layout ([conclusion](../paper/sections/conclusion.tex)). A projection is only as good as the simulator's agreement with live runs, so the study first repeats the live trials and checks that the simulator reproduces their staging gains.

### Requirements

1. **Reproducible.** One command regenerates every projected number from checked-in inputs: hardware specs with their sources, model shapes, layouts, loads, seeds and calibrations. Results are archived under `results/` with a README that names the command.
2. **Reproduces the live staging gains.** The free overheads are fitted on one reference trial (Qwen3-8B, c16, reactive) and kept unchanged. The study repeats the live Qwen3-8B trial pairs at c16, c22 and c22 with warm-up preemption with every sweep seed. The judged effect is the median TTFT change of staged turns: resumes that `reactive` offloads through P and `oracle` stages. A live run is one seed, so the check is that each live value lies within the simulated seeds' spread. The simulator also reproduces the inputs to that effect: the P-phase time of offloaded resumes and the share of them missing at least 1,000 prefix tokens on P.
3. **Per-turn gains with seed intervals.** A projected point reports the staged-turn median per seed, and its mean over seeds with a 95% t interval. The verdict is `gain` or `loss` when the interval excludes zero. The share of resumes staged and the paired geometric-mean ratio over all resumes show how much of the per-turn gain reaches all resumes.
4. **Metrics the simulator reproduces.** Means and tails over all requests are reported with seed intervals but not judged. Each comes from two separate runs, whose load-driven route differences and session placement add noise that one live run cannot separate from staging's effect. The share of staged turns whose warmed prefix was evicted before the resume is reported, because each such turn costs several hundred milliseconds and moves the median.
5. **Healthy operating points only.** A point is excluded, with the reason recorded, when the reactive baseline is overloaded, decoder KV usage approaches capacity, or any routing decision falls outside the routing table. Overload is judged against the layout's lightest load, and the lightest load itself is excluded when its queues grow through the window.
6. **Mechanism and sensitivity.** A staged gain must come from the prefill phase of the staged resumes. A claim must keep its sign when each unfitted parameter (compute efficiency, link rate, decode overhead, per-token request overhead, tool wait scale, warm-up overhead) varies by 2x in either direction.

### Components

```mermaid
flowchart LR
    SPEC[(sim/projection/study.yaml)] --> BLD[build.py]
    CAL[(Reference calibration)] --> BLD
    BLD -->|calibration and thresholds per layout| THR[analysis.model.thresholds --max-load]
    THR --> SWP[sweep.py]
    BLD --> SWP
    SWP -->|layouts x loads x policies x seeds| RUN[sim.run]
    RUN --> SWP
    SWP --> RES[(resumes per run)]
    RES --> ANA[analyze.py]
    LIVE[(Archived live trials)] -->|trial configurations and staged-turn effects| SPEC
    ANA --> OUT[(results/: tables, verdicts, README)]
```

| Component | Owns | Interacts with |
|---|---|---|
| `sim/projection/study.yaml` | GPU specs with sources, model shapes, layouts, loads per GPU, seeds, sensitivity variants, live trial pairs and their staged-turn effects | Read by `build.py`, `sweep.py` and `analyze.py` |
| `sim/projection/build.py` | Per-layout calibration from the reference fit, and its routing table with rows up to the largest decode batch the layout can reach | Calls `analysis.model.thresholds` |
| `sim/projection/sweep.py` | Runs every point in parallel and keeps one compact resume table per run | Calls `sim.run` |
| `sim/projection/analyze.py` | Pairing, staged-turn effects, seed intervals, operating-point checks, phase decomposition, verdicts | Reads the sweep's runs |
| `sim/projection/__main__.py` | The stages: repeats of the live trials, the layout grid, the sensitivity variants, and the reports | Calls the other components |

### Layouts

The study keeps layouts that real deployments use and that are not memory-starved: the live Qwen3-8B layout on A100 as the anchor; Qwen3-8B on H100 with one prefill and one decode GPU, and with two prefill and six decode GPUs; Qwen3-30B-A3B with four TP1 prefill workers and a TP4 decoder; Qwen3-32B with two TP2 prefill workers and a TP4 decoder; Llama-3.3-70B FP8 with four TP1, two TP2 or one TP4 prefill worker and a TP4 decoder, and a 16-GPU layout with four TP2 prefill workers and a TP8 decoder; Mistral-Large-2 123B FP8 with two TP2 prefill workers and a TP4 decoder, and four TP2 prefill workers and a TP8 decoder; Llama-3.1-405B FP8 with one TP4, two TP4 or one TP8 prefill worker and a TP8 decoder; and Qwen3-235B-A22B FP8 with TP4 prefill and decode, and a 16-GPU layout with two TP4 prefill workers and a TP8 decoder. Layouts whose decoders hold under about 100k tokens of KV overload at the lightest load and measure nothing about staging, so they are excluded. The 123B and 405B layouts sweep 1 to 4 sessions per GPU, because they saturate at lower loads.

### Known limits

- The batch-time model is fitted on one GPU and one model. Other models and GPUs are roofline extrapolations, optimistic for MoE and FP8.
- Validation uses only the archived Qwen3-8B trials, one seed each. No further live runs are planned.
- Live mean and tail effects are reproduced in direction only. At c16 without `preserve_reactive_routing`, live and simulated `oracle` are both slower over all requests, live by more than any simulated seed. The simulator underestimates the delay that long warm-ups cause other resumes on P without warm-up preemption.
