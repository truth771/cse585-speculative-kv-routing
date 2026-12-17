# Vidur fork

This package is a trimmed fork of [Microsoft Vidur](https://github.com/microsoft/vidur), an LLM inference simulator. It is forked from upstream commit `abae7f63aa857300f5cdc6f5e0d27860cd24721b` under the MIT license in [LICENSE](LICENSE). The project's simulator in `sim/` drives it. [plan/07_simulator.md](../../plan/07_simulator.md) describes the engine model.

## Kept from upstream

- The discrete-event core: `Simulator`, `BaseEvent` and a time-ordered event queue.
- The entity model: requests, batches, replicas and a cluster.
- A replica scheduler per worker and a global scheduler that places requests.
- The execution-time predictor interface.

## Changed

- **Replica scheduler.** One scheduler follows vLLM v1: chunked prefill under `max_num_batched_tokens`, running requests before waiting ones, `fcfs` or `priority` order, recompute preemption, abort, and requests that wait for remote KV.
- **KV cache.** `KvCacheManager` adds per-session prefix caching with LRU eviction, tail first. Usage counts only blocks held by requests, as vLLM's `kv_cache_usage_perc` does.
- **Disaggregated prefill.** Requests can export KV, held until the consumer's import ends, or import KV from another worker. `KvLink` models a directed link as a FIFO queue with a fixed overhead and a byte rate.
- **Execution time.** `RooflineExecutionTimePredictor` replaces the profile-trained sklearn predictor. Upstream has no profiles for the project's Qwen3 models. The roofline uses the project's calibrated cost model.
- **Global scheduler.** `BaseGlobalScheduler` is a controller with callbacks for first token and finish. The project's proxy implements it and submits requests through events.
- **Configuration.** Frozen, validated dataclasses replace upstream's CLI-generated configuration.

## Removed

- The configuration optimizer, profiling scripts and profiling data.
- Synthetic request generators; the project replays its own traces.
- The vLLM v0, Orca, Sarathi, LightLLM and FasterTransformer schedulers.
- Pipeline parallelism, upstream's profiled tensor-parallel costs, and the metrics store and plots. The roofline predictor models tensor parallelism analytically instead. The project's run directory and `analysis` package replace the metrics store.
- Upstream's third-party dependencies. The fork needs only the standard library.
