# Copilot Qwen3-8B trial on Vast.ai, 2026-12-05

Quick `reactive` vs `oracle` test with **Qwen3-8B** (`Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218`) on the same 4× A100-SXM4-40GB instance (`64320760`, machine `154942`, `NV4` NVLink).

## Setup

- **KV capacity per worker:** 134,448 tokens (`gpu-memory-utilization: 0.90`).
- **Load:** 22 sessions in flight, seed 0 (scaled from 50 on 1.7B for 8B's smaller KV cache).
- **Routing table:** `model/thresholds.yaml`, derived from this machine's measured NV4 transfer fit (`62.1 ms + 42.3 GB/s`) with Qwen3-8B's architecture (`36` layers, `8` KV heads, `147.5 kB/tok` KV).
- **P-contention settings:** `--scheduling-policy priority` on P in both arms, `staging.warmup_priority=1`, `staging.p_inflight_cap=1`, `staging.warmup_overhead_s=0.15`, cancel-on-timeout (`commit 04d636c`).

## Gates

| Gate | `reactive` | `oracle` |
|---|---|---|
| A. Valid load | Mean decoder KV 56.6%, peak 99.8%, 1 preemption, 0 errors. | Mean decoder KV 53.9%, peak 99.8%, 1 preemption, 0 errors. |
| B. Eviction | 22 / 59 (37.3%) scored offloaded resumes missed ≥ 1,000 prefix tokens on P (median 511, mean 5,834, p90 19,448). | Not applicable |
| C. Staging works | Not applicable | 45 dispatched: 33 used, 10 unused, 1 fallback, 1 abandoned (198k wasted tokens). |

## Paired results (46 P-routed resumes across 23 sessions)

| Metric | `reactive` | `oracle` | Paired difference, median | Paired difference, mean |
|---|---:|---:|---:|---:|
| P prefill time | p50 926 ms, mean 1,289 ms | p50 1,037 ms, mean 1,690 ms | +19 ms [−31, +148] | +402 ms [+90, +730] |
| Resume TTFT | p50 1,327 ms, mean 1,864 ms | p50 1,363 ms, mean 2,447 ms | +29 ms [−46, +190] | +583 ms [+105, +1,077] |

Breakdown by staging outcome:

| Subset | Pairs | `late_wait_s` mean | P prefill diff (p50 / mean) | TTFT diff (p50 / mean) |
|---|---:|---:|---:|---:|
| `Pstaged>D` (settled in time) | 16 | 6.2 ms | −37 ms / +312 ms | −78 ms / +399 ms |
| `P>D` (`warmup_late`) | 1 | 1,057 ms | +151 ms / +151 ms | +1,218 ms / +1,218 ms |
| `P>D` (not staged) | 29 | 0.0 ms | +32 ms / +460 ms | +42 ms / +663 ms |

## Takeaway

- **Per-turn median saving scaled up as expected:** on settled staged resumes (`Pstaged>D`), median TTFT dropped by **78 ms** (and P prefill by **37 ms**) even on turns with a median of only 212 missing tokens.
- **Non-preemptible long warm-ups dominate the mean on 8B:** a single 25k–35k-token warm-up on Qwen3-8B occupies P for 3–5 seconds. Because vLLM's `--scheduling-policy priority` does not preempt an already-running warm-up, any resume arriving during those seconds queues behind it, adding +460 ms mean P delay even to unstaged `P>D` resumes. Each long warm-up also consumes ~22% of P's 134k-token 40 GB KV cache, increasing eviction for other sessions.

## Trial with proxy-side warm-up preemption (`trials-c22-preempt/`)

Added `staging.preempt_on_p_arrival=true` (commit `f695cff`), which cancels any active warm-up on P as soon as any real request (initial or resume) arrives at P. Paired against the same 8B `reactive` run (`20261206-030220-pd-reactive-ls1-s0`); 92% of the 48 pairs ran on the same decoder in both runs.

- **Gate A:** Mean decoder KV 53.6%, peak 99.1%, 1 preemption, 0 errors.
- **Gate C:** 50 warm-ups dispatched — 32 used, 13 cleanly preempted (`cancelled`: 10 unused, 3 fallback), 4 ready-unused, 1 abandoned. Wasted compute dropped 68% from 198k to 62k tokens.

| Metric | `reactive` | `oracle` (preempt) | Paired difference, median | Paired difference, mean |
|---|---:|---:|---:|---:|
| P prefill time | p50 930 ms, mean 1,250 ms | p50 914 ms, mean 1,260 ms | −7 ms [−85, +30] | +10 ms [−150, +187] |
| Resume TTFT | p50 1,327 ms, mean 1,773 ms | p50 1,232 ms, mean 1,896 ms | −16 ms [−113, +208] | +123 ms [−201, +537] |

Breakdown by staging outcome:

| Subset | Pairs | `late_wait_s` mean | P prefill diff (p50 / mean) | TTFT diff (p50 / mean) |
|---|---:|---:|---:|---:|
| `Pstaged>D` (settled in time) | 18 | 0.0 ms | −88 ms / −120 ms | −102 ms / +159 ms |
| `P>D` (not staged) | 30 | 0.0 ms | +9 ms / +88 ms | +45 ms / +101 ms |

Proxy-side preemption eliminated almost all of the +402 ms head-of-line blocking on P (overall P prefill mean fell from +402 ms to +10 ms; unstaged P prefill mean fell 5× from +460 ms to +88 ms) and delivered **−88 ms median / −120 ms mean P prefill** and **−102 ms median TTFT** on settled staged resumes. The residual +88 ms mean on unstaged turns reflects cache eviction on P's 134k-token 40 GB cache (`6,444` vs `5,774` mean missing tokens).
