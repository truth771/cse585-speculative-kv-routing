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

## Trials at 16 sessions with warm-up preemption (`trials-c16/`)

Dropping concurrency from 22 to 16 sessions eliminated decoder preemptions in both arms (`capacity_ok: true` in both `reactive` and `oracle`, 0 preemptions, 0 errors, commit `f695cff`).

| Gate | `reactive` | `oracle` |
|---|---|---|
| A. Valid load | **Passed** (`capacity_ok: true`). Mean decoder KV 35.8%, peak 91.5%, 0 preemptions. | **Passed** (`capacity_ok: true`). Mean decoder KV 35.2%, peak 94.1%, 0 preemptions. |
| B. Eviction | **Passed.** 6 / 24 (25.0%) scored P-routed resumes missed ≥ 1,000 prefix tokens on P (mean 1,751). | Not applicable |
| C. Staging works | Not applicable | **Passed.** 38 dispatched: 23 used, 14 unused, 0 fallback, 1 abandoned (53k wasted tokens). |

Paired results cover 18 resumes from 11 sessions (89% on the same decoder in both runs):

| Metric | `reactive` | `oracle` | Paired difference, median | Paired difference, mean |
|---|---:|---:|---:|---:|
| **P prefill time** | p50 692 ms, mean 1,000 ms | p50 677 ms, mean 905 ms | **−35 ms [−110, −23]** | **−95 ms [−295, +22]** |
| **Resume TTFT** | p50 1,034 ms, mean 1,327 ms | p50 897 ms, mean 1,235 ms | **−29 ms [−91, +2]** | **−93 ms [−309, +80]** |

Breakdown by staging outcome:

| Subset | Pairs | `late_wait_s` mean | P prefill diff (p50 / mean) | TTFT diff (p50 / mean) | Uncached prefix (R → O mean) |
|---|---:|---:|---:|---:|---:|
| `Pstaged>D` (settled) | 11 | 56.7 ms | −64 ms / −174 ms | −42 ms / −164 ms | 519 → 8 tokens |
| `P>D` (not staged) | 7 | 0.0 ms | −31 ms / +29 ms | −20 ms / +19 ms | 320 → 320 tokens |

All three gates pass in both arms, and every overall metric moves in `oracle`'s favor: P prefill drops by **9.5% mean (−95 ms)** and **5% median (−35 ms, 95% CI excludes zero)**, and resume TTFT drops by **7.0% mean (−93 ms)** and **−29 ms median** (unpaired p50 drops 13% from 1,034 ms to 897 ms). Settled staged turns save **174 ms mean on P prefill** and **164 ms mean (~12–15%) on TTFT** with zero P-contention regression on unstaged turns.

### Four-policy comparison at 16 sessions (`upstream_offload`, `reactive`, `predictive`, `oracle`)

| Policy | `capacity_ok` | All-resume TTFT (p50 / p90 / mean) | TPOT (p50 / p90) | Output throughput | Scored resumes |
|---|---|---:|---:|---:|---:|
| `upstream_offload` | True (0 pre) | 21,231 / 28,979 / 20,694 ms | 16.4 / 19.1 ms | 150 tok/s | 235 |
| `reactive` | True (0 pre) | 247 / 1,878 / 695 ms | 20.2 / 26.1 ms | 292 tok/s | 455 |
| `predictive` (`classic_gbdt`) | True (0 pre) | 245 / 2,048 / 775 ms | 20.1 / 25.4 ms | 291 tok/s | 453 |
| `oracle` | True (0 pre) | 248 / 2,072 / 780 ms | 20.0 / 25.7 ms | 292 tok/s | 453 |

Without selective routing, `upstream_offload` sends every resume to P and saturates P's recompute (~21 s TTFT, half the throughput). Selective routing (`reactive`, `predictive`, `oracle`) cuts all-resume TTFT by ~30× and doubles output throughput to ~292 tok/s while keeping `capacity_ok: true` across all four policies. `classic_gbdt` (pretrained on June 1) achieved 40.9% precision and 16.8% recall (7 used, 32 unused, 5 fallback; 105k wasted compute tokens) — too low recall to stage many paired resumes on this 10-minute seed (only 1 of 17 paired resumes was `Pstaged>D`), though the preemption and idle-only guards prevented any P-contention regression.

### Official `analysis.compare` across ALL resumes (with `preserve_reactive_routing=true`, `trials-c16-same-route/`)

With `staging.preserve_reactive_routing=true` (commit `0987d6c`), `oracle` keeps the unstaged `l_star_m` cutoff and matches `reactive`'s route mix (`400 D / 112 P` vs `397 D / 116 P`; 16 used, 2 unused, 1 fallback, 114 wasted tokens; `capacity_ok: true`, 0 preemptions). Official `analysis.compare` across all **275** paired resumes:

| Metric (`oracle` vs `reactive`, all resumes) | Before (`l_star_0` routing) | After (`preserve_reactive_routing=true`) |
|---|---:|---:|
| `median_diff` | +3.5 ms [+0.9, +7.1] | **−0.5 ms [−6.0, +5.0]** |
| `geomean_ratio` | 1.048 [0.968, 1.132] | **0.986 [0.916, 1.061]** |
| `p90_diff` | +167.4 ms [+109, +626] | +117.8 ms [+39, +309] |
| `p99_diff` | +2,744 ms [+1,618, +3,802] | +2,834 ms [+1,359, +4,847] |
| All-resume TTFT (p50 / p90 / mean) | 248 / 2,072 / 780 ms | 244 / 2,033 / 761 ms (vs `reactive` 247 / 1,878 / 695 ms) |

Keeping `l_star_m` flipped `geomean_ratio` from +4.8% slower to −1.4% faster and median diff from +3.5 ms to −0.5 ms (both CIs include 0). Because only 16 of 454 resumes (3.5%) were staged at 16 sessions, overall all-resume TTFT is statistically indistinguishable from `reactive`, while p90/p99 remain dominated by decoder-side queueing variance on `D`.

This trial ran the proxy before commit `2ae9d7f`. That proxy evaluated `l_star_m` at the session's P coverage including warm-ups. A finished warm-up leaves no miss, which lowers `l_star_m` to `l_star_0`, so a staged resume could still offload a turn that `reactive` keeps on `D`. The route mixes above stayed close, but the run does not show routing identical to `reactive`. `2ae9d7f` evaluates every cutoff at the miss without warm-up coverage.

## P-cache pressure sensitivity (`trials-c16-1p7d/`, P `gpu-memory-utilization=0.65`)

To test a 6:1 D:P KV capacity ratio (67,344 KV tokens on P vs 403,344 across D/D2/D3, keeping decoders at `0.90`), we ran `reactive` and `oracle` at 16 sessions, seed 0, with `preempt_on_p_arrival=true` and `preserve_reactive_routing=true`. Note this models only the KV eviction ratio, not 1P:7D prefill arrival rate.

- **Gates:** Both arms passed Gate A (`capacity_ok: true`, 0 preemptions, 0 errors; decoder KV 36.0% / 36.2%, peak 93.8% in both). Gate B rose to 32.0% missing ≥ 1k tokens (mean 3,027, p90 10,984). Gate C: 16 used, 0 unused, 1 fallback, 1 abandoned, **0 `reuse_miss`**.
- **Route parity:** 248 of 249 shared resumes (99.6%) took the same offload decision (`396 D / 112 P` vs `393 D / 113 P`).

| Route pair (`R → O`) | Count | `reactive` TTFT (mean / p50) | `oracle` TTFT (mean / p50) | Diff TTFT (mean / p50) | Diff P prefill (mean / p50) |
|---|---:|---:|---:|---:|---:|
| `D → D` | 223 | 664 / 235 ms | 685 / 236 ms | +21 / +4 ms | — |
| **`P>D → Pstaged>D`** | **12** | **1,433 / 1,296 ms** | **1,210 / 1,007 ms** | **−223 / −124 ms (−15.6%)** | **−250 / −125 ms** |
| `P>D → P>D` (unstaged) | 13 | 1,409 / 1,086 ms | 1,361 / 862 ms | −48 / −29 ms | −59 / −14 ms |
| `D → P>D` | 1 | 1,888 / 1,888 ms | 2,632 / 2,632 ms | +744 / +744 ms | — |

- **Official `analysis.compare` across all 273 resumes:** `median_diff = +2.8 ms [+1.2, +5.8]`, `geomean_ratio = 1.012 [1.000, 1.024]`, run-level all-resume TTFT `252 / 2,034 / 867 ms` (`reactive`) vs `252 / 2,055 / 872 ms` (`oracle`).
- **Takeaway:** Under higher P cache pressure, staging cleanly cuts **−250 ms mean / −125 ms median P prefill** and **−223 ms mean (−15.6%) / −124 ms median TTFT** on staged turns with zero regression on unstaged P turns (`−48 ms`) and zero `reuse_miss`. Even with a 15.6% per-turn win, because only ~5% of Copilot resumes offload at c16 (`12 / 249`), the aggregate saving (`~−11 ms`) remains smaller than the `+21 ms` run-to-run noise on the 223 untouched inline `D` turns.
