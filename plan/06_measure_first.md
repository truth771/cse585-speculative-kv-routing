# 06 Measure-first validation of staging

This plan sets the order of work for deciding whether staging pays. It narrows [04_benchmarking.md](04_benchmarking.md) until its decision gate passes. The other plans still own their designs.

Three measured terms decide the result: P's recompute time for a missing prefix, inline interference at b = 16, and the offload resume cost. Controlled microbenchmarks measure them directly. An end-to-end replay mainly validates queueing and cache effects and is the most failure-prone run, so it runs only after the gate passes.

## Current results

The [results folder](../results/measure-first-2026-12-05/README.md) holds the data behind every number here, with full provenance. Full run outputs stay in the ignored `runs/` folder.

| Result | Data |
|---|---|
| Trace characterization | [predictor/](../results/measure-first-2026-12-05/predictor/) |
| Calibrated predictor accuracy, 25% training | [Predictor summary](../results/measure-first-2026-12-05/predictor/report_split25_a100_summary.json) |
| A100 pre-flight and calibration sweeps | [A100 measurements](../results/measure-first-2026-12-05/a100/) |
| Calibrated parameters and replay | [Parameters](../results/measure-first-2026-12-05/model/a100_calibration_v2.json), [routing table](../results/measure-first-2026-12-05/model/thresholds_a100.yaml), [replay CSV](../results/measure-first-2026-12-05/model/gap_calibrated_v2_split25.csv) |

The 25% training split leaves 75 SWE-bench and 77 BrowseComp-Plus sessions for evaluation. Of these, 73 per workload have tool turns and contribute to the model replay. At the same spec thresholds, reducing training from 50% to 25% kept SWE-bench precision near 0.33 but reduced recall from 0.53 to 0.32 at b = 8. BrowseComp-Plus precision and recall stayed at 0.9 or higher. The larger held-out set is used for the calibrated comparison.

## Platform

- **Hardware.** 2x A100 SXM4 80 GB on RunPod Secure Cloud. NVLink joins the GPUs, so KV moves without PCIe peer-to-peer.
- **Pre-flight.** Every pod must show `NV#` between its two GPUs in `nvidia-smi topo -m` and pass the data-checked link probe in both directions before any worker starts. Otherwise terminate the pod.
- **Storage.** Run with `paths.hf_home` on the container disk. Copy results off the pod after each sweep.

## Calibration sweeps

All points use `--env runpod` with 5 repeats unless noted. The [microbenchmark grids](../bench/micro/grids.py) define the routes and capacity checks. `--only KEY=V1,V2` selects points.

| Sweep | Points | Measures |
|---|---|---|
| `resume` | b = 16, append in {1k, 4k}, every route, at (`m_h` = 1k, `m_r` in {4k, 16k}) and (`m_h` = 8k, `m_r` = 0) | Hidden recompute time (staged versus unstaged), the pulled-prefix cost that the handle variant pays, inline TTFT, and victim gaps under the same load |
| `interference` | b = 16, append in {4k, 8k, 16k} | Inline victim slowdown for SWE-sized long appends |
| `prefill` | Full grid | P's achieved prefill throughput and attention term |
| `transfer` | 64 tokens, 10 repeats. 4k, 16k and 39k, 3 repeats each. Both directions. | Fixed cost and effective rate of a whole transfer request with D unloaded |
| `transfer --victims` | 8k and 32k, b = 16, both directions, 3 repeats | Decode slowdown during pulls and pushes |

## A100 measurements

The following resume TTFT medians use b = 16.

| Missing prefix | Append | `inline` | `pull_on_return` (unstaged) | Staged | Staged warm-up |
|---|---|---|---|---|---|
| 8k pullable | 1k | 90 ms | 276 ms (262 to 487) | 183 ms (`pull`) | 77 ms pull |
| 4k recomputed | 1k | 74 ms | 274 ms | 145 ms (`recompute`) | 153 ms |
| 4k recomputed | 4k | 188 ms | 394 ms | 323 ms (`recompute`) | 160 ms |
| 16k recomputed | 1k | 130 ms | 771 ms | 255 ms (`recompute`) | 598 ms |
| 16k recomputed | 4k | 299 ms | 969 ms | 421 ms (`recompute`) | 601 ms |

Every staged run had its prefix ready before the tool returned, and P reused it. The 16k/4k staged median pools six repeats across two sweeps. The three repeats in the supplemental sweep had a median of 378 ms. Recomputing 8k took 239 ms, and pulling it took 77 ms.

The no-append decode gap for the b = 16 interference sweep was 8.7 ms.

| Append | Append TTFT | Victim token gap |
|---|---|---|
| 4k | 138 ms | 20.6 ms |
| 8k | 277 ms | 28.3 ms |
| 16k | 630 ms | 42 ms |

At b = 16, the 8k and 32k D-to-P transfers had median victim gaps of 8.6 and 9.1 ms. The corresponding P-to-D gaps were 9.3 and 28.2 ms. The median raw NIXL copy for 32k under load took 271 to 343 ms across directions.

## Calibrated model

The pooled unloaded transfer fit gives 40.5 ms per request plus 59.5 GB/s. It uses all repeats at 64, 4k, 16k and 39k tokens in both directions, including high-latency first repeats. The fitted offload round trip is 33.5 ms, iteration overhead is 2.25 ms, effective memory bandwidth is 1.92 TB/s, and P compute efficiency is 0.63.

The staging-waste model uses a 2.1% decode slowdown for D-to-P pulls. It reports the measured 3.2× victim gap for large P-to-D pushes separately. The replay omits push interference and uses the unloaded transfer fit at both loads. Link and P utilization remain assumptions, and the model omits D's extra KV residency for handles.

The predictor evaluation uses each workload's training history. These are the scores for the 8k pull scenario.

| Workload | b | Long turns | Precision | Recall |
|---|---:|---:|---:|---:|
| SWE-bench | 4 | 92 | 0.00 | 0.00 |
| SWE-bench | 8 | 186 | 0.22 | 0.22 |
| SWE-bench | 16 | 148 | 0.05 | 0.03 |
| BrowseComp-Plus | 4 | 314 | 0.93 | 1.00 |
| BrowseComp-Plus | 8 | 314 | 0.93 | 1.00 |
| BrowseComp-Plus | 16 | 314 | 0.94 | 0.97 |

The offline cost replay learns online from the held-out turns and uses the prefix state at each resume. Its long-turn counts can differ from the fixed pull scenario above. The replay charges a 50 ms launch delay and reports the reduction in total resume and victim cost relative to reactive.

| Workload | b | Predictive | Always stage | Oracle | Reactive + handles | Predictive + handles | Always stage + handles | Oracle + handles |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SWE-bench | 4 | 0.0% | -10.9% | 4.9% | 3.8% | 4.2% | -17.0% | 6.6% |
| SWE-bench | 16 | 0.0% | -1.0% | 5.5% | 4.8% | 5.9% | -37.5% | 8.8% |
| BrowseComp-Plus | 4 | 15.3% | 13.4% | 17.3% | 9.9% | 16.6% | 9.8% | 17.3% |
| BrowseComp-Plus | 16 | 6.5% | 4.0% | 7.2% | -0.3% | 6.2% | -14.5% | 7.2% |

Across these four points, reactive routing reduces modeled cost by 63% to 87% versus always offloading and by 9% to 63% versus always running inline.

## Handle-on-every-turn variant

A direct `D` request can return a handle covering the whole context when it carries placeholder transfer parameters ([vLLM 0.34 behavior](03_policies.md#d-handle-ownership)). With such handles, a long resume's missing prefix becomes a pull instead of a recompute. This strengthens `reactive` and shrinks staging's gain, at the cost of D holding blocks for each turn until the handle is used or expires. The model replay reports policies with and without this variant through `gap.replay(..., inline_handles=True)` in `analysis/model/gap.py`.

## Decision gate

1. The [hardware staging gate](04_benchmarking.md#g5-staging-gain) passes in recompute mode. At b = 16, staging the missing 16k prefix before a 4k append reduced median resume TTFT by 548 ms across the pooled repeats. The repeat standard deviation used by the gate was 51 ms. No measured pull cell met the calibrated offload cutoff.
2. BrowseComp-Plus passes the model criterion for predictive staging. It beats reactive both with and without handles. SWE-bench fails that criterion. Reactive with handles reduces modeled cost by 3.8% to 4.8%, so the SWE-bench comparison should measure the benefit and residency cost of handles.

## Next steps

1. Build and test the [sustained-load harness](04_benchmarking.md#load-design) locally. Check single replay per held-out session, paired arrival schedules, and automatic detection of load drift, queue growth, and D preemption.
2. On one A100 pair, pilot BrowseComp-Plus near b = 16 under the baseline. At the same offered load, compare `decode_inline`, `reactive` and `predictive`. Measure paired resume TTFT, victim gaps, session completion time, P queueing and KV occupancy. If pull-mode staging dominates, add a matched pull cell at a qualifying append size to establish hardware coverage.
3. Implement and validate D handles on inline turns before the SWE-bench comparison. Compare `reactive` with and without handles at matched load and record D KV residency and preemptions. Keep finer command categories as a separate offline experiment if the project expands the [predictor feature scope](03_policies.md#category-key).
4. Lead the write-up with reactive routing. Report staging and handles by workload, along with the model's transfer and residency limitations and the use of synthetic token content at real lengths.

## Adaptive routing and oracle recompute comparison

The comparison replays Azure GitHub Copilot coding-agent sessions on the Vast.ai profile: four 40 GB A100 SXM4 GPUs with one prefill and three decode workers, serving Qwen3-1.7B. P-to-D transfer stays enabled, but D does not export handles for reverse transfers. The handle-free SWE-bench trials in the [results folder](../results/measure-first-2026-12-05/README.md#handle-free-a100-comparison) found no oracle gain because P's 80 GB cache never evicted the prefix. On 40 GB workers shared by three decoders, P is expected to evict.

- Compare `upstream_offload` with `reactive` to measure adaptive routing against always-offloading prefill in a disaggregated vLLM setup.
- Compare `reactive` with `oracle` to measure the additional effect of starting prefill during the tool wait. Oracle may recompute tokens missing from P's local cache before the resume.

Each trial holds a fixed number of sessions in flight. Sessions are scheduled far faster than they finish, and the open-loop in-flight cap starts the next scheduled session when one ends. Replayed Copilot sessions last about seven minutes on average, so a fixed arrival rate would take more than ten minutes to reach steady load. With the cap, decode load is at its target within seconds. The trials therefore compare policies at a fixed occupancy, not a fixed demand. Paired per-turn latencies remain comparable, but session throughput and completion times differ between policies by design.

Each run lasts 10 minutes. The first three minutes are a warm-up while P absorbs the initial prompts. Score matched, completed resumes whose tools returned between the 3- and 10-minute marks in both trials, even if their sessions began during warm-up. Keep request and worker telemetry for the full replay. The `full_replay_load_by_minute` section of `analysis/summary.json` reports warm-up and scoring minutes separately.

Check P's eviction directly before reading the latency comparison. In the reactive trial, compare P's cached tokens on offloaded resumes with each resume's prefix. In the oracle trial, verify that staged prefixes were dispatched and used before eviction. If P keeps nearly the whole prefix, the trial cannot show a staging gain.

Count unfinished sessions separately from completed sessions. See [the setup commands](../README.md#adaptive-routing-and-oracle-recompute-trials).
