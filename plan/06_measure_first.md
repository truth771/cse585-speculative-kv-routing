# 06 Measure-first validation of staging

This plan sets the order of work for deciding whether staging pays. It narrows [04_benchmarking.md](04_benchmarking.md) to the measurements that decide the result. The other plans still own their designs.

Three measured terms decide the result: P's recompute time for a missing prefix, inline interference at b = 16, and the offload resume cost. Controlled microbenchmarks measure them directly. An end-to-end replay mainly validates queueing and cache effects and is the most failure-prone run, so it runs only after the [decision gate](#decision-gate) passes.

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
- **Pre-flight.** Every pod must show `NV#` between its two GPUs in `nvidia-smi topo -m` before any worker starts. Otherwise terminate the pod.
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

1. Staging passes in recompute mode: at a measured point where `reactive` offloads, staged offload must cut median resume TTFT by more than three standard deviations of repeat noise. At b = 16, staging the missing 16k prefix before a 4k append reduced median resume TTFT by 548 ms across the pooled repeats. The repeat standard deviation was 51 ms. No measured pull cell met the calibrated offload cutoff.
2. BrowseComp-Plus passes the model criterion for predictive staging. It beats reactive both with and without handles. SWE-bench fails that criterion. Reactive with handles reduces modeled cost by 3.8% to 4.8%, so the SWE-bench comparison should measure the benefit and residency cost of handles.

## Next steps

The project no longer captures its own traces. Experiments replay the Azure GitHub Copilot coding-agent trace.

1. Run the [quick Copilot test](#quick-copilot-test) of `reactive` against `oracle`.
2. If staging shows a gain, run the full Vast.ai calibration, add the `upstream_offload` arm, repeat with a second seed, and convert more days of the trace before reporting an effect size. Consider Qwen3-4B or Qwen3-8B only if the 1.7B effect is real but small.
3. If P does not evict or staging shows no gain, stop the staging work. Lead the write-up with the comparison of `reactive` and `upstream_offload`, and report the staging result with the measured eviction rate.

## Quick Copilot test

This test decides, in one short instance rental, whether staging during the tool wait helps when P actually evicts. [The comparison design](#adaptive-routing-and-oracle-recompute-comparison) defines the trials and scoring. [The setup commands](../README.md#adaptive-routing-and-oracle-recompute-trials) cover conversion and launch.

### Setup

| Item | Choice |
|---|---|
| Hardware | A Vast.ai offer with four A100 SXM4 GPUs, 40 GB or 80 GB, NVLinked between every pair. P on GPU 0, decoders on GPUs 1 to 3. |
| Model | Qwen3-1.7B, as pinned, which keeps the existing calibration. A worker holds about 250,000 KV tokens on a 40 GB GPU and 626,624 on an 80 GB GPU, as measured on the 80 GB pod. |
| Workload | `data/traces/copilot-2026-06-02.jsonl`: 13,978 whole sessions from Tuesday 2026-06-02 at or under 40,960 tokens, waits capped at 60 s. SHA-256 `a49da37c12ec024896be493dd616eb595f48d3c74f40e34fbe85ebc57c5a6bd2`. |
| Load | Fill the decoders: 36 sessions in flight on 40 GB GPUs, 90 on 80 GB GPUs. The proxy assigns each new session to the decoder holding the least context, because a fixed rotation overloaded one decoder in the first trial. |
| Routing table | `thresholds_a100.yaml` from the 80 GB pod, if the transfer check below passes |
| Trials | `reactive`, then `oracle`, each 10 minutes with seed 0. `upstream_offload` is optional. |

**Topology.** Every GPU pair must show an `NV` link in `nvidia-smi topo -m`, as on an HGX board with direct links or NVSwitch. Vast.ai listings do not show the layout; their `nvlink` and `bw_nvlink` fields were identical on a machine whose GPUs formed two NVLink pairs joined only through the CPU sockets. On such a machine, two of the three decoders would pull KV across the sockets. Check the topology as soon as SSH works, and release the instance if any pair shows `SYS` or `NODE`.

**Load scales with capacity.** P becomes short of memory because it holds the prefixes of three decoders' sessions. When the decoders are full, those sessions need about three times P's capacity. Eviction depends on how fast P writes new tokens relative to its capacity, and that write rate grows with the number of sessions in flight. On 80 GB GPUs at 36 sessions, decoders stay under half full and the model predicts that P evicts on only 6% of offloaded resumes. That is close to the null A100 result. Scaling sessions with capacity, to 90, restores the 40 GB eviction rate. If a decoder preempts at 90, use 75.

On 80 GB GPUs the decoders run about 17 sessions in their batch, above the routing table's calibrated range of 16. The routing table's transfer and recompute costs still apply because the GPU, model and NVLink match the 80 GB pod where it was calibrated.

### Expected result

An offline model predicts the result. It replays each session with 45 ms per output token plus the capped waits, routes resumes as `reactive` does, and tracks P's copy of each prefix. It estimates eviction from P's token write rate and capacity. Applied with no eviction to the SWE-bench capture, the same model reproduced the null A100 result: a median missing prefix of 110 tokens, against 96 recovered live. The interval assumes each pair is half as informative as an independent sample, because resumes within a session are correlated.

| Quantity | 40 GB, 36 sessions | 80 GB, 90 sessions |
|---|---:|---:|
| Mean decoder batch | 7.0 | 17.5 |
| Decoder KV held by running requests | 64% | 63% |
| Session prefixes per decoder, as a share of its capacity | 106% | 106% |
| Resumes routed to P | 26% | 26% |
| Offloaded resumes per minute | 20 | 50 |
| Offloaded resumes where P evicted the prefix | 22% | 22% |
| P prefill on offloaded resumes, reactive to oracle | 278 to 153 ms | 278 to 153 ms |
| Scored pairs in minutes 3 to 10 | 140 | 350 |
| 95% interval on the mean saving | ±65 ms | ±41 ms |
| P busy with prefill | 9% | 23% |

At 20 ms per output token, sessions end sooner, so P writes faster. Eviction rises to 26%, the saving to 158 ms, and P load to 38% on 80 GB. The 80 GB setup gives the same expected saving with about 2.5 times the pairs, so it separates a 125 ms effect from zero more clearly. Both setups also overfill the decoders' prefix caches slightly, so some inline resumes recompute part of their prefix on D in both trials.

The eviction estimate is an approximation that has not been checked live. The live gain in resume TTFT also includes transfer and D queueing, so expect less than 125 ms.

### Workload choice

Appends are the tool results and user messages that each call adds to the prompt. The converter reads them from the dataset's prompt segments. The response re-sent by the client is not an append, because replay keeps the generated response in context. Under this rule, 25.5% of tool resumes append at least 1,024 tokens. `run_build` and `run_command_in_terminal` produce about 60% of the long appends whose tool wait covers a full-prefix recompute. `get_file` produces many long appends, but it returns in about 50 ms, too soon for staging.

The five weekdays are nearly identical. Each has 25% to 27% long resumes and about 19 to 20 offloaded resumes per minute at 36 sessions. The weekend days are weaker, with about 14 to 15 offloaded resumes per minute. 2026-06-02 has the most whole sessions under 40,960 tokens, so it is the workload.

Shards are not selected. Across 606 shards, the standard deviation of stageable resumes per minute is 1.3, close to the 1.1 resampling noise within one shard. Shard differences are mostly sampling noise. A 10-minute trial also uses about as many sessions as one shard holds, so choosing a high-scoring shard would replay the sessions that produced its score.

### Steps

| Step | Time | Output |
|---|---|---|
| 1. Rent the offer and check the topology. Copy the converted trace to the same path on the instance and check its SHA-256. | 10 min | Running instance with NVLink between every GPU pair |
| 2. Bootstrap, then start the workers once and confirm that P and D serve and transfer KV. | 40 min | Healthy workers |
| 3. Run the `transfer` microbenchmark and fit the link with `analysis.model.calibrate`. Write to a fresh output directory named for the instance. | 15 min | Transfer fit for this instance |
| 4. Run `reactive`, then check gates A and B. | 13 min | Reactive run and eviction share |
| 5. Run `oracle`, then check gate C. | 13 min | Oracle run and staging outcomes |
| 6. Run `analysis.compare`. Copy all run directories off the instance. | 10 min | Paired comparison |

The whole test takes about 1.5 to 2 hours of rental. Stop at the first failed gate.

### Gates

- **Transfer.** Fit the per-request overhead and rate from step 3. Reuse the 80 GB routing table only if both are within 25% of its fit: 40.5 ms per request and 59.5 GB/s. Otherwise, calibrate this instance before running trials.
- **A. Valid load.** During scoring, D reports no preemptions and peak KV usage stays below 0.95, and no request fails. If D saturates, rerun `reactive` at 30 sessions on 40 GB GPUs or 75 on 80 GB GPUs. vLLM's KV usage gauge counts only blocks held by running requests, not cached prefixes, so it cannot show whether P's cache is full. Gate B measures P's cache state directly.
- **B. Eviction.** On resumes routed to P in the `reactive` run, compare P's cached tokens with the resume's prefix. The model expects about 22% to miss at least 1,000 prefix tokens. Below 5%, staging has nothing to recover; skip `oracle` and record the result.
- **C. Staging works.** In the `oracle` run, at least 80% of dispatched stages finish as used, and few are skipped at the P in-flight cap.

### Result

The primary result is the paired difference in resume TTFT between `oracle` and `reactive` on resumes routed to P in both runs, with session-clustered bootstrap intervals from `analysis.compare`. Report the measured eviction share and the share of offloaded resumes that oracle staged alongside it.

- **Gain:** the interval excludes zero, and oracle is faster. Continue with step 2 of the next steps.
- **No gain:** the interval includes zero after gates A to C pass. Continue with step 3 of the next steps.
- **Borderline:** rerun both trials with seed 1 before deciding.

Archive the runs as a new folder under `results/`, with a README in the style of the [measure-first results](../results/measure-first-2026-12-05/README.md).

## Adaptive routing and oracle recompute comparison

The comparison replays Azure GitHub Copilot coding-agent sessions on the Vast.ai profile: four A100 SXM4 GPUs with one prefill and three decode workers, serving Qwen3-1.7B. P-to-D transfer stays enabled, but D does not export handles for reverse transfers. The handle-free SWE-bench trials in the [results folder](../results/measure-first-2026-12-05/README.md#handle-free-a100-comparison) found no oracle gain because P's 80 GB cache never evicted the prefix. When P serves three full decoders, it is expected to evict.

- Compare `upstream_offload` with `reactive` to measure adaptive routing against always-offloading prefill in a disaggregated vLLM setup.
- Compare `reactive` with `oracle` to measure the additional effect of starting prefill during the tool wait. Oracle may recompute tokens missing from P's local cache before the resume.

Each trial holds a fixed number of sessions in flight. Sessions are scheduled far faster than they finish, and the open-loop in-flight cap starts the next scheduled session when one ends. Replayed Copilot sessions last about seven minutes on average, so a fixed arrival rate would take more than ten minutes to reach steady load. With the cap, decode load is at its target within seconds. The trials therefore compare policies at a fixed occupancy, not a fixed demand. Paired per-turn latencies remain comparable, but session throughput and completion times differ between policies by design.

Each run lasts 10 minutes. The first three minutes are a warm-up while P absorbs the initial prompts. Score matched, completed resumes whose tools returned between the 3- and 10-minute marks in both trials, even if their sessions began during warm-up. Keep request and worker telemetry for the full replay. The `full_replay_load_by_minute` section of `analysis/summary.json` reports warm-up and scoring minutes separately.

Check P's eviction directly before reading the latency comparison. In the reactive trial, compare P's cached tokens on offloaded resumes with each resume's prefix. In the oracle trial, verify that staged prefixes were dispatched and used before eviction. If P keeps nearly the whole prefix, the trial cannot show a staging gain.

Count unfinished sessions separately from completed sessions. The [quick Copilot test](#quick-copilot-test) sets the order, load and decision gates for these trials. See [the setup commands](../README.md#adaptive-routing-and-oracle-recompute-trials).
