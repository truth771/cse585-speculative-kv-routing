# Copilot quick test on Vast.ai, 2026-12-05

These files back the setup of the [quick Copilot test](../../plan/06_measure_first.md#quick-copilot-test) on one Vast.ai instance. They hold the topology, link, bring-up and transfer measurements, and the routing table refit for this machine. Directory names follow the `runs/` layout that the gates and calibration read. Worker logs stay on the instance.

## Instance

| Item | Value |
|---|---|
| Offer, instance | 62376178, 64320760 |
| Machine, host | 154942, 554156 (Massachusetts) |
| Server | Gigabyte G262 (motherboard MZ62-HD5-00), HGX A100 4-GPU board, two AMD EPYC 7532 sockets |
| GPUs | 4x A100-SXM4-40GB, driver 580.178.04 |
| NVLink | `NV4` between every GPU pair. All 12 links per GPU active at 25 GB/s, no link errors on GPU 0. GPUs 0 and 1 attach to NUMA node 0, GPUs 2 and 3 to node 1. |
| Image | `vastai/base-image@sha256:16467fe13178efe3f17b0925a1e0f31afdfda572da8d6ce5d9d7f4602b27578e` |
| Code | Commit `c6b454a`, shipped as a git bundle |
| KV capacity per worker | 292,304 tokens (Qwen3-1.7B, `gpu-memory-utilization` 0.90) |

`env-vastai-64320760/` records packages, GPUs and topology from bootstrap.

## Contents

| Path | What it holds | Produced by |
|---|---|---|
| `micro/vastai-a100-40gb/link/` | Data-checked CUDA peer copy between GPUs 0 and 1 in both directions | `bench.link_probe --env vastai` |
| `vastai/gates/bringup.json` | Bring-up verdict: NIXL KV transfers in both directions between P and each decoder, and P/D output matching the single-server reference | `bench.gates bringup --env vastai` |
| `gates/bringup-20261206-004424/` | Bring-up environment record and correctness references | `bench.gates bringup` |
| `micro/vastai-a100-40gb/transfer/` | Unloaded P-D transfers at 64, 4,096 and 16,384 tokens, 3 repeats each, both directions | `bench.micro transfer --env vastai --only n_tokens=64,4096,16384 --repeats 3` |
| `vastai/gates/link.json` | Link gate verdict | `bench.gates link --env vastai` |
| `vastai/model/calibration.json` | A100 calibration with the transfer terms and P capacity refit for this machine | [`scripts/refit_link.py`](scripts/refit_link.py) |
| `vastai/model/thresholds.yaml` | Routing table used by the trials on this machine | `analysis.model.thresholds --calibration vastai/model/calibration.json` |

## Results

- **Bring-up passed.** NIXL moved KV between P and all three decoders in both directions, and P/D output matched the single-server reference.
- **Peer copy.** The probe verified data in both directions between GPUs 0 and 1 and peaked at 93.9 GB/s, consistent with four NVLink links per pair.
- **Transfer cost.** The NIXL copy for 16,384 tokens (1.88 GB) took 21 ms in each direction, about 90 GB/s. Whole transfer requests, which add the connector handshake, fit 62.1 ms plus 42.3 GB/s. The 80 GB pod fit 40.5 ms plus 59.5 GB/s, so overhead is 1.53 times and rate 0.71 times the pod's values. Both fall outside plan 06's 25% tolerance.
- **Link gate failed.** The 64-token points vary by more than the gate's 10% limit. With 3 repeats, the first repeat of each direction includes a one-time handshake of about 0.19 s, against about 0.025 s afterwards. The full sweep uses 10 repeats at 64 tokens for this reason. The gate lists `tcp` as the UCX transport for both workers. The measured copy rate of about 90 GB/s rules out TCP for the KV data, so the label likely reflects UCX's connection setup.

## Routing table refit

The routing table weighs the cost of moving KV from P to D, so it must match the machine. The GPU model, serving model and vLLM version match the 80 GB pod, so the prefill, decode and round-trip terms of `results/measure-first-2026-12-05/model/a100_calibration_v2.json` carry over. `scripts/refit_link.py` refits only the transfer overhead and link rate with `analysis.model.calibrate.fit_link` on this transfer sweep, and sets P's capacity to the measured 292,304 tokens. Run it from the repository root on the instance, with the repository on `PYTHONPATH`, and pass the capacity as its argument.

## Load

Workers hold 292,304 tokens instead of the 250,000 assumed in plan 06, so the trials run 42 sessions in flight instead of 36. That keeps decoder occupancy and P's write rate relative to its capacity at the planned levels.

## Trials at 42 sessions with round-robin decoders

`trials-c42-round-robin/` holds the summaries of the first `reactive` and `oracle` runs: 42 sessions in flight, seed 0, the refit routing table, and commit `c6b454a`, which assigned new sessions to decoders in a fixed rotation. Full run directories are kept locally under `runs/reactive-oracle/copilot/vastai-c42/`. [`scripts/paired.py`](scripts/paired.py) produced `paired.txt` from them.

| Gate | Result |
|---|---|
| A. Valid load | Failed. D reached 99.8% KV with 2 preemptions in `reactive` and 99.98% with 4 in `oracle`, while D3 averaged 17% KV. Sessions on D lasted twice as long as on D3, and the rotation kept sending D a third of new sessions, so D held about twice as many open sessions. |
| B. Eviction | Passed. On P-routed resumes scored in minutes 3 to 10, 26% lacked at least 1,000 prefix tokens on P, by the proxy's record of P's cached tokens. |
| C. Staging works | Passed. 196 of 207 dispatched stages were used. |

Paired results cover 70 resumes from 38 sessions that both runs sent to P, with tool returns in minutes 3 to 10. Intervals are 95% and resample sessions.

| Metric | `reactive` | `oracle` | Paired difference, median | Paired difference, mean |
|---|---:|---:|---:|---:|
| P prefill time | p50 387 ms, mean 541 ms | p50 340 ms, mean 481 ms | −34 ms [−48, −22] | −60 ms [−145, +12] |
| Resume TTFT | p50 1,729 ms, mean 3,476 ms | p50 1,500 ms, mean 3,385 ms | −43 ms [−344, +52] | −91 ms [−749, +489] |

Staging shortened P's prefill on staged resumes, whose missing prefix had a median of 482 tokens. The TTFT difference is not resolved because queueing on the overloaded decoder dominated offloaded resume TTFT. `analysis.compare` excludes runs that fail the capacity check, so it reported no comparison for this pair. `oracle` also sent more scored resumes to P, 109 against 81, because a staged prefix lets the routing table use its lower offload cutoff.

## Trials at 50 sessions with least-context decoders

`trials-c50-balanced/` holds the summaries of the second `reactive` and `oracle` runs: 50 sessions in flight, seed 0, the refit routing table, and commit `eafe7ae`, which assigns each new session to the decoder holding the least context. Full run directories are kept locally under `runs/reactive-oracle/copilot/vastai-c50/`.

| Gate | `reactive` | `oracle` |
|---|---|---|
| A. Valid load | Decoders averaged 72%, 60% and 57% KV. D peaked at 100% with 2 preemptions. | Decoders averaged 62%, 68% and 61% KV, peaks below 1.0, no preemptions. |
| B. Eviction | 24% of scored P-routed resumes lacked at least 1,000 prefix tokens on P. | Not applicable |
| C. Staging works | Not applicable | 341 of 358 dispatched stages were used. |

Paired results cover 134 resumes from 66 sessions that both runs sent to P. Only 34% of the pairs ran on the same decoder in both runs, because assignment now depends on timing.

| Metric | `reactive` | `oracle` | Paired difference, median | Paired difference, mean |
|---|---:|---:|---:|---:|
| P prefill time | p50 335 ms, mean 589 ms | p50 448 ms, mean 721 ms | −3 ms [−16, +11] | +133 ms [+4, +259] |
| Resume TTFT | p50 740 ms, mean 1,216 ms | p50 1,050 ms, mean 1,497 ms | +62 ms [+14, +216] | +281 ms [−29, +574] |

Oracle was slower. Staging did recover the prefix: on the 120 staged pairs, P's uncached prefix at resume fell from a median of 571 tokens to 9, and from a mean of 5,145 to 2,863. Two costs outweighed that:

- **Waiting for staging.** A staged resume waits until its warm-up finishes. 58 of the 120 staged resumes waited, adding 203 ms on average across all of them. The proxy waits unconditionally in `_settle_staging`, even when recomputing the prefix at resume would finish sooner.
- **Contention on P.** Oracle sent more work to P: 549 P-routed requests against 466, plus the warm-ups. P has no priority between resumes and warm-ups, so resumes queued behind warm-ups. On staged pairs, the P phase took 400 ms at the median against 314 ms in `reactive`, although P had fewer tokens to compute.

The first trial pair ran with less P load (42 sessions, an overloaded decoder slowing session turnover), so these costs did not dominate there.

## Trials at 50 sessions with bounded wait and P priority

`trials-c50-bounded-priority/` holds the summaries of the third `reactive` and `oracle` runs: 50 sessions in flight, seed 0, commit `fb13b5f`, `--scheduling-policy priority` on P in both arms, `staging.warmup_priority=1` (resumes run at default priority 0), and bounded resume waits in `_settle_staging`. Full run directories are kept locally under `runs/reactive-oracle/copilot/vastai-c50-bounded-priority/`.

| Gate | `reactive` | `oracle` |
|---|---|---|
| A. Valid load | Passed (`capacity_ok: true`). Mean decoder KV 59.3%, peak 99.7%, 0 preemptions. | Failed. Mean decoder KV 57.4%, peak 99.9%, 3 preemptions. |
| B. Eviction | 52 of 145 (35.9%) scored P-routed resumes lacked at least 1,000 prefix tokens on P. | Not applicable |
| C. Staging works | Not applicable | 146 used, 135 fallback (timed out), 49 unused, 10 abandoned (340 dispatched). |

Paired results cover 126 resumes from 56 sessions that both runs sent to P (43% on the same decoder in both runs):

| Metric | `reactive` | `oracle` | Paired difference, median | Paired difference, mean |
|---|---:|---:|---:|---:|
| P prefill time | p50 381 ms, mean 559 ms | p50 412 ms, mean 678 ms | +7 ms [−5, +28] | +119 ms [−5, +238] |
| Resume TTFT | p50 704 ms, mean 1,013 ms | p50 821 ms, mean 1,194 ms | +34 ms [+2, +112] | +181 ms [−12, +379] |

Breakdown by staging outcome across the 126 pairs:

| Subset | Pairs | `late_wait_s` mean | P prefill diff (p50 / mean) | TTFT diff (p50 / mean) |
|---|---:|---:|---:|---:|
| `Pstaged>D` (warm-up settled in time) | 58 | 0.5 ms | −15 ms / +26 ms | −4 ms / −34 ms |
| `P>D` (`warmup_late`, timed out) | 55 | 33.0 ms | +29 ms / +163 ms | +101 ms / +353 ms |
| `P>D` (not staged) | 13 | 0.0 ms | +48 ms / +346 ms | +157 ms / +412 ms |

The regression shrank (TTFT diff fell from +62 ms median / +281 ms mean to +34 ms / +181 ms), and settled warm-ups (`Pstaged>D`) were slightly faster than `reactive` (−4 ms median, −34 ms mean). However, `oracle` still lost overall for two reasons:

- **Timed-out warm-ups kept running on P.** Bounded wait cut waiter delay from 419 ms to 33 ms, but abandoned warm-ups were not cancelled on P. 135 timed-out warm-ups kept executing concurrently with their fallback resumes, adding 786k wasted compute tokens and saturating P.
- **vLLM priority scheduling does not preempt running warm-ups.** Once a warm-up enters P's running batch, a higher-priority resume still shares or waits behind its chunked prefill, slowing even the 13 unstaged `P>D` turns (+346 ms mean P phase).

## Trials at 50 sessions with idle-only warm-ups, overhead floor, and cancel-on-timeout

`trials-c50-idle-cancel/` holds the summary of the fourth `oracle` run (commit `5971a61`, 50 sessions in flight, seed 0), paired against the clean `reactive` run from `trials-c50-bounded-priority/` (`20261206-020630-pd-reactive-ls1-s0`, `capacity_ok: true`, 0 preemptions, identical `--scheduling-policy priority` on P). Three settings eliminated P contention:

- `staging.warmup_overhead_s=0.15` (skips short tool waits below P's fixed warm-up floor).
- `staging.p_inflight_cap=1` (admits warm-ups only when P has 0 in-flight requests).
- Cancel timed-out warm-ups (`WARMUP_LATE`) on P so they do not run alongside their fallback resumes.

| Gate | `reactive` (reused) | `oracle` |
|---|---|---|
| A. Valid load | Passed (`capacity_ok: true`). Mean decoder KV 59.3%, peak 99.7%, 0 preemptions. | Failed. Mean decoder KV 58.5%, peak 100.0%, 3 preemptions. |
| B. Eviction | 52 of 145 (35.9%) scored P-routed resumes lacked at least 1,000 prefix tokens on P. | Not applicable |
| C. Staging works | Not applicable | 106 used, 2 fallback, 8 unused, 6 abandoned (122 dispatched; wasted compute fell 77% from 786k to 179k tokens). |

Paired results cover 137 resumes from 64 sessions that both runs sent to P (50% on the same decoder in both runs):

| Metric | `reactive` | `oracle` | Paired difference, median | Paired difference, mean |
|---|---:|---:|---:|---:|
| P prefill time | p50 372 ms, mean 559 ms | p50 362 ms, mean 534 ms | −2 ms [−23, +16] | −25 ms [−104, +57] |
| Resume TTFT | p50 708 ms, mean 1,025 ms | p50 701 ms, mean 1,024 ms | −1 ms [−17, +28] | −1 ms [−163, +181] |

Breakdown by staging outcome across the 137 pairs:

| Subset | Pairs | `late_wait_s` mean | P prefill diff (p50 / mean) | TTFT diff (p50 / mean) |
|---|---:|---:|---:|---:|
| `Pstaged>D` (warm-up settled in time) | 45 | 0.0 ms | −25 ms / −84 ms | −7 ms / −119 ms |
| `P>D` (`warmup_late`, timed out) | 1 | 56.4 ms | −382 ms / −382 ms | +1,290 ms / +1,290 ms |
| `P>D` (not staged) | 91 | 0.0 ms | +3 ms / +9 ms | −1 ms / +43 ms |

All P-contention regression is gone: unstaged `P>D` turns match `reactive` (+3 ms median / +9 ms mean P phase, down from +48 ms / +346 ms), timed-out fallbacks dropped from 135 to 2, and settled staged turns (`Pstaged>D`, 45 pairs) are faster on both P prefill (−25 ms median / −84 ms mean) and TTFT (−7 ms median / −119 ms mean). Across all 137 pairs, the overall TTFT difference is essentially flat because only a third of pairs were staged and 1.7B's median missing prefix (~300 tokens) is small relative to decoder queueing noise (3 preemptions in `oracle`).
