# 06 Measure-first validation of staging

This plan sets the order of work for deciding whether staging pays. It narrows [04_benchmarking.md](04_benchmarking.md) until its decision gate passes. The other plans still own their designs.

Three measured terms decide the result: P's recompute time for a missing prefix, inline interference at b = 16, and the offload resume cost. Controlled microbenchmarks measure them directly. An end-to-end replay mainly validates queueing and cache effects and is the most failure-prone run, so it runs only after the gate passes.

## Current results

The [results folder](../results/measure-first-2026-12-05/README.md) holds the data behind every number here, with full provenance. Full run outputs stay in the ignored `runs/` folder.

| Result | Data |
|---|---|
| Trace characterization | [predictor/](../results/measure-first-2026-12-05/predictor/) |
| Predictor accuracy on held-out halves | [predictor/report_summary.json](../results/measure-first-2026-12-05/predictor/report_summary.json) |
| Spec-model replay of held-out traces | [model/gap_summary.csv](../results/measure-first-2026-12-05/model/gap_summary.csv) |
| A100 pre-flight and calibration sweeps | [a100/](../results/measure-first-2026-12-05/a100/) |
| Calibrated parameters and replay | [model/a100_calibration.json](../results/measure-first-2026-12-05/model/a100_calibration.json), [model/gap_calibrated.csv](../results/measure-first-2026-12-05/model/gap_calibrated.csv) |

Findings:

- Long appends are 6% of SWE-bench turns and 15% of BrowseComp-Plus turns but 65% and 96% of appended tokens. Median tool wait is 0.15 s overall and 0.5 s to 1.3 s for long turns.
- Every accepted capture run combines into 100 distinct sessions per workload. With 25% training, 75 SWE-bench and 77 BrowseComp-Plus sessions remain for evaluation and replay. Against the 50% split on the same sessions, BrowseComp-Plus precision and recall stay above 0.9, and SWE-bench keeps its precision of about 0.33 while recall at b = 8 falls from 0.53 to 0.32.
- At b = 16 the SWE-bench predictor stages no turn under either split. Long outputs concentrate in `export`, `pip`, `grep`, `cat` and `ls`, whose long-output shares stay below 30%, while the staging condition requires `p_long` above 0.43. That threshold comes from the uncalibrated staging-waste coefficients.
- In the spec-model replay of 5,257 held-out turns, routing long appends wins on every setup. Reactive beats `decode_inline` by 21% to 82% and `upstream_offload` by 21% to 51%.
- Staging adds 4% to 11% over reactive on SWE-bench and under 1% on BrowseComp-Plus at the spec setups. BrowseComp-Plus keeps P nearly current because long `get_document` turns are frequent.
- On SWE-bench, short turns stay on D, so a long resume finds P missing about 15k tokens with no valid handle. P recomputes them, so staging's gain depends on P's recompute time against the tool wait. Link speed matters little.

## Platform

- **Hardware.** 2x A100 SXM4 80 GB on RunPod Secure Cloud. NVLink joins the GPUs, so KV moves without PCIe peer-to-peer.
- **Pre-flight.** Every pod must show `NV#` between its two GPUs in `nvidia-smi topo -m` and pass the data-checked link probe in both directions before any worker starts. Otherwise terminate the pod.
- **Storage.** Run with `paths.hf_home` on the container disk. Copy results off the pod after each sweep.

## Spec-model result

At the spec parameters, giving every `D` turn a handle beats staging on every fast-link setup, and staging adds little on top:

| SWE-bench, b = 16 | `predictive` over `reactive` | `reactive` with handles over `reactive` | `predictive` over `reactive`, both with handles |
|---|---|---|---|
| 1.7B, A100 SXM | 11.1% | 14.3% | 0.1% |
| 8B, H100 RDMA | 4.5% | 5.2% | 0.1% |

The model does not charge `D` for holding handle blocks, so this favors the variant. The calibration sweeps therefore measure a pulled missing prefix against a recomputed one under the same load, and the calibrated replay reports both policies.

## Calibration sweeps

All points use `--env runpod` with 5 repeats unless noted. The [microbenchmark grids](../bench/micro/grids.py) define the routes and capacity checks. `--only KEY=V1,V2` selects points.

| Sweep | Points | Measures |
|---|---|---|
| `resume` | b = 16, append in {1k, 4k}, every route, at (`m_h` = 1k, `m_r` in {4k, 16k}) and (`m_h` = 8k, `m_r` = 0) | Hidden recompute time (staged versus unstaged), the pulled-prefix cost that the handle variant pays, inline TTFT, and victim gaps under the same load |
| `interference` | b = 16, append in {4k, 8k, 16k} | Inline victim slowdown for SWE-sized long appends |
| `prefill` | Full grid | P's achieved prefill throughput and attention term |
| `transfer` | Full grid, 10 repeats | Link cost for the handle variant and offload resumes |

## A100 measurements

Resume TTFT medians at b = 16, with ranges where they matter:

| Missing prefix | Append | `inline` | `pull_on_return` (unstaged) | Staged | Staged warm-up |
|---|---|---|---|---|---|
| 8k pullable | 1k | 90 ms | 276 ms (262 to 487) | 183 ms (`pull`) | 77 ms pull |
| 4k recomputed | 1k | 74 ms | 274 ms | 145 ms (`recompute`) | 153 ms |
| 4k recomputed | 4k | 188 ms | 394 ms | 323 ms (`recompute`) | 160 ms |
| 16k recomputed | 1k | 130 ms | 771 ms | 255 ms (`recompute`) | 598 ms |
| 16k recomputed | 4k | 299 ms | 969 ms | Not run | 598 ms |

Every staged run had its prefix ready before the tool returned, and P reused it. Recomputing 8k took 239 ms against 77 ms to pull it.

Inline interference at b = 16, with a no-append decode gap of 8.7 ms:

| Append | Append TTFT | Victim token gap |
|---|---|---|
| 4k | 138 ms | 20.6 ms |
| 8k | 277 ms | 28.3 ms |
| 16k | 630 ms | 42 ms |

## Calibrated model

`analysis/model/calibrate.py` fits these A100 parameters:

- `eta_p` 0.63.
- Iteration overhead 2.25 ms.
- Effective memory bandwidth 1.9 TB/s.
- Link 12.4 GB/s with 0.9 ms per transfer.
- Offload round trip 64 ms.

The link rate comes from one 8k pull that includes request time, so it is unresolved.

Held-out unstaged offload costs fall within -9% to +20%. Staged recompute warm-ups run 15% to 29% longer than modeled because of client request time. The replay delays every warm-up launch by 50 ms.

Calibrated replay of the held-out turns, gain over `reactive` in total resume and victim cost:

| Workload, b = 16 | `predictive` | `reactive` with handles | `predictive` with handles over `reactive` with handles |
|---|---|---|---|
| SWE-bench, link 12.4 GB/s | 4.6% | 2.8% | 2.3% |
| SWE-bench, link 25 GB/s | 4.8% | 6.3% | 1.5% |
| BrowseComp-Plus, link 12.4 GB/s | 26.9% | 28.0% | 0.5% |
| BrowseComp-Plus, link 25 GB/s | 0.7% | 0.6% | 0.3% |

Routing long appends beats `upstream_offload` by 46% to 81% at every point. On SWE-bench, staging's gain is about 0.2 s per session. The BrowseComp-Plus staging and handle gains depend on the link rate. Between 12.4 and 25 GB/s, `reactive` switches long BrowseComp-Plus appends between D and P, which changes the prefix P is missing.

## Handle-on-every-turn variant

A direct `D` request can return a handle covering the whole context when it carries placeholder transfer parameters ([vLLM 0.34 behavior](03_policies.md#d-handle-ownership)). With such handles, a long resume's missing prefix becomes a pull instead of a recompute. This strengthens `reactive` and shrinks staging's gain, at the cost of D holding blocks for each turn until the handle is used or expires. The model replay reports policies with and without this variant through `gap.replay(..., inline_handles=True)` in `analysis/model/gap.py`.

## Decision gate for step 4

Run the end-to-end replay only if both hold:

1. At the `resume` points, staged offload beats unstaged offload by more than the spread across repeats. This holds at every measured cell.
2. The calibrated replay predicts that `predictive` beats `reactive` on SWE-bench by a clear margin, and that the margin survives the handle-on-every-turn variant of reactive. If only the handle variant wins, step 4 compares `reactive` with and without handles instead. This awaits the measured link rate.

Otherwise report the calibrated model result, the measurements, and the conditions under which staging would pay.

## Next steps

In order. Each step states what it decides.

1. **Promote the replay drivers into `analysis/model/` with tests.** The trace export, the spec replay across setups and the calibrated replay are archived in `results/measure-first-2026-12-05/scripts/`. Rewrite them as a tested module that regenerates every replay number from `model/eval_turns.json`.
2. **Measure the vLLM KV transfer rate and its effect on D's decodes on the A100.** Use one short pod with the pre-flight above. Run `bench.micro transfer` at 4k, 16k and 39k tokens in both directions, `transfer --victims` at b = 16, and the 16k-recompute, 4k-append staged `resume` cell, each with 3 repeats. The link rate decides the BrowseComp-Plus outcome, which swings from 27% to under 1% between 12.4 and 25 GB/s. The transfer slowdown sets the staging-waste coefficient behind the SWE-bench threshold.
3. **Fit the transfer slowdown in `calibrate.py`** from the victim gaps during transfers, so the staging condition uses measured waste. Then rerun the predictor evaluation with the calibrated table.
4. **Evaluate finer SWE-bench command keys offline** if SWE-bench still stages nothing at b = 16. Candidates are `pip install`, `grep -r`, `ls -R` and the command after `export ... &&`. These use command arguments, which [plan 03](03_policies.md#category-key) currently excludes, so adopt them only with the project team's agreement.
5. **Recalibrate and rerun the replay** on the 25% split's held-out sessions with the measured parameters, then apply the [decision gate](#decision-gate-for-step-4). No GPU.
6. **If the gate passes, build the load harness and run the end-to-end replay** on one A100 pod. Every held-out session arrives once on a Poisson schedule at a rate confirmed to hold about 16 decodes on D, with no background copies, so the online predictor never sees a session twice. The run fails automatically if decode load drifts, queues grow, or D preempts. Compare `decode_inline`, `reactive` and `predictive` on SWE-bench at least, and add `reactive` with handles after the proxy implements them (step 7).
7. **If handles stay competitive, implement them in the proxy.** Direct `D` requests carry placeholder transfer parameters so D returns a handle every turn. Measure D's extra KV held by these handles under load, which the model does not charge.
8. **Write up.** Lead with the routing result, which holds at every setup. Report staging and handles as conditional gains with the measured terms behind them. State the caveats: synthetic token content at real lengths, fast local tools with short waits, the 1.7B model, and NVLink between the GPUs.

Smaller follow-ups:

- Add a unit test for `calibrate.py` with a synthetic CSV whose parameters it must recover.
- Shorten the `resume` microbenchmark's wait for prefix-cache resets between repeats, about 30 s per repeat, before any larger sweep.
