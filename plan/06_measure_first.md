# 06 Measure-first validation of staging

This plan sets the current order of work for deciding whether staging pays. It narrows [04_benchmarking.md](04_benchmarking.md) until its decision gate passes. The other plans still own their designs.

## Status

| Step | State | Output |
|---|---|---|
| Trace characterization | Done | `runs/predictor_eval/` |
| Predictor accuracy on held-out halves | Done | `runs/predictor_eval/part1/report.json` |
| Spec-model replay of held-out traces | Done | `runs/model_project/gap_summary.csv` |
| Handle-on-every-turn variant in the model | Done | `gap.replay(..., inline_handles=True)` |
| Step 1: pre-flight on one A100 SXM pod | Done: `NV12`, NIXL read 110 GB/s with correct data | `runs/a100-calib-2026-12-05/runs/micro/a100/preflight/` |
| Step 2: calibration sweeps on the same pod | Done, with the deviations below | `runs/a100-calib-2026-12-05/runs/micro/a100/` |
| Step 3: calibrated replay | Done; link rate unresolved | `analysis/model/calibrate.py`, `runs/model_project/a100_calibration.json`, `runs/model_project/gap_calibrated.csv` |
| Step 4: end-to-end replay under the 04 load design | Only if the gate passes | Plan 04 |

## Why this order

- The spec-model replay of 5,257 held-out turns finds that routing long appends wins on every setup. Reactive beats `decode_inline` by 21% to 82% and `upstream_offload` by 21% to 51%.
- Staging adds 4% to 11% over reactive on SWE-bench and under 1% on BrowseComp-Plus at the same setups. BrowseComp-Plus keeps P nearly current because long `get_document` turns are frequent.
- On SWE-bench, short turns stay on D, so a long resume finds P missing about 15k tokens with no valid handle. P recomputes them, so staging's gain depends on P's recompute time against the tool wait. Link speed matters little.
- Three measured terms decide the result: P's recompute time for a missing prefix, inline interference at b = 16, and the offload resume cost. Controlled microbenchmarks measure them directly. An end-to-end replay mainly validates queueing and cache effects and is the most failure-prone run.

## Spec-model result with the handle variant

At the spec parameters, giving every `D` turn a handle beats staging on every fast-link setup, and staging adds little on top:

| SWE-bench, b = 16 | `predictive` over `reactive` | `reactive` with handles over `reactive` | `predictive` over `reactive`, both with handles |
|---|---|---|---|
| 1.7B, A100 SXM | 11.1% | 14.3% | 0.1% |
| 1.7B, A40 PCIe 25 GB/s | 3.9% | 5.8% | 0.2% |
| 8B, H100 RDMA | 4.5% | 5.2% | 0.1% |

The model does not charge `D` for holding handle blocks, so this favors the variant. Step 2 therefore measures a pulled missing prefix against a recomputed one under the same load, and step 3 reports both policies.

## Platform

- **Hardware.** 2x A100 SXM 80GB on RunPod Secure Cloud. NVLink joins every GPU pair on the HGX board, so KV moves without PCIe peer-to-peer.
- **Excluded.** RunPod A40 pairs lose or hang PCIe peer-to-peer copies under the hosts' IOMMU settings. Their TCP fallback makes offload itself unprofitable. Their results stay in `runs/a40-tcp-fallback-2026-12-05/` as a labeled baseline only.
- **Pre-flight.** Every pod must show `NV#` between its two GPUs and pass the data-checked link probe in both directions before any worker starts.

## Step 2 points

All points use `--env runpod` with `paths.hf_home` on the container disk and 5 repeats unless noted. The [microbenchmark grids](../bench/micro/grids.py) define the routes and capacity checks.

| Sweep | Points | Measures |
|---|---|---|
| `resume` | b = 16, append in {1k, 4k}, every route, at (`m_h` = 1k, `m_r` in {4k, 16k}) and (`m_h` = 8k, `m_r` = 0) | Hidden recompute time (staged versus unstaged), the pulled-prefix cost that the handle variant pays, inline TTFT, and victim gaps under the same load |
| `interference` | b = 16, append in {4k, 8k, 16k} | Inline victim slowdown for SWE-sized long appends |
| `prefill` | Full grid | P's achieved prefill throughput and attention term |
| `transfer` | Full grid, 10 repeats | Link cost for the handle variant and offload resumes |

## Time budget

The pod run must finish within 90 minutes. Each sweep starts its own workers, about 3 minutes each.

| Phase | Estimate | Hard limit |
|---|---|---|
| Boot, setup on container disk, pre-flight | 6 min | 12 min |
| `resume`, 24 points | 35 min | 42 min |
| `interference`, 3 points | 7 min | 10 min |
| `prefill`, 15 points | 6 min | 9 min |
| `transfer`, 7 points | 7 min | 9 min |
| Total | about 61 min | 82 min; the pod deletes itself at 95 min |

Sweeps run in that order, so the decisive `resume` data arrive first. Results are copied off the pod after each sweep.

## Step 2 as run

The pod ran for 38 minutes. Two sweeps deviated from the plan:

- **`resume`.** Five repeats took about 2.5 minutes per point, mostly waiting for prefix-cache resets between repeats, which would have overrun the budget. The 8k pullable cell ran all routes with 5 repeats. The 4k and 16k recompute cells ran `inline`, `pull_on_return` and staged `recompute` with 3 repeats. The 8k cell with a 4k append and staged `pull` at the recompute cells were dropped.
- **`transfer`.** It reached its 8-minute limit after the 64-token point. The 8k staged `pull` warm-ups in `resume` supply the pull cost instead: 77 ms median for 8,192 tokens at b = 16.

## Step 3 result

`analysis/model/calibrate.py` fits the A100 parameters: `eta_p` 0.63, iteration overhead 2.25 ms, effective memory bandwidth 1.9 TB/s, link 12.4 GB/s with 0.9 ms per transfer, and a 64 ms offload round trip. Held-out unstaged offload costs fall within -9% to +20%. Staged recompute warm-ups run 15% to 29% longer than modeled because of client request time, so the replay delays every warm-up launch by 50 ms.

Calibrated replay of the held-out turns, gain over `reactive` in total resume and victim cost:

| Workload, b = 16 | `predictive` | `reactive` with handles | `predictive` with handles over `reactive` with handles |
|---|---|---|---|
| SWE-bench, link 12.4 GB/s | 4.6% | 2.8% | 2.3% |
| SWE-bench, link 25 GB/s | 4.8% | 6.3% | 1.5% |
| BrowseComp-Plus, link 12.4 GB/s | 26.9% | 28.0% | 0.5% |
| BrowseComp-Plus, link 25 GB/s | 0.7% | 0.6% | 0.3% |

Routing long appends beats `upstream_offload` by 46% to 81% at every point. The BrowseComp-Plus staging and handle gains depend on the link rate. Between 12.4 and 25 GB/s, `reactive` switches long BrowseComp-Plus appends between D and P, which changes the prefix P is missing. The 12.4 GB/s value comes from one 8k pull that includes request time, because the `transfer` sweep timed out. The vLLM transfer rate must be measured before step 4.

## Decision gate for step 4

Run the end-to-end replay only if both hold:

1. At the `resume` points, staged offload beats unstaged offload by more than the spread across repeats.
2. The calibrated replay predicts that `predictive` beats `reactive` on SWE-bench by a clear margin, and that the margin survives the handle-on-every-turn variant of reactive. If only the handle variant wins, step 4 compares `reactive` with and without handles instead.

Otherwise report the calibrated model result, the measurements, and the conditions under which staging would pay.

## Handle-on-every-turn variant

A direct `D` request can return a handle covering the whole context when it carries placeholder transfer parameters ([vLLM 0.34 behavior](03_policies.md#d-handle-ownership)). With such handles, a long resume's missing prefix becomes a pull instead of a recompute. This strengthens `reactive` and shrinks staging's gain, at the cost of D holding blocks for each turn until the handle is used or expires. The model replay reports policies with and without this variant.
