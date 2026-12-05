# 06 Measure-first validation of staging

This plan sets the current order of work for deciding whether staging pays. It narrows [04_benchmarking.md](04_benchmarking.md) until its decision gate passes. The other plans still own their designs.

## Done

| Step | Result | Output |
|---|---|---|
| Trace characterization | Long appends are 6% of SWE-bench turns and 15% of BrowseComp-Plus turns but 65% and 96% of appended tokens. Median tool wait is 0.15 s overall and 0.5 s to 1.3 s for long turns. | `results/measure-first-2026-12-05/predictor/` |
| Predictor accuracy on held-out halves | BrowseComp-Plus in-domain precision and recall 1.0. SWE-bench in-domain precision 0.54 to 0.67 and recall 0.63 at b = 4 to 8, falling to 0.25 and 0.21 at b = 16. | `results/measure-first-2026-12-05/predictor/report_summary.json` |
| Spec-model replay of held-out traces | See [Spec-model result](#spec-model-result) | `results/measure-first-2026-12-05/model/gap_summary.csv` |
| Handle-on-every-turn variant in the model | `gap.replay(..., inline_handles=True)` | `analysis/model/gap.py` |
| Step 1: pre-flight on one A100 SXM pod | `NV12` between the GPUs; NIXL read of 256 MB at 110 GB/s with correct data | `results/measure-first-2026-12-05/a100/preflight/` |
| Step 2: calibration sweeps | See [A100 measurements](#a100-measurements) and [Step 2 as run](#step-2-as-run) | `results/measure-first-2026-12-05/a100/` |
| Step 3: calibrated replay | See [Step 3 result](#step-3-result). The link rate is unresolved. | `analysis/model/calibrate.py`, `results/measure-first-2026-12-05/model/a100_calibration.json`, `results/measure-first-2026-12-05/model/gap_calibrated.csv` |
| Platform investigation | RunPod A40 pairs cannot run P/D transfers correctly; see [Platform](#platform) | `results/measure-first-2026-12-05/a40-p2p-fault/`, `results/measure-first-2026-12-05/a40-tcp-baseline/` |

The A100 pod ran for 38 minutes. [The results folder](../results/measure-first-2026-12-05/README.md) holds the data behind every number here; full run outputs stay in the ignored `runs/` folder.

## Next

In order. Each step states what it decides.

1. **Promote the replay drivers into `analysis/model/`.** The session versions of the trace export, the spec replay across setups and the calibrated replay are archived in `results/measure-first-2026-12-05/scripts/` exactly as they ran. Rewrite them as a tested module that regenerates every replay number from `model/eval_turns.json`.
2. **Measure the vLLM KV transfer rate on the A100.** One pod, about 15 minutes, about $1.50. Run `bench.micro transfer` at 4k, 16k and 39k tokens in both directions with 3 repeats, after the same pre-flight. The 12.4 GB/s in use comes from one 8k pull that includes request time. It decides the BrowseComp-Plus result, which swings from 27% to under 1% between 12.4 and 25 GB/s.
3. **Recalibrate and rerun the replay** with the measured link rate, then apply the [decision gate](#decision-gate-for-step-4). No GPU.
4. **If the gate passes, run step 4** on one A100 pod: SWE-bench at the b = 16 load point under the plan 04 load design, comparing `decode_inline`, `reactive` and `predictive` on the same tagged sessions. Add `reactive` with handles only after the proxy implements it (step 5). Budget about 2 to 3 hours.
5. **If handles stay competitive, implement them in the proxy.** Direct `D` requests would carry placeholder transfer parameters so D returns a handle every turn. Measure D's extra KV held by these handles under load, which the model does not charge.
6. **Write up.** Lead with the routing result, which holds at every setup. Report staging and handles as conditional gains with the measured terms behind them. State the caveats: synthetic token content at real lengths, fast local tools with short waits, the 1.7B model, NVLink A100s in place of the planned PCIe A40s, and the A40 TCP results as a labeled baseline only.

Smaller follow-ups:

- `calibrate.py` has no unit test; add one with a synthetic CSV whose parameters it must recover.
- `deploy/runpod/guard.py` still allows only A40s and requires a network volume. The A100 pods were created directly without a volume. Update the guard if it stays in use.
- The `resume` microbenchmark spends about 30 s per repeat waiting for prefix-cache resets. Shorten that wait before any larger sweep.

## Why this order

- The spec-model replay of 5,257 held-out turns finds that routing long appends wins on every setup. Reactive beats `decode_inline` by 21% to 82% and `upstream_offload` by 21% to 51%.
- Staging adds 4% to 11% over reactive on SWE-bench and under 1% on BrowseComp-Plus at the same setups. BrowseComp-Plus keeps P nearly current because long `get_document` turns are frequent.
- On SWE-bench, short turns stay on D, so a long resume finds P missing about 15k tokens with no valid handle. P recomputes them, so staging's gain depends on P's recompute time against the tool wait. Link speed matters little.
- Three measured terms decide the result: P's recompute time for a missing prefix, inline interference at b = 16, and the offload resume cost. Controlled microbenchmarks measure them directly. An end-to-end replay mainly validates queueing and cache effects and is the most failure-prone run.

## Spec-model result

At the spec parameters, giving every `D` turn a handle beats staging on every fast-link setup, and staging adds little on top:

| SWE-bench, b = 16 | `predictive` over `reactive` | `reactive` with handles over `reactive` | `predictive` over `reactive`, both with handles |
|---|---|---|---|
| 1.7B, A100 SXM | 11.1% | 14.3% | 0.1% |
| 1.7B, A40 PCIe 25 GB/s | 3.9% | 5.8% | 0.2% |
| 8B, H100 RDMA | 4.5% | 5.2% | 0.1% |

The model does not charge `D` for holding handle blocks, so this favors the variant. Step 2 therefore measures a pulled missing prefix against a recomputed one under the same load, and step 3 reports both policies.

## Platform

- **Hardware.** 2x A100 SXM 80GB on RunPod Secure Cloud. NVLink joins every GPU pair on the HGX board, so KV moves without PCIe peer-to-peer.
- **Excluded.** On three RunPod A40 hosts, the driver reported peer access, but raw CUDA peer writes lost data in one direction and peer reads hung and left a GPU unusable. The hosts run the IOMMU in translated mode with `DmaRemapPeerMmio=1`. vLLM's host-buffer mode cannot serve D-to-P pulls, and the TCP fallback makes offload itself unprofitable. The A40 TCP results stay in `results/measure-first-2026-12-05/a40-tcp-baseline/` as a labeled baseline only.
- **Pre-flight.** Every pod must show `NV#` between its two GPUs and pass the data-checked link probe in both directions before any worker starts.

## Step 2 points

All points use `--env runpod` with `paths.hf_home` on the container disk and 5 repeats unless noted. The [microbenchmark grids](../bench/micro/grids.py) define the routes and capacity checks.

| Sweep | Points | Measures |
|---|---|---|
| `resume` | b = 16, append in {1k, 4k}, every route, at (`m_h` = 1k, `m_r` in {4k, 16k}) and (`m_h` = 8k, `m_r` = 0) | Hidden recompute time (staged versus unstaged), the pulled-prefix cost that the handle variant pays, inline TTFT, and victim gaps under the same load |
| `interference` | b = 16, append in {4k, 8k, 16k} | Inline victim slowdown for SWE-sized long appends |
| `prefill` | Full grid | P's achieved prefill throughput and attention term |
| `transfer` | Full grid, 10 repeats | Link cost for the handle variant and offload resumes |

The pod run must finish within 90 minutes. Each sweep starts its own workers, about 3 minutes each, and results are copied off the pod after each sweep.

## Step 2 as run

Two sweeps deviated from the plan:

- **`resume`.** Five repeats took about 2.5 minutes per point, mostly waiting for prefix-cache resets between repeats, which would have overrun the budget. The 8k pullable cell ran all routes with 5 repeats. The 4k and 16k recompute cells ran `inline`, `pull_on_return` and staged `recompute` with 3 repeats. The 8k cell with a 4k append and staged `pull` at the recompute cells were dropped.
- **`transfer`.** It reached its 8-minute limit after the 64-token point. The 8k staged `pull` warm-ups in `resume` supply the pull cost instead: 77 ms median for 8,192 tokens at b = 16.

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

## Step 3 result

`analysis/model/calibrate.py` fits the A100 parameters: `eta_p` 0.63, iteration overhead 2.25 ms, effective memory bandwidth 1.9 TB/s, link 12.4 GB/s with 0.9 ms per transfer, and a 64 ms offload round trip. Held-out unstaged offload costs fall within -9% to +20%. Staged recompute warm-ups run 15% to 29% longer than modeled because of client request time, so the replay delays every warm-up launch by 50 ms.

Calibrated replay of the held-out turns, gain over `reactive` in total resume and victim cost:

| Workload, b = 16 | `predictive` | `reactive` with handles | `predictive` with handles over `reactive` with handles |
|---|---|---|---|
| SWE-bench, link 12.4 GB/s | 4.6% | 2.8% | 2.3% |
| SWE-bench, link 25 GB/s | 4.8% | 6.3% | 1.5% |
| BrowseComp-Plus, link 12.4 GB/s | 26.9% | 28.0% | 0.5% |
| BrowseComp-Plus, link 25 GB/s | 0.7% | 0.6% | 0.3% |

Routing long appends beats `upstream_offload` by 46% to 81% at every point. On SWE-bench, staging's gain is about 0.2 s per session. The BrowseComp-Plus staging and handle gains depend on the link rate. Between 12.4 and 25 GB/s, `reactive` switches long BrowseComp-Plus appends between D and P, which changes the prefix P is missing.

## Decision gate for step 4

Run the end-to-end replay only if both hold:

1. At the `resume` points, staged offload beats unstaged offload by more than the spread across repeats. This holds at every measured cell.
2. The calibrated replay predicts that `predictive` beats `reactive` on SWE-bench by a clear margin, and that the margin survives the handle-on-every-turn variant of reactive. If only the handle variant wins, step 4 compares `reactive` with and without handles instead. This awaits the measured link rate.

Otherwise report the calibrated model result, the measurements, and the conditions under which staging would pay.

## Handle-on-every-turn variant

A direct `D` request can return a handle covering the whole context when it carries placeholder transfer parameters ([vLLM 0.34 behavior](03_policies.md#d-handle-ownership)). With such handles, a long resume's missing prefix becomes a pull instead of a recompute. This strengthens `reactive` and shrinks staging's gain, at the cost of D holding blocks for each turn until the handle is used or expires. The model replay reports policies with and without this variant.
