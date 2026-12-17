# Master plan: tool-output-aware routing for disaggregated agent serving

This plan states the problem, the global decisions, and how the workstreams fit together. Each workstream's details live in its own plan.

| Plan | Workstream |
|---|---|
| [01_math_model.md](01_math_model.md) | Mathematical model |
| [02_agent_traces.md](02_agent_traces.md) | Agent traces |
| [03_policies.md](03_policies.md) | Routing policies |
| [04_benchmarking.md](04_benchmarking.md) | Benchmarking |
| [05_tools_and_conventions.md](05_tools_and_conventions.md) | Tools and conventions |
| [06_measure_first.md](06_measure_first.md) | Current order of work: calibration before the end-to-end matrix |
| [07_simulator.md](07_simulator.md) | Vidur-based simulator of the proxy and workers |

The [original proposal](proposal/proposal.md) records the initial scope. The workstream plans define the current scope.

## Problem and thesis

An agent session alternates model turns with tool calls, and each tool result is appended to the context. Tool results range from a few tokens to tens of thousands.

- **Static policies have different costs.**
  - vLLM's multi-turn disaggregation proxy prefills every new turn on the prefill instance (P), then moves the KV cache to the decode instance (D). A short append can pay more in offload overhead than it would cost to prefill on D.
  - Keeping every resume on D makes a long append prefill on D, which stalls the other decodes there.
- **Reactive routing still waits.** Routing at tool return uses the actual append length and estimated prefix costs. A long append then waits while P catches up on the session's prefix.
- **Prediction hides the wait.** The proxy predicts each turn's append length while the tool runs, and brings P's prefix up to date during the wait for turns predicted long. The final route uses the actual length and staging outcome. Output equivalence is checked separately on hardware.

## System overview

```mermaid
flowchart LR
    subgraph capture["Trace capture on the 4090 host (02)"]
        T[Benchmark tasks] --> H[mini-SWE-agent on host]
        H -->|tool commands| SB[Task sandbox]
        H <--> V1[Single vLLM instance]
        H --> R[Raw traces]
        R --> C[Converter and validator]
    end

    C --> J[(Accepted session JSONL)]
    J --> SP["Train/eval split (03)"]
    SP --> E[(Held-out sessions)]
    SP -->|training history| PO
    J -->|coverage verdict| G3[G3 capture gate]

    subgraph experiment["Replay benchmarks on 2xA100 (04)"]
        RP[Replayer] --> PX
        subgraph policies["Proxy (03)"]
            PX[Extended vLLM proxy] --- PO[Policy and predictor]
        end
        PX --> P[vLLM P]
        PX --> D[vLLM D]
        P <-->|NIXL KV transfer| D
        PX --> L[Logs and metrics]
    end

    E --> RP
    E --> M["Cost model (01)"]
    M -->|thresholds and staging condition| PO
    MIC["A100 microbenchmarks (04)"] -->|calibration measurements| M
    L -->|pilot load and observed outcomes| M
```

Tools run only during capture. Experiments replay recorded token lengths and tool waits.

## Global decisions

- **Model:** `Qwen/Qwen3-1.7B`, pinned to a Hugging Face revision. It is the only model, used for capture, gates and every experiment.
- **Thinking:** capture disables thinking with `enable_thinking: false`. Replay uses token-ID prompts with the matching chat template.
- **Context:** vLLM's default maximum model length, 40,960 tokens, with no rope scaling.
- **Workloads:** SWE-bench Verified and BrowseComp-Plus, each a deterministic subset.
- **Inference engine:** vLLM 0.34.0. Serving versions and the model revision are pinned in `deploy/versions.lock`. Capture uses the same version.
- **Policy baseline:** vLLM's multi-turn disaggregation proxy. Every policy extends it ([03_policies.md](03_policies.md)).
- **Machines:**
  - **4090 host (`agent-box`):** trace capture, P/D correctness gates and functional policy runs, with P and D on one GPU. Access and locking: [05_tools_and_conventions.md](05_tools_and_conventions.md).
  - **RunPod pod with two NVLink-connected A100 SXM GPUs:** every timed measurement.

## Workstreams and interfaces

Synthetic checks can run independently of capture and calibration. The workload pilot uses the upstream baseline and the verified evaluation exports. E1 uses a routing table informed by the A100 microbenchmarks and the confirmed pilot rates.

| Plan | Goal |
|---|---|
| [01](01_math_model.md) | Show with a NanoFlow-style cost model that both static policies lose, and where prediction pays |
| [02](02_agent_traces.md) | Capture reproducible agent sessions on both benchmarks |
| [03](03_policies.md) | Extend vLLM's proxy with routing policies and a Continuum-style output-length predictor |
| [04](04_benchmarking.md) | Validate correctness and the model on hardware, then compare policies |

Each artifact has one owner, whose plan or code defines its format.

| Artifact | Owner | Consumers |
|---|---|---|
| Cost equations, parameter list, `analysis/model/thresholds.yaml` | 01 | 03, 04 |
| Accepted session JSONL, validation and coverage reports | 02 | 03, 04 |
| Train/eval manifest, held-out sessions and training history | 03 | 01, 04 |
| Proxy, policies and decision logs | 03 | 04 |
| Microbenchmark measurements, gate verdicts, experiment results | 04 | 01, 03 |

## Gates

Each blocking gate stops its dependent work. A fallback that changes a global decision needs sign-off from the project team.

| Gate | Owner |
|---|---|
| G1 · P/D correctness, output equivalence and staged reuse | [04](04_benchmarking.md#hardware-gates) |
| G2 · Measurable decode interference on the A100s | [04](04_benchmarking.md#g2-measurable-interference) |
| G3 · Capture coverage and replayable long tool outputs | [02](02_agent_traces.md#coverage-and-expansion) |
| G4 · Repeatable link and NIXL measurements on the A100s | [04](04_benchmarking.md#g4-link-bandwidth-and-latency) |

The [staging-gain check](04_benchmarking.md#g5-staging-gain) tests a model prediction. Its verdict is reported either way and E1 proceeds when the blocking gates pass.

## Priorities

1. **Core.** Together these give a complete result:
   - the cost model calibrated on the A100 ([01](01_math_model.md));
   - traces that meet their coverage targets ([02](02_agent_traces.md));
   - the proxy with `upstream_offload`, `decode_inline`, `reactive`, `stage_always` and `predictive` ([03](03_policies.md));
   - the 30-run E1 matrix at the b = 16 load point with paired results and the model comparison ([04](04_benchmarking.md)).
2. **Extensions.** The b = 4 load point, timed `oracle` runs, and additional report panels follow the core result. The `oracle` policy remains available for functional staging tests.

Argument-derived predictor features are deferred. The predictor uses tool-category history only.
