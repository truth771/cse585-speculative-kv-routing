# Master plan: tool-output-aware routing for disaggregated agent serving

This plan states the problem, the global decisions, and how the workstreams fit together. Each workstream's details live in its own plan.

| Plan | Workstream |
|---|---|
| [01_math_model.md](01_math_model.md) | Mathematical model |
| [02_agent_traces.md](02_agent_traces.md) | Agent traces |
| [03_policies.md](03_policies.md) | Routing policies |
| [04_benchmarking.md](04_benchmarking.md) | Benchmarking |
| [05_tools_and_conventions.md](05_tools_and_conventions.md) | Tools and conventions |

The [original proposal](proposal/proposal.md) records the initial scope. The workstream plans define the current scope.

## Problem and thesis

An agent session alternates model turns with tool calls, and each tool result is appended to the context. Tool results range from a few tokens to tens of thousands.

- **Static policies lose.**
  - vLLM's multi-turn disaggregation proxy prefills every new turn on the prefill instance (P), then moves the KV cache to the decode instance (D). A short append pays a P round trip and a KV transfer for nothing.
  - Keeping every resume on D makes a long append prefill on D, which stalls the other decodes there.
- **Reactive routing still waits.** Routing on the actual length at tool return picks the right instance. A long append then waits while P catches up on the session's prefix.
- **Prediction hides the wait.** The proxy predicts each turn's append length while the tool runs, and brings P's prefix up to date during the wait for turns predicted long. The route at tool return still uses the actual length, so a misprediction costs efficiency, never correctness.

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

    subgraph experiment["Replay benchmarks on 2xA40 (04)"]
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
    MIC["A40 microbenchmarks (04)"] -->|calibration measurements| M
    L -->|observed routes and timing| M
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
  - **RunPod pod with two A40 GPUs:** every timed measurement.

## Workstreams and interfaces

The model, trace capture, proxy, and synthetic benchmarks can be developed in parallel. Project replay uses accepted traces and the policy split. Timed E1 runs use calibrated thresholds from the A40 microbenchmarks.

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

A gate failure stops dependent work. A fallback that changes a global decision needs sign-off from the project team.

| Gate | Owner |
|---|---|
| P/D transfer in both directions, prefix caching across turns, and early-staged reuse under load on the A40s | [04](04_benchmarking.md) |
| Decode interference from long appends is measurable on the A40s | [04](04_benchmarking.md), predicted in [01](01_math_model.md) |
| G3: Captured traces contain enough replayable long tool outputs | [02](02_agent_traces.md#coverage-and-expansion) |

The [staging-gain check](04_benchmarking.md#g5-staging-gain) tests a model prediction. Its verdict is reported either way and E1 proceeds when the blocking gates pass.

## Priorities

1. **Core.** Together these give a complete result:
   - the cost model calibrated on the A40 ([01](01_math_model.md));
   - traces that meet their coverage targets ([02](02_agent_traces.md));
   - the proxy with `upstream_offload`, `decode_inline`, `reactive`, `stage_always` and `predictive` ([03](03_policies.md));
   - E1 at the b = 16 load point ([04](04_benchmarking.md)).
2. **Full experiment.** `oracle` and the b = 4 load point.

Argument-derived predictor features are deferred. The predictor uses tool-category history only.
