# Master plan: tool-output-aware routing for disaggregated agent serving

This plan states the problem, the global decisions, and how the workstreams fit together. Each workstream's details live in its own plan.

| Plan | Workstream |
|---|---|
| [01_math_model.md](01_math_model.md) | Mathematical model |
| [03_policies.md](03_policies.md) | Routing policies |
| [04_benchmarking.md](04_benchmarking.md) | Benchmarking |
| [06_measure_first.md](06_measure_first.md) | Order of work and results: calibration before end-to-end replay |
| [07_simulator.md](07_simulator.md) | Vidur-based simulator of the proxy and workers |

The [original proposal](proposal/proposal.md) records the initial scope. The workstream plans define the current scope.

## Problem and thesis

An agent session alternates model turns with tool calls, and each tool result is appended to the context. Tool results range from a few tokens to tens of thousands.

- **Static policies have different costs.**
  - vLLM's multi-turn disaggregation proxy prefills every new turn on the prefill instance (P), then moves the KV cache to the decode instance (D). A short append can pay more in offload overhead than it would cost to prefill on D.
  - Keeping every resume on D makes a long append prefill on D, which stalls the other decodes there.
- **Reactive routing still waits.** Routing at tool return uses the actual append length and estimated prefix costs. A long append then waits while P catches up on the session's prefix.
- **Prediction hides the wait.** The proxy predicts each turn's append length while the tool runs, and brings P's prefix up to date during the wait for turns predicted long. The final route uses the actual length and staging outcome.

## System overview

```mermaid
flowchart LR
    CP[("Azure Copilot trace")] --> CV[traces.convert_copilot]
    CV --> J[(Session JSONL)]
    J --> SP["Train/eval split (03)"]
    SP --> E[(Held-out sessions)]
    SP -->|training history| PO

    subgraph experiment["Replay on A100 hosts (04)"]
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
    L -->|observed outcomes| M
    L --> SIM["Simulator (07)"]
```

Experiments replay recorded token lengths and tool waits. No tools run.

## Global decisions

- **Model:** `Qwen/Qwen3-1.7B` for the calibration microbenchmarks and the first trials, and `Qwen/Qwen3-8B` for the later trials.
- **Thinking:** replay uses token-ID prompts with the matching chat template and `enable_thinking: false`.
- **Context:** vLLM's default maximum model length, 40,960 tokens, with no rope scaling.
- **Workload:** the Azure GitHub Copilot coding-agent trace, converted by `traces.convert_copilot` ([06_measure_first.md](06_measure_first.md)).
- **Inference engine:** vLLM 0.34.0. Serving versions and the model revision are pinned in `deploy/versions.lock`.
- **Policy baseline:** vLLM's multi-turn disaggregation proxy. Every policy extends it ([03_policies.md](03_policies.md)).
- **Machines:** A100 SXM hosts with NVLink run every measurement: a RunPod pair for the calibration sweeps and Vast.ai instances for the trials ([Vast.ai runbook](../deploy/vastai.md)).

## Workstreams and interfaces

Synthetic checks run independently of calibration. Replay trials use a routing table informed by the A100 microbenchmarks.

| Plan | Goal |
|---|---|
| [01](01_math_model.md) | Show with a NanoFlow-style cost model that both static policies lose, and where prediction pays |
| [03](03_policies.md) | Extend vLLM's proxy with routing policies and a Continuum-style output-length predictor |
| [04](04_benchmarking.md) | Measure the cost terms on A100s and run the replay trials |
| [06](06_measure_first.md) | Order of work, results and the decision gates |
| [07](07_simulator.md) | Replay sessions without GPUs |

Each artifact has one owner, whose plan or code defines its format.

| Artifact | Owner | Consumers |
|---|---|---|
| Cost equations, parameter list, `analysis/model/thresholds.yaml` | 01 | 03, 04 |
| Session JSONL | [`traces/schema.py`](../traces/schema.py) | 03, 04, 07 |
| Train/eval manifest, held-out sessions and training history | 03 | 01, 04 |
| Proxy, policies and decision logs | 03 | 04 |
| Microbenchmark measurements and run results | 04 | 01, 03 |

## Scope

The deliverables are the calibrated cost model ([01](01_math_model.md)), the proxy with `upstream_offload`, `decode_inline`, `reactive`, `stage_always`, `predictive` and `oracle` ([03](03_policies.md)), and the measure-first comparison of `reactive` against `oracle` ([06](06_measure_first.md)).

`predictive` accepts any predictor in `proxy/predictors/`. The default, `baseline_empirical`, uses tool-category history only.
