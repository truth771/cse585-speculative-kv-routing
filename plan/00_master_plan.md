# Master plan: tool-output-aware routing for disaggregated agent serving

This is the top-level direction for the project. It states the problem, the global decisions, and how the four workstreams fit together. Each workstream's details live in its own plan; this file links to them and does not repeat them.

| Plan | Workstream |
|---|---|
| [01_math_model.md](01_math_model.md) | Mathematical model |
| [02_agent_traces.md](02_agent_traces.md) | Agent traces |
| [03_policies.md](03_policies.md) | Routing policies |
| [04_benchmarking.md](04_benchmarking.md) | Benchmarking |
| [05_tools_and_conventions.md](05_tools_and_conventions.md) | Tools and conventions |

The proposal is [proposal/proposal.md](proposal/proposal.md). These plans are authoritative for the design, interfaces, and execution of the project.

## Problem and thesis

**Static policies.** An agent session alternates model turns with tool calls, and each tool result is appended to the context before the next turn. Tool results range from a few tokens to tens of thousands. vLLM's disaggregated multi-turn proxy sends every new turn to the prefill instance (P), then moves the KV cache to the decode instance (D). A short append then pays a P round trip and a KV transfer that buy nothing. The opposite static policy keeps every resume on D, where a long append runs as a prefill and stalls the decodes that share D.

**Reactive routing.** Routing on the actual output length, once the tool returns, chooses the right instance. A long append then still waits for P to receive the session's missing prefix KV, so the transfer sits on the critical path.

**Prediction.** The project predicts each tool call's output length while the tool runs. A predicted-long call has its prefix KV staged on P during the wait, and its resume is offloaded. A predicted-short call stays on D. The route at tool return still uses the actual length, so a misprediction costs efficiency, never correctness:

- A missed long output falls back to reactive routing.
- A false long prediction wastes transfer bandwidth and P cache space.

[01_math_model.md](01_math_model.md) shows when and by how much this matters.

## System overview

```mermaid
flowchart LR
    subgraph capture["Trace capture on the 4090 host (02)"]
        T[Benchmark tasks] --> H[mini-SWE-agent in sandbox]
        H <--> V1[Single vLLM instance]
        H --> R[Raw traces]
        R --> C[Converter]
    end

    C --> J[(Session trace JSONL)]

    subgraph experiment["Experiments on the 4090 host and RunPod 2xA40 (04)"]
        RP[Replayer] --> PX
        subgraph policies["Proxy (03)"]
            PX[Extended vLLM proxy] --- PO[Policy and predictor]
        end
        PX --> P[vLLM P]
        PX --> D[vLLM D]
        P <-->|NIXL KV transfer| D
        PX --> L[Logs and metrics]
    end

    J --> RP
    J --> M["Cost model (01)"]
    TL[(TraceLab data)] --> M
    M -->|L* and staging condition| PO
    L -->|measured parameters| M
```

Tools run only during capture. Experiments replay recorded token lengths and tool waits, so no tool runs on the serving machines.

## Global decisions

These decisions apply to more than one workstream. Every other decision belongs to the plan that owns it.

- **Model:** `Qwen/Qwen3-1.7B`, a dense model, pinned to a Hugging Face revision. It is the only model, used for trace capture, the correctness checks and every experiment.
- **Thinking:** off on every request (`enable_thinking: false`).
- **Context:** vLLM's default maximum model length for this model (40,960 tokens, from `max_position_embeddings`), with no rope scaling, for capture and serving alike.
- **Workloads:** SWE-bench Verified and BrowseComp-Plus. Each uses a deterministic subset, sized to drive the concurrent experiments. Cross-workload tests train on one benchmark and test on the other.
- **Inference engine:** vLLM, pinned to the latest release at the time pins are resolved. Serving versions and the model revision are pinned in one place, `deploy/versions.lock`. Capture runs the same vLLM version. Capture-only pins belong to [02_agent_traces.md](02_agent_traces.md).
- **Policy baseline:** vLLM's own multi-turn disaggregation proxy. Every policy is an extension of that proxy ([03_policies.md](03_policies.md)).
- **Machines:**
  - **4090 host (`agent-box`):** captures the traces ([02_agent_traces.md](02_agent_traces.md)), runs single-GPU P/D correctness checks, and provides single-instance timing ([04_benchmarking.md](04_benchmarking.md)). Host specs, `ssh` access, and single-task locking live in [05_tools_and_conventions.md](05_tools_and_conventions.md).
  - **RunPod pod with two A40 GPUs:** all P/D transfer and policy timing ([04_benchmarking.md](04_benchmarking.md)).

## Workstreams

The math model, traces and policies proceed in parallel. Benchmarking needs the policies and the traces.

| Plan | Goal | Produces for other workstreams |
|---|---|---|
| [01 Math model](01_math_model.md) | Show with a NanoFlow-style cost model that both static policies lose, and where prediction pays | Cost equations, the list of parameters to measure, projected benefits, the offload thresholds and staging condition in `analysis/model/thresholds.yaml` |
| [02 Agent traces](02_agent_traces.md) | Capture reproducible Qwen3-1.7B agent sessions on both benchmarks with a runnable pipeline | Session trace JSONL in the `traces/schema.py` format, coverage reports |
| [03 Policies](03_policies.md) | Extend vLLM's proxy with routing policies and a Continuum-style output-length predictor | A proxy that runs one policy per run, selected with `--policy`; decision logs; predictor history files; offline predictor accuracy |
| [04 Benchmarking](04_benchmarking.md) | Validate correctness and the model, then compare policies on real hardware | Measured cost parameters, gate verdicts, experiment results and figures |

## Interfaces between workstreams

Each artifact has one owner. The owner's plan, or the code it points to, defines the format. Consumers link to that definition instead of restating it.

| Artifact | Owner | Consumers |
|---|---|---|
| Cost equations, parameter list, `analysis/model/thresholds.yaml` | 01 | 03, 04 |
| Session trace JSONL and coverage report | 02 | 01, 03, 04 |
| Proxy, policies, predictor, history files | 03 | 04 |
| Microbenchmark measurements, gate verdicts, experiment results | 04 | 01, 03 |

## Gates

A gate failure stops dependent work until the owner resolves it. A fallback that changes a global decision needs sign-off from the project team.

| Gate | Owner |
|---|---|
| The pinned vLLM moves KV between P and D over the RunPod A40 link in both directions, keeps prefix caching across turns, and preserves early-staged reuse under A40 concurrency | [04](04_benchmarking.md), with the policy-side mechanism in [03](03_policies.md) |
| Decode interference from long appends is measurable on the A40s | Predicted in [01](01_math_model.md), measured in [04](04_benchmarking.md) |
| Staging during the tool wait gains measurably over `reactive` | Predicted in [01](01_math_model.md), measured in [04](04_benchmarking.md) |
| Captured traces contain enough long tool outputs | [02](02_agent_traces.md) |
| The P-to-D link bandwidth on RunPod is measured, not assumed | [04](04_benchmarking.md) |

## Priorities

Work proceeds tier by tier. Each tier yields a complete result without the tiers after it.

1. **Core.**
   - The cost model with spec-sheet projections and A40 calibration ([01](01_math_model.md)).
   - Traces captured to their coverage targets ([02](02_agent_traces.md)).
   - The proxy with `upstream_offload`, `decode_inline`, `reactive`, `stage_always` and `predictive` ([03](03_policies.md)).
   - E1 at the b = 16 load point on both workloads ([04](04_benchmarking.md)).
2. **Full comparison.** `oracle` and `colocated`, the remaining E1 load points, and E5.
3. **Extensions.**
   - 4090 calibration, TraceLab overlays, the parametric sensitivity sweep, and the SLO sensitivity analysis.
   - Argument-derived features for the predictor. The proposal names tool arguments as a predictor input. The current predictor uses tool-category history only, and argument features are deferred.
