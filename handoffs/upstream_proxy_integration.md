# Extending vLLM's proxy for routing experiments

## Status and scope

This document describes the proposed migration from our custom HTTP proxy to an extended copy of vLLM's multi-turn disaggregation proxy. The migration is not implemented. The current router remains in `router/server.py`, with three policies: `colocated`, `baseline_disagg`, and `always_offload`.

The goal is to preserve upstream's request and KV-transfer handling as the starting point, then add tool-aware routing policies and experiment measurements. P and D remain independently launched, unmodified vLLM servers. No vLLM rebuild is required for proxy or policy changes.

## Upstream starting point

Use the proxy from the release pinned by this repository, v0.34.0:

- [Multi-turn proxy source](https://github.com/vllm-project/vllm/blob/v0.34.0/examples/disaggregated/disaggregated_serving/disagg_proxy_multiturn.py)
- [NIXL multi-turn proxy setup](https://docs.vllm.ai/en/v0.34.0/features/nixl_connector_usage/#multi-turn-proxy-setup)

The guide says, "Use the provided multi-turn proxy to manage `kv_transfer_params` caching across conversation turns." It documents an external stateful proxy; it does not require writing a replacement from scratch.

Copy the upstream script into the repository, preserve its license, and record the source URL and resolved commit. Keep an unmodified reference for validation. This does not require installing a source build of vLLM or maintaining a fork of its inference engine.

Upstream's multi-turn proxy implements the behavior we call `always_offload`. Our `baseline_disagg` is a separate, project-defined policy in which later turns run directly on D.

## Processes and ownership

```mermaid
flowchart LR
    R[Trace replayer] -->|HTTP requests and tool events| X[Extended upstream proxy: CPU, port 8000]
    X -->|HTTP| P[vLLM P: GPU 0, port 8100]
    X -->|HTTP| D[vLLM D: GPU 1, port 8200]
    P <-->|KV blocks through NIXL| D
```

| Component | Responsibility and owned state |
|---|---|
| Replayer | Sends exact token-ID contexts, generation requests, and tool lifecycle events. Models tool waits and records client latency. |
| Proxy | Owns HTTP clients, per-session metadata, policy selection, background staging tasks, and phase logs. Passes KV-transfer metadata between worker requests. |
| Policy | Runs as Python code inside the proxy. Selects the request sequence and reacts to tool events. Does not own GPU memory or perform KV copies. |
| P and D | Own GPU execution, local scheduling, prefix caching, and KV block lifetimes. Their NIXL connectors perform transfers. |
| Experiment runner | Launches services, resets experiment state, runs replay, saves results, and stops services it owns. |

The proxy connects to existing worker HTTP endpoints. It does not need to launch P or D as child processes. Any subprocesses internal to a vLLM server remain vLLM's responsibility. KV tensors travel between workers, not through the proxy.

## Request execution

Preserve upstream's existing offload path:

1. Retrieve and consume the session's previous D transfer metadata, if available.
2. Send P the prompt and that metadata with `max_tokens=1` and `stream=false`. This is the upstream prefill handshake.
3. Read P's returned `kv_transfer_params` and set the producer host as upstream does.
4. Send D the generation request with P's transfer metadata.
5. Stream D's response to the client and capture its final transfer metadata for the next turn.

The metadata identifies remotely available blocks. Workers decide whether to transfer or reuse/recompute tokens based on their caches and connector settings. A route labeled D-to-P-to-D does not guarantee that the entire prefix is physically copied.

Add a direct-D path that sends the generation request without transfer parameters. D then uses its local prefix cache and computes any missing prompt tokens. Keep session affinity to D for policies that depend on that cache.

The proxy selects one policy at startup. On each request, that policy returns a plan; the shared forwarding code executes it. Policies are ordinary Python objects in the proxy process, not plugins compiled into vLLM and not separate GPU workers.

```python
# Proposed structure, not an additional implementation.
policy = make_policy(args.policy)

async def handle_completion(request):
    session = sessions.get_or_create(request.session_id)
    plan = policy.route(session, request)
    return await execute_plan(plan, request)
```

| Policy | Initial request | Later request after tool return | During tool wait |
|---|---|---|---|
| `always_offload` | P prefill, then D generation | Existing upstream P-to-D path; P may pull D's previous KV | No action |
| `baseline_disagg` | P prefill, then D generation | Direct D, without transfer parameters | No action |
| Reactive, to implement | P prefill, then D generation | Choose direct D or offload using actual tool output and measured costs | No action |
| Speculative, to implement | P prefill, then D generation | Choose direct D or offload, accounting for staging | May send P a warm-up request to stage KV |

Keep the existing colocated comparison as a separate deployment with ordinary vLLM servers. Its session affinity and measurements still need support after migration.

## Required extensions and contracts

- Adapt our `agentic.session_id` to upstream's `conversation_id`, and consume project metadata before forwarding. Validate metadata at the proxy boundary.
- Retain `/agentic/tool_call` and `/agentic/session_end` so the existing replayer can report the tool wait and session completion.
- Preserve streamed token IDs, usage, and response fields needed by replay and analysis. In particular, verify both streaming and non-streaming behavior instead of assuming upstream's response reconstruction preserves all extensions.
- Add policy selection around shared request execution, retaining the upstream offload sequence as the baseline.
- Use the same logging and measurement path across policies. Record decisions, request phases, cache information, failures, and staging outcomes.
- Treat D transfer metadata as single-use and bounded by worker block lifetimes. A warm-up can consume the handle that a later request would otherwise use; staging state must account for that ownership.
- Clear sessions and drain or cancel background tasks between experiments. Reset GPU cache and held-block state before treating a reused deployment as a fresh run. A prefix-cache reset alone must not be assumed to release all leased transfer blocks; restart workers when a reliable reset cannot be established.

Speculative staging must be validated on hardware: P must retain and reuse the warmed prefix, and expiry or cancellation must not silently change correctness. A worker change is only needed if existing vLLM behavior cannot support the required mechanism.

## Launching and switching policies

Worker setup and allocation instructions remain in [README.md](../README.md). The existing launcher already starts P and D separately with NIXL bidirectional transfer enabled:

```bash
deploy/launch_pd.sh
```

Leave that terminal attached. The configured endpoints are P at `127.0.0.1:8100` and D at `127.0.0.1:8200`. Both workers need compatible model and connector settings regardless of which proxy is used. Changing the proxy adds no new worker requirement.

After migration, keep the existing proxy entry point and configuration interface. Start one policy in another terminal:

```bash
uv run python -m router.server --policy always_offload
```

Run replay against port 8000 and save the results. To change policies, stop the proxy, establish clean experiment state, and start it with another policy. For example, after the speculative policy has been implemented and registered:

```bash
uv run python -m router.server --policy speculative
```

The speculative command is a proposed future mode; it does not work today. Select one policy per experiment. Do not change policies midway through an active session.

P and D can stay running while the proxy is restarted, provided experiment state is reliably reset. Restarting the proxy changes its Python objects and session state; it does not reset worker caches. The experiment runner should automate the reset, proxy startup, replay, and shutdown sequence. Do not launch another proxy on port 8000 while one is already listening there.

| Change | Restart or build action |
|---|---|
| Select another implemented policy | Restart proxy with another `--policy`; no compilation |
| Edit policy Python code | Restart proxy; no compilation |
| Edit proxy forwarding or logging code | Restart proxy; no compilation |
| Change worker startup settings, model, or connector configuration | Restart affected workers; no rebuild for configuration changes |
| Modify vLLM internals | Depends on the change; compiled extension changes may require rebuilding |

The intended migration and policy experiments use the first three rows. They do not require a vLLM source build.

## Migration and validation sequence

1. Bring in the pinned upstream reference and an explicitly attributed working copy.
2. Integrate the replayer contract and measurements while preserving upstream's `always_offload` behavior.
3. Compare the extended baseline against the unmodified upstream proxy using equivalent requests with stable conversation IDs. Verify outputs, KV-transfer metadata flow, and instrumentation overhead.
4. Add the direct-D policy and preserve the colocated comparison.
5. Add reactive routing, then speculative staging, through the same request execution and measurement code.
6. Compare policies with identical worker settings, workload, and starting-state procedure. Check output equivalence and actual cache/transfer behavior before interpreting latency.

An upstream-derived proxy provides clear provenance and reduces duplicated protocol code. Fair comparison still depends on preserving baseline behavior and controlling the experiment; using upstream code alone does not establish fairness.
