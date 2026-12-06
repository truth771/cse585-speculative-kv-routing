# Policies: extended vLLM proxy, predictor and KV staging

The extended proxy runs the routing and staging policies. Interfaces with other workstreams are in [00_master_plan.md](00_master_plan.md).

## Requirements

- P and D run stock vLLM 0.34.0, as pinned in `deploy/versions.lock`.
- The unmodified upstream proxy is the baseline. `upstream_offload` preserves parity for [valid completion traffic](#parity-definition).
- One policy runs per proxy process, selected with `--policy` at startup.
- Adaptive policies compare the actual append length with the applicable cutoff at tool return. Prediction only decides whether to attempt staging during the tool wait.
- The proxy never releases D's held blocks explicitly. D frees them when P reads them or when `decoder_kv_blocks_ttl` expires.
- The proxy validates the replayer's metadata and strips it before forwarding requests to workers.

## Components and ownership

```mermaid
flowchart TB
    RP[Replayer]

    subgraph proxy["Proxy process"]
        IN[Completion handler<br/>validation and route orchestration]
        EV[Event handlers<br/>tool call and session end]
        POL[Policy<br/>route and decide_staging]
        EXE[Executor<br/>worker HTTP, stream capture and load counters]
        SS[(Session store<br/>prefix IDs, D handle,<br/>staging record)]
        PR[Predictor<br/>category key, length and wait histories]
        CO[Cost inputs<br/>thresholds and staging condition]
        ST[Staging manager<br/>background warm-up tasks]
        LG[(Decision log<br/>proxy.jsonl)]
    end

    SP[Split tool<br/>analysis/predictor_split.py]
    PE[Offline evaluation<br/>analysis/predictor_eval.py]
    HF[(Split and history files)]
    TH[(thresholds.yaml from 01)]

    P[vLLM P]
    D[vLLM D]

    RP -->|POST /v1/completions| IN
    RP -->|POST /agentic/tool_call<br/>POST /agentic/session_end| EV

    IN <-->|request and route plan| POL
    IN <-->|prefill and decode calls, response capture| EXE
    IN <-->|prefix and handle lifecycle| SS
    IN -->|matched resume outcomes| PR
    IN -->|wait for or close warm-up| ST
    EXE -->|prefills and warm-ups| P
    EXE -->|streamed generation| D

    EV <-->|stage decision| POL
    EV <-->|event matching and session lifecycle| SS
    EV -->|admit and start warm-up after event match| ST
    ST <-->|prefill and shared P load| EXE
    ST <-->|prefix snapshot and pull handle| SS

    SP --> HF
    HF -->|preload| PR
    HF --> PE
    TH --> PE
    TH --> CO
    CO --> POL
    PR --> POL

    IN --> LG
    EV --> LG
    ST --> LG

    P <-->|NIXL KV transfer| D
```

| Component | File | Responsibility | Owns |
|---|---|---|---|
| Upstream reference | `proxy/upstream/` | Unmodified copy of the upstream proxy, used only for parity tests | Source, license, provenance record |
| Completion handler | [`proxy/server.py`](../proxy/server.py) | Validates the `agentic` field and the prompt against session state, strips metadata, and runs the policy's route plan through the executor. Commits the captured prefix and handle. | Completion boundary and route orchestration |
| Event handlers | [`proxy/server.py`](../proxy/server.py) | Validate tool and session-end events, match tool calls to committed turns for every policy, and coordinate staging. Only `oracle` receives ground truth as a policy input. | Event boundary and session lifecycle |
| Executor | `proxy/executor.py` | Performs worker calls for both the completion handler and staging manager. Relays D's stream and captures transfer params and generated token IDs. | Worker HTTP clients, P in-flight and D decode counters |
| Session store | `proxy/session.py` | Per-session state and D handle ownership | `SessionState`, `DHandle` |
| Policy | `proxy/policies/` | Pure decisions: the route for a request and whether to stage at a tool call | Nothing; it reads state and returns decisions |
| Predictor | `proxy/predictor.py`, `proxy/category.py` | Category key, length and wait histories, `p_long` and the wait distribution, history preload | Histories, the history file format |
| Cost inputs | `proxy/cost.py` | Loads the thresholds file. Exposes `final_thresholds` and `should_stage`. | Nothing; values come from the thresholds file |
| Staging manager | `proxy/staging.py` | Admits warm-ups using the executor's P counter and pending reservations. Runs warm-ups through the executor and closes staging records. | Background tasks, reservations and staging records |
| Decision log | `proxy/records.py` | Typed records for every decision and outcome | The log schema |
| Split tool | `analysis/predictor_split.py` | Splits each benchmark's sessions into training and evaluation sets. Writes the split file and the training history file. | The split rule |
| Offline evaluation | `analysis/predictor_eval.py` | Runs the predictor over traces and reports accuracy, in-domain and cross-workload | Evaluation reports |

Policies send no HTTP requests and do not mutate session state. The server and staging manager update session state through `proxy/session.py`; the executor has no session state.

All policies assign a new session to the decoder holding the least open-session context. The session keeps that decoder for cache reuse. Staging and resume routing sample the assigned decoder's load independently at their decision times. Both decision records include `decode_worker` and the sampled load `b`.

## Upstream base and parity

### Source

[`proxy/upstream/`](../proxy/upstream/) holds the unmodified vLLM v0.34.0 reference, its license, and its [provenance](../proxy/upstream/PROVENANCE). The parity tests check its digest. The extended server and executor retain upstream attribution.

### Upstream behavior to preserve

This is the behavior of `disagg_proxy_multiturn.py` at `v0.34.0`. It defines `upstream_offload`.

- **Session key.** `conversation_id` is a top-level body field. The proxy pops it before forwarding. Without it, the turn runs without cache reuse.
- **Handle cache.** A per-conversation cache stores D's `kv_transfer_params`. A `get` removes the entry, so each handle is used at most once. Entries older than 450 s are dropped, below the 480 s NIXL abort timeout.
- **P call.** The body is copied with `stream=False` and `max_tokens=1`. `max_completion_tokens`, `min_tokens` and `stream_options` are removed. `return_token_ids` is kept. With a cached handle, P gets it with `do_remote_decode=True` and `do_remote_prefill=False`. Without one, P gets placeholder params with null remote fields.
- **D call.** P's returned params get `remote_host` set to P's host and are attached to the D request.
- **Capture.** D's final stream chunk carries D's params. The proxy sets `remote_host` to D's host and caches them for the conversation.
- **Endpoints.** `POST /v1/completions`, `POST /v1/chat/completions` and `GET /health`.
- **Instances.** P and D are each chosen round-robin from their configured lists.

Upstream's non-streaming branch returns `usage: None`, so replay uses the streaming path. Both client response forms stream from D.

If P omits `kv_transfer_params`, upstream forwards the original P-bound transfer params to D. Only `upstream_offload` preserves this legacy fallback; other policies treat a missing P export as a worker failure rather than passing P-bound params to D.

### Replay boundary

[`proxy/server.py`](../proxy/server.py) validates the `agentic` object and replay events.
It checks turn order and token counts, then strips metadata before forwarding.
Agentic requests use one token-ID prompt with returned token IDs and no echo or worker-side truncation.
Requests without `agentic` are stateless.

For every policy, a tool event must match a committed turn's prefix length.
The server waits up to `staging.response_wait_s` for the turn to commit, then checks turn ownership and rejects duplicates.

The executor requires one finished choice and a delimited `[DONE]` before signaling the server to commit.
On a malformed or incomplete agentic stream after HTTP 200, the proxy sends an SSE error and does not commit the prefix.
Non-streaming agentic responses include generated token IDs except under `upstream_offload`, which preserves the reference JSON shape.

The extended proxy uses one P/D pair and adds the `x-agentic-route` and `x-agentic-request-id` response headers.

### Parity definition

Parity covers normalized traffic for valid `/v1/completions` requests.
[`tests/integration/test_parity.py`](../tests/integration/test_parity.py) drives both proxies through the same multi-turn sequence in streaming
and non-streaming modes and compares what the mock workers and clients receive.

Equal after normalization:

- worker order and target (P or D) per request;
- the full JSON body, including `prompt`, `max_tokens`, `stream` and dropped fields;
- `kv_transfer_params`, with engine IDs, request IDs and ports normalized;
- client-visible SSE lines and non-streaming JSON, with generated identifiers normalized.

Allowed differences: the `X-Request-Id` header, the metadata field name and the two response headers above.

Real-worker validation belongs to [benchmarking](04_benchmarking.md).

### Local smoke test

From the repository root, run `uv run --locked pytest -q tests/integration/test_parity.py tests/integration/test_policies_e2e.py`.
These tests use mock P and D workers and checked-in fixtures. They do not need GPUs, captured traces, or calibrated thresholds.

Workload evaluation needs the verified accepted traces from [capture](02_agent_traces.md) and a thresholds table from the [cost model](01_math_model.md).
Use the same tokenizer, context budget, and replay settings for the split, offline evaluation, and benchmark replay.
Keep restricted captures in the private storage described by the capture guide.

## Policies

### Shared definitions

- **Actual append length `n`.** The resume prompt must extend the session's stored prefix (`prompt[:len(prefix)] == prefix`). Then `n = len(prompt) - len(prefix)`, and the handler checks `n == agentic.new_tokens`.
- **Prefix mismatch.** If the prompt does not extend the stored prefix, the handler logs `prefix_mismatch`, drops the handle, closes any staging record and routes `P>D`.
- **Missing prefix `m_h` and `m_r`.** Split the tokens P lacks by how they reach P. Let `p_len` be the prompt length of the session's last completed P request. Let `h` be the stored handle's `covered_tokens`, or 0 without a valid handle.
  - `m_h = max(0, h - p_len)`: tokens D's handle covers. P pulls them.
  - `m_r = len(prefix) - max(p_len, h)`: tokens appended during turns routed `D`. No handle covers them, so P recomputes them.
  - Both are estimates. P may have evicted blocks since its last request. The worker's `cached_tokens` reports observed hits.
- **Decode batch `b`.** The number of D requests past their first token and not yet finished. 01's thresholds are indexed by it.

### Route kinds

Labels go in `x-agentic-route` and the log.

| Label | P call | D call |
|---|---|---|
| `P>D` | Placeholder params; P computes what its prefix cache lacks | P's returned params |
| `D>P>D` | D's handle; P pulls what it lacks from D, or recomputes below `kv_recompute_threshold` | P's returned params |
| `Pstaged>D` | Placeholder params, after the warm-up; the prefix hits P's cache | P's returned params |
| `D` | None | No params; D uses its own prefix cache |

Every policy routes the initial request as `P>D`.

### Final route

`reactive`, `predictive`, `stage_always` and `oracle` share `final_route` in `proxy/policies/base.py`. It reads `(L*_0, L*) = final_thresholds(b, m_h, m_r)` from `proxy/cost.py`. [01_math_model.md](01_math_model.md) defines both thresholds: `L*_0(b)` applies when the prefix is staged, and `L*(b, m_h, m_r)` when the missing prefix is on the critical path.

1. If the turn's staging record is `READY`, `INFLIGHT`, or `FAILED`:
   - If `n < L*_0`, route `D` and mark the warm-up unused.
   - If staging failed, route `P>D`, even when `n < L*`.
   - Otherwise route `Pstaged>D`. Wait for an in-flight warm-up and fall back to `P>D` if it fails.
2. With no warm-up or a skipped warm-up, route `D` if `n < L*`. Otherwise route `D>P>D` if a valid D handle exists and `P>D` if none exists.

### Per-policy behavior

| Policy | At tool call | At resume (`resume` or `final`) |
|---|---|---|
| `upstream_offload` | Log only | `D>P>D` if a valid handle exists, else `P>D` (upstream's rule) |
| `decode_inline` | Log only | `D` |
| `reactive` | Log only | `final_route` with no staging record |
| `predictive` | Predict `p_long` and the wait distribution. Stage if `should_stage` holds and the staging checks pass. | `final_route` |
| `stage_always` | Stage on every observation of kind `tool` if the staging checks pass | `final_route` |
| `oracle` | Read `oracle.new_tokens` and `oracle.wait_s`. Stage if `new_tokens >= L*_0` and `should_stage` holds with `p_long = 1` and the true wait. | `final_route` |

- `decode_inline` never uses D handles.
- The other policies keep only the newest handle. A new handle from D overwrites the stored one.
- Observations of kind `scaffold` or `user` never trigger staging. Their appends still route through `final_route`.
- `oracle` is a ground-truth staging heuristic, not an optimal bound. Its gain is relative to unstaged offload, not to the cheaper of offload and inline decoding.

### Policy interface

[`proxy/policies/base.py`](../proxy/policies/base.py) defines the policy interface and its immutable snapshots.
`route` selects a worker sequence from the completion snapshot. `decide_staging` selects a warm-up from the event snapshot.
The server owns the live session and supplies ground truth only to `oracle`.

## Predictor

The predictor applies Continuum's (arXiv 2511.02230) per-tool online history, category key and cold-start rule to the append length `n` and the tool wait. Argument-derived features are out of scope.

### Category key

`proxy/category.py` maps one observation to a key. The proxy, the split tool and the offline evaluation share it.

- **SWE-bench.** Start from the observation's `args.command` ([02_agent_traces.md](02_agent_traces.md)).
  1. Repeatedly strip a leading `cd <path> &&` or `cd <path>;`.
  2. Strip leading `NAME=value` environment assignments.
  3. Take the first whitespace-separated word.
  4. Take its basename, so `/usr/bin/python3` becomes `python3`.
- **Fallback.** Without `args.command`, use the observation `name`.
- **BrowseComp-Plus.** Use the tool name: `search` or `get_document`.
- **Non-tool observations.** `scaffold` and `user` observations get no key.

Unit tests cover each category rule with synthetic observations.

### History and estimate

For each category `f`, the predictor keeps online histories `L[f]` of append lengths `n` in tokens and `W[f]` of tool waits in seconds. The append length includes the chat template tokens around the tool output. Routing compares that same length with `L*_0`. The predictor also keeps global histories `L[*]` and `W[*]`. The empirical CDF `F(x, f)` is the fraction of history entries at or below `x`.

Selection with `K = predictor.min_history`:

1. If `|L[*]| <= K`, or the turn has no tool observation, use `predictor.default_p_long` with no wait estimate. The policy does not stage.
2. Else, if `|L[f]| <= K`, use the global distribution.
3. Else, use the per-category distribution.

Outputs for each tool category `f` in the turn:

- `p_long = 1 - F_L(L*_0(b) - 1, f)`, the fraction of history at or above `L*_0(b)`;
- the wait CDF `F_W(f)`, which `should_stage` reads;
- `source` (`default`, `global` or `category`) and the history size used.

A turn with several tool observations uses the largest `p_long` and the wait CDF from the category that supplied it.

### Update timing

- **Length.** Updated when a matching resume arrives, with its validated `n`. The tool event must identify the committed prefix. Match observation kinds and names by position before asking the predictor to update.
- **Wait.** Use `t_recv(resume) - t_recv(tool_call event)` on the proxy clock.
- **Histories.** Each matched turn updates `W[*]`. Each matched tool turn also updates `L[*]`. If the turn contains one observation and it is a tool, the turn also updates that tool's `L[f]` and `W[f]`. With several observations, the turn updates only the global histories because its append length and wait cannot be attributed to one tool. Each mini-SWE-agent turn has one observation, so every tool turn in both captured workloads updates its category. [Agent traces](02_agent_traces.md)
- **Ordering.** Updates happen after the resume's route decision, so a turn never sees its own outcome.

### Train/eval split

[`analysis/predictor_split.py`](../analysis/predictor_split.py) partitions sessions by a deterministic hash of their IDs. A session trains when its hash modulo 100 falls below `--train-percent`, which defaults to 25. The small training set leaves enough distinct held-out sessions to sustain load without replaying any session twice.
It builds history only from replayable training turns, using the [predictor's history format](../proxy/predictor.py).
The manifest records the training share and binds both sets to the source trace, planner inputs, training history, and any held-out export. The offline evaluation re-derives the split with the recorded share.

Contract for project workload runs with [hardware benchmarking](04_benchmarking.md#replay):

- Generate the held-out export with `--eval-jsonl`. The split tool requires unique session IDs in the accepted source. The manifest binds the export and training history to the same source and planner settings.
- Every policy replays the `eval` set from `split.json`. A preloaded `predictive` run uses the same manifest's `history.jsonl`. Plan 04 owns verification and run provenance.
- Preloaded waits are multiplied by `replay.latency_scale`, matching the replayer's wait scaling.
- With `predictor.history_file` unset, the predictor starts empty and learns online.

### Offline evaluation

`analysis/predictor_eval.py` replays the predictor over trace files in session and turn order, with the proxy's update timing.

- **Labels.** A turn is long if `n >= L*_0(b)` at each `b` in the thresholds file where `L*_0(b)` is finite. `n` is the exact appended segment from `replayer.session.plan_session`.
- **Decision.** A turn is predicted long if `p_long` is strictly above the threshold, as in `should_stage`. The operating point and every precision-recall curve point use this rule. The operating point is the `p` bound from 01's staging condition when the wait covers the staging time. These are classifier metrics, not live staging outcomes.
- **Staging scenarios.** Offline traces do not record P cache coverage or D handles. The evaluator reports the operating point for explicit pull and recompute scenarios with configurable missing-prefix counts. Non-tool turns update the global wait history but do not enter the classifier scores.
- **Configurations.** Each evaluates online on the `eval` half:
  - in-domain: preload the same benchmark's `train` history;
  - cross-workload: preload the other benchmark's `train` history, in both directions;
  - cold start: no preload.
- **Report.** Per benchmark, per category and overall, at each `L*_0(b)`:
  - precision and recall at the operating point;
  - the base rate of long turns;
  - scored tool turns, including how many have a wait estimate;
  - the fraction using `category` or `global` history rather than `default`;
  - a precision-recall curve over the threshold;
  - how often the predicted wait covers the transfer time for true long turns.

Report the number of replayable resume turns per workload, including non-tool turns.
Run `uv run python -m analysis.predictor_split --help` and `uv run python -m analysis.predictor_eval --help` for command options.

## KV staging

### Mechanism

During the tool wait, the staging manager sends P a warm-up request for the session's current prefix.
A long resume can then route `Pstaged>D`. If the staged blocks are still cached, P avoids recomputing that portion of the prefix.

The warm-up uses an `X-Request-Id` of the form `stage-<uuid>` to correlate the worker request with its staging record.
The request body contains:

- `model`, and `cache_salt` if the session's requests carry one;
- `prompt`: the stored prefix, which is the last prompt plus the generated token IDs captured from D's stream;
- `max_tokens: 1`, `stream: false`, `temperature: 0`;
- `kv_transfer_params` by `staging.mode`:
  - `pull`: D's handle with `do_remote_decode=True` and `do_remote_prefill=False`. P pulls `m_h` from D and recomputes `m_r`.
  - `recompute`: none. P recomputes the whole missing prefix. Results are labeled `recompute`.

A `pull` warm-up consumes D's handle. Its returned P params go unread, so P holds those blocks until `kv_lease_duration` expires. The log records this as `p_lease_unused`.

Staging admission follows this sequence:

1. The server [matches the event to a committed turn](#replay-boundary). Only an event with a tool observation can trigger staging.
2. The server computes `m_h` and `m_r` and asks the policy whether to stage. A `pull` needs a valid handle with `m_h > 0` and `m_h >= kv_recompute_threshold`; otherwise the warm-up uses `recompute`.
3. If the policy elects to stage, the manager requires `m_h + m_r > 0` and room under `staging.p_inflight_cap`. Both active P requests and pending warm-up reservations count toward admission. The manager rechecks capacity before dispatch.

Each failed check logs a reason code.

### D handle ownership

A `DHandle` holds D's params, `covered_tokens` (`remote_num_tokens`), and `t_issued` on the proxy clock.

- **Single owner.** `SessionState.take_handle()` returns the handle and clears it. The completion handler takes it for `D>P>D`; the staging manager takes it for `pull`.
- **Validity.** A handle is valid while `now - t_issued < proxy.d_handle_ttl_s`. The proxy TTL must be shorter than the worker TTL. D's `remote_blocks_expiry_time` is on the host monotonic clock that the proxy also reads. The proxy uses it only to recognize a pull that failed because the lease expired.
- **Issuers.** P-initiated routes normally yield a D handle. When a direct `D` request returns no handle, the previous valid handle still covers only its original prefix. If D returns a new handle with coverage, it supersedes the older one.
- **Failure.** A handle taken by a request that then fails is treated as consumed. If a D→P pull fails with HTTP 500 after D's lease deadline, the proxy prefills the full prompt once with fresh transfer parameters and records the route as `P>D` with reason `handle_expired`. The decision record keeps the failed prefill phase.
- **Overwrite and session end.** A new handle overwrites the stored one, and session end drops it. D's held blocks then expire by `decoder_kv_blocks_ttl`.

`deploy/config.yaml` sets `kv_load_failure_policy: fail`, so a pull with an invalid handle fails loudly instead of recomputing. The proxy never sends a handle it knows is invalid.

### Warm-up lifecycle

One staging record exists per session and turn. Worker progress and the disposition of the warm-up are independent.

```mermaid
stateDiagram-v2
    [*] --> SKIPPED: no admission
    [*] --> INFLIGHT: warm-up scheduled
    INFLIGHT --> SKIPPED: dispatch cap reached
    INFLIGHT --> READY: P returns 200
    INFLIGHT --> FAILED: HTTP error or timeout
```

| Disposition | Handling |
|---|---|
| `SKIPPED` | No warm-up was dispatched. |
| `USED` | The resume routes `Pstaged>D`. If the warm-up was still running, the resume logs its `late_wait_s`. Cache reuse is measured separately. |
| `FALLBACK` | A warm-up failed and the long resume routes `P>D`. A `pull` handle taken at dispatch remains consumed. |
| `UNUSED` | A short resume routes `D`. Warmed blocks on P stay evictable; the log records local compute and P time. |
| `ABANDONED` | Ended sessions release waiting resumes; cancellation or invalidated prefixes can also close the record. An unsent warm-up is dropped. Sent warm-ups finish in the background because aborting HTTP does not stop an in-flight NIXL read. |

Shutdown waits for sent warm-ups before closing the worker clients.

**Reuse check.** On a `Pstaged>D` request, the completion handler compares P's reported cache hits with the stored prefix length rounded down to a full worker cache block. A shortfall logs `reuse_miss` with both values.

## Configuration

[`deploy/config.yaml`](../deploy/config.yaml) owns the shipped configuration. `reactive`, `predictive`, `stage_always` and `oracle` need the thresholds file from the [cost model](01_math_model.md). [`proxy/cost.py`](../proxy/cost.py) evaluates the final-route and staging thresholds and rejects objectives other than `completion_time`. The table's `theta_r_tokens` must match the workers' `kv_recompute_threshold`. The three staging policies also need a complete `staging` section.

Staging requires an explicit `vllm.serve_args.block-size`. The proxy uses that size for reuse accounting and rejects overrides in `vllm.extra_args`. The proxy validates the table's structure and requires its rows to start at `b = 0`. The benchmark validates the calibrated table against the pinned serving profile before E1. [Routing table contract](01_math_model.md#71-offload-thresholds)

## Decision log schema

[`proxy/records.py`](../proxy/records.py) defines the `proxy.jsonl` schema and reason codes.
Tool-call records keep ground truth for evaluation and record the load and cutoff at the staging decision.
Use the tool-call values when evaluating that decision. The load and cutoff can differ from the resume's.
Staging records report unused local compute separately from unused transfer. Worker cache-hit usage combines local hits
and external KV transfers, so it cannot attribute waste to a specific pull. An unavailable transfer count is recorded as null.

The run-level `proxy_drained` event confirms shutdown finished warm-ups and closed worker I/O.
Benchmarking must check it for the current run before accepting final metrics.
A process exit code alone does not confirm the drain.

## Test plan

Unit and mock end-to-end tests run locally with `tests/support/mock_vllm.py`. Hardware validation belongs to [04_benchmarking.md](04_benchmarking.md).

### Mock extensions

- **`MockFabric`.** One object shared by the P and D mocks. It tracks D handles by `remote_request_id`. A P pull of an unknown, consumed or expired handle returns HTTP 500, as `kv_load_failure_policy: fail` does. A successful pull marks the handle consumed.
- **Fault injection.** Fail the next matching P request or pause it until the test releases it.
- **Handle TTL.** A short configurable TTL that models `decoder_kv_blocks_ttl`.
- **Direct-D handle switch.** `direct_returns_handle` (default `false`) makes D return params for a request without `kv_transfer_params`, for the G1g outcome.
- **Prefix-hit alignment.** `cache_align_tokens` rounds cache hits down to a block size.

### Unit tests

- `test_category.py`: `cd` stripping, environment assignments, paths, fallback to `name`, BrowseComp-Plus names.
- `test_predictor.py`: the CDF formula, the three selection branches at `K` and `K+1`, only single-tool turns training `L[f]` and `W[f]`, update after routing, preload scaling by `latency_scale`, and rejection of invalid turns.
- `test_predictor_split.py`: the hash is stable across processes; the training share follows `--train-percent`; the sets are disjoint and cover every session; the history file holds one row per replayable `train` turn, with its append length; the header matches `split.json`.
- `test_predictor_eval.py`: report coverage across both workloads and all preload configurations; reject split and history artifacts that do not match the trace and planner inputs.
- `test_cost.py`: `final_thresholds` and `should_stage` against 01's worked examples; rejection of a wrong `objective`.
- `test_staging.py`, with an httpx mock transport: single-owner handle use, each staging check and shutdown draining.
- Boundary validation: a malformed `agentic` field gives HTTP 400. Unknown sessions and stale events are logged and ignored. The `oracle` block never reaches a non-oracle policy.

### End-to-end tests (replayer, proxy, mock P and D)

- **Parity.** `upstream_offload` against the reference, as in [Parity definition](#parity-definition).
- **Baseline flows.** `decode_inline` and `upstream_offload`, including pulls into a cold P cache.
- **Reactive.** Short routes `D`. Long routes `D>P>D` with a valid handle and `P>D` with none or an expired one. A long append after short turns pulls only the covered tokens, and P recomputes the rest.
- **Staging, driven by `oracle`.** Tests cover pull and recompute, including admission, failure, and abandonment. On a successful warm-up, a long append routes `Pstaged>D` with `cached_tokens` equal to the aligned prefix. A delayed warm-up ends `USED` with `late_wait_s > 0`.
- **Predictive.** A preloaded history that marks one category long stages that category only. A false long ends `UNUSED`, and a missed long routes as `reactive` would.
- **Stage always.** Every `tool` observation stages when the checks pass.
- **Output equivalence.** `analysis/equivalence.py` reports identical tokens across all policies with greedy decoding.

## Risks

| Risk | Signal | Response |
|---|---|---|
| P does not reuse blocks pulled by a warm-up under load | 04's retention check, `reuse_miss` on staged resumes | Follow the [G1 fallback](04_benchmarking.md#g1-standard-pd) and repeat the affected checks. |
| Unused P leases from `pull` warm-ups take P memory | `p_lease_unused`; P's expired-lease counter | Lower `staging.p_inflight_cap` |
| Late warm-ups queue behind P prefills | `late_wait_s` distribution | Lower `staging.p_inflight_cap` |
