# Policies: extended vLLM proxy, predictor and KV staging

This plan covers the proxy that runs every policy in an experiment. It owns:

- the port of vLLM's multi-turn disaggregation proxy and parity with it;
- the policy definitions;
- the tool-output length predictor and its offline evaluation;
- the held-out split of sessions and the predictor history files;
- the KV staging mechanism and its failure handling;
- the proxy log schema;
- unit tests and mock end-to-end tests;
- deleting `router/` once the proxy reaches parity.

Global decisions and the interfaces between workstreams are in [00_master_plan.md](00_master_plan.md). This plan consumes:

- cost equations, the offload thresholds and the staging condition from [01_math_model.md](01_math_model.md);
- session traces from [02_agent_traces.md](02_agent_traces.md);
- hardware gates, measured parameters, server settings and the experiment matrix from [04_benchmarking.md](04_benchmarking.md).

## Requirements

- P and D run stock vLLM at the version pinned in `deploy/versions.lock`. A worker change is allowed only if stock vLLM cannot support a required mechanism. Such a change must be raised as an open question first.
- The unmodified upstream proxy is the baseline. The `upstream_offload` policy must reproduce its behavior exactly.
- One policy runs per proxy process. It is selected with `--policy` at startup.
- The route at tool return always uses the actual append length. Prediction only decides whether to pre-stage the prefix KV on P during the tool wait. A misprediction costs efficiency, never correctness.
- The proxy never releases D's held blocks explicitly. D frees them when P reads them or when `decoder_kv_blocks_ttl` expires.
- The replayer contract in `replayer/replay.py` stays as it is. The proxy adapts to it.
- Tools never run on serving machines. The proxy sees only recorded lengths and replayed waits.

## Components and ownership

```mermaid
flowchart TB
    RP[Replayer]

    subgraph proxy["Proxy process (proxy/server.py)"]
        IN[Request handler<br/>validates agentic metadata]
        EV[Event handler<br/>validates tool_call and session_end]
        POL[Policy<br/>route and decide_staging]
        EXE[Plan executor<br/>upstream-derived P and D calls]
        SS[(Session store<br/>prefix IDs, D handle,<br/>staging record)]
        PR[Predictor<br/>category key, length and wait histories]
        CO[Cost inputs<br/>L*, transfer time, staging condition]
        ST[Staging manager<br/>background warm-up tasks]
        LG[Decision log<br/>proxy.jsonl]
    end

    SP[Split tool<br/>analysis/predictor_split.py]
    HF[(Split and history files)]
    TH[(thresholds.yaml from 01)]

    P[vLLM P]
    D[vLLM D]

    RP -->|POST /v1/completions| IN
    RP -->|POST /agentic/tool_call<br/>POST /agentic/session_end| EV

    IN --> POL
    POL --> EXE
    EXE -->|prefill, max_tokens=1| P
    EXE -->|generate, streamed| D
    EXE <--> SS
    IN -->|actual lengths and waits| PR

    EV --> PR
    EV --> POL
    POL -->|StageDecision| ST
    ST -->|warm-up, max_tokens=1| P
    ST <--> SS

    SP --> HF
    HF -->|preload| PR
    TH --> CO
    CO --> POL
    PR --> POL

    IN --> LG
    EV --> LG
    EXE --> LG
    ST --> LG

    P <-->|NIXL KV transfer| D
```

| Component | File | Responsibility | Owns |
|---|---|---|---|
| Upstream reference | `proxy/upstream/` | Unmodified copy of the pinned upstream proxy, used only for parity tests | Source, license, provenance record |
| Request handler | `proxy/server.py` | Validates the `agentic` field and the prompt against session state. Strips metadata before forwarding. | The boundary contract for completion requests |
| Event handler | `proxy/server.py` | Validates tool events. Strips the `oracle` block for every policy except `oracle`. | The boundary contract for tool events |
| Plan executor | `proxy/executor.py` | Runs a `RoutePlan` with upstream's request sequence. Streams D's response back. Captures D's transfer params and generated token IDs. | HTTP clients, the P in-flight counter |
| Session store | `proxy/session.py` | Per-session state and D handle ownership | `SessionState`, `DHandle` |
| Policy | `proxy/policies/` | Pure decisions: the route for a request and whether to stage at a tool call | Nothing; it reads state and returns decisions |
| Predictor | `proxy/predictor.py`, `proxy/category.py` | Category key, per-category length and wait histories, `p_long` and the wait distribution, history preload | Histories, the history file format |
| Cost inputs | `proxy/cost.py` | Loads the thresholds file and evaluates the thresholds, the transfer-time function and the staging condition | Nothing; values come from the thresholds file |
| Staging manager | `proxy/staging.py` | Runs warm-ups, enforces the P queue cap, drives the staging state machine | Background tasks, staging records |
| Decision log | `proxy/records.py` | Typed records for every decision and outcome | The log schema |
| Split tool | `analysis/predictor_split.py` | Splits each benchmark's sessions into training and evaluation halves. Writes the split file and the training-half history file. | The split rule |
| Offline evaluation | `analysis/predictor_eval.py` | Runs the predictor over traces and reports accuracy at the thresholds | Evaluation reports |

Policies never send HTTP requests and have no response hook. Session bookkeeping happens in one place: the executor and the request handler.

## Upstream base and parity

### Source

- Copy `examples/disaggregated/disaggregated_serving/disagg_proxy_multiturn.py` from the vLLM release tag pinned in `deploy/versions.lock` into `proxy/upstream/disagg_proxy_multiturn.py`. Do not edit it. Verify the path at the pinned tag; if the file has moved, record the new path in `PROVENANCE`.
- Add `proxy/upstream/LICENSE` with the Apache-2.0 text. The upstream file carries an `SPDX-License-Identifier: Apache-2.0` header.
- Add `proxy/upstream/PROVENANCE` with the source URL, the tag, the resolved commit SHA, the retrieval date and the file's SHA-256.
- `proxy/server.py` and `proxy/executor.py` start from that file. Their module docstrings name the upstream file and commit, and keep the SPDX header.

### Upstream behavior to preserve

These points are the exact behavior of `disagg_proxy_multiturn.py` at tag `v0.34.0` (`sha256: d6c1459bd706e9d68c7bd36e53e3b5b11345413db31c8b4d2d5c27532d469c34`) and define `upstream_offload`:

- **Session key.** `conversation_id` is a top-level body field. The proxy pops it before forwarding. Without it, the turn runs without cache reuse.
- **Handle cache.** A per-conversation cache stores D's `kv_transfer_params`. A `get` removes the entry, so each handle is used at most once. Entries older than 450 s are dropped. That bound sits below the 480 s NIXL abort timeout.
- **P call.** The body is copied with `stream=False` and `max_tokens=1`. `max_completion_tokens`, `min_tokens` and `stream_options` are removed. With a cached handle, P gets it with `do_remote_decode=True` and `do_remote_prefill=False`. Without one, P gets placeholder params with null remote fields.
- **D call.** P's returned params get `remote_host` set to P's host and are attached to the D request.
- **Capture.** D's final stream chunk carries D's params. The proxy sets `remote_host` to D's host and caches them for the conversation.
- **Endpoints.** `POST /v1/completions`, `POST /v1/chat/completions` and `GET /health`.
- **Instances.** P and D are each chosen round-robin from their configured lists.

The P call keeps `return_token_ids`, as upstream does. Upstream's non-streaming branch returns `usage: None`, so replay and capture use the streaming path.

### Changes the extended proxy makes

| Change | Reason |
|---|---|
| Read the session key from `agentic.session_id` and strip `agentic` | Replayer contract |
| Add `POST /agentic/tool_call` and `POST /agentic/session_end` | Tool events drive staging and session cleanup |
| Keep D's params in `SessionState.d_handle`, valid for `proxy.d_handle_ttl_s` | Staging needs explicit handle ownership (see [D handle ownership](#d-handle-ownership)) |
| Add the direct-D path and the staged path | Policies other than `upstream_offload` |
| Use one P and one D from `deploy/config.yaml` | The experiments use 1P+1D |
| Write `proxy.jsonl` | Decision log |
| Return `x-agentic-route` and `x-agentic-request-id` headers | Existing replayer and analysis contract |

The non-streaming path stays as upstream wrote it. The replayer only streams, so no extension is needed there.

### Parity definition

`upstream_offload` and the reference copy must produce the same worker traffic for the same client requests. A test drives both proxies with one scripted multi-turn sequence, streaming and non-streaming. It sends `conversation_id` to the reference and `agentic` to the extended proxy. The test then compares the requests each mock worker recorded.

Equal after normalization:

- worker order and target (P or D) per request;
- the full JSON body, including `prompt`, `max_tokens`, `stream` and dropped fields;
- `kv_transfer_params`, with engine IDs, request IDs and ports normalized;
- the client-visible SSE lines, with completion IDs normalized.

Allowed differences: the `X-Request-Id` header, the metadata field name and the two response headers above.

The same harness runs against real workers in [04_benchmarking.md](04_benchmarking.md).

## Policies

### Shared definitions

- **Actual append length `n`.** The resume prompt must extend the session's stored prefix (`prompt[:len(prefix)] == prefix`). Then `n = len(prompt) - len(prefix)`. The request handler also checks `n == agentic.new_tokens`. This one value is what every route compares against the thresholds.
- **Prefix mismatch.** If the prompt does not extend the stored prefix, the handler logs `prefix_mismatch`. It drops the handle, closes any staging record and routes the request as `P>D`. This keeps correctness when a chat template rewrites history.
- **P-missing estimates `m_h` and `m_r`.** The tokens P lacks for the stored prefix, split by how they can reach P. `p_len` is the prompt length of the last P request that completed for this session, and `h` is the stored handle's `covered_tokens` (0 without a valid handle).
  - `m_h = max(0, h - p_len)`: tokens D's handle covers. P can pull them.
  - `m_r = len(prefix) - max(p_len, h)`: tokens appended during `D`-routed turns. Direct `D` requests return no handle, so no handle covers them, and P must recompute them.
  - `m = m_h + m_r`. Both are upper bounds, because P may have evicted blocks. The P call's `cached_tokens` shows the true value after the fact.
- **Decode batch `b`.** The number of D requests that have streamed their first token and not yet finished. These are the sequences in D's decode batch, which is what 01's thresholds are indexed by. The proxy logs this count once per `proxy.load_log_s` in a `load` record, and [04_benchmarking.md](04_benchmarking.md) defines its load points by the same count.

Route kinds. Labels go in `x-agentic-route` and the log.

| Label | P call | D call |
|---|---|---|
| `P>D` | Placeholder params; P computes what its prefix cache lacks | P's returned params |
| `D>P>D` | D's handle; P pulls what it lacks from D, or recomputes if fewer than `kv_recompute_threshold` (64) tokens | P's returned params |
| `Pstaged>D` | Placeholder params, after the warm-up; the prefix should hit P's cache | P's returned params |
| `D` | None | No params; D uses its own prefix cache |
| `<server>` | None | Colocated server with session affinity |

Every P/D policy routes the initial request as `P>D`.

**Final route at tool return.** `reactive`, `predictive`, `stage_always` and `oracle` share one function, `final_route`, in `proxy/policies/base.py`. It is the only place this rule lives. It uses the two thresholds that [01_math_model.md](01_math_model.md) defines and publishes:

- `L*_0(b)` applies when the turn's prefix is staged on P.
- `L*(b, m_h, m_r)` applies otherwise, because the missing tokens must reach P on the critical path: `m_h` by transfer and `m_r` by recompute.

The rule:

1. If the turn's staging record is `READY` or `INFLIGHT` and `n >= L*_0(b)`, route `Pstaged>D`.
2. Else, if `n < L*(b, m_h, m_r)`, route `D`.
3. Else, if the session holds a valid D handle, route `D>P>D`.
4. Else, route `P>D`.

Prediction changes only which staging record exists. Without a staging record, the rule is exactly `reactive`'s.

### Per-policy behavior

| Policy | Initial request | At tool call | At resume (`resume` or `final`) |
|---|---|---|---|
| `upstream_offload` | `P>D` | Log only | `D>P>D` if a valid handle exists, else `P>D`. This is upstream's rule. |
| `decode_inline` | `P>D` | Log only | `D` |
| `reactive` | `P>D` | Log only | `final_route` with no staging record |
| `predictive` | `P>D` | Predict `p_long` and the wait distribution. Stage if the staging condition holds and the checks pass. | `final_route` |
| `stage_always` | `P>D` | Stage on every tool observation of kind `tool`, if the staging checks pass. No prediction and no staging condition. | `final_route` |
| `oracle` | `P>D` | Read `oracle.new_tokens` and `oracle.wait_s`. Stage if `new_tokens >= L*_0(b)` and the staging condition holds with `p_long = 1`. | `final_route` |
| `colocated` | Pick the server with the fewest sessions, then keep it | Log only | Same server |

Notes:

- `decode_inline` never uses D handles. D's held blocks for its sessions expire by `decoder_kv_blocks_ttl`.
- `reactive`, `predictive`, `stage_always` and `oracle` keep only the newest handle. A new handle from D overwrites the stored one.
- `oracle` is the upper bound for prediction. Its staging condition uses the true wait, so it also bounds the wait estimate.
- `stage_always` isolates the value of prediction. It gets every staging gain that `predictive` can get and pays the waste of staging on every short output. `predictive` earns its place only by matching `stage_always`'s gain with less waste, which matters when P is loaded or its cache is under pressure ([01_math_model.md](01_math_model.md)).
- `colocated` runs on the `colocated` deployment: two plain vLLM servers with no KV connector. Its logic is ported unchanged from `router/policies/colocated.py`. It uses the same request handler, executor and log, so its measurements are comparable.
- Observations of kind `scaffold` or `user` never trigger staging. Their appends still route through `final_route`.

### Policy interface

```python
class Policy(ABC):
    name: ClassVar[str]
    needs_pd: ClassVar[bool]  # requires exactly one kv_producer and one kv_consumer

    @abstractmethod
    def route(self, session: SessionState | None, req: ValidatedRequest) -> RoutePlan:
        """Return the route for one completion request. Must not mutate session."""

    def decide_staging(self, session: SessionState, event: ToolEvent) -> StageDecision:
        """Return whether to stage this turn. Default: StageDecision.no("policy")."""
```

`ValidatedRequest` carries `n`, `m_h`, `m_r`, `b`, the request kind, the handle state and the staging record state. `ToolEvent` carries the validated event. Its `oracle` field is `None` for every policy except `oracle`. `StageDecision` carries the decision, a reason code, the warm-up mode and the predictor outputs used.

## Predictor

The predictor is inspired by Continuum (arXiv 2511.02230). Continuum predicts tool-call duration per tool to set a KV-cache time-to-live. This project keeps its category key, online history and cold-start rule, and applies them to output length. It also uses Continuum's duration distribution for the wait estimate.

### Category key

`proxy/category.py` maps one observation to a key. The same function serves the proxy, the split tool and the offline evaluation.

- **SWE-bench (mini-SWE-agent).** Start from the full command string in the observation's `args.command`, which [02_agent_traces.md](02_agent_traces.md) records.
  1. Repeatedly strip a leading `cd <path> &&` or `cd <path>;`.
  2. Strip leading `NAME=value` environment assignments.
  3. Take the first whitespace-separated word.
  4. Take its basename, so `/usr/bin/python3` becomes `python3`.
- **Fallback.** If `args.command` is missing, use the observation `name`.
- **BrowseComp-Plus.** Use the tool name as is: `search` or `get_document`.
- **Non-tool observations.** `scaffold` and `user` observations get no key and are never staged.

The rules stay this small. Every rule has a unit test with a real command taken from captured traces.

### History and estimate

For each category f, the predictor keeps two online histories:

- `L[f]`: observed output lengths in tokens (`output_len_tokens`).
- `W[f]`: observed tool waits in seconds.

It also keeps the global histories `L[*]` and `W[*]` over all categories.

The empirical CDF follows Continuum: `F(x, f) = (1/|S[f]|) · Σ_{s in S[f]} 1[s <= x]`.

Selection with `K = predictor.min_history` (default 20):

1. If the total history has `K` or fewer entries, use the default: `p_long = predictor.default_p_long` (default 0) and no wait estimate. The policy then does not stage, so it behaves like `reactive`.
2. Else, if `|L[f]| <= K`, use the global distribution.
3. Else, use the per-category distribution.

Outputs for one observation:

- `p_long = 1 - F_L(L*_0(b) - 1, f)`: the fraction of history at or above the staged-offload threshold `L*_0(b)`.
- The wait CDF `F_W(·, f)`. The staging condition reads from it.
- `source`: `default`, `global` or `category`, plus the history size used.

**Multi-observation turns.** Turn `p_long` is the maximum over the turn's tool observations. This underestimates a turn whose outputs are only long in sum. Such turns are rare in mini-SWE-agent traces, and the log records `n_observations` so their effect can be measured. The turn's wait estimate uses the category of its longest-predicted observation.

**Prediction target.** The predictor predicts tool output tokens. The route compares `n`, which also includes chat-template tokens around each observation. The overhead is a few tokens per observation, far below any plausible threshold. Offline evaluation labels turns with the exact `n` (see [Offline evaluation](#offline-evaluation)), so the gap shows up in the reported accuracy.

### Update timing

- **Length.** Updated when the resume arrives. `agentic.observations` carries each observation's `output_len_tokens`. Categories come from the stored tool event for that turn, matched by position.
- **Wait.** Updated when the resume arrives. The value is `t_recv(resume) - t_recv(tool_call event)`, both from the proxy clock. Only single-observation turns update `W[f]`. Every turn updates `W[*]`.
- **Ordering.** Updates happen after the resume's route decision. A turn never sees its own outcome.

### Training split and history files

`analysis/predictor_split.py` owns the split. For one benchmark's converted trace file it:

1. assigns each session to a half by a stable hash: `int.from_bytes(sha256(session_id.encode()).digest()[:8], "big") % 2`, where 0 is `train` and 1 is `eval`;
2. writes `analysis/predictor/<benchmark>/split.json` with the hash rule, the source file's SHA-256 and the sorted session IDs of each half;
3. writes `analysis/predictor/<benchmark>/history.jsonl` from the `train` half only.

The history file has one header line with the benchmark, the source SHA-256 and the training session IDs. Each following line is one tool observation in session and turn order: `session_id`, `turn_idx`, `category`, `output_len_tokens` and the unscaled turn wait from `replayer.session.plan_session`. `proxy/predictor.py` defines and loads this format. Both files are small and contain no text, so they are committed, and every machine that runs the proxy has them.

```bash
python -m analysis.predictor_split TRACES.jsonl --benchmark swebench-verified
```

Contract between this plan and [04_benchmarking.md](04_benchmarking.md):

- **In-domain runs.** A `predictive` run preloads the `train` history of the benchmark it replays.
- **Cross-workload runs.** A `predictive` run preloads the `train` history of the other benchmark.
- **Replayed sessions.** Plan 04 chooses the sessions each run replays. It replays the `eval` half of the benchmark from `split.json`, for every policy, so all policies see the same sessions.
- **Leakage check.** At startup the proxy loads the history's training session IDs. A request for a session in that set logs a `history_overlap` record. A nonzero count invalidates an in-domain run.
- **Wait scaling.** Preloaded waits are multiplied by `replay.latency_scale`, because the replayer scales every wait by that factor.
- **Cold start.** With `predictor.history_file` unset, the predictor starts empty and learns online.

### Tool arguments

The proposal names tool arguments as a predictor input. The predictor uses category history only. Argument-derived features, such as the line limit in `head -n N`, are deferred ([00_master_plan.md](00_master_plan.md)).

### Offline evaluation

`analysis/predictor_eval.py` replays the predictor over trace files in session order, turn by turn, with the same update timing as the proxy.

- **Labels.** A turn is long if `n >= L*_0(b)`, at the `b` values and objectives in the thresholds file. `n` comes from `replayer.session.plan_session`, which gives each turn's exact appended segment. `p_long` uses the same `L*_0(b)`.
- **Decision.** For the curve, a turn is predicted long if `p_long >= threshold`. At the operating point, the threshold is the one implied by the staging condition in [01_math_model.md](01_math_model.md) with the wait term ignored.
- **Splits.** Every configuration evaluates online on the `eval` half from `split.json`:
  - in-domain: preload the same benchmark's `train` history;
  - cross-benchmark: preload the other benchmark's `train` history, in both directions;
  - cold start: no preload.
- **Report.** Per benchmark, per category and overall:
  - precision and recall at `L*_0(b)`;
  - base rate of long turns;
  - coverage, meaning the fraction of turns decided by `category` or `global` rather than `default`;
  - a precision-recall curve over the threshold;
  - results at `K = 20` and `K = 100`, and across the `L*_0(b)` values in the thresholds file.
- **Wait.** Also report how often the predicted wait covers the transfer time for true long turns, using the transfer-time function from the thresholds file.
- **Output.** `runs/predictor_eval/<name>/report.json` and `per_category.csv`.

## KV staging

### Mechanism

During the tool wait, the staging manager sends P a warm-up request for the session's current prefix. At tool return, a long resume routes `Pstaged>D`. P should then hit its prefix cache and prefill only the new tokens, and D pulls only the KV it lacks.

Warm-up request body:

- `model`, and `cache_salt` if the session's requests carry one. Without the same salt there is no prefix hit.
- `prompt`: the stored prefix, which is the last prompt plus the generated token IDs captured from D's stream.
- `max_tokens: 1`, `stream: false`, `temperature: 0`.
- `X-Request-Id: stage-<session>-<turn>-<uuid>`.
- `kv_transfer_params` depends on the mode:
  - `pull`: D's handle with `do_remote_decode=True` and `do_remote_prefill=False`, as upstream builds it. P pulls the tokens it lacks from D, or recomputes them if there are fewer than `kv_recompute_threshold`.
  - `recompute`: no `kv_transfer_params`. P computes the missing tokens itself.

Facts the design depends on:

- P already caches every prompt it has processed for the session. Staging matters when P lacks many tokens: after turns routed `D`, or after P evicted blocks. Tokens from `D`-routed turns are `m_r`, which P recomputes in either mode, so staging hides that recompute as well as the pull. Under `upstream_offload`, P usually lacks only D's generated tokens. Those are often fewer than `kv_recompute_threshold`, so P recomputes them.
- A `pull` warm-up consumes D's handle. After P's read completes, D frees its held blocks. They stay in D's prefix cache until evicted, so a later `D` route still hits.
- A `pull` warm-up returns P params that no D request reads. P holds those blocks until `kv_lease_duration` (default 30 s) expires. This costs P memory for that time and counts in P's expired-lease counter. The log records it.
- A `recompute` warm-up leaves D's handle unused. The handle stays valid for a later `D>P>D` until it expires.

Staging is chosen per turn only if all of these hold:

1. The policy's `decide_staging` returns stage.
2. `staging.mode` is not `off`.
3. The session's response for this turn is finalized, so the prefix and handle are known. The manager waits for it for at most `staging.response_wait_s`.
4. The stored prefix length equals the event's `prefix_len`.
5. P in-flight requests (real prefills plus warm-ups, counted by the proxy) are below `staging.p_inflight_cap`.
6. For `pull`: the session holds a valid handle and `m_h >= kv_recompute_threshold`. P pulls the covered part and recomputes `m_r`. Otherwise the manager uses `recompute` if `m > 0`. If `m == 0`, it skips the warm-up, because P already holds the prefix.

Each failed check produces a logged reason code.

### D handle ownership

A `DHandle` holds D's params, `covered_tokens` (`remote_num_tokens`), `t_issued` on the proxy clock and the source turn.

- **Single owner.** `SessionState.take_handle()` returns the handle and clears it. Only the executor (for `D>P>D`) and the staging manager (for `pull`) call it.
- **Validity.** A handle is valid if `now - t_issued < proxy.d_handle_ttl_s`. The default is `decoder_kv_blocks_ttl` minus 30 s, which 04 sets. The margin covers request latency between the proxy and D. The proxy does not compare against `remote_blocks_expiry_time`, because that value is on D's monotonic clock.
- **Partial coverage.** Direct `D` requests return no transfer handle ([04_benchmarking.md](04_benchmarking.md)), so only `P>D`, `D>P>D`, and `Pstaged>D` responses issue a `DHandle`. After inline turns routed `D`, the stored handle covers only up to the last P-initiated turn; P pulls that covered part and computes the tokens appended during intermediate `D` turns.
- **Consumed by a failed request.** A handle taken by a request that then fails is treated as consumed. Its state on D is unknown.
- **Overwritten or abandoned.** When D returns a new handle, it overwrites the stored one. At session end, the stored handle is dropped. In both cases D's held blocks expire by `decoder_kv_blocks_ttl`.

`kv_load_failure_policy: fail` is set in `deploy/config.yaml`. A pull with an expired or consumed handle fails loudly; it does not recompute silently. The proxy never sends a handle it knows is invalid.

### State machine

One staging record exists per session and turn.

```mermaid
stateDiagram-v2
    [*] --> SKIPPED: decision is no, or a check fails
    [*] --> INFLIGHT: warm-up sent
    INFLIGHT --> READY: P returns 200
    INFLIGHT --> FAILED: HTTP error or timeout
    INFLIGHT --> LATE: resume is long before warm-up ends
    LATE --> USED: warm-up ends, real request sent
    LATE --> FALLBACK: warm-up fails
    READY --> USED: resume is long
    READY --> UNUSED: resume is short
    INFLIGHT --> UNUSED: resume is short (warm-up completes in background)
    FAILED --> FALLBACK: resume is long
    FAILED --> UNUSED: resume is short
    INFLIGHT --> ABANDONED: session ends
    READY --> ABANDONED: session ends
    USED --> [*]
    UNUSED --> [*]
    FALLBACK --> [*]
    SKIPPED --> [*]
    ABANDONED --> [*]
```

Case handling:

| Case | Handling |
|---|---|
| Warm-up late | The real request waits for the warm-up. The warm-up is doing the transfer the reactive path would do anyway. The log records `late_wait_s`. |
| Warm-up failed | Long resume: the executor routes `P>D`, and P computes what it lacks. A `pull` handle is consumed. Short resume: `D`. |
| Warm-up unused (short output) | Route `D`. The staged blocks on P stay evictable. The log records the wasted tokens and the warm-up's P time. |
| Cancellation | A warm-up not yet sent is dropped. A sent warm-up is never aborted: neither HTTP cancellation nor `POST /abort_requests` stops an in-flight NIXL read (it still finishes in the background and consumes D's handle). |
| Stale or consumed handle | Not sent. The manager falls back to `recompute` if `m > 0`. |
| Event arrives after its resume | Ignored and logged as `stale_event`. |
| Event before the turn's response is finalized | The manager waits up to `staging.response_wait_s`, then skips with `response_not_ready`. |
| P queue cap reached | Skip with `p_inflight_cap`. |
| Session ends | Records close as `ABANDONED`. In-flight warm-ups finish in the background. |
| Proxy shutdown | `aclose` awaits all background tasks before closing clients. |

**Reuse check.** On every `Pstaged>D` request, the executor compares P's `usage.prompt_tokens_details.cached_tokens` with the expected hit: `align_down(len(prefix), staging.reuse_align_tokens)`. vLLM caches only full KV blocks, so the expected hit rounds down to the block size. A shortfall is logged as `reuse_miss` with both values. Per-request `cached_tokens` counts local prefix hits only, and the staged request loads nothing remotely, so the value is unambiguous. Plan 04 also checks P's prefix-hit metrics.

### Staging mode

`staging.mode` defaults to `pull`, where P retains and reuses blocks pulled during a warm-up as local prefix-cache hits. Two alternative modes exist for fallback or ablation:

| `staging.mode` | Behavior |
|---|---|
| `pull` | Warm-up pulls D's blocks during the tool wait; resume hits P's local prefix cache (default). |
| `recompute` | Warm-up recomputes the missing tokens on P during the wait without pulling from D. Logs and results label it `recompute`, never as a transfer. |
| `off` | `predictive`, `stage_always` and `oracle` stage nothing and match `reactive`. |

## Configuration inputs

All keys live in `deploy/config.yaml`, under `proxy:`, `cost:`, `predictor:` and `staging:`. Cost values are not copied into the config. The proxy reads them from `analysis/model/thresholds.yaml`, which [01_math_model.md](01_math_model.md) publishes. That file is authoritative for their names and equations.

| Key | Default | Meaning |
|---|---|---|
| `proxy.policy` | `upstream_offload` | One of the seven policies |
| `proxy.load_log_s` | 1.0 | Interval of the `load` record that logs `b` and P's in-flight count |
| `proxy.host`, `proxy.port` | `127.0.0.1`, `8000` | Listen address |
| `proxy.upstream_timeout_s` | 900 | Per worker request |
| `proxy.d_handle_ttl_s` | `decoder_kv_blocks_ttl` minus 30 s | Handle validity. 04 sets `decoder_kv_blocks_ttl`. |
| `cost.thresholds_file` | `analysis/model/thresholds.yaml` | Thresholds, the transfer-time function, the recompute cost and the staging constants from 01 |
| `cost.objective` | `completion_time` | Objective in `thresholds.yaml` used for routing. [04_benchmarking.md](04_benchmarking.md) uses this default for every run. |
| `predictor.min_history` | 20 | Continuum's K |
| `predictor.default_p_long` | 0.0 | Cold-start value |
| `predictor.history_file` | `null` | `history.jsonl` to preload; `null` for a cold start |
| `staging.mode` | `pull` | `pull`, `recompute` or `off` |
| `staging.p_inflight_cap` | none (required for staging) | P queue cap |
| `staging.response_wait_s` | 1.0 | Wait for the turn's response to finalize |
| `staging.reuse_align_tokens` | none (required for staging) | Expected prefix-hit granularity: the KV block size B recorded by [04_benchmarking.md](04_benchmarking.md) |

`proxy/cost.py` loads the thresholds file. It exposes `final_thresholds(b, m_h, m_r) -> (L*_0, L*)` and `should_stage(inputs) -> (bool, reason)`. `inputs` carries `p_long`, the wait CDF, `m_h` and `m_r`. `should_stage` implements the staging condition in [01_math_model.md](01_math_model.md). A unit test checks both functions against 01's worked examples.

The proxy refuses to start when a policy needs a missing input. `reactive`, `predictive`, `stage_always` and `oracle` need the thresholds file. `predictive`, `stage_always` and `oracle` also need every `staging.*` key.

## Decision log schema

`proxy.jsonl` holds one JSON object per line. Every record has `event`, `t` (proxy clock), `run_id`, `policy` and `session_id` (`null` for run-level records). Records are typed dataclasses in `proxy/records.py`, so the schema has one home in code.

| `event` | When | Fields |
|---|---|---|
| `request` | A completion request finishes or fails | `request_id`, `turn_idx`, `request_kind`, `prompt_len`, `n`, `m_h`, `m_r`, `route`, `route_reason`, `b`, `l_star_0`, `l_star_m`, `handle_state` (`valid`, `absent`, `expired`, `taken`), `handle_covered_tokens`, `staging_state`, `late_wait_s`, `reuse_expected`, `reuse_cached`, `reuse_miss`, `phases` (instance, role, `kv_in`, `kv_out`, `t_send`, `t_first_chunk`, `t_done`, `prompt_tokens`, `cached_tokens`, `status`, `error`), `t_recv`, `t_done`, `error` |
| `tool_call` | A tool event is processed | `turn_idx`, `prefix_len`, `n_observations`, `categories`, `category_source`, `history_n`, `p_long`, `wait_q50_s`, `wait_cover_prob`, `predicted_latency_s` (replayer value, logged only), `decision`, `reason`, `mode`, `m_h`, `m_r`, `truth_new_tokens`, `truth_wait_s` |
| `staging` | A staging record closes | `staging_id`, `turn_idx`, `mode`, `t_decide`, `t_send`, `t_done`, `status`, `final_state`, `http_status`, `error`, `prompt_tokens`, `cached_tokens`, `handle_consumed`, `p_lease_unused`, `wasted_tokens` |
| `predictor_update` | Histories are updated at resume | `turn_idx`, `categories`, `lengths`, `wait_s` |
| `predictor_preload` | Startup, once per run | `history_file`, `benchmark`, `source_sha256`, `n_observations`, `n_training_sessions`, `latency_scale` |
| `history_overlap` | First request of a session that is in the preloaded training set | None beyond the common fields |
| `session_end` | Session ends | `status`, `known`, `open_staging` |
| `load` | Every `proxy.load_log_s` | `b`, `p_inflight` (`session_id` is `null`) |

`truth_new_tokens` and `truth_wait_s` are copied from the `oracle` block for every policy, so precision and recall can be computed online. Only the event handler reads them. Non-oracle policies never see them.

Reason codes are enums in `proxy/records.py`. Examples: `short`, `staged`, `handle_valid`, `no_handle`, `prefix_mismatch`, `cold_start`, `below_threshold`, `wait_too_short`, `p_inflight_cap`, `response_not_ready`, `stale_event`, `m_zero`, `mode_off`.

## Files

### Create

| Path | Content |
|---|---|
| `proxy/__init__.py` | Package marker |
| `proxy/upstream/disagg_proxy_multiturn.py`, `LICENSE`, `PROVENANCE` | Unmodified reference |
| `proxy/server.py` | FastAPI app, boundary validation, endpoints, CLI (`--config`, `--policy`, `--log`, `--run-id`, `--set`) |
| `proxy/executor.py` | Upstream-derived P and D calls, stream relay, capture of handles and token IDs, P in-flight counter |
| `proxy/session.py` | `SessionState`, `DHandle`, `SessionStore` |
| `proxy/staging.py` | Staging manager and state machine |
| `proxy/predictor.py` | Histories, CDFs, cold-start selection, history file format and preload |
| `proxy/category.py` | Category key normalization |
| `proxy/cost.py` | Thresholds, transfer time, staging condition |
| `proxy/records.py` | Log record types and reason codes |
| `proxy/policies/__init__.py` | Registry and `make_policy` |
| `proxy/policies/base.py` | `Policy`, `RoutePlan`, `Phase`, `StageDecision`, `final_route` |
| `proxy/policies/upstream_offload.py`, `decode_inline.py`, `reactive.py`, `predictive.py`, `stage_always.py`, `oracle.py`, `colocated.py` | One policy each |
| `analysis/predictor_split.py` | Split and history file CLI |
| `analysis/predictor/<benchmark>/split.json`, `history.jsonl` | Committed outputs of the split tool, one directory per benchmark |
| `analysis/predictor_eval.py` | Offline evaluation CLI |
| `tests/test_parity.py`, `tests/test_policies_e2e.py`, `tests/test_staging.py`, `tests/test_predictor.py`, `tests/test_predictor_split.py`, `tests/test_category.py`, `tests/test_cost.py` | Tests |
| `traces/fixtures/staging_sessions.jsonl` | Checked-in fixture with short and long appends around a test threshold |

### Modify

| Path | Change |
|---|---|
| `tests/mock_vllm.py` | Shared `MockFabric` for handle state, failure and delay injection, handle expiry, direct-D handle switch, prefix-hit alignment. Remove release-request handling. |
| `tests/test_e2e.py` | Import the proxy, not the router. Rename the router policies `always_offload` to `upstream_offload` and `baseline_disagg` to `decode_inline`. Delete the D-block release tests and the `release` parametrization. Replay-only tests are unchanged. |
| `tests/test_deploy.py` | Replace the `router.release_d_blocks` override with a `proxy.*` key |
| `deploy/config.yaml` | Rename `router:` to `proxy:` and drop `release_d_blocks` and `release_prompt_token_id`. Add `cost:`, `predictor:` and `staging:`. Set `replay.target: proxy`. |
| `deploy/launch.py`, `deploy/run.py` | Start `python -m proxy.server`; log to `proxy.jsonl`; policy registry from `proxy.policies` |
| `common/config.py` | Rename `router_url` to `proxy_url`; update docstrings |
| `analysis/metrics.py`, `analysis/plots.py`, `analysis/equivalence.py` | Read `proxy.jsonl` and `cfg["proxy"]` |
| `README.md` | Entry point, policy names, layout table |

### Reuse from `router/`

| From | To | Note |
|---|---|---|
| `AgenticMeta` | `proxy/server.py` | Becomes the validated request type |
| `summarize_kv`, `fresh_remote_decode_params`, `pull_from_d_params` | `proxy/executor.py` | Checked against upstream's params in the parity test |
| `RoutePlan`, `Phase` | `proxy/policies/base.py` | Keep the validation in `__post_init__` |
| `ColocatedPolicy` | `proxy/policies/colocated.py` | Unchanged logic |
| httpx transport injection | `proxy/executor.py` | For unit tests |

The router's stream parsing in `_generate_stream` and its `release_d_blocks` method are not reused. The relay follows upstream, with capture logic added to it.

### Delete

Delete `router/` after step 3 passes. The proxy's entry point is `python -m proxy.server`.

## Implementation steps

| # | Step | Exit check |
|---|---|---|
| 1 | Add the upstream reference with license and provenance. Verify the upstream behavior list at the pinned tag. Run the reference against the mock workers. | A test runs a two-turn conversation through the reference on the mock and sees P pull D's handle on turn 2. The SHA-256 matches `PROVENANCE`. |
| 2 | Build `proxy/server.py` and `proxy/executor.py` from upstream with the replayer contract, the log and `upstream_offload` only. | `test_parity.py` passes for streaming and non-streaming. A replayer run on the mock has zero failures. |
| 3 | Port `decode_inline` and `colocated`; the router's `baseline_disagg` maps to `decode_inline`. Rename config keys and remove the release keys. Switch deploy and analysis. Delete `router/`. | All tests in `tests/test_e2e.py` pass against the proxy with new names. `grep -rE "router\.|release_d_blocks" --include=*.py` finds nothing. Hand the proxy to 04 for the hardware parity run. |
| 4 | Add `DHandle` ownership, prefix capture, request validation and `reactive`. | Reactive e2e tests pass (see below). Every `request` record carries `n`, `m_h`, `m_r`, `route_reason` and `handle_state`. |
| 5 | Add `category.py`, `predictor.py`, `predictor_split.py` and `predictor_eval.py`. Commit the split and history files for both benchmarks. This step can run in parallel with 2 to 4. | Unit tests pass. The evaluation report exists for both benchmarks, with in-domain, both cross-benchmark and cold-start results at `K = 20` and `K = 100`. |
| 6 | Add `staging.py`, `oracle` and `stage_always`. | Every row of the staging case table has a passing mock test. Staged resumes show `reuse_miss = false` on the mock. |
| 7 | Add `cost.py` with 01's equations, then `predictive`. | `test_cost.py` matches 01's worked examples. The predictive e2e test passes. Every `tool_call` record has a decision and reason. |
| 8 | Set `staging.reuse_align_tokens` from 04's recorded block size B. | `proxy/cost.py` and `deploy/config.yaml` match 04's recorded B. |

## Test plan

Unit tests and mock end-to-end tests run locally with `tests/mock_vllm.py`. Hardware validation belongs to [04_benchmarking.md](04_benchmarking.md), on the 4090 host with P and D on one GPU and on RunPod.

### Mock extensions

- **`MockFabric`.** One object shared by the P and D mocks. It tracks D handles by `remote_request_id`. A P pull of an unknown, consumed or expired handle returns HTTP 500, which models `kv_load_failure_policy: fail`. A successful pull marks the handle consumed.
- **Fault injection.** Fail, or delay by a set time, the next P request that matches a predicate. Delays create late warm-ups.
- **Handle TTL.** A short configurable TTL that models `decoder_kv_blocks_ttl`.
- **Direct-D handle switch.** `direct_returns_handle` (default `false`) controls whether D returns params for a request without `kv_transfer_params`. Tests cover the default `false` behavior and also validate the `true` path.
- **Prefix-hit alignment.** `cache_align_tokens` rounds cache hits down to a block size.

### Unit tests

- `test_category.py`: `cd` stripping, environment assignments, paths, fallback to `name`, BrowseComp-Plus names.
- `test_predictor.py`: the CDF formula, the three cold-start branches at `K` and `K+1`, multi-observation turns, update after routing, preload scaling by `latency_scale`, the training session set for the overlap check.
- `test_predictor_split.py`: the hash is stable across processes; the halves are disjoint and cover every session; the history file holds only `train` sessions; the header matches `split.json`.
- `test_cost.py`: thresholds and staging condition against 01's examples, and `cost.objective` selection.
- `test_staging.py`, with an httpx mock transport: every state transition, single-owner handle use, the P in-flight cap, `response_wait_s`, and shutdown draining.
- Boundary validation: a malformed `agentic` field gives HTTP 400. Unknown sessions and stale events are logged and ignored. The `oracle` block never reaches a non-oracle policy.

### End-to-end tests (replayer, proxy, mock P and D)

- **Parity.** `upstream_offload` against the reference, as defined in [Parity definition](#parity-definition).
- **Existing flows.** The current `decode_inline`, `upstream_offload`, cold-P and colocated tests, renamed.
- **Handle expiry.** A handle older than `proxy.d_handle_ttl_s` is never sent. A long resume then routes `P>D`.
- **Reactive.** Sequences of short then long and long then short appends. Short routes `D`. Long routes `D>P>D` with a valid handle and `P>D` without one. With `direct_returns_handle` off, a long append after short turns pulls only the covered tokens and P computes the rest.
- **Oracle.**
  - Long appends route `Pstaged>D`. P's `cached_tokens` on the real request equals the aligned prefix, and D pulls only the new tokens.
  - Short appends never stage.
  - A delayed warm-up gives `LATE` then `USED`.
  - A failing warm-up gives `FALLBACK` and route `P>D`.
  - A consumed or expired handle is never sent; the manager falls back to `recompute`.
- **Predictive.**
  - With a preloaded history that marks one category long, that category stages and others do not.
  - A wrongly predicted long turn gives `UNUSED` and routes `D`.
  - A missed long turn routes reactively.
  - Replaying a session from the history's training set logs `history_overlap`.
- **Stage always.** Every `tool` observation stages when the checks pass. A short output gives `UNUSED`.
- **Modes.** `recompute` sends warm-ups without params. `off` makes `predictive` and `stage_always` match `reactive` route for route.
- **Output equivalence.** `analysis/equivalence.py` reports identical tokens across all P/D policies with greedy decoding.

## Risks

| Risk | Signal | Response |
|---|---|---|
| P does not keep or reuse blocks pulled by a warm-up under load | 04's retention check; `reuse_miss` on staged resumes | `staging.mode` fallback (`recompute` or `off`), as in [Staging mode](#staging-mode) |
| Direct D requests return no `kv_transfer_params` | Default D behavior; 04's direct-D handle probe | Pulls cover up to the last P-routed turn. P recomputes tokens from intermediate `D` turns, and `m_r` shows it. If 04's probe finds a request form that makes D return a handle, `D` routes use it and `m_r` falls to 0. |
| D holds unused blocks until `decoder_kv_blocks_ttl` and loses KV capacity | D's KV cache usage in 04's metrics | 04 sizes the TTL. The cost applies to every P/D policy alike. |
| Unused P leases from `pull` warm-ups take P memory until `kv_lease_duration` expires | `p_lease_unused` count; P's expired-lease counter | Lower `staging.p_inflight_cap` |
| Late warm-ups add queueing on P | `late_wait_s` distribution | The cap; 01's condition with measured transfer time |
| Parity drift from upstream edits | `test_parity.py` | Keep upstream-derived code in `executor.py` and keep changes listed in this plan |
| Too few long outputs or too little history per category | Offline coverage and base rate | Report the global fallback and the K sensitivity. 02 owns trace coverage. |
| Training sessions replayed in an in-domain run | `history_overlap` count | Fix the run's session list to the `eval` half and rerun |
| Tool event arrives after the resume for very short waits | `stale_event` count | Expected and harmless; such waits cannot hide a transfer |

