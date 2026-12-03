# Policies: extended vLLM proxy, predictor and KV staging

This plan covers the proxy that runs every policy in an experiment. It owns the port of vLLM's multi-turn disaggregation proxy, the policies, the tool-output length predictor with its session split and offline evaluation, KV staging, the proxy log schema and the mock tests. The proxy replaces `router/`.

Global decisions and the interfaces between workstreams are in [00_master_plan.md](00_master_plan.md). This plan consumes the thresholds file from [01_math_model.md](01_math_model.md), session traces from [02_agent_traces.md](02_agent_traces.md), and gate verdicts and server settings from [04_benchmarking.md](04_benchmarking.md).

## Requirements

- P and D run stock vLLM 0.34.0, as pinned in `deploy/versions.lock`.
- The unmodified upstream proxy is the baseline. The `upstream_offload` policy reproduces its behavior exactly.
- One policy runs per proxy process, selected with `--policy` at startup.
- The route at tool return always uses the actual append length. Prediction only decides whether to stage the prefix KV on P during the tool wait. A misprediction costs efficiency, never correctness.
- The proxy never releases D's held blocks explicitly. D frees them when P reads them or when `decoder_kv_blocks_ttl` expires.
- The proxy adapts to the replayer contract in `replayer/replay.py`, which stays as it is.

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
        CO[Cost inputs<br/>thresholds and staging condition]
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

    proxy --> LG

    P <-->|NIXL KV transfer| D
```

| Component | File | Responsibility | Owns |
|---|---|---|---|
| Upstream reference | `proxy/upstream/` | Unmodified copy of the upstream proxy, used only for parity tests | Source, license, provenance record |
| Request handler | `proxy/server.py` | Validates the `agentic` field and the prompt against session state. Strips metadata before forwarding. | The boundary contract for completion requests |
| Event handler | `proxy/server.py` | Validates tool events. Strips the `oracle` block for every policy except `oracle`. | The boundary contract for tool events |
| Plan executor | `proxy/executor.py` | Runs a `RoutePlan` with upstream's request sequence. Streams D's response back. Captures D's transfer params and generated token IDs. | HTTP clients, the P in-flight counter |
| Session store | `proxy/session.py` | Per-session state and D handle ownership | `SessionState`, `DHandle` |
| Policy | `proxy/policies/` | Pure decisions: the route for a request and whether to stage at a tool call | Nothing; it reads state and returns decisions |
| Predictor | `proxy/predictor.py`, `proxy/category.py` | Category key, length and wait histories, `p_long` and the wait distribution, history preload | Histories, the history file format |
| Cost inputs | `proxy/cost.py` | Loads the thresholds file. Exposes `final_thresholds` and `should_stage`. | Nothing; values come from the thresholds file |
| Staging manager | `proxy/staging.py` | Runs warm-ups, enforces the P queue cap, drives the staging state machine | Background tasks, staging records |
| Decision log | `proxy/records.py` | Typed records for every decision and outcome | The log schema |
| Split tool | `analysis/predictor_split.py` | Splits each benchmark's sessions into halves. Writes the split file and the training-half history file. | The split rule |
| Offline evaluation | `analysis/predictor_eval.py` | Runs the predictor over traces and reports accuracy, in-domain and cross-workload | Evaluation reports |

Policies send no HTTP requests. Session bookkeeping happens only in the executor and the request handler.

## Upstream base and parity

### Source

- Copy `examples/disaggregated/disaggregated_serving/disagg_proxy_multiturn.py` from vLLM tag `v0.34.0` into `proxy/upstream/disagg_proxy_multiturn.py`. Do not edit it.
- Add `proxy/upstream/LICENSE` with the Apache-2.0 text, matching the file's `SPDX-License-Identifier: Apache-2.0` header.
- Add `proxy/upstream/PROVENANCE` with the source URL, the tag, the commit SHA, the retrieval date and the file's SHA-256 (`d6c1459bd706e9d68c7bd36e53e3b5b11345413db31c8b4d2d5c27532d469c34`).
- `proxy/server.py` and `proxy/executor.py` start from that file. Their module docstrings name the upstream file and commit and keep the SPDX header.

### Upstream behavior to preserve

This is the behavior of `disagg_proxy_multiturn.py` at `v0.34.0`. It defines `upstream_offload`.

- **Session key.** `conversation_id` is a top-level body field. The proxy pops it before forwarding. Without it, the turn runs without cache reuse.
- **Handle cache.** A per-conversation cache stores D's `kv_transfer_params`. A `get` removes the entry, so each handle is used at most once. Entries older than 450 s are dropped, below the 480 s NIXL abort timeout.
- **P call.** The body is copied with `stream=False` and `max_tokens=1`. `max_completion_tokens`, `min_tokens` and `stream_options` are removed. `return_token_ids` is kept. With a cached handle, P gets it with `do_remote_decode=True` and `do_remote_prefill=False`. Without one, P gets placeholder params with null remote fields.
- **D call.** P's returned params get `remote_host` set to P's host and are attached to the D request.
- **Capture.** D's final stream chunk carries D's params. The proxy sets `remote_host` to D's host and caches them for the conversation.
- **Endpoints.** `POST /v1/completions`, `POST /v1/chat/completions` and `GET /health`.
- **Instances.** P and D are each chosen round-robin from their configured lists.

Upstream's non-streaming branch returns `usage: None`, so replay uses the streaming path. The non-streaming path stays as upstream wrote it.

### Changes the extended proxy makes

| Change | Reason |
|---|---|
| Read the session key from `agentic.session_id` and strip `agentic` | Replayer contract |
| Add `POST /agentic/tool_call` and `POST /agentic/session_end` | Tool events drive staging and session cleanup |
| Keep D's params in `SessionState.d_handle`, valid for `proxy.d_handle_ttl_s` | Staging needs explicit handle ownership |
| Add the direct-D path and the staged path | Policies other than `upstream_offload` |
| Use one P and one D from `deploy/config.yaml` | The experiments use 1P+1D |
| Write `proxy.jsonl` | Decision log |
| Return `x-agentic-route` and `x-agentic-request-id` headers | Existing replayer and analysis contract |

### Parity definition

`upstream_offload` and the reference copy must produce the same worker traffic for the same client requests. A test drives both proxies with one scripted multi-turn sequence, streaming and non-streaming. It sends `conversation_id` to the reference and `agentic` to the extended proxy, then compares the requests each mock worker recorded.

Equal after normalization:

- worker order and target (P or D) per request;
- the full JSON body, including `prompt`, `max_tokens`, `stream` and dropped fields;
- `kv_transfer_params`, with engine IDs, request IDs and ports normalized;
- the client-visible SSE lines, with completion IDs normalized.

Allowed differences: the `X-Request-Id` header, the metadata field name and the two response headers above.

The same harness runs against real workers in [04_benchmarking.md](04_benchmarking.md).

## Policies

### Shared definitions

- **Actual append length `n`.** The resume prompt must extend the session's stored prefix (`prompt[:len(prefix)] == prefix`). Then `n = len(prompt) - len(prefix)`, and the handler checks `n == agentic.new_tokens`. Every route compares this value against the thresholds.
- **Prefix mismatch.** If the prompt does not extend the stored prefix, the handler logs `prefix_mismatch`, drops the handle, closes any staging record and routes `P>D`.
- **Missing prefix `m_h` and `m_r`.** The tokens P lacks for the stored prefix, split by how they reach P. `p_len` is the prompt length of the session's last completed P request. `h` is the stored handle's `covered_tokens`, or 0 without a valid handle.
  - `m_h = max(0, h - p_len)`: tokens D's handle covers. P pulls them.
  - `m_r = len(prefix) - max(p_len, h)`: tokens appended during turns routed `D`. No handle covers them, so P recomputes them.
  - Both are upper bounds, because P may have evicted blocks. The P call's `cached_tokens` shows the true value.
- **Decode batch `b`.** The number of D requests past their first token and not yet finished. 01's thresholds are indexed by it. The proxy logs it every `proxy.load_log_s` in a `load` record, and [04_benchmarking.md](04_benchmarking.md) defines its load points by it.

### Route kinds

Labels go in `x-agentic-route` and the log.

| Label | P call | D call |
|---|---|---|
| `P>D` | Placeholder params; P computes what its prefix cache lacks | P's returned params |
| `D>P>D` | D's handle; P pulls what it lacks from D, or recomputes if fewer than `kv_recompute_threshold` (64) tokens | P's returned params |
| `Pstaged>D` | Placeholder params, after the warm-up; the prefix hits P's cache | P's returned params |
| `D` | None | No params; D uses its own prefix cache |

Every policy routes the initial request as `P>D`.

### Final route

`reactive`, `predictive`, `stage_always` and `oracle` share `final_route` in `proxy/policies/base.py`. It reads `(L*_0, L*) = final_thresholds(b, m_h, m_r)` from `proxy/cost.py`. [01_math_model.md](01_math_model.md) defines both thresholds: `L*_0(b)` applies when the prefix is staged, and `L*(b, m_h, m_r)` when the missing prefix is on the critical path.

1. If the turn's staging record is `READY` or `INFLIGHT` and `n >= L*_0`, route `Pstaged>D`.
2. Else, if `n < L*`, route `D`.
3. Else, if the session holds a valid D handle, route `D>P>D`.
4. Else, route `P>D`.

Without a staging record, the rule is exactly `reactive`'s.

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
- `stage_always` gets every staging gain `predictive` can get and pays for staging every short output. `predictive` must match its gain with less waste.
- Observations of kind `scaffold` or `user` never trigger staging. Their appends still route through `final_route`.

### Policy interface

```python
class Policy(ABC):
    name: ClassVar[str]

    @abstractmethod
    def route(self, session: SessionState | None, req: ValidatedRequest) -> RoutePlan:
        """Return the route for one completion request. Must not mutate session."""

    def decide_staging(self, session: SessionState, event: ToolEvent) -> StageDecision:
        """Return whether to stage this turn. Default: StageDecision.no("policy")."""
```

`ValidatedRequest` carries `n`, `m_h`, `m_r`, `b`, the request kind, the handle state and the staging record state. `ToolEvent` carries the validated event; its `oracle` field is `None` for every policy except `oracle`. `StageDecision` carries the decision, a reason code, the warm-up mode and the predictor outputs used.

## Predictor

The predictor follows Continuum (arXiv 2511.02230), which predicts tool-call duration per tool from online history. This project keeps Continuum's category key, history and cold-start rule, applies them to output length, and uses Continuum's duration distribution for the wait. Argument-derived features, such as the line limit in `head -n N`, are deferred.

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

Every rule has a unit test with a real command from captured traces.

### History and estimate

For each category `f`, the predictor keeps online histories `L[f]` of output lengths in tokens and `W[f]` of tool waits in seconds. It also keeps global histories `L[*]` and `W[*]`. As in Continuum, `F(x, f)` is the empirical CDF: the fraction of history entries at or below `x`.

Selection with `K = predictor.min_history` (default 20):

1. If the total history has `K` or fewer entries, `p_long = predictor.default_p_long` (default 0) with no wait estimate. The policy does not stage, so it behaves like `reactive`.
2. Else, if `|L[f]| <= K`, use the global distribution.
3. Else, use the per-category distribution.

Outputs for one observation:

- `p_long = 1 - F_L(L*_0(b) - 1, f)`, the fraction of history at or above `L*_0(b)`;
- the wait CDF `F_W(f)`, which `should_stage` reads;
- `source` (`default`, `global` or `category`) and the history size used.

A turn with several tool observations takes the maximum `p_long` and the wait CDF of its longest-predicted category, and only single-observation turns update `W[f]`.

### Update timing

- **Length.** Updated when the resume arrives, from `agentic.observations[*].output_len_tokens`. Categories come from the turn's stored tool event, matched by position.
- **Wait.** Updated when the resume arrives, as `t_recv(resume) - t_recv(tool_call event)` on the proxy clock. Every turn updates `W[*]`.
- **Ordering.** Updates happen after the resume's route decision, so a turn never sees its own outcome.

### Split and history files

`analysis/predictor_split.py` owns the split. For one benchmark's converted trace file it:

1. assigns each session to a half by `int.from_bytes(sha256(session_id.encode()).digest()[:8], "big") % 2`, where 0 is `train` and 1 is `eval`;
2. writes `analysis/predictor/<benchmark>/split.json` with the hash rule, the source file's SHA-256 and the sorted session IDs of each half;
3. writes `analysis/predictor/<benchmark>/history.jsonl` from the `train` half only.

```bash
python -m analysis.predictor_split TRACES.jsonl --benchmark swebench-verified
```

`history.jsonl` has one header line with the benchmark, the source SHA-256 and the training session IDs. Each following line is one tool observation in session and turn order: `session_id`, `turn_idx`, `category`, `output_len_tokens` and the unscaled turn wait from `replayer.session.plan_session`. `proxy/predictor.py` defines and loads this format. Both files are small and contain no text, so they are committed.

Contract with [04_benchmarking.md](04_benchmarking.md):

- Every run replays the `eval` half from `split.json`, for every policy.
- A `predictive` run sets `predictor.history_file` to the same benchmark's `history.jsonl`.
- Preloaded waits are multiplied by `replay.latency_scale`, matching the replayer's wait scaling.
- With `predictor.history_file` unset, the predictor starts empty and learns online.

### Offline evaluation

`analysis/predictor_eval.py` replays the predictor over trace files in session and turn order, with the proxy's update timing. It is where cross-workload transfer is measured.

- **Labels.** A turn is long if `n >= L*_0(b)` at each `b` in the thresholds file. `n` is the exact appended segment from `replayer.session.plan_session`.
- **Decision.** A turn is predicted long if `p_long >= threshold`. The operating point is the `p` bound from 01's staging condition when the wait covers the staging time.
- **Configurations.** Each evaluates online on the `eval` half:
  - in-domain: preload the same benchmark's `train` history;
  - cross-workload: preload the other benchmark's `train` history, in both directions;
  - cold start: no preload.
- **Report.** Per benchmark, per category and overall, at each `L*_0(b)`:
  - precision and recall at the operating point;
  - the base rate of long turns;
  - coverage, the fraction of turns decided by `category` or `global` rather than `default`;
  - a precision-recall curve over the threshold;
  - how often the predicted wait covers the transfer time for true long turns.
- **Output.** `runs/predictor_eval/<name>/report.json` and `per_category.csv`.

## KV staging

### Mechanism

During the tool wait, the staging manager sends P a warm-up request for the session's current prefix. A long resume then routes `Pstaged>D`. P hits its prefix cache and prefills only the new tokens, and D pulls only the KV it lacks.

Warm-up request body:

- `model`, and `cache_salt` if the session's requests carry one;
- `prompt`: the stored prefix, which is the last prompt plus the generated token IDs captured from D's stream;
- `max_tokens: 1`, `stream: false`, `temperature: 0`;
- `X-Request-Id: stage-<session>-<turn>-<uuid>`;
- `kv_transfer_params` by `staging.mode`:
  - `pull` (default): D's handle with `do_remote_decode=True` and `do_remote_prefill=False`. P pulls `m_h` from D and recomputes `m_r`.
  - `recompute`: none. P recomputes the whole missing prefix. Results are labeled `recompute`.

Staging hides both the pull of `m_h` and the recompute of `m_r`. A `pull` warm-up consumes D's handle. Its returned P params go unread, so P holds those blocks until `kv_lease_duration` (default 30 s) expires; the log records this as `p_lease_unused`.

Staging runs for a turn only if all of these hold:

1. The policy's `decide_staging` returns stage.
2. The turn's response is finalized, so the prefix and handle are known. The manager waits for it up to `staging.response_wait_s`.
3. The stored prefix length equals the event's `prefix_len`.
4. P in-flight requests (prefills plus warm-ups) are below `staging.p_inflight_cap`.
5. `m = m_h + m_r > 0`. For `pull`, the session also holds a valid handle with `m_h >= kv_recompute_threshold`; otherwise the warm-up uses `recompute`.

Each failed check logs a reason code.

### D handle ownership

A `DHandle` holds D's params, `covered_tokens` (`remote_num_tokens`), `t_issued` on the proxy clock and the source turn.

- **Single owner.** `SessionState.take_handle()` returns the handle and clears it. Only the executor (for `D>P>D`) and the staging manager (for `pull`) call it.
- **Validity.** A handle is valid while `now - t_issued < proxy.d_handle_ttl_s`. The default is `decoder_kv_blocks_ttl` minus 30 s, which covers proxy-to-D latency. D's `remote_blocks_expiry_time` is on D's monotonic clock, so the proxy does not use it.
- **Issuers.** Only `P>D`, `D>P>D` and `Pstaged>D` responses issue a handle. Direct `D` requests return none at v0.34.0, so the handle covers the prefix up to the last P-initiated turn. If 04's G1g probe finds a request form that makes D return a handle, `D` routes use it and `m_r` is 0.
- **Failure.** A handle taken by a request that then fails is treated as consumed.
- **Overwrite and session end.** A new handle overwrites the stored one, and session end drops it. D's held blocks then expire by `decoder_kv_blocks_ttl`.

`deploy/config.yaml` sets `kv_load_failure_policy: fail`, so a pull with an invalid handle fails loudly instead of recomputing. The proxy never sends a handle it knows is invalid.

### State machine

One staging record exists per session and turn. A long resume that finds the record `INFLIGHT` waits for the warm-up to finish and logs `late_wait_s`.

```mermaid
stateDiagram-v2
    [*] --> SKIPPED: decision is no, or a check fails
    [*] --> INFLIGHT: warm-up sent
    INFLIGHT --> READY: P returns 200
    INFLIGHT --> FAILED: HTTP error or timeout
    INFLIGHT --> UNUSED: resume is short
    READY --> USED: resume is long
    READY --> UNUSED: resume is short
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

| Case | Handling |
|---|---|
| Warm-up failed | Long resume routes `P>D`. A `pull` handle is consumed. Short resume routes `D`. |
| Warm-up unused | Route `D`. The staged blocks on P stay evictable. The log records the wasted tokens and P time. |
| Cancellation | An unsent warm-up is dropped. A sent warm-up is never aborted, because neither HTTP cancellation nor `POST /abort_requests` stops an in-flight NIXL read. |
| Event arrives after its resume | Ignored and logged as `stale_event`. |
| Session ends | Records close as `ABANDONED`. In-flight warm-ups finish in the background. |
| Proxy shutdown | `aclose` awaits all background tasks before closing clients. |

**Reuse check.** On every `Pstaged>D` request, the executor compares P's `usage.prompt_tokens_details.cached_tokens` with `align_down(len(prefix), staging.reuse_align_tokens)`, since vLLM caches only full blocks. A shortfall logs `reuse_miss` with both values.

## Configuration

All keys live in `deploy/config.yaml` under `proxy:`, `cost:`, `predictor:` and `staging:`. Cost values are not copied into the config; [01_math_model.md](01_math_model.md) owns them in the thresholds file.

| Key | Default | Meaning |
|---|---|---|
| `proxy.policy` | `upstream_offload` | One of the six policies |
| `proxy.host`, `proxy.port` | `127.0.0.1`, `8000` | Listen address |
| `proxy.upstream_timeout_s` | 900 | Per worker request |
| `proxy.d_handle_ttl_s` | `decoder_kv_blocks_ttl` minus 30 s | Handle validity; 04 sets `decoder_kv_blocks_ttl` |
| `proxy.load_log_s` | 1.0 | Interval of the `load` record |
| `cost.thresholds_file` | `analysis/model/thresholds.yaml` | Thresholds file from 01 |
| `predictor.min_history` | 20 | Continuum's K |
| `predictor.default_p_long` | 0.0 | Cold-start value |
| `predictor.history_file` | `null` | `history.jsonl` to preload |
| `staging.mode` | `pull` | `pull` or `recompute` |
| `staging.p_inflight_cap` | required for staging | P queue cap |
| `staging.response_wait_s` | 1.0 | Wait for the turn's response to finalize |
| `staging.reuse_align_tokens` | 64 | KV block size B recorded by 04 |

`proxy/cost.py` exposes `final_thresholds(b, m_h, m_r) -> (L*_0, L*)` and `should_stage(inputs) -> (bool, reason)`, where `inputs` carries `p_long`, the wait CDF, `m_h` and `m_r`. Both implement [01_math_model.md](01_math_model.md)'s equations from the thresholds file. The loader rejects a file whose `objective` is not `completion_time`.

The proxy refuses to start when a policy lacks an input. `reactive`, `predictive`, `stage_always` and `oracle` need the thresholds file. The three staging policies also need every `staging.*` key.

## Decision log schema

`proxy.jsonl` holds one JSON object per line. Every record has `event`, `t` (proxy clock), `run_id`, `policy` and `session_id` (`null` for run-level records). Records are typed dataclasses in `proxy/records.py`, which is the schema's one home.

| `event` | When | Fields |
|---|---|---|
| `request` | A completion request finishes or fails | `request_id`, `turn_idx`, `request_kind`, `prompt_len`, `n`, `m_h`, `m_r`, `route`, `route_reason`, `b`, `l_star_0`, `l_star_m`, `handle_state` (`valid`, `absent`, `expired`, `taken`), `handle_covered_tokens`, `staging_state`, `late_wait_s`, `reuse_expected`, `reuse_cached`, `reuse_miss`, `phases` (instance, role, `kv_in`, `kv_out`, `t_send`, `t_first_chunk`, `t_done`, `prompt_tokens`, `cached_tokens`, `status`, `error`), `t_recv`, `t_done`, `error` |
| `tool_call` | A tool event is processed | `turn_idx`, `prefix_len`, `n_observations`, `categories`, `category_source`, `history_n`, `p_long`, `wait_q50_s`, `wait_cover_prob`, `decision`, `reason`, `mode`, `m_h`, `m_r`, `truth_new_tokens`, `truth_wait_s` |
| `staging` | A staging record closes | `staging_id`, `turn_idx`, `mode`, `t_decide`, `t_send`, `t_done`, `status`, `final_state`, `http_status`, `error`, `prompt_tokens`, `cached_tokens`, `handle_consumed`, `p_lease_unused`, `wasted_tokens` |
| `predictor_update` | Histories are updated at resume | `turn_idx`, `categories`, `lengths`, `wait_s` |
| `predictor_preload` | Startup, once per run | `history_file`, `benchmark`, `source_sha256`, `n_observations`, `n_training_sessions`, `latency_scale` |
| `session_end` | Session ends | `status`, `known`, `open_staging` |
| `load` | Every `proxy.load_log_s` | `b`, `p_inflight` |

The event handler copies `truth_new_tokens` and `truth_wait_s` from the `oracle` block for every policy, so online precision and recall can be computed. Non-oracle policies never see them.

Reason codes are enums in `proxy/records.py`, for example `short`, `staged`, `handle_valid`, `no_handle`, `prefix_mismatch`, `cold_start`, `below_threshold`, `wait_too_short`, `p_inflight_cap`, `response_not_ready`, `stale_event` and `m_zero`.

## Files

### Create

| Path | Content |
|---|---|
| Every file in [Components and ownership](#components-and-ownership), plus `proxy/__init__.py` | As listed there. `proxy/server.py` has the CLI (`--config`, `--policy`, `--log`, `--run-id`, `--set`). |
| `proxy/policies/__init__.py` | Registry and `make_policy` |
| `proxy/policies/base.py` | `Policy`, `RoutePlan`, `Phase`, `StageDecision`, `final_route` |
| `proxy/policies/<policy>.py` | One file per policy |
| `analysis/predictor/<benchmark>/split.json`, `history.jsonl` | Committed outputs of the split tool |
| `tests/test_parity.py`, `tests/test_policies_e2e.py`, `tests/test_staging.py`, `tests/test_predictor.py`, `tests/test_predictor_split.py`, `tests/test_category.py`, `tests/test_cost.py` | Tests |
| `traces/fixtures/staging_sessions.jsonl` | Checked-in fixture with short and long appends around a test threshold |

### Modify

| Path | Change |
|---|---|
| `tests/mock_vllm.py` | Add `MockFabric` (see [Mock extensions](#mock-extensions)). Remove release-request handling. |
| `tests/test_e2e.py` | Import the proxy, not the router. Rename `always_offload` to `upstream_offload` and `baseline_disagg` to `decode_inline`. Keep only tests for the six policies and replay-only tests. Delete the D-block release tests and the `release` parametrization. |
| `tests/test_deploy.py` | Replace the `router.release_d_blocks` override with a `proxy.*` key |
| `deploy/config.yaml` | Rename `router:` to `proxy:`. Drop `release_d_blocks` and `release_prompt_token_id`. Add `cost:`, `predictor:` and `staging:`. Set `replay.target: proxy`. |
| `deploy/launch.py`, `deploy/run.py` | Start `python -m proxy.server`, log to `proxy.jsonl`, take the registry from `proxy.policies` |
| `common/config.py` | Rename `router_url` to `proxy_url` |
| `analysis/metrics.py`, `analysis/plots.py`, `analysis/equivalence.py` | Read `proxy.jsonl` and `cfg["proxy"]` |
| `README.md` | Entry point, policy names, layout table |

### Reuse from `router/`

| From | To | Note |
|---|---|---|
| `AgenticMeta` | `proxy/server.py` | Becomes the validated request type |
| `summarize_kv`, `fresh_remote_decode_params`, `pull_from_d_params` | `proxy/executor.py` | Checked against upstream's params in the parity test |
| `RoutePlan`, `Phase` | `proxy/policies/base.py` | Keep the validation in `__post_init__` |
| httpx transport injection | `proxy/executor.py` | For unit tests |

The stream relay follows upstream with capture added. The router's `_generate_stream` and `release_d_blocks` are not reused.

## Implementation steps

| # | Step | Exit check |
|---|---|---|
| 1 | Add the upstream reference with license and provenance. Run it against the mock workers. | A two-turn conversation through the reference shows P pulling D's handle on turn 2. The SHA-256 matches `PROVENANCE`. |
| 2 | Build `proxy/server.py` and `proxy/executor.py` from upstream with the replayer contract, the log and `upstream_offload`. | `test_parity.py` passes for streaming and non-streaming. A replayer run on the mock has zero failures. |
| 3 | Add `decode_inline`. Rename config keys and remove the release keys. Switch deploy and analysis. Delete `router/`. | `tests/test_e2e.py` passes against the proxy. `grep -rE "router\.|release_d_blocks" --include=*.py` finds nothing. Hand the proxy to 04 for the hardware parity run. |
| 4 | Add `DHandle` ownership, prefix capture, request validation and `reactive`. | Reactive e2e tests pass. Every `request` record carries `n`, `m_h`, `m_r`, `route_reason` and `handle_state`. |
| 5 | Add `category.py`, `predictor.py`, `predictor_split.py` and `predictor_eval.py`. Commit the split and history files for both benchmarks. Runs in parallel with steps 2 to 4. | Unit tests pass. The evaluation report exists for both benchmarks with in-domain, both cross-workload and cold-start results. |
| 6 | Add `staging.py`, `oracle` and `stage_always`. | The staging e2e tests pass with `reuse_miss = false` on the mock. |
| 7 | Add `cost.py`, then `predictive`. | `test_cost.py` matches 01's worked examples. The predictive e2e test passes. Every `tool_call` record has a decision and reason. |

## Test plan

Unit and mock end-to-end tests run locally with `tests/mock_vllm.py`. Hardware validation belongs to [04_benchmarking.md](04_benchmarking.md).

### Mock extensions

- **`MockFabric`.** One object shared by the P and D mocks. It tracks D handles by `remote_request_id`. A P pull of an unknown, consumed or expired handle returns HTTP 500, as `kv_load_failure_policy: fail` does. A successful pull marks the handle consumed.
- **Fault injection.** Fail, or delay by a set time, the next P request that matches a predicate.
- **Handle TTL.** A short configurable TTL that models `decoder_kv_blocks_ttl`.
- **Direct-D handle switch.** `direct_returns_handle` (default `false`) makes D return params for a request without `kv_transfer_params`, for the G1g outcome.
- **Prefix-hit alignment.** `cache_align_tokens` rounds cache hits down to a block size.

### Unit tests

- `test_category.py`: `cd` stripping, environment assignments, paths, fallback to `name`, BrowseComp-Plus names.
- `test_predictor.py`: the CDF formula, the three selection branches at `K` and `K+1`, multi-observation turns, update after routing, preload scaling by `latency_scale`.
- `test_predictor_split.py`: the hash is stable across processes; the halves are disjoint and cover every session; the history file holds only `train` sessions; the header matches `split.json`.
- `test_cost.py`: `final_thresholds` and `should_stage` against 01's worked examples; rejection of a wrong `objective`.
- `test_staging.py`, with an httpx mock transport: single-owner handle use, each staging check and shutdown draining.
- Boundary validation: a malformed `agentic` field gives HTTP 400. Unknown sessions and stale events are logged and ignored. The `oracle` block never reaches a non-oracle policy.

### End-to-end tests (replayer, proxy, mock P and D)

- **Parity.** `upstream_offload` against the reference, as in [Parity definition](#parity-definition).
- **Existing flows.** The `decode_inline`, `upstream_offload` and cold-P tests, renamed.
- **Reactive.** Short routes `D`. Long routes `D>P>D` with a valid handle and `P>D` with none or an expired one. A long append after short turns pulls only the covered tokens, and P recomputes the rest.
- **Staging, driven by `oracle`.** Every state transition and every row of the case table, in both modes. Long appends route `Pstaged>D` with `cached_tokens` equal to the aligned prefix. A delayed warm-up ends `USED` with `late_wait_s > 0`.
- **Predictive.** A preloaded history that marks one category long stages that category only. A false long ends `UNUSED`, and a missed long routes as `reactive` would.
- **Stage always.** Every `tool` observation stages when the checks pass.
- **Output equivalence.** `analysis/equivalence.py` reports identical tokens across all policies with greedy decoding.

## Risks

| Risk | Signal | Response |
|---|---|---|
| P does not reuse blocks pulled by a warm-up under load | 04's retention check; `reuse_miss` on staged resumes | Set `staging.mode: recompute` |
| Unused P leases from `pull` warm-ups take P memory | `p_lease_unused`; P's expired-lease counter | Lower `staging.p_inflight_cap` |
| Late warm-ups queue behind P prefills | `late_wait_s` distribution | Lower `staging.p_inflight_cap` |
| Too little history per category | Offline coverage and base rate | The global fallback covers it; 02 owns trace coverage |
