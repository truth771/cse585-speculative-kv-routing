# Codebase walkthrough

_As of 2026-12-01. Covers Steps 1–2: the trace replayer and the disaggregated baselines. For setup and run commands, see [README.md](../README.md)._

The repo replays recorded agent sessions against vLLM to measure how the placement of a session's KV cache affects resume latency. A session is an LLM conversation interrupted by tool calls. P (prefill) and D (decode) are two vLLM servers on two GPUs that share KV through NIXL. Steps 3–7 add profiling, pre-staging, new router policies, a predictor and the experiments, all on top of this replayer and router.

Status: built and tested on a laptop against a mock vLLM server (`uv run pytest`: 37 tests). It has not run on a GPU yet. The trace converters are not written yet.

## The big picture

```
traces/*.jsonl ──► replayer ──HTTP──► router ──► vLLM P + D   (or S0/S1, or one server)
 (sessions)      (token IDs,         (policy picks       │
                  tool waits)         where each         │
                    │                 request runs)      │
                    ▼                   ▼                ▼
              requests.jsonl       router.jsonl      metrics/*.prom
              sessions.jsonl            └──────┬─────────┘
                                               ▼
                                analysis/ → summary.json, CDF plots
```

`python -m deploy.run` does all of it in one command: launch the servers, start the router, replay, then analyze. Each run writes its own `runs/<run_id>/` directory.

## Terms

| Term | Meaning |
|---|---|
| **P / D** | The `kv_producer` (prefill) and `kv_consumer` (decode) vLLM instances in the `pd` deployment. |
| **`kv_transfer_params`** | The handle vLLM returns that names an instance's KV blocks for a request. Passing it to the other instance lets it pull those blocks over NIXL. |
| **Bidirectional mode** | `bidirectional_kv_xfer`: P can also pull from D, not only D from P. `always_offload` depends on it. |
| **`kv_recompute_threshold`** | 64 tokens. If P lacks fewer tokens than this, it recomputes them instead of pulling. |
| **Held blocks** | In bidirectional mode, D keeps a request's blocks for `decoder_kv_blocks_ttl` (480 s) in case P pulls them. |
| **initial / resume / final** | Request kinds. A resume is the request right after a tool returns; the final request is the session's last generation. |
| **`new_tokens`** | On a resume, the appended segment: end-of-turn token, tool-result wrapper, next assistant header and the tool output. For Qwen the wrapper adds about 11 tokens per tool result. |
| **Resume TTFT** | `t_first_token − t_tool_return`, the main metric. |
| **`latency_scale`** | Multiplier on every tool wait. Step 7 sweeps it (0.25 to 4). |

## Life of one session

The replayer ([`replayer/replay.py`](../replayer/replay.py), `Replayer.run_session`) runs this loop for each session:

1. Send `POST /v1/completions` with the context as **token IDs** and `max_tokens` set to the recorded assistant length. `ignore_eos` is on, so the output has exactly that length.
2. Append the generated token IDs exactly as returned. Each prompt is then an exact token prefix of the next one, which prefix caching and NIXL both need.
3. Fire `POST /agentic/tool_call` to the router without waiting. It carries the tool names and arguments and the predicted wait, plus an `oracle` block with the true wait and output length, for the Step 5 oracle only.
4. Sleep for the tool wait × `latency_scale`, then append the observation segment.
5. Send the next request as a `resume`. After the last turn comes a `final` request, then `POST /agentic/session_end`.

Metadata rides in a top-level `agentic` field on each request. The router removes it before forwarding, and the mock vLLM rejects any request that still has it.

## Components

### `traces/`: the session format

- [`schema.py`](../traces/schema.py) defines the format in Pydantic. It's strict: unknown fields are errors.
  - A **Session** has an initial prompt (system prompt, tool schemas, user message, or only `initial_len_tokens` when the text was stripped), a list of turns, and `final_len_tokens`.
  - A **Turn** has `assistant_len_tokens`, which becomes `max_tokens`, and its observations. It also has `parallel` (the wait is the max of the tool latencies instead of their sum) and an optional recorded `wait_s`, which overrides both.
  - An **Observation** has `kind` (`tool`, `user` or `scaffold`), the tool name and arguments, the output text (may be null), `output_len_tokens`, and a latency whose source is `recorded`, `modeled` or `missing`.
  - Validate a file with `python -m traces.schema check FILE`.
- [`convert_base.py`](../traces/convert_base.py) is the base class for converters. A subclass implements `iter_raw` and `convert_one` and raises `SkipSession(reason)` to drop a record. The base class writes the JSONL and a `.report.json` that counts skip reasons. No concrete converters exist yet; see the README for what each source needs.
- [`stats.py`](../traces/stats.py) prints quantiles for a file: turns, tokens, output lengths and latency coverage.
- `fixtures/` holds three hand-made sessions, each covering one path: `swe-like` (text, recorded latencies), `parallel` (parallel calls plus a user turn, modeled latencies) and `textless` (lengths only, like TraceLab).

### `replayer/`: from a session to timed requests

- [`tokens.py`](../replayer/tokens.py) (`ChatTokenizer`) builds every prompt as token IDs.
  - It finds the chat template's wrapper text by rendering the template with placeholder strings and splitting on them, so nothing is hard-coded for Qwen. A test checks that the IDs built turn by turn equal the full template render.
  - For text-less observations, `FillerSource` gives seeded random IDs that are never special tokens, or windows of a corpus file.
  - Converters should use `count_assistant_tokens` and `count_text_tokens` for lengths.
- [`latency.py`](../replayer/latency.py) (`LatencyModel`) decides each tool wait.
  - A recorded latency is used if there is one. Otherwise it samples from the tool's distribution, then the observation kind's, then the default, all from [`deploy/latency.yaml`](../deploy/latency.yaml).
  - Sampling is seeded per (seed, session, turn, observation), so waits don't change with concurrency or arrival order.
  - `deploy/latency.yaml` is all placeholders (`null`) on purpose. A run that needs one fails while planning, before using any GPU time.
  - `predicted_wait` is the distribution's median, which is all a real router would know in advance.
  - `python -m replayer.latency fit SESSIONS.jsonl -o OUT.yaml` fits per-tool lognormals from recorded traces.
- [`session.py`](../replayer/session.py) (`plan_session`) computes every segment and wait before anything is sent. It keeps turns while `context + final ≤ max_model_len − 512`, and raises `DroppedSession` if even the initial prompt plus the final generation don't fit.
- [`replay.py`](../replayer/replay.py) runs the replay.
  - `build_plans` shuffles the sessions with a seed and takes `num_sessions` of them. Repeated copies get a `cache_salt` so they can't share prefix cache with each other.
  - `CompletionClient` streams responses and timestamps every token.
  - Arrivals use one of two modes: open loop (Poisson arrivals at `replay.rate`) or closed loop (`replay.concurrency` sessions in flight).
  - It snapshots each server's Prometheus metrics before and after the run, and polls KV usage and queue gauges every 2 s into `metrics/poll.jsonl`.
  - `--plan-only` reports truncation without contacting any server.

### `router/`: where each request runs

- [`server.py`](../router/server.py) (`Router`) is a FastAPI proxy. For each completion it:
  1. removes the `agentic` metadata;
  2. asks the policy for a `RoutePlan`, an ordered list of `Phase(instance, role, kv_params)`;
  3. runs every phase but the last as a prefill-only call (non-streamed, `max_tokens=1`, streaming-only fields removed) and captures the returned `kv_transfer_params`;
  4. streams the last phase back to the replayer, capturing D's own `kv_transfer_params` and usage from the final chunk on the way through.

  Every phase is logged with timing and a KV summary to `router.jsonl`. The `x-agentic-route` response header says where the request ran, for example `P>D` or `D>P>D`.
- The router also implements `PolicyContext`, which gives policies three things:
  - `spawn(coro, label)` for background work, such as Step 4 warm-ups;
  - `log_event(...)`;
  - `release_d_blocks(session, reason)`. This sends P a 1-token request carrying D's params. One token is below the 64-token threshold, so P skips the pull and only tells D to free its blocks. It's behind `router.release_d_blocks: false` until verified on a GPU.
- [`state.py`](../router/state.py) (`SessionState`) holds per-session state: affinity, D's latest KV params, which instance holds the newest KV, and an `extra` dict for new policies.
- [`policies/base.py`](../router/policies/base.py) defines the interface:
  - hooks `on_session_start`, `on_tool_call`, `route`, `on_response` and `on_session_end`;
  - helpers `fresh_remote_decode_params` (P computes the whole prompt) and `pull_from_d_params` (P pulls from D).

  The default `on_response` stores D's returned params on the session.

The three Step 2 policies:

| Policy | Initial request | Resume / final | D's held blocks |
|---|---|---|---|
| `colocated` | Goes to S0 or S1. The session sticks to whichever had fewer sessions when it started. | Same server; its prefix cache covers the context. | n/a |
| `baseline_disagg` | `P>D`: P prefills, D pulls from P and decodes. | `D` only: D prefills the new tokens inline from its own prefix cache. | Released after each response (behind the flag). |
| `always_offload` | `P>D` | `D>P>D`: P pulls what it lacks from D (or recomputes if under 64 tokens), prefills the new tokens, then D pulls back and decodes. | Freed when P pulls them; the last ones are released at session end (behind the flag). |

To add a policy, subclass `Policy` and register it in [`policies/__init__.py`](../router/policies/__init__.py).

### `deploy/` and `common/`: configuration and running

- [`deploy/config.yaml`](../deploy/config.yaml) is the only config file. It holds:
  - the model `profile`: `dev` is Qwen2.5-0.5B for debugging, `prod` is Qwen2.5-7B for timing runs;
  - vLLM serve arguments, identical on every server;
  - NIXL settings;
  - the deployments `pd`, `colocated` and `single`, each with GPU index, port and kv_role;
  - router, replay and analysis-SLO settings.
- Override any key from the command line with `--set a.b=value` (parsed as YAML). [`common/config.py`](../common/config.py) applies `model.*` overrides after resolving the profile, so they take effect.
- [`common/util.py`](../common/util.py) has `stable_hash` (blake2b; all seeding goes through it so results match across processes), `JsonlWriter` and `now()`.
- [`deploy/launch.py`](../deploy/launch.py) builds each `vllm serve` command: GPU index to `CUDA_VISIBLE_DEVICES`, NIXL side-channel port, `--kv-transfer-config`. It waits on `/health` and tracks processes in `pids.json`. It never touches CUDA, because the Great Lakes A40s are in Exclusive Process mode. `launch_pd.sh` and `launch_colocated.sh` are thin wrappers.
- [`deploy/run.py`](../deploy/run.py) does one run end to end:
  1. check that the policy matches the deployment;
  2. plan every session;
  3. write `config.yaml`, `run_meta.json` and `env.json`;
  4. launch the servers, or reset their prefix caches with `--reuse-servers`;
  5. start the router and replay;
  6. tear down, then write `analysis/summary.json` and the plots.
- [`deploy/capture_env.py`](../deploy/capture_env.py) records package versions against `versions.lock`, the driver, the GPUs and `nvidia-smi topo` for every run. [`deploy/slurm/run.sbatch`](../deploy/slurm/run.sbatch) wraps `run.py` as a batch job.

### `analysis/`: results

- [`metrics.py`](../analysis/metrics.py) computes:
  - resume TTFT, TPOT, session JCT and throughput;
  - prefix hit ratio, `cached_tokens / (prompt_len − new_tokens)`;
  - SLO attainment and Prometheus counter deltas.

  `--compare` adds a coefficient-of-variation row (Step 2 exit: under 5%). `--slo-from-baseline` sets the SLO to 2× an unloaded run's p50.
- [`plots.py`](../analysis/plots.py) draws CDFs: replayed `new_tokens` against trace output lengths (the Step 1 exit check), resume TTFT and TPOT.
- [`equivalence.py`](../analysis/equivalence.py) compares generated token IDs across policy runs. A divergence within the first 8 tokens of a turn means KV landed in the wrong place. Run it before any timing run.

### `tests/`

- [`mock_vllm.py`](../tests/mock_vllm.py) is a fake vLLM server. It has:
  - a block-level prefix cache;
  - streaming with `return_token_ids`;
  - the NIXL handshake for producer and consumer, including skipping the pull under the threshold.

  Its generated tokens depend only on prompt length, so outputs match across policies by construction.
- `test_schema_latency.py` covers the schema and the latency model, including that placeholders fail loudly.
- `test_tokens_plan.py` checks that IDs built turn by turn equal the full template render, and covers truncation.
- `test_deploy.py` covers command building, GPU and role mapping, and fast failure on placeholders.
- `test_e2e.py` runs each policy's request flow against mock P and D: D-block release, a full pull when P's cache is cold, colocated affinity, analysis, and the equivalence check.

## Where later steps plug in

| Step | Start here |
|---|---|
| Converters (SWE-agent, TraceLab, tau-bench) | Subclass `traces/convert_base.Converter`. Check output with `traces.schema check` and `traces.stats`. |
| 3: profiling | P's `vllm:prompt_tokens_by_source` and the router's per-phase timings in `router.jsonl`. |
| 4: pre-staging | A policy's `on_tool_call` plus `ctx.spawn(...)` for background requests. |
| 5: router policies | New `Policy` subclasses. The oracle reads `event["oracle"]`; realistic policies use `predicted_latency_s`. |
| 6: predictor | `Observation.args` and `name` in the trace; the tool-call event carries `tool_calls` with the arguments. |
| 7: experiments | `--set replay.latency_scale=...`, `replay.rate`, `replay.seed`; compare runs with `analysis.metrics --compare` and `analysis.plots --compare`. |

## Findings to keep in mind

- **always_offload moves less KV than you'd expect.** P's prefix cache still holds the previous prompt, so on a resume P lacks only the tokens D generated since. That's often under 64, and then P recomputes instead of pulling. A large pull happens only when P's copy is gone (evicted, or the recent turns ran only on D). So pre-staging has to move what P is missing, not the session's whole prefix.
- **D holds blocks.** After any request that arrived with `kv_transfer_params`, D keeps its blocks for 480 s unless P reads them. That's why the release flag exists, and why KV usage is polled during runs.
- **Not done yet:** `deploy/latency.yaml`, `decoder_kv_blocks_ttl` and the SLO targets all wait on real traces. The release flag and the whole stack still need their first GPU run (checklist in the README).
