# 02 Agent traces

This plan covers the trace capture pipeline and the capture runs. The pipeline runs `Qwen/Qwen3-1.7B` as a mini-SWE-agent agent on SWE-bench Verified and BrowseComp-Plus. It records every model call and tool execution and converts the sessions to the `traces/schema.py` format. Global decisions (model, thinking, context, workloads, engine, machines) live in [00_master_plan.md](00_master_plan.md).

## Scope

This plan owns the harness and its settings, capture-only pins, the capture host, sandboxes, task selection, instrumentation, the converter and its schema changes, the acceptance checks, and the coverage report. Serving pins, replay and experiments belong to [04_benchmarking.md](04_benchmarking.md). Tool-name normalization, predictor features and the session split belong to [03_policies.md](03_policies.md).

Capture runs no task evaluator or answer judge. A wrong answer or a bad patch is still a valid trace.

## Components and ownership

```mermaid
flowchart TB
    subgraph host["Capture host: linux-4090"]
        RUN["capture.run (orchestrator)"] --> PINS["capture.pins"]
        RUN --> TASKS["capture.tasks"]
        RUN --> LED[("ledger.jsonl")]
        RUN --> SBX["capture.sandbox"]
        RUN --> VLLM["vLLM server on the RTX 4090, all defaults"]
        RUN --> ATT["capture.attempt"]
        ATT --> AG["mini-SWE-agent DefaultAgent (stock)"]
        AG --> IM["InstrumentedTextModel"]
        AG --> IE["InstrumentedDockerEnvironment"]
        IM -->|"streamed chat completions"| VLLM
        IE -->|"docker exec"| SB["Task sandbox: fresh container"]
        SB -->|"search, get_document"| RET["BM25 retrieval service"]
        IM --> EV[("events.jsonl")]
        IE --> EV
        AG --> TR[("traj.json")]
    end
    EV --> CONV["traces.convert_minisweagent"]
    TR --> CONV
    CONV --> J[("session JSONL")]
    J --> VAL["capture.validate"]
    VAL --> PO["replayer.replay --plan-only"]
    J --> COV["capture.coverage"]
    COV -->|"expansion decision"| RUN
```

| Component | Module | Owns |
|---|---|---|
| Orchestrator | `capture/run.py` | Preflight, vLLM lifecycle, stage order, the expansion rule, the manifest and checksums |
| Pins | `capture/pins.py`, `capture/pins.yaml` | Resolving, fetching and verifying capture-only pins |
| Task freezer | `capture/tasks.py` | Hash ordering and stage assignment of tasks |
| Sandbox manager | `capture/sandbox.py`, `capture/sandbox/` | Sandbox images, networks and the retrieval service |
| Instrumentation | `capture/instrumented.py` | Subclasses of the model and environment that record events and change no behavior |
| Attempt runner | `capture/attempt.py` | One attempt with the stock `DefaultAgent`, its termination and `result.json` |
| Ledger | `capture/ledger.py` | Attempt ledger, run lock and resume |
| Converter | `traces/convert_minisweagent.py` | Raw attempt to `Session` |
| Validator | `capture/validate.py` | Acceptance checks |
| Coverage | `capture/coverage.py` | Coverage report and expansion-rule numbers |
| Capture configs | `capture/configs/` | mini-SWE-agent overlays and the BrowseComp-Plus task template |

mini-SWE-agent owns the agent loop, prompts, action parsing and observation formatting. The BrowseComp-Plus searcher owns retrieval and its result format.

## Capture settings

### Harness

Both benchmarks use mini-SWE-agent 2.4.6 with the stock `DefaultAgent` and text actions.

- **Action format.** `LitellmTextbasedModel` parses one `mswea_bash_command` fenced block with the stock regex. The base config is `swebench_backticks.yaml`. vLLM needs no tool-call parser.
- **Observations.** Each observation is sent as a plain `user` message.
- **Format errors.** A response without exactly one action raises `FormatError` inside `model.query`. Only the format-error `user` message enters the message list, not the malformed response.
- **Templates.** SWE-bench uses the stock system and instance templates. BrowseComp-Plus (`capture/configs/browsecomp_plus.yaml`) keeps the stock system template. Its instance template is upstream `QUERY_TEMPLATE`, then `search "<query>"` and `get_document <docid>` with upstream's tool descriptions, then the submission rule: write the answer to `answer.txt` and run `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat answer.txt` as its own command.

The table lists every key the capture overlay sets. Everything else stays stock. The merged config is saved with each run.

| Key (mini-SWE-agent 2.4.6) | Stock | Capture | Reason |
|---|---|---|---|
| `model.observation_template` | Over 10,000 characters: warning, first 5,000 and last 5,000 characters | The stock short-output branch for every length: optional `<exception>`, `<returncode>`, full `<output>` | No truncation of the long outputs the project studies |
| `agent.cost_limit` | `3.0` | `0` (disabled) | Cost is meaningless for a local model |
| `model.cost_tracking` | `default` | `ignore_errors` | The stock cost lookup raises for a local model |
| `model.model_class` | not set | `capture.instrumented.InstrumentedTextModel` | Text actions plus instrumentation |
| `model.model_name` | Claude Sonnet | `hosted_vllm/Qwen/Qwen3-1.7B` | The local capture server |
| `model.model_kwargs` | empty | `temperature: 0.7`, `top_p: 0.8`, `seed: 17`, `extra_body: {top_k: 20, min_p: 0, chat_template_kwargs: {enable_thinking: false}}` | Sampling and thinking, below |
| `environment.environment_class` | `docker` | `capture.instrumented.InstrumentedDockerEnvironment` | Instrumentation |
| `environment.image` | from the runner | The frozen image digest for the task | Pinned sandbox |
| `environment.run_args` | `["--rm"]` | `--rm`, network, CPU and memory limits, `--security-opt no-new-privileges` | Isolation and fixed resources |
| `environment.container_timeout` | `2h` | `24h` | The stock value acts as a hidden wall-time limit |

Stock values kept: `agent.step_limit: 250`, `agent.max_consecutive_format_errors: 3`, `agent.wall_time_limit_seconds: 0` (no limit), and `environment.timeout: 60`. A timed-out command returns its partial output with return code -1. That is tool behavior, not a token cap.

### Thinking

Every request passes `chat_template_kwargs: {"enable_thinking": false}`, because the Qwen3 template defaults to thinking mode. The generation prompt then ends with `<|im_start|>assistant\n<think>\n\n</think>\n\n`.

vLLM runs without a reasoning parser, and `<think>` and `</think>` are not special tokens, so any emitted reasoning stays in `content` and in the token counts. The run records the SHA-256 of the loaded chat template and `outputs_contain_reasoning`, which is true if any response contains `<think>` or `</think>`.

### Sampling

Every request carries the model card's non-thinking settings. Explicit request values override the thinking-mode defaults vLLM loads from `generation_config.json`. All other parameters stay at vLLM defaults.

| Parameter | Value |
|---|---|
| `temperature` | 0.7 |
| `top_p` | 0.8 |
| `top_k` | 20 |
| `min_p` | 0 |
| `presence_penalty` | Not sent (vLLM default 0). Loops are model behavior the traces record. |
| `seed` | 17. It makes smoke reruns repeatable. |

### No caps and no summarization

- **Observations** reach the model in full.
- **Context** is never compacted or summarized.
- **Responses** carry no `max_tokens`. vLLM's default, the rest of the context window, applies.
- **Model requests** have no client timeout.
- **Context exhaustion** ends the attempt. vLLM rejects the request as too long, `InstrumentedTextModel` raises litellm's `ContextWindowExceededError` (not retried), and the attempt ends as `context_exhausted`. The session is kept.
- **BrowseComp-Plus search** uses upstream defaults: `search` returns k=5 hits with snippets cut to 512 tokens of the retriever's Qwen3-0.6B tokenizer, and `get_document` returns the full document.

### Capture engine

One vLLM instance runs on the RTX 4090 at the version in `deploy/versions.lock`, with every default. The only arguments are the model, `--revision`, `--tokenizer-revision`, `--host 127.0.0.1` and `--port`. Binding to localhost keeps the server unreachable from sandboxes. The max model length is the default 40,960 with no rope scaling. The weights and one full-length KV cache fit in 24 GB at default memory utilization.

`vllm/effective.json` records the `vllm serve` argv and version, the `/v1/models` response, the startup engine configuration and the effective sampling.

## Pins

`capture/pins.yaml` records every capture-only pin. `python -m capture.pins resolve` fills it, and `python -m capture.pins verify` checks the installed state at the start of every run. A pin or config change after smoke starts a new run ID, and runs are never mixed.

| Pin | Value or source | How it is resolved |
|---|---|---|
| Model and tokenizer | `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | Copied from `deploy/versions.lock` |
| Chat template | SHA-256 `a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8` | Hash of `tokenizer.chat_template` as loaded |
| vLLM | `deploy/versions.lock` | Recorded, not pinned here |
| mini-SWE-agent | `2.4.6` (commit `a83fcae82d2a08f0ee0c688f9d137b3566c097f8`) | `capture` dependency group, `uv.lock` |
| `datasets`, `litellm`, `huggingface_hub` | `uv.lock` | `uv lock` |
| SWE-bench Verified | `princeton-nlp/SWE-bench_Verified`, test split | Dataset commit SHA |
| SWE-bench task images | `docker.io/swebench/sweb.eval.x86_64.<id>:latest` per selected task | Digest from `docker buildx imagetools inspect`, resolved before smoke |
| BrowseComp-Plus code | `texttron/BrowseComp-Plus` commit `046949032b0328319cc9a02663a759ec601d9402` | Git commit |
| BrowseComp-Plus queries | `Tevatron/browsecomp-plus`, test split, decrypted with upstream `decrypt_dataset.py` | Dataset commit SHA plus SHA-256 of the decrypted JSONL |
| BM25 index | `Tevatron/browsecomp-plus-indexes`, `bm25/*` | Dataset commit SHA plus SHA-256 of every index file |
| Snippet tokenizer | `Qwen/Qwen3-0.6B` | Resolved revision, baked into the retrieval image with `HF_HUB_OFFLINE=1` |
| Retrieval image | `capture/sandbox/retrieval/Dockerfile`: pinned Java 21 base, BrowseComp-Plus at the pinned commit | Built on the host. Image ID recorded. |
| BrowseComp-Plus sandbox image | `capture/sandbox/bcp/Dockerfile`: pinned Python base, `fastmcp==2.9.2`, the two commands | Built on the host. Image ID recorded. |
| Selection salt and run seed | `cse585-v1` and `17` | Constants in `pins.yaml` |

The run also records Docker Engine, NVIDIA driver, GPU, kernel and CPU architecture through `deploy.capture_env.capture()`.

## Capture host

Capture runs on the `linux-4090` profile on `agent-box` ([05_tools_and_conventions.md](05_tools_and_conventions.md)). RunPod pods cannot run Docker.

`capture/profiles/linux-4090.yaml` holds the host label, the vLLM launch command, Docker run arguments per benchmark, the resource limits below, `concurrency: 2`, the capture root and the wall budget for each stage.

| Consumer | CPUs | Memory |
|---|---|---|
| Task sandbox (per attempt, up to 2 concurrent) | 2 | 8 GB |
| Retrieval service (BrowseComp-Plus only) | 2 | 8 GB |
| Reserve for vLLM and the orchestrator | 4 | 16 GB |

Smoke records peak sandbox and retrieval memory from `docker stats`.

Host preflight:

1. `uname -m` reports `x86_64`, because the SWE-bench images are x86_64 only.
2. `docker info` succeeds for the runner's user.
3. `nvidia-smi` reports exactly one RTX 4090 with no other compute process.
4. The host has at least `concurrency * sandbox + retrieval + reserve`: 10 CPUs and 40 GB.

## Sandboxes

Each attempt starts a fresh container from a pinned image and removes it at the end. Sandboxes get no host mounts, no Docker socket, no credentials or forwarded environment variables, no GPU, and the profile's CPU and memory limits. `InstrumentedDockerEnvironment` records the `docker inspect` result at container start.

| Benchmark | Image | Network | Working directory |
|---|---|---|---|
| SWE-bench Verified | Official task image by digest | Default bridge, as in stock mini-SWE-agent. vLLM is unreachable on localhost. | `/testbed` |
| BrowseComp-Plus | `cse585-bcp-sandbox` | `cse585-bcp`, a Docker `--internal` network whose only other member is the retrieval service | `/workspace` |

BrowseComp-Plus retrieval:

- **Service.** A container running upstream `searcher/mcp_server.py --searcher-type bm25 --index-path /index/bm25 --k 5 --snippet-max-tokens 512 --get-document --transport streamable-http --port 8080`. The index is mounted read-only into this container only. It joins `cse585-bcp` as `retrieval`.
- **Commands.** `search` and `get_document` are Python scripts in the sandbox image. Each calls the matching MCP tool through `fastmcp.Client("http://retrieval:8080/mcp")` and prints the result text unchanged.
- **Warm-up.** The orchestrator starts the service before the first BrowseComp-Plus attempt and runs 20 fixed warm-up queries, excluded from all data. The service stays up for the whole stage.

## Protocol

### Task selection

`capture/tasks.py` orders every task ID by SHA-256 of `cse585-v1:<benchmark>:<task_id>`, with ties broken by task ID. Selection never uses answers, gold patches, output lengths or success labels. The ordered list is frozen to `tasks/<benchmark>.json` before smoke.

| Stage | SWE-bench Verified | BrowseComp-Plus | Purpose |
|---|---|---|---|
| Smoke | First 2 tasks | First 2 questions | End-to-end check. All acceptance checks must pass before the pilot. |
| Pilot | Next 10 | Next 20 | Main capture |
| Expansion | Blocks of 10, up to 100 tasks after smoke | Blocks of 10, up to 100 questions after smoke | Only while coverage targets are unmet |

Smoke sessions stay in the dataset with `meta.stage = "smoke"`.

### Expansion rule

After the pilot and after each expansion block, `capture/coverage.py` computes for each benchmark:

- `replayable_sessions`: sessions that plan-only replay keeps with at least 3 turns inside the 40,960-token budget;
- `long_outputs`: tool observations with `output_len_tokens >= 2048` in turns that plan-only replay keeps, at most 5 per session. An output that overflows the context never reaches a resume and does not count.

The next block runs while `replayable_sessions < 40` or `long_outputs < 30`, up to the cap. Forty sessions give each half of the split in [03_policies.md](03_policies.md) about 20 sessions. Reaching the cap with a target unmet fails the "enough long tool outputs" gate in [00_master_plan.md](00_master_plan.md). The orchestrator writes the decision and numbers to `stages.json`. No session is dropped to improve coverage.

### Execution

- **Order and concurrency.** Within each stage, SWE-bench runs before BrowseComp-Plus. Up to 2 attempts run concurrently in one `capture.run` process against the shared vLLM instance and retrieval service. Ledger writes and image pruning are serialized.
- **Warm-up.** One warm-up request before each stage, excluded from all data.
- **Timings.** The prefix cache is not reset between attempts, so capture-side model timings are reference data only.
- **Transport retries.** Stock mini-SWE-agent retries. Each request attempt gets its own `request_attempt` number.
- **Infrastructure failures.** An image start failure, vLLM crash or lost retrieval service marks the attempt `infra_failed`. The task is retried from a fresh sandbox at most twice. Agent outcomes are never retried.
- **Stage wall budget.** When it runs out, no new attempt starts. Running attempts finish.

### Termination reasons

| Reason | Source |
|---|---|
| `submitted` | mini-SWE-agent `Submitted`. Says nothing about correctness. |
| `step_limit` | `LimitsExceeded` at 250 steps |
| `format_errors` | `RepeatedFormatError` |
| `context_exhausted` | vLLM rejects the prompt as too long |
| `infra_failed` | Docker, vLLM or retrieval failure |
| `interrupted` | The runner stopped during the attempt |

### Ledger and resume

- `capture/ledger.py` holds an exclusive `fcntl` lock on `run.lock`, so one runner owns a run.
- Attempt IDs (`a0`, `a1`, ...) are numbered per task and never reused.
- Each attempt appends a `start` row before any work and an `end` row after `result.json`. Rows are single `O_APPEND` writes, fsynced.
- On `--resume`, a torn last line is skipped, an open attempt gets an `interrupted` end row and restarts with a new ID (not counted as an infrastructure retry), and closed attempts are never rerun.

## Run command

One command runs preflight, smoke, pilot, expansion, conversion, validation and coverage:

```bash
uv run --group serve --group capture python -m capture.run --profile capture/profiles/linux-4090.yaml
```

Options: `--run-id ID` (default: UTC timestamp), `--resume ID`, and `--until {smoke,pilot,expansion}` (default `expansion`).

The orchestrator exits non-zero with a report if preflight or the smoke checks fail.

Preflight:

1. The host checks pass.
2. `capture.pins verify` passes, including the model snapshot and chat-template hash.
3. vLLM starts, and `/v1/models` reports `max_model_len` 40,960.
4. One streamed request through `InstrumentedTextModel._query` returns usage, `prompt_token_ids` and `token_ids`, and its `prompt_token_ids` end with the thinking-off generation prompt.
5. The same prompt through stock `LitellmTextbasedModel` and through `InstrumentedTextModel` gives identical content at the same seed.
6. Throwaway sandboxes for both benchmarks pass the isolation inspection. Sandbox `search` and `get_document` output equals direct upstream calls.

## Host setup

On `agent-box`, under the single-task lock in [05_tools_and_conventions.md](05_tools_and_conventions.md):

```bash
uv sync --group serve --group capture --frozen
uv run python -m capture.pins fetch      # every pinned model, dataset, index and tokenizer, hash-checked
uv run python -m capture.sandbox build   # cse585-bcp network, retrieval and sandbox images
```

`HF_HOME` and `CAPTURE_ROOT` live on the root filesystem, and the profile's `capture_root` matches `CAPTURE_ROOT`.

## Artifacts

Each run writes to `<capture_root>/<host_label>/<run_id>/`:

| Path | Content |
|---|---|
| `manifest.json`, `env.json` | Resolved pins, profile hash, git commit, effective vLLM and sampling settings, host record, task-list hashes |
| `configs/<benchmark>.yaml` | Merged mini-SWE-agent config |
| `vllm/` | `effective.json`, server log |
| `tasks/<benchmark>.json` | Frozen ordered task IDs with stages |
| `ledger.jsonl`, `stages.json` | Attempt ledger; stage decisions and their numbers |
| `attempts/<benchmark>/<task_id>/<attempt_id>/` | `traj.json`, `events.jsonl`, `result.json` |
| `converted/<benchmark>.jsonl` | Converted sessions and the converter report |
| `validation/<benchmark>.json` | Acceptance check results |
| `coverage/<benchmark>.json`, `coverage/<benchmark>/*.png` | Coverage report and plots |
| `SHA256SUMS` | Hashes of every file above |

Raw data stays outside git. The orchestrator packs each run into `cse585-traces-<host_label>-<run_id>.tar.zst`, which the team uploads to private storage. `capture/artifacts.yaml` lists each archive's run ID, location, retrieval command, size and SHA-256, and the SHA-256 of each converted JSONL. Consumers verify downloads against it.

`traces/fixtures/minisweagent/` holds, per benchmark, the smallest complete attempt with at least two tool turns, raw and converted. BrowseComp-Plus asks that its data not be published, so the repository and the archives stay private.

## Capture contract

`events.jsonl` is an append-only JSONL file per attempt (`event_version: 1`), flushed after each event. Times use `time.monotonic_ns()`. The first event records a wall-clock anchor.

| Event | Written by | Fields |
|---|---|---|
| `attempt_start` | Attempt runner | Run, benchmark, task, attempt, stage, host label, wall-clock anchor, image digest |
| `sandbox` | Environment | Container ID, `docker inspect` record |
| `model_request` | Model | `call_index`, `request_attempt`, `t_send`, `t_first_token`, `t_done`, HTTP status, error, `finish_reason`, `usage`, `prompt_token_ids`, `token_ids`, sampling fields and `chat_template_kwargs`, SHA-256 of the messages sent, assembled content |
| `tool_exec` | Environment | `call_index`, full command, `t_start`, `t_end`, return code, `exception_info`, timed-out flag, raw output, `submitted` flag |
| `observation` | Model | `call_index`, kind (`tool` or `format_error`), delivered content, `t_ready` |
| `attempt_end` | Attempt runner | Termination reason, exit status, final submission |

Instrumentation:

- **`InstrumentedTextModel._query`** posts the same messages and `model_kwargs` directly to vLLM's `/v1/chat/completions` over SSE, because `litellm.completion(stream=True)` strips `prompt_token_ids` and `token_ids`.
  - The body merges `extra_body` into the top level and adds `stream: true`, `stream_options.include_usage` and `return_token_ids: true`.
  - `prompt_token_ids` arrive in chunk 0, `choices[0]["token_ids"]` in each delta (including the trailing `<|im_end|>`), and `usage` in the final `choices=[]` chunk.
  - It returns an assembled `litellm.ModelResponse`.
  - Its config adds `api_base` and the events path, both set by the attempt runner.
- **`format_observation_messages`** calls the parent and records each delivered observation.
- **`query`** catches `FormatError` only to record a `format_error` observation, then re-raises it.
- **`InstrumentedDockerEnvironment.execute`** records `tool_exec` in a `finally` block, so the submit command, which raises `Submitted`, is recorded too.
- **`_start_container`** calls the parent, then records the `sandbox` event.

Timing:

| Quantity | Definition |
|---|---|
| Model call | `t_send` when sent, `t_first_token` at the first content chunk, `t_done` at the final chunk |
| Tool latency | `t_end - t_start` of `tool_exec`, including `docker exec` overhead |
| Between-turn gap | `t_send` of call k+1 minus `t_done` of call k |

The raw output is the command's combined stdout and stderr. The delivered observation is the rendered `observation_template` exactly as sent, which the Qwen3 template renders verbatim. Both are kept.

## Conversion contract

`traces/convert_minisweagent.py` defines `MiniSweAgentConverter(Converter)`. It writes one `Session` per closed attempt.

```bash
uv run python -m traces.convert_minisweagent RUN_DIR --benchmark swebench-verified \
    -o RUN_DIR/converted/swebench-verified.jsonl
```

The tokenizer name and revision come from the run manifest. `convert_one` raises `SkipSession` for attempts that ended `infra_failed` or `interrupted`, or made no successful model call. Conversion is deterministic.

Model call k becomes turn k. The last successful call becomes the final generation. A trailing tool execution never reaches the model, so it goes to `meta.trailing_observation` (name, output length, latency).

| Schema field | Value |
|---|---|
| `Session.session_id` | `<host_label>:<benchmark>:<task_id>:<attempt_id>`. Never changes once written. |
| `Session.source` | `<benchmark>/mini-swe-agent/<host_label>` |
| `Session.tokenizer` | `Qwen/Qwen3-1.7B`. The revision goes in `meta.tokenizer_revision`. |
| `Session.chat_template_kwargs` | `{"enable_thinking": false}` |
| `system_prompt`, `initial_user` | The system and instance messages as sent |
| `tools` | `null` |
| `initial_len_tokens` | `usage.prompt_tokens` of call 0 |
| `Turn.assistant_len_tokens` | `len(token_ids)`, minus one if the last ID is an end-of-turn token, minimum 1. Clamped turns are counted in `meta.n_clamped_empty_turns`. Without token IDs, `usage.completion_tokens` under the same rule, and `meta.token_ids_verified = false`. |
| `Turn.assistant_text` | Assembled response content |
| `Turn.observations` | One tool observation, or one `scaffold` observation for a format error |
| `Turn.parallel` | `false` |
| `Turn.wait_s` | Between-turn gap from call k to call k+1 |
| `Observation.kind`, `role` | `tool` with `role: "user"` for a command. `scaffold` with `name: "format_error"` for a format error. |
| `Observation.name` | First whitespace-separated word of the command, or `(empty)` |
| `Observation.args`, `args_raw` | `{"command": <full command>}` and the full command string |
| `Observation.output_text`, `output_chars` | Delivered observation text and its length |
| `Observation.output_len_tokens` | `ChatTokenizer.count_text_tokens(output_text)` with the pinned tokenizer |
| `Observation.latency_s`, `latency_source` | Tool latency, `recorded`. Format errors: `0.0`, `recorded`. |
| `Observation.is_error` | Non-zero return code or exception. `null` for format errors. |
| `final_len_tokens` | The last call's generated tokens, by the `assistant_len_tokens` rule |

`Session.meta` holds:

- identity: `run_id`, `benchmark`, `task_id`, `attempt_id`, `stage`, `host_profile`;
- outcome: `termination`, `n_model_calls`, `n_format_error_turns`, `n_length_finishes`, the final submission's length and SHA-256;
- pins: `chat_template_sha256`, `outputs_contain_reasoning`, `vllm_version`, `harness`, `seed`, the effective sampling;
- token accounting: `token_ids_verified`, `context_drift`.

Format-error turns keep the malformed response as the turn's assistant tokens, although live mini-SWE-agent never puts it in later context. The resulting drift is reported.

### Schema changes

`traces/schema.py` gains two optional fields. Existing files stay valid, and `SCHEMA_VERSION` stays 1.

- **`Observation.role: Literal["tool", "user"] | None = None`.** The chat role used to render the observation. `null` keeps the `ROLE_FOR_KIND` mapping. The Qwen3 template wraps a `tool` message in `<tool_response>` tags that the live model never saw, so mini-SWE-agent observations need `user`. `ChatTokenizer.segment_pieces` uses `o.role or ROLE_FOR_KIND[o.kind]`.
- **`Session.chat_template_kwargs: dict[str, Any] | None = None`.** The template arguments the capture used. Without `{"enable_thinking": false}`, replayed prompts would miss the empty think block. The replayer builds its `ChatTokenizer` with the sessions' value and rejects a file whose sessions disagree.

Also:

- The `final_len_tokens` docstring states that it excludes the end-of-turn token.
- `ChatTokenizer` gains optional `revision` and `chat_template_kwargs` arguments, passed to `AutoTokenizer.from_pretrained` and every `apply_chat_template` call.
- `Converter` gains an optional `revision` argument.

### Token continuity

Replay is append-only: each prompt is the previous prompt plus the turn's generated IDs plus the observation segment. The segment runs from the end-of-turn token through the observation to the next assistant header and empty think block.

The live server re-renders the whole conversation on each request, so its context drifts from the replay context. `meta.context_drift` reports, for the last successful call, the replay prompt length minus the live `prompt_tokens` as `total`, with two known terms. `think_blocks` is 4 tokens per earlier assistant turn, because the template drops the empty `<think>\n\n</think>\n\n` block from every assistant message except the last. `format_errors` is the tokens of malformed responses and their wrappers, which the live context omits. The rest of `total` is re-tokenization of assistant text.

The validator asserts:

1. `ChatTokenizer.initial_prompt_ids` equals the live `prompt_token_ids` of call 0.
2. For each call k >= 1, the live `prompt_token_ids` end with the replay segment of turn k-1.
3. Each turn's assistant length equals the recorded generated IDs under the end-of-turn rule.
4. For each call, `think_blocks` and `format_errors` equal their expected values.

### Qwen3 continuity tests

New tests in `tests/test_tokens_plan.py`, marked `tokenizer`, use `Qwen/Qwen3-1.7B` at the pinned revision. The Qwen2.5 tests stay.

| Test | Property |
|---|---|
| `test_qwen3_template_hash_pinned` | The template hash equals the pin in `capture/pins.yaml`. |
| `test_qwen3_initial_prompt_nonthinking` | With `{"enable_thinking": false}`, `initial_prompt_ids` equals the template render and ends with the empty think block. |
| `test_qwen3_user_role_segment_matches_live_suffix` | With `role: user` observations, the render of the first k turns plus a generation prompt ends with the replay segment of turn k-1. |
| `test_qwen3_drift_is_think_blocks` | The full render is shorter than the incremental IDs by exactly 4 tokens per earlier assistant turn. |
| `test_qwen3_format_error_drift` | A live message list without the malformed response and a replay with the `scaffold` observation differ by exactly the `format_errors` term. |
| `test_qwen3_count_assistant_tokens_excludes_end_of_turn` | `count_assistant_tokens` excludes `<|im_end|>`. |

## Acceptance checks

`capture/validate.py` runs these after conversion and writes `validation/<benchmark>.json`. Smoke must pass all of them. On later attempts, a failure marks that attempt incomplete in the report and keeps its raw data.

Per attempt:

1. Each successful `model_request` maps to exactly one assistant or format-error message in `traj.json`, with matching content hashes.
2. Each executed action has a complete `tool_exec` event. Each delivered observation has a matching `observation` event.
3. `usage.completion_tokens == len(token_ids)` when token IDs exist, and `finish_reason` is present.
4. Every request carried the four card sampling values and `enable_thinking: false`, and no `max_tokens`.
5. Times are ordered: `t_send <= t_first_token <= t_done <= t_start <= t_end <= t_ready <=` the next `t_send`.
6. No delivered observation contains `<elided_chars>`, and every `<output>` body equals the raw output exactly.
7. The `docker inspect` record shows no mounts, no Docker socket, only the configured environment variables and network.
8. The ledger has one `end` per `start`, and each completed task has exactly one final attempt.

Per converted file:

1. `python -m traces.schema check converted/<benchmark>.jsonl` reports 0 invalid.
2. Plan-only replay succeeds with `n_dropped == 0`, truncation only for `context_exhausted` sessions, and all waits `recorded`:

   ```bash
   uv run python -m replayer.replay --sessions RUN_DIR/converted/<benchmark>.jsonl --plan-only \
       --set model.tokenizer=Qwen/Qwen3-1.7B --set model.max_model_len=40960 \
       --set replay.num_sessions=null
   ```

3. The token continuity assertions pass for every session.
4. Every `output_len_tokens` equals a recount of `output_text`.
5. `chat_template_sha256` matches the pin.

## Coverage report

`capture/coverage.py` extends `traces.stats.stats()` with, per benchmark:

- output-length CDFs per command first word (top 15 plus "other"), and counts at 512, 2,048 and 8,192 tokens with the number of contributing sessions;
- tool latency and turn wait CDFs;
- turns and final context length per session;
- termination reasons, format-error turns, `finish_reason: length` turns and `context_drift.total`;
- the expansion-rule numbers and decision, plus long outputs in dropped turns.

## Implementation steps

| Step | Work | Exit check |
|---|---|---|
| 1 | `capture/pins.py`, `capture/pins.yaml`, the `capture` dependency group, `capture/profiles/linux-4090.yaml` | `capture.pins fetch` and `verify` pass on the host. Template hash matches. Host preflight passes. |
| 2 | `Observation.role`, `Session.chat_template_kwargs`, `ChatTokenizer` arguments, Qwen3 continuity tests | `uv run pytest` passes, including the `tokenizer` tests. |
| 3 | `capture/instrumented.py`, `capture/attempt.py`, `capture/configs/` | Same-seed parity passes. One manual SWE-bench attempt has fully joined events with the capture sampling. |
| 4 | `capture/sandbox.py`, retrieval and sandbox images, `cse585-bcp` network | Isolation inspection passes. Sandbox tool output equals direct upstream calls. `curl` to the internet fails in the BrowseComp-Plus sandbox. |
| 5 | `capture/tasks.py`, `capture/ledger.py`, `capture/run.py` | `kill -9` during an attempt, then `--resume`: the ledger shows `interrupted` and a new attempt, with no duplicate closed attempts. |
| 6 | `traces/convert_minisweagent.py`, `capture/validate.py`, `capture/coverage.py`, converter unit tests | All acceptance checks pass on the step 3 attempt. |
| 7 | Smoke run | All smoke checks pass for both benchmarks. |
| 8 | Pilot and expansion | Pilot sessions validated. `stages.json` records the expansion decision. |
| 9 | Fixtures, archive upload, `capture/artifacts.yaml`, README update | Fixture conversion test passes. A fresh download verifies against the recorded hashes. |

## Files to create or modify

Create:

- `capture/__init__.py`, `capture/run.py`, `capture/pins.py`, `capture/tasks.py`, `capture/sandbox.py`, `capture/instrumented.py`, `capture/attempt.py`, `capture/ledger.py`, `capture/validate.py`, `capture/coverage.py`
- `capture/pins.yaml`, `capture/artifacts.yaml`, `capture/profiles/linux-4090.yaml`
- `capture/configs/common.yaml`, `capture/configs/swebench_verified.yaml`, `capture/configs/browsecomp_plus.yaml`
- `capture/sandbox/retrieval/Dockerfile`, `capture/sandbox/bcp/Dockerfile`, `capture/sandbox/bcp/search`, `capture/sandbox/bcp/get_document`
- `traces/convert_minisweagent.py`, `traces/fixtures/minisweagent/`
- `tests/test_convert_minisweagent.py`, `tests/test_capture_ledger.py`, `tests/test_capture_tasks.py`

Modify:

- `traces/schema.py`: `Observation.role`, `Session.chat_template_kwargs`, `final_len_tokens` docstring
- `replayer/tokens.py`: role override, `revision` and `chat_template_kwargs` arguments
- `replayer/replay.py`: build `ChatTokenizer` with the sessions' `chat_template_kwargs`, reject mixed values
- `traces/convert_base.py`: `revision` argument
- `tests/test_tokens_plan.py`, `tests/conftest.py`: Qwen3 tokenizer fixture and tests
- `pyproject.toml`, `uv.lock`: `capture` group with `mini-swe-agent==2.4.6` and `datasets`
- `README.md`: point to this pipeline and add the capture setup commands

## Risks

- **Format failures.** Three malformed responses in a row end the attempt as `format_errors`, giving short sessions. The expansion rule adds tasks. If the cap is reached, the long-output gate fails.
- **Context exhaustion.** Full file reads and full BrowseComp-Plus documents can fill 40,960 tokens within a few turns, and a degenerate response with no `max_tokens` can do the same. Such attempts end as `context_exhausted` and are kept, but the overflowing output does not count toward `long_outputs`.
- **Fast tools.** Sandboxed commands and local BM25 often return in under a second, leaving little staging slack. Latencies are recorded as measured and never padded.
- **Disk.** SWE-bench images take several GB each. They are pulled per block and pruned after finished tasks. Pull failures are `infra_failed`.

## Open questions

1. **Re-tokenization drift.** How often vLLM's generated IDs differ from the re-tokenized assistant text is unknown. Smoke measures it. If it is common, [04_benchmarking.md](04_benchmarking.md) decides whether replay accounts for it.
