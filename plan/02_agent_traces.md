# 02 Agent traces

This plan covers the trace capture pipeline and the capture runs. The pipeline runs `Qwen/Qwen3-1.7B` as a mini-SWE-agent agent on SWE-bench Verified and BrowseComp-Plus. It records every model call and tool execution and converts the sessions to the `traces/schema.py` format. Global decisions (model, thinking, context, workloads, engine, machines) live in [00_master_plan.md](00_master_plan.md). Replay and experiments belong to [04_benchmarking.md](04_benchmarking.md). Predictor features, tool categorization and the predictor's session split belong to [03_policies.md](03_policies.md).

## Scope

This plan owns:

- the harness, its config overlay, the per-request sampling and thinking settings, and the no-cap and no-summarization rules;
- capture-only pins: harness, datasets, task images, retrieval index, and capture host software;
- the `linux-4090` host profile, sandboxes, task selection, execution, and instrumentation;
- the converter to `traces/schema.py`, the schema and tokenizer changes the traces need, and the trace acceptance checks;
- the capture runs, their artifacts and the coverage report.

It does not own:

- serving version pins, including vLLM: `deploy/versions.lock`, owned by [04_benchmarking.md](04_benchmarking.md) per [00_master_plan.md](00_master_plan.md);
- replay against servers, experiments, hardware gates, and which sessions each experiment replays ([04_benchmarking.md](04_benchmarking.md));
- tool-name normalization, predictor features and categories, and the held-out session split ([03_policies.md](03_policies.md));
- cost equations and L* ([01_math_model.md](01_math_model.md)).

Capture runs no task evaluator, answer judge or correctness scoring. A wrong answer or a bad patch is still a valid trace.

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

| Component | Module | Owns | Interacts with |
|---|---|---|---|
| Orchestrator | `capture/run.py` | The entry command. Preflight, vLLM lifecycle, stage order, the expansion rule, invoking conversion, validation and coverage, the run manifest and checksums | Every other component |
| Pins | `capture/pins.py`, `capture/pins.yaml` | Resolving, fetching and verifying capture-only pins. `pins.yaml` is the checked-in record | Orchestrator (verify at start), sandbox (image digests) |
| Task freezer | `capture/tasks.py` | Loading datasets at pinned revisions, hash ordering, stage assignment, task inputs. Never reads answers or labels | Orchestrator |
| Sandbox manager | `capture/sandbox.py`, `capture/sandbox/` | Sandbox images, Docker networks, Docker run arguments per benchmark, the retrieval service lifecycle | Attempt runner, instrumented environment |
| Instrumentation | `capture/instrumented.py` | `InstrumentedTextModel` and `InstrumentedDockerEnvironment`, thin subclasses that record events and change no behavior; the event writer | mini-SWE-agent, vLLM, sandbox |
| Attempt runner | `capture/attempt.py` | One attempt: merged config, model, environment, stock `DefaultAgent`, termination, `result.json` | Orchestrator, ledger |
| Ledger | `capture/ledger.py` | The append-only attempt ledger, attempt IDs, the run lock and resume | Orchestrator |
| Converter | `traces/convert_minisweagent.py` | Raw attempt to `Session`, per the conversion contract below | Base class `traces/convert_base.py` |
| Validator | `capture/validate.py` | Integrity checks, the token continuity check, and the plan-only check | Converter output, `replayer/session.py` |
| Coverage | `capture/coverage.py` | Coverage report and the numbers behind the expansion rule | Builds on `traces/stats.py` |
| Capture configs | `capture/configs/` | mini-SWE-agent overlays and the BrowseComp-Plus task template | Attempt runner |

Upstream code keeps its responsibilities. mini-SWE-agent owns the agent loop, prompts, action parsing and observation formatting. The BrowseComp-Plus searcher owns retrieval and the `search` and `get_document` result format.

## Capture settings

### Harness

Both benchmarks use mini-SWE-agent 2.4.6 with the stock `DefaultAgent`, the text-action model class, and the same sampling and thinking settings.

- **Action format.** Text actions, parsed by `LitellmTextbasedModel` with the stock regex for a `mswea_bash_command` fenced block. The base config is the pinned `swebench_backticks.yaml`. vLLM needs no tool-call parser flags.
- **Model class.** `capture.instrumented.InstrumentedTextModel`, a subclass of `LitellmTextbasedModel`, set through `model.model_class`.
- **Environment class.** `capture.instrumented.InstrumentedDockerEnvironment`, a subclass of `DockerEnvironment`, set through `environment.environment_class`.
- **Observations.** The text-action model class sends each observation as a plain `user` message. The converter keeps that role (see [Schema changes](#schema-changes)).
- **Format errors.** A response without exactly one action raises `FormatError` inside `model.query`. The malformed response never enters the message list. Only the format-error `user` message does.
- **SWE-bench task template.** Stock `swebench_backticks.yaml` system and instance templates, unchanged.
- **BrowseComp-Plus task template.** Stored in `capture/configs/browsecomp_plus.yaml`:
  - the system template is the stock `swebench_backticks.yaml` system template, unchanged;
  - the instance template is upstream `QUERY_TEMPLATE` with the question, followed by a short command section;
  - the command section gives the usage of `search "<query>"` and `get_document <docid>`, using upstream's tool descriptions verbatim;
  - it ends with the submission rule: write the answer in the required format to `answer.txt`, then run `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat answer.txt` as its own command.

The table lists every key the capture overlay sets. Everything else stays stock. The resolved, merged config is saved with each run.

| Key (mini-SWE-agent 2.4.6) | Stock | Capture | Reason |
|---|---|---|---|
| `model.observation_template` | Over 10,000 characters: warning, first 5,000 and last 5,000 characters | The stock short-output branch for every length: optional `<exception>`, `<returncode>`, full `<output>` | No token caps. Truncation would remove the long tool outputs the project studies. |
| `agent.cost_limit` | `3.0` | `0` (disables the check) | Cost is meaningless for a local model. |
| `model.cost_tracking` | `default` | `ignore_errors` | The stock cost lookup raises for an unregistered local model. |
| `model.model_class` | not set | `capture.instrumented.InstrumentedTextModel` | Text actions plus instrumentation. |
| `model.model_name` | Claude Sonnet | `hosted_vllm/Qwen/Qwen3-1.7B` | The local capture server. |
| `model.model_kwargs` | empty | `temperature: 0.7`, `top_p: 0.8`, `seed: 17`, and `extra_body: {top_k: 20, min_p: 0, chat_template_kwargs: {enable_thinking: false}}` | Sampling and thinking (see [Sampling](#sampling) and [Thinking](#thinking)). `extra_body` carries the fields that are not OpenAI parameters. |
| `environment.environment_class` | `docker` | `capture.instrumented.InstrumentedDockerEnvironment` | Instrumentation. |
| `environment.image` | from the runner | The frozen image digest for the task | Pinned sandbox. |
| `environment.run_args` | `["--rm"]` | `--rm`, network, CPU and memory limits, `--security-opt no-new-privileges` | Isolation and fixed resources (see [Sandboxes](#sandboxes)). |
| `environment.container_timeout` | `2h` | `24h` | The stock sandbox exits after 2 hours, which would act as a hidden wall-time limit. |

Kept at stock values on purpose:

- `agent.step_limit: 250` is the stock step limit.
- `agent.max_consecutive_format_errors: 3` is stock termination behavior.
- `agent.wall_time_limit_seconds: 0` means no wall-time limit.
- `environment.timeout: 60` is the stock per-command timeout. A timed-out command returns its partial output with return code -1. That is tool behavior, not a token cap.

### Thinking

Every request passes `chat_template_kwargs: {"enable_thinking": false}`. The Qwen3 template defaults to thinking mode, so the flag is required.

With the flag, the pinned template ends the generation prompt with `<|im_start|>assistant\n<think>\n\n</think>\n\n`. The model then writes the response directly. The model card states that with `enable_thinking=False` the model generates no think content and no `<think>` block.

The run records:

- the SHA-256 of the chat template loaded by the pinned tokenizer;
- `outputs_contain_reasoning`, which is true if any response contains `<think>` or `</think>`.

`<think>` (ID 151667) and `</think>` (ID 151668) are added tokens that are not marked special. vLLM's default `skip_special_tokens` therefore keeps them in the text if the model emits them. vLLM runs without a reasoning parser, so any reasoning text stays in `content` and in the token counts.

### Sampling

Every capture request carries the model card's recommended non-thinking settings:

| Parameter | Value | Source |
|---|---|---|
| `temperature` | 0.7 | Model card, non-thinking mode |
| `top_p` | 0.8 | Model card, non-thinking mode |
| `top_k` | 20 | Model card, non-thinking mode |
| `min_p` | 0 | Model card, non-thinking mode |
| `presence_penalty` | Not sent. vLLM's default, 0, applies. | The card offers it as an optional 0 to 2 adjustment against endless repetition and warns that higher values can cause language mixing. Loops are model behavior that the traces record. The step limit and the coverage caps bound them. |
| `seed` | 17 | Run seed. It makes smoke reruns repeatable and does not change the sampling distribution. |

The model's `generation_config.json` holds the thinking-mode values: `temperature` 0.6, `top_p` 0.95, `top_k` 20. vLLM's default `--generation-config auto` loads these as server-side defaults. Explicit request values take precedence, so the four card values above always apply. All other sampling parameters stay at vLLM defaults.

The run records the effective sampling in `vllm/effective.json`: the server's default sampling parameters as logged at startup, the sampling fields of the request body, and the merged values that apply. The validator checks that every request carried the four card values and the thinking flag.

### No caps and no summarization

- **Observations** reach the model in full. The validator proves this per observation (see [Acceptance checks](#acceptance-checks)).
- **Context** is never compacted or summarized. mini-SWE-agent 2.4.6 has no such step, and the capture adds none.
- **Responses** carry no `max_tokens`. vLLM's default applies: the rest of the context window.
- **Model requests** have no client timeout. The context length bounds each generation.
- **Context exhaustion** ends the attempt. vLLM rejects the request as too long, `InstrumentedTextModel` raises litellm's `ContextWindowExceededError` (a stock abort exception, so it is not retried), and the attempt ends as `context_exhausted`. The session is kept.
- **BrowseComp-Plus search** uses upstream defaults as tool semantics:
  - `search` returns k=5 hits, each snippet cut to 512 tokens of the retriever's Qwen3-0.6B tokenizer;
  - `get_document` returns the full document.

### Capture engine

The capture runs one vLLM instance on the RTX 4090. The vLLM version is the one pinned in `deploy/versions.lock`, the same version used for serving. The engine uses every vLLM default. The only arguments are the model, `--revision`, `--tokenizer-revision`, `--host 127.0.0.1` and `--port`. Binding to localhost keeps the server unreachable from sandboxes.

The default max model length is 40,960 tokens, from the model's `max_position_embeddings`. The config sets `rope_scaling: null`, and the capture adds no rope scaling.

The run records these effective settings in `vllm/effective.json`:

- `vllm serve` argv and the vLLM version;
- the `/v1/models` response, including `max_model_len`;
- the engine configuration printed at startup: dtype, KV cache size, block size, prefix caching, chunked prefill;
- the effective sampling described in [Sampling](#sampling).

Qwen3-1.7B is a dense model with 28 layers, 8 KV heads and head dimension 128 in BF16. Its KV cache is 28 x 2 x 8 x 128 x 2 bytes = 112 KiB per token, so one 40,960-token sequence needs about 4.7 GB. The BF16 weights take about 3.4 GB. Both fit easily in the 24 GB GPU at vLLM's default memory utilization. Preflight confirms that vLLM starts with the default length.

## Pins

All capture-only pins are recorded in `capture/pins.yaml`. `python -m capture.pins resolve` fills it, and `python -m capture.pins verify` checks the installed state against it at the start of every run. Changing a pin after smoke starts a new run ID.

| Pin | Value or source | How it is resolved |
|---|---|---|
| Model and tokenizer | `Qwen/Qwen3-1.7B`. `main` resolves to `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. | Global pin in `deploy/versions.lock`, per [00_master_plan.md](00_master_plan.md). `capture/pins.yaml` copies it. `huggingface_hub` snapshot at the revision. |
| Chat template | SHA-256 `a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8` (the `chat_template` string in `tokenizer_config.json` at the revision above) | Hash of `tokenizer.chat_template` as loaded by the pinned transformers. `capture.pins resolve` recomputes it, and it must equal this value. |
| vLLM | `deploy/versions.lock` | Owned by [04_benchmarking.md](04_benchmarking.md). Recorded, not pinned here. |
| mini-SWE-agent | `2.4.6` (tag commit `a83fcae82d2a08f0ee0c688f9d137b3566c097f8`) | `capture` dependency group in `pyproject.toml`, locked in `uv.lock`. |
| `datasets`, `litellm`, `huggingface_hub` | Versions in `uv.lock` | `uv lock`. |
| SWE-bench Verified | `princeton-nlp/SWE-bench_Verified`, test split | Dataset commit SHA from `HfApi().dataset_info`. |
| SWE-bench task images | `docker.io/swebench/sweb.eval.x86_64.<id>:latest` per selected task | Digest from `docker buildx imagetools inspect`, resolved for all selected tasks before smoke. Images are pulled before each block, outside measured time. |
| BrowseComp-Plus code | `texttron/BrowseComp-Plus` commit `046949032b0328319cc9a02663a759ec601d9402` | Git commit. The retrieval image builds from it. |
| BrowseComp-Plus queries | `Tevatron/browsecomp-plus`, test split, decrypted with upstream `decrypt_dataset.py` | Dataset commit SHA plus SHA-256 of the decrypted JSONL. |
| BM25 index | `Tevatron/browsecomp-plus-indexes`, `bm25/*` | Dataset commit SHA plus SHA-256 of every index file. |
| Snippet tokenizer | `Qwen/Qwen3-0.6B` | Snapshot at a resolved revision, baked into the retrieval image with `HF_HUB_OFFLINE=1`. Upstream loads it by name only. |
| Retrieval service image | `capture/sandbox/retrieval/Dockerfile`: pinned Java 21 base, BrowseComp-Plus at the pinned commit, its `uv.lock` | Built on the capture host. Image ID recorded. |
| BrowseComp-Plus sandbox image | `capture/sandbox/bcp/Dockerfile`: pinned Python base, `fastmcp==2.9.2` (upstream's pin), the two commands | Built on the capture host. Image ID recorded. |
| Base images | Python and Java base images | Digests written into the Dockerfiles. |
| Selection salt and run seed | `cse585-v1` and `17` | Constants in `pins.yaml`. |

The run also records versions it does not pin: Docker Engine, NVIDIA driver, GPU model, kernel, and CPU architecture. It reuses `deploy.capture_env.capture()` for the shared fields.

## Capture host

Capture runs on one host profile, `linux-4090`, on `agent-box` ([05_tools_and_conventions.md](05_tools_and_conventions.md)). RunPod pods cannot run Docker, so RunPod is not a capture host.

The profile is `capture/profiles/linux-4090.yaml`. It holds:

- the host label, `linux-4090`;
- the vLLM launch command;
- Docker run arguments for each benchmark;
- CPU and memory limits for each sandbox and the retrieval service;
- the maximum concurrent attempts (`concurrency: 2`);
- the CPU and memory reserved for vLLM and the orchestrator;
- the capture root directory;
- the wall budget for each stage.

Resource limits:

| Consumer | CPUs | Memory |
|---|---|---|
| Task sandbox (per attempt, up to 2 concurrent) | 2 | 8 GB |
| Retrieval service (BrowseComp-Plus only) | 2 | 8 GB |
| Reserve for vLLM and the orchestrator | 4 | 16 GB |

Sandboxes and the retrieval service get no GPU. The sandbox limits apply to every attempt. Smoke records the peak memory of the sandbox and the retrieval service from `docker stats`.

Host preflight checks, run before any other preflight step:

1. `uname -m` reports `x86_64`. The SWE-bench task images are x86_64 only.
2. `docker info` succeeds for the runner's user.
3. `nvidia-smi` reports the driver version and exactly one RTX 4090, with no other compute process on it.
4. The host's CPU count and memory are at least `concurrency * sandbox + retrieval + reserve` (`10` CPUs and `40 GB` at `concurrency = 2`). On `agent-box` (12 vCPUs, 64 GiB) this leaves 2 vCPUs for Docker and the OS.

## Sandboxes

Each attempt starts a fresh container from a pinned image and removes it at the end. Sandboxes get:

- no host mounts;
- no Docker socket;
- no credentials or forwarded environment variables;
- no GPU;
- the CPU and memory limits from the host profile.

At container start, `InstrumentedDockerEnvironment` records the `docker inspect` result. The validator checks that it shows no mounts and no extra environment variables.

| Benchmark | Image | Network | Working directory |
|---|---|---|---|
| SWE-bench Verified | Official task image at its base commit, by digest | Default bridge, as in stock mini-SWE-agent. The agent may install packages. vLLM listens only on localhost and is unreachable. | `/testbed` |
| BrowseComp-Plus | `cse585-bcp-sandbox` | `cse585-bcp`, a Docker `--internal` network with no internet access. Its only other member is the retrieval service. | `/workspace` |

BrowseComp-Plus tools:

- **Retrieval service.** A container running upstream `searcher/mcp_server.py --searcher-type bm25 --index-path /index/bm25 --k 5 --snippet-max-tokens 512 --get-document --transport streamable-http --port 8080`. The index is mounted read-only into this service container, not into the sandbox. It joins `cse585-bcp` as `retrieval`.
- **Commands.** `search` and `get_document` are small Python scripts in the sandbox image. Each calls the matching MCP tool through `fastmcp.Client("http://retrieval:8080/mcp")` and prints the tool result text unchanged.
- **Warm-up.** The orchestrator starts the service before the first BrowseComp-Plus attempt and runs 20 fixed warm-up queries, excluded from all measurements. The service stays up for the whole stage.

## Protocol

### Task selection

`capture/tasks.py` orders every task ID in each benchmark by SHA-256 of `cse585-v1:<benchmark>:<task_id>`, with ties broken by task ID. Selection never uses answers, gold patches, output lengths or success labels. The ordered list is frozen to `tasks/<benchmark>.json` before smoke, together with the dataset revision. Its hash goes in the manifest.

| Stage | SWE-bench Verified | BrowseComp-Plus | Purpose |
|---|---|---|---|
| Smoke | First 2 tasks | First 2 questions | Check the pipeline end to end. The automatic checks must pass before the pilot starts. |
| Pilot | Next 10 | Next 20 | Main capture |
| Expansion | Next blocks of 10, up to 100 tasks after smoke | Next blocks of 10, up to 100 questions after smoke | Only when coverage targets are unmet |

Smoke sessions stay in the dataset with `meta.stage = "smoke"`. A config or pin change after smoke starts a new run ID, and runs are never mixed.

### Expansion rule

After the pilot and after each expansion block, `capture/coverage.py` computes these numbers for each benchmark from all converted sessions in the run:

- `replayable_sessions`: sessions that plan-only replay keeps with at least 3 turns inside the 40,960-token replay budget.
- `long_outputs`: tool observations with `output_len_tokens >= 2048` in turns that plan-only replay keeps, counting at most 5 per session, so one looping session cannot meet the target alone. An output that overflows the context ends its session before a resume, so the replay cannot use it, and it does not count.
- `dropped_long_outputs`: tool observations of at least 2,048 tokens in turns that plan-only replay drops. They are reported, not counted toward the target.

The next block runs if `replayable_sessions < 40` or `long_outputs < 30`, and the cap is not reached. Forty replayable sessions give each half of [03_policies.md](03_policies.md)'s 50/50 split about 20 distinct sessions. Otherwise the benchmark stops. Reaching the cap with a target unmet fails the master plan's "enough long tool outputs" gate. The orchestrator writes `stages.json` with the decision and the numbers. Short-output, failed or `context_exhausted` sessions are never dropped to improve coverage.

The 2,048-token threshold is frozen when the pilot starts. If [01_math_model.md](01_math_model.md) supplies L* before the run ends, the coverage report adds counts at L*, but the rule does not change.

### Execution

- **Order and concurrency.** Within each stage, SWE-bench runs before BrowseComp-Plus, and up to `concurrency` (2) attempts run concurrently inside a single `capture.run` process against the shared vLLM instance (and shared BrowseComp-Plus retrieval service). Ledger writes and finished SWE-bench image pruning are serialized inside `capture.run`.
- **Warm-up.** Before each stage, the orchestrator sends one warm-up request, excluded from all data.
- **Prefix cache.** The vLLM prefix cache is not reset between attempts. Capture-side model timings are reference data only. Experiments measure serving in [04_benchmarking.md](04_benchmarking.md).
- **Transport retries.** mini-SWE-agent's stock retry handles transport errors to vLLM. Every request attempt is logged with its own `request_attempt` number.
- **Infrastructure failures.** Image start failures, a vLLM crash or a lost retrieval service mark the attempt `infra_failed`. The task is retried from a fresh sandbox with a new attempt ID, at most twice. Agent outcomes are never retried.
- **Stage wall budget.** Each stage has a wall budget in the host profile. When it runs out, no new attempt starts. The running attempt finishes and is unaffected.

### Termination reasons

| Reason | Source |
|---|---|
| `submitted` | mini-SWE-agent `Submitted` |
| `step_limit` | `LimitsExceeded` at 250 steps |
| `format_errors` | `RepeatedFormatError` |
| `context_exhausted` | vLLM rejects the prompt as too long |
| `infra_failed` | Docker, vLLM or retrieval failure |
| `interrupted` | The runner stopped during the attempt |

`submitted` means only that the agent ran the submit command. It says nothing about correctness.

### Resume

- **Run lock.** `capture/ledger.py` takes an exclusive `fcntl` lock on `run.lock` in the run directory, so two runners cannot share a run.
- **Attempt IDs.** The ledger numbers attempts per task in order: `a0`, `a1`, and so on. An ID is never reused.
- **Writes.** Each ledger row is one JSON line, written in a single `write` call to a file opened with `O_APPEND`, then flushed and fsynced.
- **Row types.** An attempt writes `start` before any work. It writes `end`, with outcome and termination, after `result.json` is written. `result.json` is written last, so its presence means the attempt is closed.
- **Torn lines.** On resume, if the ledger does not end with a newline, the runner appends one. The torn fragment becomes an invalid line that the loader skips and reports. Existing bytes are never rewritten.
- **Open attempts.** An attempt with `start` and no `end` gets an `end` row with outcome `interrupted`. Its directory is kept and never converted. The task restarts with the next attempt ID, and the restart does not count against the infrastructure retry limit.
- **Repeated work.** Completed attempts and stage decisions are read back from the ledger and `stages.json`. Resume never reruns a closed attempt.

## Run command

One command runs preflight, smoke, pilot, expansion, conversion, validation and coverage, and writes every artifact:

```bash
uv run --group serve --group capture python -m capture.run --profile capture/profiles/linux-4090.yaml
```

Options:

- `--run-id ID` names the run. The default is a UTC timestamp.
- `--resume ID` continues an interrupted run.
- `--until {smoke,pilot,expansion}` stops after a stage, for example to inspect smoke output by hand. The default is `expansion`.

The orchestrator starts and stops vLLM and the retrieval service itself. It stops with a non-zero exit and a report if preflight or the smoke checks fail.

Preflight checks:

1. The host checks in [Capture host](#capture-host) pass.
2. `capture.pins verify` passes. The model snapshot and chat-template hash match.
3. vLLM starts with defaults, and `/v1/models` reports the model and `max_model_len` 40,960.
4. One streamed `/v1/chat/completions` request via `InstrumentedTextModel._query` returns usage, `prompt_token_ids`, and `token_ids`. Its `prompt_token_ids` end with the thinking-off generation prompt (`<|im_start|>assistant\n<think>\n\n</think>\n\n`).
5. Same-seed parity: the same prompt sent through stock `LitellmTextbasedModel` and through `InstrumentedTextModel` gives identical content.
6. A throwaway SWE-bench sandbox and BrowseComp-Plus sandbox pass the isolation inspection. `search` and `get_document` in the sandbox return output identical to calling the upstream tool functions directly.

## Host setup

1. Connect to `agent-box` under the single-task lock and prerequisites in [05_tools_and_conventions.md](05_tools_and_conventions.md). Sandboxes never receive the Docker socket.
2. Clone the repository and run `uv sync --group serve --group capture --frozen`.
3. Set `HF_HOME` and `CAPTURE_ROOT` on the root filesystem, and set `capture_root` in `capture/profiles/linux-4090.yaml` to match.
4. Run `uv run python -m capture.pins fetch`. It downloads the model, tokenizer and template at their revisions, the two datasets, the BM25 index and the snippet tokenizer, and checks every hash.
5. Run `uv run python -m capture.sandbox build`. It creates the `cse585-bcp` network, builds the retrieval and sandbox images, and records their image IDs.
6. Run `uv run python -m capture.pins verify --profile capture/profiles/linux-4090.yaml`.
7. Run the entry command. Prune finished SWE-bench task images after each task or block so Docker stays within `agent-box`'s disk capacity.

## Artifacts

Each run writes to `<capture_root>/<host_label>/<run_id>/`:

| Path | Content |
|---|---|
| `manifest.json` | Pins with resolved values, profile and its hash, git commit, chat-template hash, thinking setting, effective vLLM and sampling settings, host and environment record, frozen task-list hashes |
| `env.json` | Output of `deploy.capture_env.capture()` |
| `configs/<benchmark>.yaml` | Fully merged mini-SWE-agent config, including the task templates |
| `vllm/` | `effective.json`, server log |
| `tasks/<benchmark>.json` | Frozen ordered task IDs with stage assignment |
| `ledger.jsonl` | Attempt ledger |
| `stages.json` | Stage decisions and the coverage numbers behind them |
| `attempts/<benchmark>/<task_id>/<attempt_id>/` | `traj.json` (stock trajectory), `events.jsonl` (timing sidecar), `result.json` |
| `converted/<benchmark>.jsonl` | Converted sessions, with `<benchmark>.report.json` from the converter |
| `validation/<benchmark>.json` | Integrity, continuity and plan-only results |
| `coverage/<benchmark>.json`, `coverage/<benchmark>/*.png` | Coverage report and CDF plots |
| `SHA256SUMS` | Hashes of every file above |

Raw data stays outside git. After a run, the orchestrator packs the run directory into `cse585-traces-<host_label>-<run_id>.tar.zst`. The team uploads it to team-private storage. `capture/artifacts.yaml` (checked in) lists, for each archive:

- run ID and host label;
- storage location and retrieval command;
- size and SHA-256;
- SHA-256 of each converted JSONL inside.

Consumers download and verify against that file.

The repository gets one small fixture per benchmark in `traces/fixtures/minisweagent/`:

- the raw attempt files;
- the converted JSONL.

Each fixture is the smallest complete captured attempt with at least two tool turns. The BrowseComp-Plus fixture keeps its question and document text.

BrowseComp-Plus asks that its data not be published. The repository and the trace archives contain that data, so both must stay private.

## Capture contract

`events.jsonl` is an append-only, versioned (`event_version: 1`) JSONL file per attempt, flushed after each event. Times use `time.monotonic_ns()` within the capture process. Each attempt's first event records the wall-clock anchor for joining with other logs.

| Event | Written by | Fields |
|---|---|---|
| `attempt_start` | Attempt runner | Run, benchmark, task, attempt, stage, host label, wall-clock anchor, image digest |
| `sandbox` | Environment | Container ID, `docker inspect` record |
| `model_request` | Model | `call_index`, `request_attempt`, `t_send`, `t_first_token`, `t_done`, HTTP status, error, `finish_reason`, server `usage`, `prompt_token_ids`, `token_ids`, the request's sampling fields and `chat_template_kwargs`, SHA-256 of the message list sent, assembled content |
| `tool_exec` | Environment | `call_index`, full command, `t_start`, `t_end`, return code, `exception_info`, timed-out flag, raw output, `submitted` flag |
| `observation` | Model | `call_index`, kind (`tool` or `format_error`), delivered content, `t_ready` |
| `attempt_end` | Attempt runner | Termination reason, mini-SWE-agent exit status, final submission |

Instrumentation rules:

- **`InstrumentedTextModel` config** extends the stock config class with `api_base` and the attempt's events path. Both are set by the attempt runner.
- **`InstrumentedTextModel._query`** sends the same prepared messages and `model_kwargs` directly to vLLM's `/v1/chat/completions` at `api_base` over HTTP SSE. It does not use `litellm.completion(stream=True)`, which strips vLLM's `prompt_token_ids` and `token_ids` fields.
  - The request merges `extra_body` into the top level of the JSON body and adds `stream: true`, `stream_options.include_usage` and `return_token_ids: true`.
  - The response gives `prompt_token_ids` in chunk 0, `choices[0]["token_ids"]` in each delta (including the trailing `<|im_end|>`), and `usage` in the final `choices=[]` chunk.
  - The method returns an assembled `litellm.ModelResponse`. Streaming and returning token IDs do not change generation.
- **`InstrumentedTextModel.format_observation_messages`** calls the parent and records each delivered observation.
- **`InstrumentedTextModel.query`** catches a `FormatError` from the parent only to record the format-error message as an `observation` event of kind `format_error`. It then re-raises the same exception.
- **`InstrumentedDockerEnvironment.execute`** wraps the parent call and records the `tool_exec` event in a `finally` block. The submit command, which raises `Submitted` inside `execute`, is therefore recorded too.
- **`InstrumentedDockerEnvironment._start_container`** calls the parent, then records the `sandbox` event.

Timing definitions:

| Quantity | Definition |
|---|---|
| Model call | `t_send` is the request sent. `t_first_token` is the first content chunk. `t_done` is the final chunk, when the full response is available to the harness. |
| Tool latency | `t_end - t_start` of `tool_exec`, including `docker exec` overhead |
| Between-turn gap | `t_send` of call k+1 minus `t_done` of call k. It covers parsing, tool execution, observation formatting and the stock trajectory save. |

Raw versus delivered output:

- **Raw output** is the command's combined stdout and stderr.
- **Delivered observation** is the content of the observation message exactly as sent: the rendered `observation_template`. The Qwen3 template renders `user` content verbatim, with no trimming, so this is the text the model reads.

Without truncation, the delivered text equals the raw output plus the `<returncode>`, `<output>` and optional `<exception>` wrappers. Both are kept.

## Conversion contract

`traces/convert_minisweagent.py` defines `MiniSweAgentConverter(Converter)`. It reads run directories and writes one `Session` per closed attempt.

```bash
uv run python -m traces.convert_minisweagent RUN_DIR --benchmark swebench-verified \
    -o RUN_DIR/converted/swebench-verified.jsonl
```

The tokenizer name and revision come from the run manifest. `iter_raw` yields every closed attempt. `convert_one` raises `SkipSession` for attempts that ended `infra_failed` or `interrupted`, or that made no successful model call. The base class's report counts these skips. Conversion is deterministic.

Model call k becomes turn k. The last successful model call becomes the final generation. Its trailing tool execution, if any, is never sent to the model, so it goes to `meta.trailing_observation` (name, output length, latency) and not into `turns`.

| Schema field | Value |
|---|---|
| `Session.session_id` | `<host_label>:<benchmark>:<task_id>:<attempt_id>` |
| `Session.source` | `<benchmark>/mini-swe-agent/<host_label>` |
| `Session.tokenizer` | `Qwen/Qwen3-1.7B`. The revision goes in `meta.tokenizer_revision`. |
| `Session.chat_template_kwargs` | `{"enable_thinking": false}` |
| `system_prompt`, `initial_user` | The system and instance messages as sent |
| `tools` | `null`. Text actions send no tool schemas. |
| `initial_len_tokens` | `usage.prompt_tokens` of call 0 |
| `Turn.assistant_len_tokens` | `len(token_ids)` of the call, minus one if the last ID is an end-of-turn token. Minimum 1; clamped turns are counted in `meta.n_clamped_empty_turns`. Falls back to `usage.completion_tokens` with the same rule when token IDs are missing, and sets `meta.token_ids_verified = false`. |
| `Turn.assistant_text` | Assembled response content |
| `Turn.observations` | One tool observation, or one `scaffold` observation for a format error |
| `Turn.parallel` | `false`. One action per turn. |
| `Turn.wait_s` | Between-turn gap from call k to call k+1 |
| `Observation.kind`, `role` | `tool` with `role: "user"` for a command. `scaffold` with `name: "format_error"` for a format error, which renders as `user` by default. |
| `Observation.name` | First whitespace-separated word of the command, or `(empty)`. [03_policies.md](03_policies.md) owns further normalization. |
| `Observation.args`, `args_raw` | `{"command": <full command>}` and the full command string |
| `Observation.output_text`, `output_chars` | Delivered observation text and its length |
| `Observation.output_len_tokens` | `ChatTokenizer.count_text_tokens(output_text)` with the pinned Qwen3-1.7B tokenizer |
| `Observation.latency_s`, `latency_source` | Tool latency, `recorded`. Format errors: `0.0`, `recorded`. |
| `Observation.is_error` | Return code non-zero or exception present. `null` for format errors. |
| `final_len_tokens` | The last call's generated tokens, by the same rule as `assistant_len_tokens` |

A `session_id` never changes once written. [03_policies.md](03_policies.md) splits sessions by a hash of `session_id`, and [04_benchmarking.md](04_benchmarking.md) chooses which half each experiment replays. This plan guarantees only that the IDs are stable.

`Session.meta` holds:

- run, task, attempt and stage identity: `run_id`, `benchmark`, `task_id`, `attempt_id`, `stage`, `host_profile`;
- outcome: `termination`, `n_model_calls`, `n_format_error_turns`, `n_length_finishes`, and the final submission's length and SHA-256;
- the template and pins: `chat_template_sha256`, `outputs_contain_reasoning`, `vllm_version`, `harness`, `seed`, the effective sampling;
- token accounting: `token_ids_verified`, `context_drift` (see [Token continuity](#token-continuity)).

Format-error turns keep the malformed response as the turn's assistant tokens. Live mini-SWE-agent never puts that response in later context, which the schema cannot express. Each such turn is counted, and the context drift it causes is reported (see [Open questions](#open-questions)).

### Schema changes

`traces/schema.py` needs two optional fields. Existing files stay valid, and `SCHEMA_VERSION` stays 1.

- **`Observation.role: Literal["tool", "user"] | None = None`.** This is the chat role used to render the observation. `null` keeps the mapping from `kind` in `ROLE_FOR_KIND`. mini-SWE-agent sends observations as plain `user` messages. The Qwen3 template renders a `tool` message as `<|im_start|>user\n<tool_response>\n…\n</tool_response><|im_end|>`. Without the field, every replayed observation would carry `<tool_response>` wrapper tokens the live model never saw. `ChatTokenizer.segment_pieces` in `replayer/tokens.py` uses `o.role or ROLE_FOR_KIND[o.kind]`.
- **`Session.chat_template_kwargs: dict[str, Any] | None = None`.** The template arguments the capture used. Qwen3 defaults to thinking mode, so a replay that renders without `{"enable_thinking": false}` would end each prompt at `<|im_start|>assistant\n` and miss the empty think block. The replayer builds its `ChatTokenizer` with the sessions' value and rejects a file whose sessions disagree.

Also:

- The docstring should say that `final_len_tokens`, like `assistant_len_tokens`, excludes the end-of-turn token.
- `ChatTokenizer` gains optional `revision` and `chat_template_kwargs` arguments. `revision` goes to `AutoTokenizer.from_pretrained`. `chat_template_kwargs` goes to every `apply_chat_template` call.
- `Converter` gains an optional `revision` argument, so the converter tokenizes with the pinned revision.

### Token continuity

Replay is append-only. The replayer builds every prompt by appending the turn's generated token IDs, then the observation segment. The segment runs from the end-of-turn token through the observation to the next assistant header and empty think block.

The pinned Qwen3 template re-renders the whole conversation on every live request. With thinking off and `user`-role observations, the live context differs from the replay context in three ways:

- **Think blocks.** The template emits `<think>\n\n</think>\n\n` in the generation prompt. It renders an assistant message with a think block only if the message is the last one or has non-empty reasoning. Every assistant turn already in the context therefore loses its empty think block on the next request. The block is 4 tokens: `<think>`, `\n\n`, `</think>`, `\n\n`. This holds for `user` and `tool` roles alike.
- **Format errors.** The live context omits each malformed response and its assistant header, think block and end-of-turn tokens. The replay keeps them.
- **Re-tokenization.** The live server re-tokenizes assistant text, which may not reproduce the generated IDs exactly. Any difference is a residual.

The template renders `user` and assistant content verbatim, so trimming causes no difference.

As a result, the live server's prompt at call k diverges from its prompt at call k-1 right after the last assistant header. The server re-prefills the last assistant response on every resume. The append-only replay does not model this re-prefill. The validator measures and reports the resulting drift.

`meta.context_drift` holds, for the last successful call, the replay prompt length minus the live `prompt_tokens`, split into `think_blocks`, `format_errors`, `residual` and `total`.

The validator asserts the parts that must match exactly:

1. Initial prompt IDs from `ChatTokenizer.initial_prompt_ids` equal the live `prompt_token_ids` of call 0.
2. For each call k >= 1, the live `prompt_token_ids` of call k end with the replay segment IDs of turn k-1.
3. Each converted turn's assistant length equals the recorded generated IDs under the end-of-turn rule.
4. For each call k, the drift's `think_blocks` term equals 4 tokens per kept assistant turn before call k, and its `format_errors` term equals the tokens of the dropped responses with their wrappers.

The `residual` term is reported per session and does not fail validation.

### Qwen3 continuity tests

New tests extend `tests/test_tokens_plan.py`. They are marked `tokenizer` and use `Qwen/Qwen3-1.7B` at the pinned revision. The existing Qwen2.5 tests stay as regression tests.

| Test | Property |
|---|---|
| `test_qwen3_template_hash_pinned` | `sha256(tokenizer.chat_template)` equals the pin in `capture/pins.yaml`. |
| `test_qwen3_initial_prompt_nonthinking` | With `{"enable_thinking": false}`, `initial_prompt_ids` equals the template render of system and user with a generation prompt, and ends with `<|im_start|>assistant\n<think>\n\n</think>\n\n`. Without the argument, it ends with `<|im_start|>assistant\n`. |
| `test_qwen3_think_block_tokens` | `<think>\n\n</think>\n\n` encodes to exactly 4 tokens. |
| `test_qwen3_user_role_segment_matches_live_suffix` | With `role: user` observations, for each k, the render of the first k turns plus a generation prompt ends with the replay segment of turn k-1. |
| `test_qwen3_tool_role_wrapper` | A `role: tool` observation renders inside `<tool_response>` tags in a `user` turn. A `role: user` observation renders without them. |
| `test_qwen3_drift_is_think_blocks` | For both roles, the full render is shorter than the incremental IDs by exactly 4 tokens per assistant turn before the last generation prompt. |
| `test_qwen3_content_verbatim` | Observation and assistant content with surrounding whitespace render unchanged, and the segment still matches the live suffix. |
| `test_qwen3_count_assistant_tokens_excludes_end_of_turn` | `count_assistant_tokens` excludes `<|im_end|>`. |
| `test_qwen3_format_error_drift` | A live message list without the malformed response and a replay with the `scaffold` observation differ by exactly the `format_errors` term. The scaffold segment matches the live suffix. |

## Acceptance checks

`capture/validate.py` runs these after conversion and writes `validation/<benchmark>.json`. Smoke must pass all of them before the pilot starts. A failed check on a later attempt marks that attempt incomplete in the report, keeps its raw data, and does not stop the run.

Per attempt:

1. Each successful `model_request` event maps to exactly one assistant message or format-error message in `traj.json`, and the content hashes match. Retried request attempts have distinct numbers.
2. Each executed action has a `tool_exec` event with an end time, a return code or exception, and raw output. Each delivered observation in the trajectory has a matching `observation` event.
3. When token IDs are available, `usage.completion_tokens == len(token_ids)`. `finish_reason` is present.
4. Every `model_request` carried `temperature` 0.7, `top_p` 0.8, `top_k` 20, `min_p` 0 and `chat_template_kwargs: {"enable_thinking": false}`, and no `max_tokens`.
5. Times are ordered: `t_send <= t_first_token <= t_done <= t_start <= t_end <= t_ready <=` the next `t_send`. Missing endpoints stay null.
6. No truncation: no delivered observation contains `<elided_chars>`, and every `<output>` body equals the raw output exactly.
7. The `docker inspect` record shows no mounts, no Docker socket, only the configured environment variables, and the configured network.
8. The ledger has one `end` per `start`, and each completed task has exactly one final attempt.

Per converted file:

1. `python -m traces.schema check converted/<benchmark>.jsonl` reports 0 invalid.
2. Plan-only replay planning succeeds:

   ```bash
   uv run python -m replayer.replay --sessions RUN_DIR/converted/<benchmark>.jsonl --plan-only \
       --set model.tokenizer=Qwen/Qwen3-1.7B --set model.max_model_len=40960 \
       --set replay.num_sessions=null
   ```

   It must report `n_dropped == 0`. Truncated sessions may only be ones with `termination == context_exhausted`. All waits must be `recorded`.
3. The token continuity assertions above pass for every session. `context_drift` is reported.
4. Every `output_len_tokens` equals a recount of `output_text` with the pinned tokenizer.
5. `chat_template_sha256` matches the pin. `outputs_contain_reasoning` is reported.

These checks establish capture integrity, not task correctness.

## Coverage report

`capture/coverage.py` writes `coverage/<benchmark>.json` and PNG plots per benchmark. It builds on `traces.stats.stats()` and adds:

- delivered output-length CDFs per command first word (the top 15 words plus "other"), with p50, p90, p99 and max;
- counts of observations with at least 512, 2,048 and 8,192 tokens: overall, per first word, and the number of distinct sessions that contribute;
- tool-wait CDFs: `Observation.latency_s` and `Turn.wait_s`;
- turns per session and final context length per session, with the count of sessions that pass 32,768 tokens;
- termination reasons;
- format-error turns, clamped empty turns, `finish_reason: length` turns, plan-only truncation, and the distribution of each `context_drift` term;
- the expansion-rule numbers and the decision, including `dropped_long_outputs`.

## Implementation steps

| Step | Work | Exit check |
|---|---|---|
| 1 | `capture/pins.py`, `capture/pins.yaml`, the `capture` dependency group, `capture/profiles/linux-4090.yaml` | `capture.pins fetch` and `verify` pass on the capture host. Template hash matches. Host preflight passes. |
| 2 | `Observation.role`, `Session.chat_template_kwargs`, `ChatTokenizer` revision and template arguments, Qwen3 continuity tests | `uv run pytest` passes, including the `tokenizer` tests for Qwen2.5 and Qwen3-1.7B. |
| 3 | `capture/instrumented.py`, `capture/attempt.py`, `capture/configs/` | Same-seed parity check passes. One manual SWE-bench attempt has fully joined events and carries the capture sampling. |
| 4 | `capture/sandbox.py`, retrieval and sandbox images, `cse585-bcp` network | Isolation inspection passes. Sandbox `search` and `get_document` output equals direct upstream calls. `curl` to the internet fails in the BrowseComp-Plus sandbox. |
| 5 | `capture/tasks.py`, `capture/ledger.py`, `capture/run.py` | `kill -9` during an attempt, then `--resume`: the ledger shows `interrupted` and a new attempt, with no duplicate closed attempts. |
| 6 | `traces/convert_minisweagent.py`, `capture/validate.py`, `capture/coverage.py`, converter unit tests on hand-built raw attempts | All acceptance checks pass on the step 3 attempt. |
| 7 | Smoke run on `linux-4090` | All smoke checks pass for both benchmarks. |
| 8 | Pilot and expansion on `linux-4090` | Converted pilot sessions validated; `stages.json` records the expansion decision. |
| 9 | Fixtures, archive upload, `capture/artifacts.yaml`, README update | Fixture conversion test passes. A fresh download verifies against the recorded hashes. |

## Files to create or modify

Create:

- `capture/__init__.py`, `capture/run.py`, `capture/pins.py`, `capture/tasks.py`, `capture/sandbox.py`, `capture/instrumented.py`, `capture/attempt.py`, `capture/ledger.py`, `capture/validate.py`, `capture/coverage.py`
- `capture/pins.yaml`, `capture/artifacts.yaml`
- `capture/profiles/linux-4090.yaml`
- `capture/configs/common.yaml`, `capture/configs/swebench_verified.yaml`, `capture/configs/browsecomp_plus.yaml`
- `capture/sandbox/retrieval/Dockerfile`
- `capture/sandbox/bcp/Dockerfile`, `capture/sandbox/bcp/search`, `capture/sandbox/bcp/get_document`
- `traces/convert_minisweagent.py`
- `traces/fixtures/minisweagent/` (one raw attempt and its converted JSONL per benchmark)
- `tests/test_convert_minisweagent.py`, `tests/test_capture_ledger.py`, `tests/test_capture_tasks.py`

Modify:

- `traces/schema.py`: `Observation.role`, `Session.chat_template_kwargs`, `final_len_tokens` docstring
- `replayer/tokens.py`: role override, `revision` and `chat_template_kwargs` arguments
- `replayer/replay.py`: build `ChatTokenizer` with the sessions' `chat_template_kwargs`, and reject mixed values
- `traces/convert_base.py`: `revision` argument
- `tests/test_tokens_plan.py`, `tests/conftest.py`: the Qwen3 tokenizer fixture and the tests above
- `pyproject.toml`, `uv.lock`: `capture` dependency group with `mini-swe-agent==2.4.6` and `datasets`
- `README.md`: remove the SWE-bench entry from "Converters still to write", point to this pipeline, and add the capture setup commands

## Risks

- **The 1.7B model fails the action format.** Three malformed responses in a row end the attempt as `format_errors`, giving short sessions. This is recorded, not fixed. The expansion rule adds tasks. If the cap is reached, the long-output gate fails and goes to the project team.
- **Loops.** The model may repeat one command until the 250-step limit. Coverage counts at most 5 long outputs per session, and per-session statistics are reported separately, so one loop cannot meet the targets alone.
- **Context exhaustion.** With no observation truncation, full file reads and full BrowseComp-Plus documents can fill the 40,960-token context within a few turns. Such attempts end as `context_exhausted` and are kept. The output that overflowed the context never reaches a resume, so it does not count toward `long_outputs` and is reported as a dropped long output. If too few long outputs or replayable sessions remain, the expansion rule adds blocks.
- **Long context quality.** The model card states a 32,768-token context. Turns past that point are within `max_position_embeddings` but may be lower quality. They are kept, and the coverage report counts the sessions that reach them.
- **Runaway responses.** With no `max_tokens`, one degenerate response can run to the end of the context. Such a turn ends with `finish_reason: length`, and the next request ends the attempt as `context_exhausted`. Stage wall budgets stop new attempts without cutting any session short. Attempt durations appear in the ledger.
- **Too few long outputs.** Covered by the expansion rule above. A failure is reported with the coverage report, not hidden by selecting tasks.
- **Fast tools.** Sandboxed commands and local BM25 may return in well under a second, leaving little staging slack. Latencies are recorded as measured and never padded.
- **Disk and pulls.** SWE-bench images take several GB each. Images are pulled per block and pruned after finished tasks or blocks; pull failures are `infra_failed`.

## Open questions

1. **Format-error turns.** mini-SWE-agent never puts a malformed response in later context. The schema cannot mark a generation as discarded, so the converter keeps it and reports the drift. A `Turn.context_kept` field would need replayer support in [04_benchmarking.md](04_benchmarking.md).
2. **Re-tokenization residual.** It is unverified how often vLLM's generated IDs differ from the re-tokenized assistant text. Smoke measures the `residual` drift term. If it is common, [04_benchmarking.md](04_benchmarking.md) decides whether replay should account for it.
