# 02 Agent traces

The capture pipeline records model calls and tool executions from `Qwen/Qwen3-1.7B` running SWE-bench Verified and BrowseComp-Plus under mini-SWE-agent. It converts the recordings to [session JSONL](../traces/schema.py) for replay. See the [master plan](00_master_plan.md) for cross-workstream decisions.

Capture does not evaluate patches or judge answers. Acceptance measures the integrity and replayability of a trace, so a wrong answer or bad patch can yield a valid trace.

## Components and ownership

```mermaid
flowchart TB
    SUP["Optional supervisor"] -->|"launch, watch, stop"| JOB
    subgraph host["agent-box (linux-4090)"]
        JOB["Job lifecycle and host lock"] --> RUN
        JOB --> STATUS[("Job state and log")]
        STATUS -->|"status and progress"| SUP
        PINS["Verified pins and frozen tasks"] --> RUN["Orchestrator"]
        RUN --> LED[("Attempt ledger")]
        RUN --> AG["Stock DefaultAgent with recording adapters"]
        AG -->|"streamed chat completions"| VLLM["Host-local vLLM"]
        AG -->|"docker exec"| SB["Fresh task container"]
        SB -->|"BrowseComp-Plus tools"| RET["BM25 retrieval on internal bridge"]
        AG --> RAW[("Events, trajectory and result")]
        LED --> CONV["Converter"]
        RAW --> CONV
        CONV --> J[("Candidate JSONL")]
        RAW --> VAL["Validator using shared replay planner"]
        J --> VAL
        VAL --> A[("Accepted JSONL")]
        VAL -->|"accepted plans"| COV["Coverage"]
        J -->|"candidate diagnostics"| COV
        COV -->|"expansion decision"| RUN
    end
    A --> REPLAY["Independent replay"]
```

| Owner | Responsibility |
|---|---|
| [Job lifecycle](../capture/job.py) | Holds the host and job locks across detached launch, publishes live state, and directs stop requests to the recorded runner. |
| [Orchestrator](../capture/run.py) and [ledger](../capture/ledger.py) | The runner owns preflight, service recovery, vLLM and stage progression. The ledger owns the run lock, attempt IDs, retry accounting and journal recovery. |
| [Pins](../capture/pins.py) and [task selection](../capture/tasks.py) | Pins fetch and verify inputs. Task selection freezes the order and stage assignments using IDs only; the runner adds immutable image references before smoke. |
| [Sandboxes](../capture/sandbox.py) | Resolve SWE-bench image digests, build BrowseComp-Plus images, enforce task isolation and manage the retrieval service. The upstream searcher defines the retrieval result format. |
| [Attempt runner](../capture/attempt.py) and [recording adapters](../capture/instrumented.py) | Configure one attempt, record requests and tool execution, and persist the outcome. The stock harness still owns the agent loop, action parsing and message formatting. |
| [Converter](../traces/convert_minisweagent.py), [validator](../capture/validate.py) and [coverage](../capture/coverage.py) | Convert closed attempts to candidates, publish only sessions that pass raw and replay checks, and report distributions and coverage for stage decisions. |
| [Artifacts](../capture/artifact.py) | Fingerprint the run, record its outcome, and pack the local archive and checksums. Private upload and the archive registry are separate team deliverables. |

## Capture settings

Both benchmarks use mini-SWE-agent 2.4.6's stock `DefaultAgent` with the `swebench_backticks.yaml` base. The stock text parser requires exactly one `mswea_bash_command` fenced block. Observations are `user` messages. When parsing fails, the agent adds a format-error `user` message but does not add the malformed assistant message to the live context.

- **Harness and prompts.** The [common overlay](../capture/configs/common.yaml) disables the cost limit, ignores cost-tracking lookup errors for the local model, and renders the full tool output with return code and optional exception. The agent keeps its 250-step limit, three consecutive format-error limit, and disabled agent wall-time limit. Commands have the stock 60-second timeout and return partial output with code `-1` on timeout; the container lifetime is 24 hours. [SWE-bench](../capture/configs/swebench_verified.yaml) retains both stock prompts. [BrowseComp-Plus](../capture/configs/browsecomp_plus.yaml) retains the system prompt and uses the upstream question template, the two retrieval commands, and an `answer.txt` submission rule.
- **Requests.** [The attempt runner](../capture/attempt.py) sets sampling to `temperature=0.7`, `top_p=0.8`, `top_k=20`, `min_p=0`, with the seed from [capture pins](../capture/pins.yaml) (17). These values override the model's generation defaults for those fields; capture does not send `presence_penalty` or `max_tokens`. [The model adapter](../capture/instrumented.py) sets `enable_thinking: false`, which yields an assistant header followed by an empty think block. There is no client request timeout, observation elision, context compaction, or summarization. A context-length HTTP 400 ends the attempt without a transport retry; earlier successful calls can still be converted and validated.
- **Serving.** [The runner](../capture/run.py) launches one vLLM instance at the version in the [serving lock](../deploy/versions.lock), with the model and tokenizer pinned to the same revision. It passes only the model, revisions, loopback bind and profile port, and checks for the default 40,960-token context without setting rope scaling. Sandboxes cannot reach the host loopback endpoint. No tool-call or reasoning parser is configured. Any emitted think tags remain in the recorded response; `outputs_contain_reasoning` is a per-session tag-presence flag, not a reasoning classifier.

## Pins

The [serving lock](../deploy/versions.lock) owns the model/tokenizer revision and recorded vLLM version. The [capture dependency group](../pyproject.toml) and [Python lock](../uv.lock) define installed packages. [Capture pins](../capture/pins.yaml) declare dataset revisions, the upstream BrowseComp-Plus code commit, the snippet-tokenizer revision, digests for decrypted queries and BM25 index files, the model's chat-template hash, and the task-selection salt and run seed.

[`capture.pins fetch`](../capture/pins.py) fetches the pinned inputs, checks dataset and index files against the Hub's metadata, decrypts BrowseComp-Plus queries with the pinned upstream code, and writes a private local inventory. Run preflight verifies local bytes against that inventory, compares the query and index digests to the capture pins, checks the upstream checkout and installed harness/vLLM versions, and hashes the locally loaded chat template. `resolve` is for pin updates: it refreshes the dataset, index and snippet-tokenizer revisions and the query/index digests. Normal setup uses `fetch`, not `resolve`.

## Sandboxes

Each attempt starts a fresh Docker container and removes it on exit. Task containers have no host mounts, Docker socket, GPU access, or capture-supplied credentials.

The [config merge](../capture/attempt.py) deliberately removes the stock `environment.env` and `environment.forward_env` before merging overlays. The sandbox rejects nonempty overrides for either key, so `docker exec` neither injects nor forwards environment variables. Inspection checks the container environment against the pinned image.

| Benchmark | Image identity | Network | Working directory |
|---|---|---|---|
| SWE-bench Verified | Docker Hub manifest digest for the official x86_64 task image. The resolver lowercases the ID and replaces `__` with `_1776_` in the repository name before looking up `latest`. | Docker's default `bridge`; no internet-egress restriction is claimed. | `/testbed` |
| BrowseComp-Plus | Immutable local ID of the [task image](../capture/sandbox/bcp/Dockerfile); its build label must match the verified build inputs. | Dedicated internal bridge `cse585-bcp`, shared with retrieval and concurrent BrowseComp-Plus sandboxes. | `/workspace` |

The [retrieval image](../capture/sandbox/retrieval/Dockerfile) runs the pinned upstream BM25 MCP server with dense backends disabled and the pinned Qwen3-0.6B tokenizer available offline. Only the service mounts the index, read-only.

The task commands `search` and `get_document` call `http://retrieval:8080/mcp` and print the tool's text. Search returns up to five hits with snippets capped at 512 snippet-tokenizer tokens. Document lookup returns the full document.

Preflight compares both commands with direct MCP calls and checks that one outbound TCP probe fails from the task network. Each BrowseComp-Plus stage starts its own shared service and runs 20 fixed warm-up searches before its blocks. Preflight and warm-up calls are excluded from the dataset.

## Protocol

### Set up and run capture

Follow the [host prerequisites](05_tools_and_conventions.md#host-profile-and-prerequisites) and [exclusive-use rules](05_tools_and_conventions.md#exclusive-single-task-rule). Archive packing needs `tar` with `--zstd` support and `zstd` on `PATH`.

Keep the cache and run directories on persistent storage. Set `CAPTURE_ROOT` to the root in the capture profile, then run these commands from the repository root on `agent-box`:

```bash
export CAPTURE_ROOT=/root/cse585-traces/runs
export HF_HOME=/root/.cache/huggingface

uv sync --group serve --group capture --frozen
uv run --group serve --group capture --frozen python -m capture.pins fetch
flock -n /var/lock/agent-box.lock uv run --group serve --group capture --frozen python -m capture.sandbox build
```

### Launch and supervise an overnight run

Use the same run ID and checkout in each SSH session. Activate the capture environment so the runner can find `vllm`, and put the host's `zstd` on `PATH`:

```bash
source .venv/bin/activate
PROFILE=capture/profiles/linux-4090.yaml
RUN_ID=ws02-overnight-20261204
RUN_DIR="/root/cse585-traces/runs/linux-4090/$RUN_ID"

# Start a new run through expansion.
python -m capture.job --profile "$PROFILE" --run-id "$RUN_ID" --detach

# Snapshot, periodic status, or detailed log. These do not launch anything.
python -m capture.job --profile "$PROFILE" --status "$RUN_ID"
python -m capture.job --profile "$PROFILE" --watch "$RUN_ID" --interval 60 --stall-after 1800
tail -F "$RUN_DIR/runner.log"

# Request graceful shutdown. Check until active=false before resuming.
python -m capture.job --profile "$PROFILE" --stop "$RUN_ID"

# Only if graceful shutdown is stuck:
python -m capture.job --profile "$PROFILE" --stop "$RUN_ID" --force

# Resume an inactive run under the same ID.
python -m capture.job --profile "$PROFILE" --resume "$RUN_ID" --detach
```

`--detach` puts the runner in its own session with no terminal input. SSH or the supervisor can disconnect without stopping it. The launcher passes the held host and job locks to the runner, so neither another launch nor a resume can overlap it. Omit `--detach` for a foreground run. `--until smoke` or `--until pilot` sets a planned endpoint. Resume keeps that endpoint unless `--until` advances it.

`--status` and `--watch` report lock ownership (`active`), phase, closed-attempt outcome counts, open attempts, and separate capture and archive results. A live job with no recent phase change, ledger entry, or open-attempt event is flagged `stalled`. Set the threshold above normal silent periods for the workload; a stall does not prove a failure or stop the runner. `--watch` prints JSON snapshots and exits 0 on completion, 1 on failure or interruption, or 2 on a stall. Disconnecting or stopping the watcher has no effect on the job.

Run capture tests with `uv run --locked --group capture pytest tests/test_capture*.py`. On Linux, `tests/test_capture_job.py` tests supervisor disconnect, both stop modes, resume and stall/error reporting without a GPU, Docker, or a model server.

### Capture a supplemental batch

From the updated checkout on `agent-box`, with the same environment as above, use a new run ID and name the completed source run:

```bash
python -m capture.job --profile capture/profiles/linux-4090.yaml \
  --run-id ws02-swe-extra-20 --supplement-from ws02-overnight-20261204 \
  --benchmark swebench-verified --task-count 20 --detach
```

The runner takes the next 20 IDs in the source's frozen order. It skips every previously attempted task for that benchmark, including infrastructure failures. It reuses frozen SWE-bench image digests and resolves any missing ones for the selected tasks. The inputs must match the source's pins. Selection can go beyond the original cap but cannot exceed the remaining split.

For another disjoint batch, use the most recent completed supplemental run for that benchmark as the source. It carries forward the prior exclusions. Using the same source twice selects overlapping tasks.

The runner processes the full batch without stopping at the regular coverage targets. Only validated sessions are published, so the accepted count can be smaller than the task count. A batch with no accepted sessions fails. Its manifest records the source run, source manifest, task-list and ledger hashes, and the exclusions. The run has its own ledger, accepted JSONL and archive; it does not modify the source. `--resume NEW_RUN_ID --detach` continues an interrupted batch without reselecting tasks. Omit the selection flags and `--until` when resuming.

### Host and preflight

The [linux-4090 profile](../capture/profiles/linux-4090.yaml) sets the capture root, port, networks, resource limits, concurrency and stage budgets on `agent-box`. At concurrency two, preflight requires at least 10 CPUs and 40 GiB: two task sandboxes at 2 CPUs and 8 GiB each, retrieval at 2 CPUs and 8 GiB, and a 4-CPU, 16-GiB reserve. Smoke samples peak sandbox and retrieval memory with Docker stats.

The runner takes the [exclusive host lock](05_tools_and_conventions.md#exclusive-single-task-rule) before touching Docker or the GPU and holds it through capture, acceptance, cleanup and local archive packing. Host preflight requires responsive Docker, an idle host (no running containers or GPU compute processes), and one RTX 4090 on x86_64. Service preflight checks the context size, streamed token IDs and usage, the non-thinking prompt suffix, and same-seed response content against the stock model path. It inspects throwaway containers for the selected benchmarks and runs the retrieval checks when BrowseComp-Plus is selected.

### Task selection

The [task freezer](../capture/tasks.py) orders each benchmark's test-split IDs by SHA-256 of `cse585-v1:<benchmark>:<task_id>`, breaking ties by task ID. Selection never uses answers, gold patches, output lengths or success labels. `tasks/<benchmark>.json` freezes the complete order, stage assignments and selected image references before smoke.

| Stage | SWE-bench Verified | BrowseComp-Plus | Purpose |
|---|---|---|---|
| Smoke | First 2 tasks | First 2 questions | End-to-end acceptance must pass before the pilot. |
| Pilot | Next 10 | Next 20 | Initial coverage sample. |
| Expansion | Blocks of 10 | Blocks of 10 | Only while coverage is insufficient, up to 100 post-smoke tasks per benchmark including the pilot. |

Accepted smoke sessions remain in the dataset with `meta.stage = "smoke"`.

### Execution

- **Order and concurrency.** SWE-bench runs before BrowseComp-Plus in each stage. The runner admits up to two concurrent attempts against one vLLM instance. It pulls missing SWE-bench images on demand and prunes them after use, preserving images already present. Stage wall budgets stop admission of new attempts; in-flight attempts may finish.
- **Timing controls.** One model warm-up request before each stage is excluded from traces. The prefix cache is not reset between attempts, so capture model timings are reference data only. Transport retries follow the stock harness policy; each request in such a retry sequence has its own `request_attempt` number.
- **Outcomes and retries.** `submitted`, `step_limit`, `format_errors` and `context_exhausted` are terminal agent outcomes and are not retried. `submitted` means the harness saw its submission marker, irrespective of correctness. A task may get up to two fresh attempts after an `infra_failed` outcome. After a nonzero BrowseComp-Plus command, a bounded known-good MCP search checks the shared service. A healthy service leaves the command result unchanged; a failed probe ends the attempt as `infra_failed`. On a confirmed shared vLLM or retrieval outage, the runner stops admitting attempts and retrying until the run is resumed after host recovery. `interrupted` attempts do not consume the infrastructure retry budget.

### Ledger and resume

The separate per-run `run.lock` protects the ledger. The ledger appends and fsyncs a `start` row before attempt work and an `end` row after the result is written. Attempt IDs (`a0`, `a1`, ...) are per task and never reused.

`--resume` first takes the host lock. It removes only subprocesses and Docker containers carrying the exact ownership token saved in `services.json` before the previous launch. The runner then checks that the host is idle. Unexpected resources remain untouched and cause preflight to fail. If a legacy run left resources without an ownership token, use the [host-exclusive rules](05_tools_and_conventions.md#exclusive-single-task-rule) to inspect them under the host lock before removing anything.

Before ledger recovery, the runner compares the manifest under the run lock. Changed pins, inputs, profile, source, lockfile, task list or images require a new run ID. If initial setup stopped before the first manifest and there is no ledger, resume can finish setup under the same ID. Recovery truncates a torn final ledger line. An open attempt with a committed result keeps that outcome; one without a result closes as `interrupted`. Eligible tasks continue under new attempt IDs, and terminal tasks do not run again.

A lost supervisor needs no restart. If the runner itself exits or the host reboots, run `--resume` once the host is available. The runner is not registered as a boot service.

## Artifacts

Each run writes available outputs under `<capture_root>/<host_label>/<run_id>/`. A failed or interrupted run may have only a subset.

| Output | Meaning |
|---|---|
| Run provenance | `manifest.json` fingerprints pins, inputs, images, profile, source, lockfile and task lists and records request settings. `env.json` records the host environment. `configs/<benchmark>.yaml` contains the run-wide merged harness config before per-attempt overrides. `vllm/effective.json` records launch arguments, the version, `/v1/models`, selected startup config lines and sampling. `vllm/` also holds the server log and process identity. |
| Progress and raw data | `tasks/` holds the frozen lists, `ledger.jsonl` the attempt journal, and `stages.json` the block decisions and counts. `attempts/<benchmark>/<task_id>/<attempt_id>/` holds the event log, stock trajectory and result when available. `preflight/`, warm-up journals, and `smoke_memory.json` contain diagnostics, not sessions. |
| Replay and audit | `converted/<benchmark>.jsonl` contains candidates, including sessions later rejected. Its adjacent `.report.json` records conversion counts and errors. `accepted/<benchmark>.jsonl` is the input for independent replay. `validation/<benchmark>.json` records errors, selected IDs, candidate and accepted digests and internal planner results. `coverage/<benchmark>.json` and the plots under `coverage/<benchmark>/` report workload distributions and gate counts. |
| Capture vs. archive status | `status.json` records the capture outcome. `complete` means the requested `--until` stage completed, so a smoke or pilot stop is not proof of coverage. Separately, `archive_status.json` tracks local packing; `published` means a local archive was written, not uploaded. An archive can contain diagnostics from a failed or interrupted capture, and packing can fail after a successful capture. |
| Job state | `job.json` records the latest invocation, including startup errors and the runner identity. `job.lock` distinguishes ownership from a stale `running` record. `runner.log` contains detached console output across invocations. |

Before finalizing a completed run, the runner regenerates missing handoff outputs or JSONL files whose hashes disagree with validation. The runner writes `SHA256SUMS` for the packaged files and atomically replaces the sibling `cse585-traces-<host_label>-<run_id>.tar.zst` only after packing succeeds. The checksum file is included; locks, live job state, the console log, temporary files and directories, and `archive_status.json` are excluded. Early preflight failure or a hard stop can leave no finalized archive or archive status.

### Private handoff

Verify a fresh download against the archive digest and its internal `SHA256SUMS`. Record the run ID, private location, retrieval command, size, archive SHA-256, and each converted and accepted JSONL digest in the [archive registry](../capture/artifacts.yaml). Report the coverage verdict separately from archive verification.

For each benchmark, retain the smallest complete accepted attempt with at least two tool turns as a private raw/converted fixture pair. Include the tokenizer manifest fields needed to reproduce conversion. Keep the full archive outside git; BrowseComp-Plus data is not for public release.

## Capture contract

The [recording adapters](../capture/instrumented.py) append version-1 events to `events.jsonl` per attempt. The attempt start anchors wall time; latency uses `time.monotonic_ns()`. Events share a `call_index`, with `request_attempt` distinguishing transport retries. The journal captures sandbox inspection and image environment, request message digests, usage and token IDs, executed commands and results (including submission), delivered observations, and termination.

The model adapter streams directly from `/v1/chat/completions` to preserve prompt and completion token IDs, then returns an assembled response to the stock parser. Raw tool output is combined stdout and stderr. It is recorded separately from the rendered `user` observation so acceptance can compare the delivered `<output>` body against the source.

| Timing | Definition |
|---|---|
| Model call | `t_send` before sending, `t_first_token` at the first nonempty content chunk (null if none), and `t_done` when stream handling ends. |
| Tool latency | `t_end - t_start`, including `docker exec` overhead. |
| Replay wait | Next successful call's `t_send` minus the previous successful call's `t_done`. This includes tool execution and any intervening harness work, retrieval health probes or transport retries. |

Latencies are not padded. A format-error observation records zero tool latency and still uses the measured between-call wait.

## Conversion contract

The [converter](../traces/convert_minisweagent.py) uses the manifest's tokenizer revision and template parameters. It produces at most one candidate per closed attempt, skipping infrastructure failures, interrupted attempts, and attempts without a successful model call. Session IDs identify attempts within a run; they are not unique across runs.

A successful call followed by another successful call becomes a turn with one observation. The last successful call supplies the final generation length. A tool call after it has no successful resume, so only its name, output length and latency enter `meta.trailing_observation`.

The [session schema](../traces/schema.py) stays at version 1. The converter records tool and format-error observations with `role: "user"` to match live prompts; a format error becomes a `scaffold` observation. Other workloads can omit `Observation.role` and use the schema's default role mapping. Observation lengths are counts of the delivered text, including its rendering. Assistant and final lengths exclude the trailing end-of-turn token and clamp to at least one. The converter has a usage-based fallback if completion IDs are missing, but acceptance requires streamed prompt and completion IDs. Replay loads the revision from session metadata and the optional `Session.chat_template_kwargs` from the trace, and rejects incompatible pins or mixed template settings.

### Token continuity

Replay appends its generated IDs and an observation segment to the previous prompt. The segment extends from the end-of-turn marker through the observation to the next assistant header and empty think block. The live server instead re-renders the conversation on each call.

The converter records the replay-minus-live prompt length as `context_drift.total` for the final successful call and records the same breakdown per call in `context_drift_by_call`. The `think_blocks` term counts the empty blocks that replay retains from earlier normal assistant turns and the live template omits (four tokens per such turn with the pinned Qwen3 template). The `format_errors` term counts malformed assistant generations and their wrappers, absent from the live history. The residual can reflect re-tokenization of assistant text. Smoke provides live measurements of the drift; replay need not match every live prompt end to end.

## Acceptance checks

The validator checks closed attempts against the candidates, then calls the [offline replay planner](../replayer/planning.py) on only the IDs that passed the raw checks. The replay CLI uses the same planner.

1. Ledger, result, event journal and trajectory must agree on attempt identity and outcome. Executed actions, tool and observation events, successful responses and format errors must join to the trajectory. The request message digests must match.
2. Requests must match the pinned sampling and thinking settings, including the seed and absence of `max_tokens`. Successful requests must have finish reasons and usage consistent with streamed IDs. Retry, tool and observation timestamps must be ordered; context exhaustion requires a terminal HTTP 400 rejection.
3. Sandbox inspection must match the image environment, profile limits and network and show no host mounts, devices, published ports or privileged mode. Each observation must exactly match the saved template's rendering and preserve the full output body.
4. The loaded template must match its pinned hash. The validator reconverts the raw attempt and compares the candidate, including token lengths and drift metadata. The replay's initial prompt must equal the first live prompt IDs, and each later live prompt must end in the corresponding replay observation segment.
5. To be accepted, a session must yield a plan at 40,960 tokens with zero margin and all kept waits from the recording. Only `context_exhausted` sessions may be truncated.

`accepted/<benchmark>.jsonl` contains the original sessions that passed, not serialized or truncated plans. The internal report can contain drops or errors among candidates even when the accepted file can be replayed without drops. Smoke requires zero validation errors before proceeding. Later validation errors are reported and exclude failing sessions without discarding raw data.

### Independent accepted-file check

Run the schema checker and replay CLI on the **accepted** file, without a model server. Set `RUN_DIR` to the capture run directory and `BENCHMARK` to `swebench-verified` or `browsecomp-plus`:

```bash
RUN_DIR=/path/to/run
BENCHMARK=swebench-verified
uv run --frozen python -m traces.schema check "$RUN_DIR/accepted/$BENCHMARK.jsonl"
uv run --frozen python -m replayer.replay --sessions "$RUN_DIR/accepted/$BENCHMARK.jsonl" --plan-only \
    --set model.tokenizer=Qwen/Qwen3-1.7B --set model.max_model_len=40960 \
    --set replay.margin_tokens=0 --set replay.num_sessions=null
```

Expect zero invalid rows, at least one planned session, `n_dropped == 0`, and only `recorded` in `wait_sources` if the plans have turns. The CLI reports aggregate truncation; the validator enforces the per-session truncation rule above. This check does not revalidate the raw attempts or the coverage gate.

## Coverage and expansion

The coverage gate uses accepted plans at the capture budget. After the pilot and each expansion block, each benchmark needs both:

- `replayable_sessions >= 40`: accepted plans with at least three kept turns.
- `long_outputs >= 30`: tool observations of at least 2,048 delivered-text tokens in kept turns, counting at most five per session. A trailing tool call with no successful resume does not count.

The runner records the numbers and expansion decision in `stages.json`. If a benchmark is below either target, it takes another block up to the task cap. Reaching the cap below a target fails the [long-output gate](00_master_plan.md#gates). Acceptance is independent of coverage; sessions are not rejected to improve these counts.

The report uses two populations. All converted candidates contribute descriptive statistics, command output-length CDFs (15 most frequent commands by first word, plus `other`), threshold counts and contributing sessions at 512, 2,048 and 8,192 tokens, latency and wait distributions, and outcome counts. The command CDFs, thresholds and tool latency distribution include trailing tool executions. Accepted plans supply kept turns, final planned context length and the reported session drift. `dropped_long_outputs` counts long observations in omitted turns of accepted plans, not trailing executions or observations in wholly rejected candidates.
