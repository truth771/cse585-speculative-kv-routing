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

- **Harness.** The common overlay disables the cost limit and ignores cost-tracking lookup errors for the local model. It renders the full tool output with the return code and any exception. The agent keeps its 250-step limit and its limit of three consecutive format errors. The agent wall-time limit stays disabled. Commands have the stock 60-second timeout and return partial output with code `-1` on timeout. The container lifetime is 24 hours. [Common overlay](../capture/configs/common.yaml)
- **Prompts.** SWE-bench retains both stock prompts. BrowseComp-Plus retains the system prompt and uses the upstream question template, two retrieval commands, and an `answer.txt` submission rule. [SWE-bench config](../capture/configs/swebench_verified.yaml), [BrowseComp-Plus config](../capture/configs/browsecomp_plus.yaml)
- **Requests.** The attempt runner overrides the model's sampling defaults with `temperature=0.7`, `top_p=0.8`, `top_k=20`, `min_p=0`, and the pinned seed (17). Capture omits `presence_penalty` and `max_tokens`. The model adapter sets `enable_thinking: false`, which yields an assistant header followed by an empty think block. Capture preserves full observations and context without a client request timeout. A context-length HTTP 400 ends the attempt without a transport retry. Earlier successful calls remain eligible for conversion and validation. [Attempt runner](../capture/attempt.py), [capture pins](../capture/pins.yaml), [model adapter](../capture/instrumented.py)
- **Serving.** [The runner](../capture/run.py) launches one vLLM instance at the version in the [serving lock](../deploy/versions.lock), with the model and tokenizer pinned to the same revision. It passes only the model, revisions, loopback bind and profile port, and checks for the default 40,960-token context without setting rope scaling. Sandboxes cannot reach the host loopback endpoint. No tool-call or reasoning parser is configured. Any emitted think tags remain in the recorded response; `outputs_contain_reasoning` is a per-session tag-presence flag, not a reasoning classifier.

## Pins

The serving lock owns the model and tokenizer revision and the recorded vLLM version. The capture dependency group and Python lock define the installed packages. [Serving lock](../deploy/versions.lock), [capture dependency group](../pyproject.toml), [Python lock](../uv.lock)

Capture pins declare the dataset and snippet-tokenizer revisions and the upstream BrowseComp-Plus code commit. They also record the decrypted-query and BM25 index digests, the model's chat-template hash, the task-selection salt, and the run seed. [Capture pins](../capture/pins.yaml)

`capture.pins fetch` fetches the pinned inputs and checks the dataset and index files against the Hub's metadata. It decrypts BrowseComp-Plus queries with the pinned upstream code and writes a private local inventory. Run preflight verifies local bytes against that inventory and compares the query and index digests to the capture pins. It also checks the upstream checkout and the installed harness and vLLM versions. Preflight hashes the locally loaded chat template.

Use `fetch` for normal setup. Use `resolve` to refresh the dataset, index and snippet-tokenizer revisions and the query and index digests when updating pins. [Pin tooling](../capture/pins.py)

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

Use the [capture run guide](../capture/README.md) to prepare the host, launch or resume a run, and check accepted traces.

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

Verify a fresh download against the archive digest and its internal `SHA256SUMS`. Check each accepted JSONL against its validation report's `accepted_sha256`. Record the run ID, private location, retrieval command, size, archive SHA-256, and each converted and accepted JSONL digest in the [archive registry](../capture/artifacts.yaml). Report the coverage verdict separately from archive verification.

The split tool consumes an accepted JSONL for each benchmark. Use the main capture's coverage report for the G3 verdict. A supplemental run adds accepted sessions and carries its own verification record. If multiple runs supply one workload, record their source digests and check for duplicate task and session IDs across runs before combining their accepted exports. Record the combined digest and pass one export per workload to the split tool.

For each benchmark, retain the smallest complete accepted attempt with at least two tool turns as a private raw and converted sample. Include the tokenizer manifest fields needed to reproduce conversion. Keep the full archive and restricted samples outside git. Local tests use repository fixtures or generate their inputs.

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

The session schema stays at version 1. The converter records tool and format-error observations with `role: "user"` to match live prompts. A format error becomes a `scaffold` observation. Other workloads can omit `Observation.role` and use the default role mapping. [Session schema](../traces/schema.py)

Observation lengths count the delivered text, including its rendering. Assistant and final lengths exclude the trailing end-of-turn token and clamp to at least one. The converter uses usage when completion IDs are missing, but acceptance requires streamed prompt and completion IDs. Replay loads the revision from session metadata and the optional `Session.chat_template_kwargs` from the trace. It rejects incompatible pins or mixed template settings.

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

Use the [independent accepted-file check](../capture/README.md#check-an-accepted-file-independently) before handing the file to replay consumers.

## Coverage and expansion

The coverage gate uses accepted plans at the capture budget. After the pilot and each expansion block, each benchmark needs both:

- `replayable_sessions >= 40`: accepted plans with at least three kept turns.
- `long_outputs >= 30`: tool observations of at least 2,048 delivered-text tokens in kept turns, counting at most five per session. A trailing tool call with no successful resume does not count.

The runner records the numbers and expansion decision in `stages.json`. If a benchmark is below either target, it takes another block up to the task cap. Reaching the cap below a target fails G3 for workload benchmarking. The gate counts delivered-text tokens for capture coverage. Routing and predictor evaluation classify the full replay append using plan 01's cutoffs. Acceptance is based on the checks above.

The report uses two populations. All converted candidates contribute descriptive statistics, latency and wait distributions, and outcome counts. Command output-length CDFs cover the 15 most frequent first words and group the rest as `other`. Threshold counts and contributing sessions are reported at 512, 2,048 and 8,192 tokens. The command CDFs, thresholds and tool latency distribution include trailing tool executions.

Accepted plans supply kept turns, final planned context length and the reported session drift. `dropped_long_outputs` counts only long observations in omitted turns of accepted plans. Trailing executions and observations in wholly rejected candidates are excluded.
