# Live benchmark subplan: Qwen3.5-0.8B on τ²-bench

For the current trace-capture task, use the [SWE-bench Verified and BrowseComp-Plus capture methodology](benchmark_methodology.md). This tau2 subplan is outside the current task.

Use the published **τ²-bench English retail text slice** as the primary live workload. Use **airline** as a second slice once capture works. Use Berkeley's **BFCL multi-turn** benchmark as an optional second suite for diagnosing function-call parsing and stateful tool use, not as a replacement for the main traces. Hand-written tasks are unit/smoke fixtures only.

The checkpoint, tool environment, and trace capture are separate: Qwen3.5-0.8B runs on local vLLM, τ²-bench runs its actual tool implementations against its simulated service database, and our instrumentation records what happened. The tools are executed rather than replayed, but do not place real orders or call production services. τ²-bench's simulated customer is a separate model. A reference-profile run may require paid API calls for that model and the official scoring judges; the serving model remains local.

## Architecture and ownership

```text
run config: upstream revision + frozen task selection + model routes + limits
    |
benchmark runner ─── creates bounded worker, saves results and timings
    |
CPU benchmark worker ─── stock τ² orchestrator, user and scoring protocol
    |                     |
    |                     +── benchmark tools → isolated task database state
    |
    +── agent requests → local vLLM: Qwen3.5-0.8B
    +── user/judge requests → explicitly configured endpoints

upstream results + timing sidecar → converter → replay session JSONL
```

| Layer | Responsibility |
| --- | --- |
| **Base harness** | Reuse τ²-bench's text orchestrator, `llm_agent`, tools, user simulator, and scoring. Own only configuration, preflight, and instrumentation at the agent model client and environment dispatch boundaries. Do not replace the agent loop or send reference answers/actions to Qwen. |
| **Sandbox** | Run the benchmark in a separate CPU worker with resource limits. The worker runs the upstream environment and its evaluation against the same task state. Keep concurrent trials isolated using distinct environment instances and verify reset between trials. |
| **Actual run** | Use the upstream benchmark's task manifest and scoring. Freeze the slice, run all attempts, retain upstream results unmodified, and label the output as a slice rather than a full leaderboard result. |
| **Converter** | Join upstream trajectories to our timing sidecar, validate the result, and write the existing replay session format. Score and capture coverage have different denominators. |

## 1. Set up the base harness and local model

Pin the τ²-bench commit, checkpoint and tokenizer revisions, vLLM version, benchmark manifest, task IDs, and user/judge configurations. Install the benchmark in its own locked environment so its dependencies do not change the serving stack. Use the benchmark's supported config or CLI to route only the **agent** to local vLLM. Pass authentication through runtime configuration, not captured request headers. Pin simulator and judge settings independently; do not point them at Qwen by accident.

Start with the text-only flags in the [Qwen model card](https://huggingface.co/Qwen/Qwen3.5-0.8B):

```bash
vllm serve Qwen/Qwen3.5-0.8B \
  --language-model-only --max-model-len 8192 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder
```

The 8k setting is an initial memory budget, not a guarantee that official prompts and later turns fit. Preflight the actual retail system prompt, tool schemas and first request, including the generation budget. Increase the context if it fits in local VRAM. If a task still hits context limits, record the failure; do not shorten official prompts or observations to manufacture a successful run. Start with thinking disabled and record that setting. The model card reports a low τ²-bench score for this model under its own settings, so expect failed tasks; do not filter for solved trajectories.

Before a batch, require a real parsed tool call from the agent endpoint, a successful request to the configured user simulator, and verification that both routes resolved to the intended providers. Confirm usage, finish reasons, and any available token IDs in the pinned vLLM API; do not assume all fields are available through the upstream client's normalization layer.

## 2. Sandbox the benchmark worker

Run the upstream benchmark in a non-root CPU container, separate from vLLM. Use a read-only image and benchmark inputs, a dedicated writable scratch and results location, dropped capabilities, and CPU, memory, process and wall-time limits. Do not mount the checkout, host home, Docker socket, or GPU devices. The worker can reach only the required model endpoints via restricted routing or an allowlisted proxy. Keep upstream credentials at the proxy where possible. This worker cannot use `--network none` if it needs remote model APIs; tool implementations still run locally in the benchmark worker and should not initiate network requests.

Start one worker for the initial run and let the upstream runner manage trial concurrency. That preserves the upstream orchestrator and evaluator without adding cross-process tool RPC to the measured runtime. Before the concurrent batch, verify that two trials start from their own task initialization state and mutations from one cannot appear in the other. If that check fails, run one worker per trial and aggregate the upstream results without altering the scores. Enforce a run deadline and record timeouts and worker crashes as infrastructure failures, with partial captures retained. Unit tests may use fake clients; they are not benchmark results.

Acceptance checks: the worker can read pinned data and write only its artifacts, cannot reach unrelated hosts, closes after failure, and does not leak model credentials into outputs. Check actual vLLM endpoint connectivity from inside the worker before starting trials.

## 3. Execute the actual benchmark

The [upstream text benchmark guide](https://github.com/sierra-research/tau2-bench/blob/main/docs/running-the-benchmark.md) documents `--benchmark text`, domain/language slices, `--num-tasks`, and dry runs. Confirm these flags at the pinned revision. A retail smoke selection should look like this once the agent route is configured for local vLLM:

```bash
tau2 run --benchmark text --language en --domain retail --num-tasks 4 \
  --agent-llm openai/qwen35-local --max-concurrency 1 \
  --save-to retail-smoke --dry-run
```

`openai/qwen35-local` is a proposed alias; configure the agent-specific API base and alias before removing `--dry-run`. A dry run resolves the task selection but does not test connectivity. Do not set a global OpenAI-compatible base pointing to vLLM if the simulator or judges depend on a remote OpenAI route. Use fresh result directories for every run.

| Run | Frozen selection | Purpose |
| --- | --- | --- |
| Retail smoke | First 4 canonical tasks, one trial each, serial | Verify protocol, environment execution, scoring, and trace joining. Reproduce any failure without replacing the original attempt. |
| Retail capture | First 20 canonical tasks from the upstream manifest, one trial each, at concurrency 1 and 4 in separate runs | Record actual multi-turn sessions and verify the concurrent harness. Freeze resolved task IDs before the runs. Do not interpret scores across two small runs as a serving-speed comparison. |
| Airline capture | First 20 canonical tasks, one trial each, same protocol | Check whether the tool-output distribution and capture adapter generalize beyond retail. |
| Expanded run | Full English retail slice; optionally full English airline slice | Increase the trace pool if the pilot contains too few replayable sessions or long appends. Decide based on trace coverage, not pass rate. |

Keep official reward components and termination reasons, including failures. Label results with the exact slice, model settings, and simulator/judge profile. If everything must be offline, explicitly select and pin local simulator/judge alternatives and label the run **custom protocol**; do not compare its scores directly to the reference profile. Consider [BFCL multi-turn](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html) as a separate lower-scope tool-call check if simulator API access is blocked. Run BFCL with its own reference backends and evaluator, and verify its Qwen model adapter before counting it as a benchmark run.

## 4. Instrument and produce replay traces

Keep the upstream result file as the authoritative task/score artifact. Add a versioned timing sidecar keyed by run, task, trial, turn, and tool-call ID. Add narrow instrumentation at the model client and tool dispatch, preferably against the pinned package interfaces; do not replace tool execution with a fixture or infer times from a final transcript.

- **Agent generation:** capture model-request start, parsed response ready, assistant response including structured tool calls, finish reason, server usage, and prompt/output IDs if exposed. Capture the upstream request/response without auth fields. Record source/version if the upstream client omits server-specific fields.
- **Tool dispatch:** capture exact name, raw and parsed arguments, status, output sent to the model, and monotonic start/end times around actual execution. Preserve tool order and whether dispatch was serial or parallel. Do not include model/user generation in tool duration.
- **Simulated user:** capture replies and their timestamps separately. User-model time is real elapsed time but is not tool runtime or a tool-call speculation opportunity. Tag tool, user, and mixed turns; only issue staging signals for actual tool calls. Keep whole-turn gaps as a separate live-capture quantity.
- **Trial:** capture IDs, resolved configuration, task outcome, and termination reason even on failure. Persist completed events before continuing so crashes do not erase all results.

The first converter (`traces/convert_tau2.py`) maps tool results to `kind: tool` and simulated user messages to `kind: user`, preserving order. Use server completion usage for assistant length and verify stop-token accounting. Tokenize result text with the pinned checkpoint. Keep both per-tool times and the actual between-turn gap. For tool-wait-only experiments use per-tool times on tool-only turns and report how user or mixed-turn gaps are handled; if the current replayer can't express the required timing or event semantics, add tests and fix that before calling the experiment faithful. Never attribute user simulator time to tool execution. Keep upstream scores for all attempts; exclude only unusable replay records such as incomplete turn sequences, missing reliable lengths, or unsupported history rewrites, with reason counts.

**Acceptance:** capture one complete official task with multiple real tool calls, validate the converted JSONL, and replay it against plain Qwen3.5 vLLM at the planned lengths with exact token-prefix continuity. A task can fail the official scorer and still be a valid serving trace. Separately report whether live chat prompts preserve their prefix; chat rerendering and replay token continuity are different properties. For the retail batch, report attempted/scored/replayable counts, number of multi-tool sessions, append sizes, tool durations, user delays, and observed overlap. If the real tools are too fast or outputs too short for much staging, keep those measurements and use separately labeled controlled sweeps to map the limits.

## Build order

1. Pin upstream and model revisions, lock the worker environment, and run a retail task with stock scoring.
2. Add instrumented capture and verify worker isolation and per-trial state reset.
3. Freeze the retail task slice and capture the serial and concurrent batches.
4. Convert and validate a replay fixture before touching routing policies.

Keep the original SWE-bench trajectories as a separate replay workload if needed for the course project. A live coding benchmark would need its own task-image sandbox and an agent proven to drive repository tools; it is not a prerequisite for collecting real τ²-bench traces on this checkpoint.
