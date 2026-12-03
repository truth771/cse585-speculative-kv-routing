# Trace capture methodology for SWE-bench Verified and BrowseComp-Plus

## Purpose and scope

Run the released `Qwen/Qwen3.5-0.8B` checkpoint on two published benchmarks, executing real tools and capturing the exact workload delivered to the model. Use SWE-bench Verified with mini-SWE-agent for coding and BrowseComp-Plus with its Qwen search agent for retrieval. The deliverable is a set of raw traces with assistant token counts, tool-output text and token counts, and measured timings.

Run only the agent and tools. Do not run task evaluators, answer judges, accuracy calculations, or correctness scoring. Tests that the coding agent chooses to execute are real tool calls and remain in the trace. Neither benchmark guarantees long outputs or successful multi-turn behavior from a 0.8B model; measure those properties from the captures.

This is the current protocol for obtaining traces from these two workloads. Capture adapters and host validation remain to be implemented. Trace conversion, replay, routing experiments, and deployment automation are outside this protocol.

## Components and ownership

```text
frozen task IDs + pinned code/data/model + resolved run settings
                              |
                     experiment runner
                      /              \
          mini-SWE-agent          upstream Qwen search agent
                |                       |
       isolated task image       MCP search + document reader
                |                       |
                +------ local Qwen3.5 vLLM ------+
                              |
              original results + event sidecar
                              |
                 capture integrity checks
                              |
              raw traces + token/timing summaries
```

The runner owns task selection, limits, attempts, environment reset, and artifact completeness. Each upstream harness owns its agent loop, prompts, parsing, and tool behavior. Instrumentation observes model requests and tool dispatch without substituting actions. Capture validation checks event joins, token accounting, and missing data without assessing task correctness.

## Freeze the experimental configuration

Before capture, save an immutable manifest with these fields. Resolve concrete revisions before executing the batch; `main` and model aliases are not reproducible pins.

| Area | Required record |
| --- | --- |
| Agent model | Checkpoint and tokenizer commit SHAs, chat-template hash, local snapshot path, BF16 dtype; no fine-tuning, adapters, quantization, or model-side speculative decoding |
| Software | mini-SWE-agent, SWE-bench, BrowseComp-Plus and Qwen-Agent commits; worker dependency locks; serving packages and launch arguments |
| Data | SWE-bench Verified dataset revision and task-image digests; BrowseComp-Plus question/corpus revisions and index hashes; resolved task ID files |
| Hardware | GPU model/count, driver, interconnect, GPU memory, CPU/RAM allocation for tools, tool-worker placement |
| Protocol | Prompts, tools, parser settings, generation parameters, context limit, limits, seeds, concurrency, retries and cache treatment |

The repository currently pins vLLM 0.34.0 in `deploy/versions.lock`; its existing config and tokenizer tests use Qwen2.5. Verify that installed stack against Qwen3.5 on the intended Linux NVIDIA host. If a compatibility change is necessary, record it as a separate environment revision and rerun preflight. Do not silently update the lock.

Use one common **non-thinking text profile** for the initial capture: thinking explicitly disabled, temperature 1.0, top_p 1.0, top_k 20, min_p 0.0, presence_penalty 2.0, repetition_penalty 1.0. This follows the model card's non-thinking text guidance. These sampling choices and the limits below define our serving-workload profile, not a reproduction of published leaderboard scores. Verify the effective request at the server; client defaults must not override it. [Qwen model card](https://huggingface.co/Qwen/Qwen3.5-0.8B)

Start with a 32,768-token context and a 4,096-token maximum per model response, subject to host preflight. Reserve the full response budget before each request. If insufficient space remains, terminate with `context_limit`; do not silently shrink the output budget, discard history, or summarize. If the host requires a smaller context, freeze it before pilot capture and label that profile separately.

### Parser compatibility

For mini-SWE-agent's native tool calls, use a text-only vLLM endpoint with automatic tool choice and `qwen3_coder` parsing. For BrowseComp-Plus's Qwen-Agent client, follow Qwen3.5's Qwen-Agent integration: raw API operation and server response parsers disabled, with the documented model type. The upstream client targets Qwen3 and hardcodes some generation settings, so a narrow compatibility/configuration adapter is required. Preserve the benchmark loop and prompts; save the adapter patch and resolved configuration. Do not copy its old reasoning-parser or RoPE flags blindly. [Qwen-Agent integration](https://huggingface.co/Qwen/Qwen3.5-0.8B#agentic-usage), [upstream Qwen client](https://github.com/texttron/BrowseComp-Plus/blob/main/search_agent/qwen_client.py)

These are two capture endpoint profiles over the same weights. Run them sequentially on one GPU if necessary. Parser behavior and harness differences must remain visible in the manifest.

### Preflight and run order

1. Identify the CUDA host and tool-worker resources. Resolve snapshots, code revisions, image digests, corpus/index hashes and task manifests. Install the two harnesses in separate locked environments from vLLM.
2. Start the appropriate endpoint profile. Verify model identity, effective sampling/thinking settings, usage and output-ID capture using a real request. Exercise a native bash call for SWE and a Qwen-Agent search/read sequence for retrieval. Synthetic calls here are protocol checks, not benchmark tasks.
3. Verify fresh task state and output formatting. Disable automatic post-run evaluation hooks. No judge endpoint or evaluator model is needed.
4. Capture the two smoke tasks per benchmark and inspect every model/tool join. Verify token counts, timings, raw outputs, and delivered observations before launching the pilot.
5. Freeze the final pilot profile and run serial capture. Enable within-session prefix reuse where supported, but clear/isolate caches between independent attempts. Perform any warm-up before task start; exclude its requests and cache-reset time from task measurements. Keep the retrieval index warm as specified below.
6. Generate capture summaries and apply the frozen expansion rule. Any preflight change that affects behavior requires a new profile and fresh pilot capture.

Confirm CLI flags with each pinned checkout's `--help`. Upstream entry points are `mini-extra swebench` with `--subset verified --split test --workers 1`, `searcher/mcp_server.py` with `--searcher-type bm25 --k 5 --snippet-max-tokens 512 --get-document`, and `search_agent/qwen_client.py` with the local model endpoint and `--query-template QUERY_TEMPLATE`. Supply the frozen ID selection and resolved config explicitly. The Qwen3.5 configuration adapter and instrumentation must exist before these upstream commands satisfy this capture protocol; their current defaults do not.

## Benchmark protocols

### SWE-bench Verified

Use official Verified test instances and mini-SWE-agent's benchmark batch runner. Keep the pinned stock prompt, tool schemas, observation formatting, and submission mechanism. mini-SWE-agent is the harness, not another benchmark. Preserve its trajectory and submitted patch artifacts, and stop without invoking SWE-bench evaluation. [Runner documentation](https://mini-swe-agent.com/latest/usage/swebench/)

Give each attempt a fresh official task image at the specified base commit. Pre-download/build images before starting measured task execution. Do not expose reference patches, hidden evaluation tests, sibling attempts, or host files to the agent. Record image failures as infrastructure failures rather than agent failures.

Preserve stock output truncation: the inspected configuration retains the first and last 5,000 characters of oversized command output and adds a warning. Capture both raw command output and the exact formatted observation delivered to Qwen; only the latter is the model's input. Do not increase this cap in the primary run. [Observation configuration](https://github.com/SWE-agent/mini-swe-agent/blob/main/src/minisweagent/config/benchmarks/swebench.yaml)

Use isolated task containers on a Linux x86 host with fixed CPU/RAM limits. No host home, credentials, GPU devices, or unrestricted host filesystem mounts belong inside task environments. The trusted runner may manage Docker; the agent container must not receive its socket. Record network policy and dependency availability consistently across tasks. Do not change access policy midway through capture to rescue particular results.

### BrowseComp-Plus

Use the official questions, complete corpus, upstream agent loop, and **search plus get_document** configuration. Start with the published prebuilt **BM25 index**, keeping retrieval on CPU and separate from the agent GPU. BM25 is a documented baseline; it avoids introducing an additional embedding model into this initial experiment. Keep the same retriever throughout capture and report it explicitly. [Upstream setup](https://github.com/texttron/BrowseComp-Plus/blob/main/docs/qwen.md)

Configure search with `k=5` and 512-token snippets per document, and enable the stock full-document reader. Select upstream `QUERY_TEMPLATE`, which describes both tools. The snippet limit uses the retriever's Qwen3-0.6B tokenizer; pin that tokenizer too. Recount delivered observations with the serving model's Qwen3.5 tokenizer for our measurements. Do not treat five snippets as 512 tokens total or assume the two tokenizers count identically. [Server options](https://github.com/texttron/BrowseComp-Plus/blob/main/searcher/mcp_server.py), [tool implementation](https://github.com/texttron/BrowseComp-Plus/blob/main/searcher/tools.py), [prompt configuration](https://github.com/texttron/BrowseComp-Plus/blob/main/search_agent/prompts.py)

Allow the agent to decide whether to read documents. Do not force reads, enlarge snippets, inject evidence, or pad outputs to manufacture long appends. If a full document causes context exhaustion, retain that attempt and classify it accordingly.

Warm the loaded index using a fixed setup query set before capture; disable application-level result memoization where configurable and document remaining caches. Record index loading separately. Real search and document-read times may be short and machine-dependent. Do not add sleeps or remote network delays to the capture.

Use only question IDs and question text as task inputs. Do not expose gold answers or relevance judgments to the agent. Preserve final answers in the trace without grading them. Do not start a judge model or invoke retrieval-quality evaluation.

## Task selection and execution schedule

For each benchmark, sort all canonical task IDs by SHA-256 of the UTF-8 string `cse585-v1:<benchmark>:<task_id>`, breaking ties by task ID. Store the resulting ordered manifest before running. Take the first two IDs for smoke and the next IDs for capture. Selection uses no answers, observed output lengths, or success labels. This is a deterministic subset of each official benchmark, not an externally defined Mini split.

| Stage | SWE-bench Verified | BrowseComp-Plus | Purpose |
| --- | --- | --- | --- |
| Smoke | 2 tasks, one attempt each | 2 questions, one attempt each | Validate tools, accounting and capture artifacts |
| Primary pilot | Next 10 tasks | Next 20 questions | Capture serial workload with seed 17 |
| Expansion if needed | Next blocks of 10, up to 50 total pilot tasks | Next blocks of 10, up to 50 total pilot questions | Obtain more sessions without selecting only favorable traces |

Use concurrency 1 for primary capture. Proposed bounded-run limits are 50 model responses per task, 30 minutes per SWE attempt, 15 minutes per retrieval attempt, 120 seconds per model request, 60 seconds per shell command, and 30 seconds per retrieval tool request. Log the first limit reached and preserve all prior events. A model response includes malformed-call recovery responses. Limits are part of the protocol; changing them creates a new profile. Cost estimation must not accidentally terminate a free local-model run.

Pass the run seed through the model client and record each request's effective seed. Verify support rather than assuming that setting Python's random seed controls vLLM. Seeds improve repeatability but do not guarantee identical generations under different scheduling conditions.

Execute calls within an upstream response according to its stock scheduling semantics. Do not serialize otherwise parallel calls for convenience. Capture scheduling and measure the actual wait interval rather than reconstructing it from sum/max assumptions. Limit inter-task concurrency independently of intra-turn scheduling.

Do not reroll failed tasks until they pass. Allow at most two retries for explicitly transient transport failures, recording every request attempt and backoff. A request that may have executed a side-effecting tool cannot be retried as if nothing happened. Infrastructure reruns start from fresh task state with a new attempt ID; originals remain in the run ledger.

After the pilot, expand in frozen manifest order if either workload has fewer than 30 completed tool-return/resume pairs or fewer than 10 resumes with at least 2,048 delivered tool-content tokens. These are trace-coverage targets. Stop at the stated cap and report the actual coverage if the small model does not produce enough usable work. Never discard short-output tasks or incomplete attempts to improve the captured distribution.

## Capture contract and timing definitions

Preserve upstream results unmodified. Add a versioned, append-only JSONL event sidecar, keyed by run, benchmark, task, attempt, model-request attempt, response index, and tool-call ID. Flush completed events as the task progresses. Strip authorization headers and credentials from capture.

| Boundary | Required capture |
| --- | --- |
| Model request | Exact post-adapter messages, schemas and generation arguments; prompt IDs and template hash where exposed; send time and request ID |
| Model response | Raw response/stream, visible content, reasoning if present, tool calls and raw arguments, finish reason, server usage, generated token IDs, first/last-token and response-ready times |
| Tool invocation | Name/arguments, scheduling group, worker ID, start/end, exit/error/timeout status, raw output and exact model-visible observation |
| Task termination | Final answer or patch if produced, termination reason and attempt lineage; no correctness label |

Use monotonic timestamps within each process and UTC timestamps for joining artifacts. Do not subtract unrelated monotonic clocks across hosts. Measure end-to-end tool dispatch at the harness boundary and internal runtime at the worker separately, with clock-domain IDs.

Define `response_ready` as the time the completed assistant response and its tool calls are available to the harness. For each actual call record dispatch, execution start, execution end, and delivered-result-ready. Define `results_ready` as when all observations needed for the next model request have been formatted, and `next_request_send` as when that request is submitted.

Report three different waits: per-tool execution duration; the tool phase from first dispatch to `results_ready`, including transport and formatting; and the full between-turn gap from `response_ready` to `next_request_send`. Record post-tool runner overhead separately. Model inference and initial image/index setup are not tool execution. If an attempt ends before another model request, leave its next-request timestamp and between-turn gap null.

For every response, retain server prompt/completion usage and actual output IDs where available. Completion tokens include generated reasoning/control tokens when charged by the server, not just displayed answer text. Check EOS/stop-token accounting with representative text, native-tool-call and Qwen-Agent responses. Tokenizing a parsed assistant message is not sufficient evidence of actual decode length. If output IDs cannot be obtained from chat, retain server usage, record the limitation, and distinguish server-reported counts from token-ID-verified counts. Missing usage requires a capture fix before the pilot; retain the affected smoke attempts as incomplete captures.

For each tool, count the exact delivered text using the pinned Qwen3.5 tokenizer with no added special tokens. Record raw-output tokens, delivered-content tokens, and truncation separately. Also capture rendered prompt IDs or lengths where exposed, including separators, wrappers, and the next assistant header. Counts of independently tokenized messages need not sum to the rendered prompt length.

## Capture validation and coverage

Keep a ledger of selected, attempted, agent-terminated, infrastructure-failed, complete-capture, and incomplete-capture attempts. Record termination as submission, final answer, response limit, context limit, timeout, tool error, or infrastructure error as applicable. Submission and final answer indicate how the run ended, not that the task was solved. Retain all attempts, including empty or partial traces.

Before accepting a batch, require:

1. Every model request and response is joined to its task, attempt and response index. Transport retries have distinct request-attempt IDs.
2. Every dispatched tool has a corresponding result, error, timeout, or explicit interrupted status. Distinguish a parsed but unexecuted call from an actual invocation.
3. Exact delivered observations and their token counts are available. Preserve raw output separately and identify truncation and formatting changes.
4. Server-reported assistant completion counts and finish reasons are captured for completed requests. Label token-ID verification status explicitly; do not replace missing server counts with displayed-text estimates.
5. Timestamps are ordered within each clock domain. Missing endpoints remain null rather than receiving fabricated durations.
6. Each benchmark has at least one captured session with multiple actual tool calls, or a coverage report explicitly states that the model did not produce one within the capture budget.

These checks establish capture integrity, not task correctness. Do not reject an intact trace because the model returned a wrong answer, generated a bad patch, looped, or encountered an ordinary tool error. Do not require partial traces to fit the repository's replay schema or invent a final response to make them fit.

For each workload, summarize captured tool calls per attempt, assistant completion lengths, raw and delivered tool-output lengths, tool durations, between-turn gaps, truncation, and termination reasons. Include the number of observations above 512, 2,048 and 8,192 delivered tokens so the amount of long-output data is visible. Keep per-task and per-call summaries separate so looping tasks do not silently dominate the distribution. No answer accuracy, patch correctness, retrieval recall, or leaderboard score is computed.

## Artifacts and completion

Each run directory contains `manifest.json`, resolved configs, frozen task IDs, environment metadata, original upstream trajectories and submissions, `events.jsonl`, a complete attempt ledger, token counts, capture-validation results, and a short coverage summary. Hash immutable inputs and final artifacts. Keep each retry/rerun in a distinct directory. Store large raw traces outside git and check in only suitable small fixtures plus retrieval instructions and hashes.

The deliverable is the captured dataset from the frozen pilot, with all attempts retained, trace-coverage counts, and explicit missing-data flags. Capture is complete when the integrity checks pass for the intact records and every incomplete record has a stated reason. If expansion reaches the cap without enough multi-tool or long-output traces, report that coverage limitation and keep the collected data. No conversion, replay, scoring, or routing run is required.

Before execution, resolve the intended CUDA host, concrete revisions, installed Qwen3.5 compatibility, capture adapters and resource limits. This protocol does not itself establish that a server or benchmark has been run.
