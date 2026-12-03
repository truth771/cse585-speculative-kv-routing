# Qwen3.5-0.8B benchmark and testing plan

The current task is trace capture only, defined in the [SWE-bench Verified and BrowseComp-Plus capture methodology](benchmark_methodology.md). It excludes scoring, replay, and routing experiments. The broader roadmap below is outside the current task.

## Goal and scope

Build a benchmark that runs real tools with `Qwen/Qwen3.5-0.8B`, records the resulting sessions, and replays them against the routing policies. Use two vLLM containers on one Linux NVIDIA GPU for correctness if that topology passes the transfer checks. Use one prefill GPU (P) and one decode GPU (D) on a two-A40 node for performance. The test runner accepts already-running endpoints; container and RunPod automation are out of scope.

Keep three workloads distinct: **live benchmark tasks** test tool execution and trace capture; **fixed replay** compares policies on the same workload; **controlled sweeps** deliberately vary load, append size, or wait time to explain when a policy helps. Use a published τ²-bench text slice for the live benchmark; hand-written tasks are fixtures only.

## Components and data flow

```text
pinned τ²-bench manifest + scored tasks
             |
     live agent runner -----> one plain vLLM server
             |
     raw sessions + manifest
             |
          converter -------> session JSONL + conversion report
                                      |
                                  replayer
                             /                \
                    plain vLLM             router -> vLLM P
                        reference              \---> vLLM D
                                      |
                          request, route and metrics logs
                                      |
                             assertions + analysis
```

- The **live runner** owns tool dispatch, task scoring, and capture. It uses the model's tool calls rather than a scripted action sequence.
- The **converter** validates raw sessions, assigns token counts and replay waits, and reports exclusions. Extend `traces/convert_base.py`; keep the first converter compatible with `traces/schema.py`.
- The **replayer** owns arrivals, wait injection, and exact token-ID assembly. The **router** owns route execution and per-session transfer state; policies decide where to run requests and whether to request a warm-up.
- The **smoke harness** runs against supplied endpoints and checks correctness using logs and metrics. It does not launch or tear down P or D.

## 1. Bring up one server and build the live workload

See the [live tool-session subplan](qwen35_live_sessions_plan.md) for the corpus, runner, capture format, and acceptance checks.

Start from the repo's pinned vLLM environment (`deploy/versions.lock`). Pin and record the Hugging Face revision for both the checkpoint and tokenizer/template. For the live runner, test `/v1/chat/completions` with the flags documented in the [Qwen model card](https://huggingface.co/Qwen/Qwen3.5-0.8B):

```bash
vllm serve Qwen/Qwen3.5-0.8B \
  --language-model-only --max-model-len 8192 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder
```

Start with `chat_template_kwargs: {"enable_thinking": false}` and a fixed sampling configuration. Set request and tool timeouts, a per-turn generation limit, and a per-task turn limit. Do not enable model-side speculative decoding for this benchmark. Verify that the model produces and consumes a parsed tool call before running the task set.

Run the pinned τ²-bench English retail smoke slice with stock tools and scoring, then capture a frozen retail subset at concurrency 1 and 4. Keep per-trial state isolated. Report task scores, tool-call validity, and whether the workload contains enough multi-turn sessions and large appends. Preserve failed attempts. The live subplan owns exact task selection, worker setup, and run acceptance.

## 2. Define the trace contract and prove replay fidelity

Record one raw record per session plus a manifest for the batch:

| Record | Required information |
|---|---|
| Batch | Model and tokenizer revisions, server version and settings, template options, sampling settings, corpus/task versions, harness commit and concurrency |
| Model turn | Raw request and response (including parsed calls and finish reason), actual completion usage, prompt and generation IDs where available, model-request and response timestamps |
| Tool call | Call ID, name, raw and parsed arguments, exact result delivered to the model, error status, monotonic start/end timestamps |
| Session | Task ID, attempt, termination reason and score |

Measure tool execution separately from the time between the completed model response and the next model request. Store per-tool duration as `latency_s`. Use `Turn.wait_s` for the measured between-turn gap when the selected replay workload is meant to include runner overhead; otherwise use the recorded tool durations. Do not include the next model request's queueing time in either. Start with serial tool execution within each session so the timing is unambiguous.

Convert actual completion usage into the schema's `assistant_len_tokens` and `final_len_tokens`. The schema excludes the end-of-turn token from intermediate lengths, so verify the usage/stop-token accounting against token IDs on representative calls; do not count only the displayed text. Count result text with the Qwen3.5 tokenizer and preserve tool arguments and schemas. Keep failed attempts in the source dataset. Report conversion exclusions, including incomplete sessions that cannot supply a final generation, unusable token counts, and context overflows. A failed task with structurally complete turns can still be a valid replay workload. Report context truncation separately and use fixtures without truncation for correctness checks.

Add a Qwen3.5-specific test for the generation header, rendered calls, grouped tool results, and resumed assistant turn. Its template can normalize or omit history when rerendering messages, so check two things separately: **whether live prompts preserve the prefix**, and **whether token-ID replay preserves it**. If live chat rerenders a prefix differently, report it and do not attach old KV to that session. If replay's template handling is wrong, fix it before collecting timing data. Keep the current Qwen2.5 fixtures as regression tests.

**Exit check:** capture a full multi-tool session, convert it, validate the JSONL via `python -m traces.schema check`, and replay it directly against one server. Every timed turn must return its planned decode length. Make `length_mismatch` fail the timing run rather than simply logging it and continuing.

## 3. Verify P/D, then add policies

Keep mock tests as the default. Add an opt-in hardware suite run against named endpoints, with explicit warm/cold cache control. For a same-GPU smoke run, start both engines with the same checkpoint, dtype, cache settings and short context, but separate HTTP/NIXL endpoints and conservative memory budgets. Two copies require about 3.2 GB for BF16 language-model weights alone. Verify the peer address from each container and record the observed transfer transport. A failure on the shared GPU does not by itself disprove P/D on two GPUs.

1. **Baselines:** compare greedy output IDs to the plain-server reference; verify P→D on turn one and local D reuse on a baseline resume. Run `always_offload` with a controlled cold P cache and a prefix large enough to trigger a D→P transfer. Assert server-side transfer/cache metrics, not merely the route label. Fail if an expected handoff is missing or the stream breaks.
2. **Reactive:** use the actual appended token count and a configurable threshold. Test short→long and long→short sequences, including whether inline D responses expose fresh transferable state. Use only current-turn metadata; if no valid handoff is available, stay inline and log why.
3. **Oracle pre-staging:** expose the exact prefix IDs at tool-call time and start a turn-scoped warm-up on P. Verify it finishes during the wait and that P actually reuses the staged prefix, rather than recomputing it on resume. Test late, failed, and unused warm-ups and stale or consumed handoffs. Route on actual length at return. If early-pulled state is not reusable, test warm-up recompute separately; do not label it as a successful transfer.

**Exit check:** prove both transfer directions and equivalent outputs before trusting any timing results. Qwen3.5 uses hybrid attention; support for basic NIXL P/D is not proof that the pinned stack can reuse its state after an early pull. Treat that as an experimental gate. If needed, use Qwen3-0.6B as a transport diagnostic without changing the Qwen3.5 benchmark checkpoint.

## 4. Measure on two A40s

First run a controlled interference test: keep several victim sessions generating on D and inject a large append into another session while they are active. Compare no append, inline on D, and offload to P. Measure victim inter-token gaps during the overlap, and measure resume TTFT from tool return to first generated token for the returning session. Keep victim load and injected work fixed between runs and verify overlap in the logs.

Then compare baseline disaggregation, always-offload, reactive, and oracle on the same frozen Qwen3.5 trace set. Repeat policies with matched arrival seeds and explicit cache initialization. Summarize resume TTFT, victim TPOT or inter-token gaps, session completion time, and transfer/cache evidence. Report the number of resumes that qualified for and used staging, failures, and unused staging. Label bytes as measured or estimated according to available instrumentation.

Run measured-wait replay and controlled wait/append-size sweeps as separate experiments. Fast local tools may leave almost no staging window; do not inflate their recorded durations. Check whether oracle staging has a measurable win region before building a learned predictor.

## First implementation milestone

Pin τ²-bench, capture one official retail task with multiple real tool calls, convert it, and replay it directly against Qwen3.5-0.8B. Save one small, complete example as a reproducible fixture. Next add the endpoint-driven P/D smoke checks, then reactive and oracle policies. Leave deployment automation, other dataset converters, and learned predictors out of the first milestone.
