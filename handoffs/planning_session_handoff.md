# Handoff: planning session for tool-output-aware P/D routing

## Purpose

This session produced the project plans. No code was written or run. Read the plans first; they are authoritative over everything else in `handoffs/`.

| File | Content |
|---|---|
| [`plan/00_master_plan.md`](../plan/00_master_plan.md) | Problem, global decisions, workstream interfaces, gates |
| [`plan/01_math_model.md`](../plan/01_math_model.md) | NanoFlow-style cost model, projections, thresholds published to the proxy |
| [`plan/02_agent_traces.md`](../plan/02_agent_traces.md) | Runnable trace capture pipeline (`capture/`), converter, acceptance checks |
| [`plan/03_policies.md`](../plan/03_policies.md) | Extended vLLM proxy, policies, Continuum-style predictor, KV staging |
| [`plan/04_benchmarking.md`](../plan/04_benchmarking.md) | 4090 and RunPod environments, gates, microbenchmarks, E1/E5 matrix, metrics |

Source material: [`plan/proposal/proposal.md`](../plan/proposal/proposal.md), [`plan/nanoflow/nanoflow.md`](../plan/nanoflow/nanoflow.md), [`plan/tracelab/tracelab.md`](../plan/tracelab/tracelab.md), and the existing code (`replayer/`, `router/`, `traces/`, `deploy/`, `analysis/`, `tests/mock_vllm.py`).

## State

- The five plan files are written and cross-checked for consistency. Every relative link resolves.
- Nothing is committed. `plan/`, `AGENTS.md` and several `handoffs/*.md` files are untracked. The user has not yet said whether to commit or which branch to use.
- No implementation has started.

## Decisions made by the user

These are reflected in the plans. Do not revisit them without the user.

| Topic | Decision |
|---|---|
| Model | `Qwen/Qwen3-1.7B` (dense, about 112 KiB KV per token) for capture, correctness checks and every experiment. No second model, no stand-ins. |
| Thinking | Off on every request (`enable_thinking: false`). |
| Context | vLLM default max length, 40,960 tokens. No YaRN or rope scaling. |
| vLLM | Latest release, pinned in `deploy/versions.lock`. This resolved to 0.34.0, which the lock already holds. |
| Benchmarks | SWE-bench Verified and BrowseComp-Plus only. No held-out third workload. Cross-workload tests train on one benchmark and test on the other. |
| Harness | mini-SWE-agent (text bash actions) for both benchmarks. BrowseComp-Plus `search` and `get_document` are CLI commands inside the sandbox. |
| No caps | No observation truncation, no compaction, no `max_tokens`. The harness keeps its stock step limit, and the cost limit is disabled. |
| Capture sampling | Qwen3 model-card non-thinking values: temperature 0.7, top_p 0.8, top_k 20, min_p 0. |
| Capture host | The user's Linux machine with one RTX 4090 and Docker. Capture is sequential, with a fresh sandbox per task. |
| Benchmark machines | 4090 host: P and D on one GPU for correctness checks, plus single-instance timing. RunPod 2×A40: all P/D and policy timing. No MacBook. |
| Policies | Built by extending a copy of vLLM's `disagg_proxy_multiturn.py`: `upstream_offload`, `decode_inline`, `reactive`, `predictive`, `oracle`, plus a `colocated` reference. |
| Predictor | Continuum-style: category is the tool name, or the first word of the bash command. Histories are preloaded from a 50/50 held-out split. K = 20, with K = 100 reported. |
| D held blocks | Never released explicitly; they expire by `decoder_kv_blocks_ttl`. |
| Link | Never modified or emulated. |
| Replay | Append-only token replay. The drift from live re-rendering is reported, not modeled. |
| Server flags | The benchmarking plan's settings table is accepted. |
| Experiments | E1 (open-loop load sweep) and E5 (cross-workload predictor) only. |
| Trace size | Expand in blocks of 10 until 20 multi-turn sessions and 30 outputs of at least 2,048 tokens per benchmark, capped at 50 tasks after smoke. |
| BrowseComp-Plus data | The repository stays private, so the fixture is checked in with its text. |

## Why Qwen3-1.7B

Projected staging gains with Qwen3.5 models were too small to measure: about 13 ms for a 32k transfer, because hybrid attention keeps KV tiny. Qwen3 dense models carry 9–12× more KV per token, so moving a missing prefix takes about 117 ms on the A40 PCIe link. 1.7B fits every environment at vLLM defaults, including P and D on one 4090, and still shows measurable decode interference. The math model's projections at this point:

- Routing short appends inline on D saves about 18–36 ms per short resume.
- A long inline append slows other sessions' token gaps 2.2× at 16k context and 4.2× at 4k.
- Staging hides 29–117 ms, about 11–23% of a long resume's time to first token.

## Open questions

Each is recorded in the owning plan.

1. **Threshold objective.** Total completion time (λ = 1) or TPOT SLO attainment, set through `cost.objective` (plan 04). The user has not decided.
2. **Same-GPU NIXL on the 4090.** Unverified. If the probe fails, the correctness gates move to RunPod (plan 04).
3. **Early-staged prefix reuse on P.** Unverified. The fallback is `staging.mode: recompute` (plans 03 and 04).
4. **Bring-up checks at vLLM 0.34.0** (plan 04):
   - the spelling of the extensible-KV-cache flag;
   - whether `vllm:prompt_tokens_by_source` exists;
   - whether a held-block gauge exists.
5. **Smaller unknowns:**
   - whether litellm forwards `extra_body` sampling fields (plan 02);
   - whether D returns transfer params for direct requests (plan 03);
   - whether aborting a sent warm-up is safe (plan 03);
   - whether thresholds need a context argument (plan 01);
   - the characters-to-tokens ratio for TraceLab (plan 01).

## Working conventions the user asked for

- Follow [`AGENTS.md`](../AGENTS.md): standard Markdown, short direct sentences, one authoritative home per idea, and links instead of repetition.
- Plans describe only the current design. Never write change history into them: no "replaces", "previously" or old choices. Leave out dates, milestones, budgets and other material not needed for implementation.
- The master plan stays high level and points to the sub-plans. Each sub-plan has a strict scope with no overlap; the scope table is in the master plan's interfaces section.
- Ask before diverging from the user's direction. Present choices with a recommendation.
- The user wants subagents used for parallel plan work when asked.

## Suggested next steps

1. Ask the user whether to commit the plans, and on which branch.
2. Get a decision on the threshold objective.
3. Start implementation. These can run in parallel:
   - **Traces:** plan 02 steps 1–5 (pins, schema changes, instrumentation, sandboxes, ledger) on the 4090 host.
   - **Policies:** plan 03 steps 1–3 (upstream proxy copy, parity test, base policies) against `tests/mock_vllm.py`.
   - **Math model:** plan 01 steps 1–5 (constants, cost library, TraceLab workload, regimes, gap analysis).
   - **Benchmarking:** plan 04's early work (config and overlays, the same-GPU NIXL probe and gates on the 4090) before any paid RunPod time.
