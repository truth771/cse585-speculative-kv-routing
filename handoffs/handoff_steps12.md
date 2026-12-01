# Handoff: Speculative Routing of Tool-Call Output for Disaggregated Agentic Serving

You are implementing **Step 1 (trace pipeline + replayer)** and **Step 2 (disaggregated baselines on vLLM)** of a CSE 585 course project at the University of Michigan. Read the whole document before writing code: the later steps constrain how Steps 1 and 2 must be built.

## 0. How to work: ask design questions before implementing

**Do not write implementation code until the user has answered your design questions.**

1. Read this whole document.
2. Look at the pinned vLLM version's disaggregated-serving docs and example proxies, and at the trace datasets, so your questions are grounded in what actually exists.
3. Send the user **one consolidated list of design questions**. Include every open question in Section 4, plus any design choice this document leaves open or that your research turned up (API details that differ from what's written here, schema gaps in the traces, repo layout, language/framework choices, how to handle edge cases). For each question, give your recommended answer and a one-line reason, so the user can reply quickly.
4. Wait for answers, then implement.
5. During implementation, if a new design decision comes up that this document and the user's answers don't settle, **stop and ask** rather than guessing. Small, easily reversible choices (variable names, file splits) don't need a question.
6. If something in this document turns out to be wrong for the pinned vLLM version, say so and propose a fix; don't silently work around it.

- **Team:** Ruthesh Thavamani, Eric Zhao, Hang Yeung
- **Course:** CSE 585, Advanced Scalable Systems for Agentic AI (Prof. Mosharaf Chowdhury), Fall 2026
- **Final report due:** Dec 17, 2026
- **Full plan (shared doc):** https://claude.ai/artifact/RFnHxoSUtXyHSjo9vLs7Lv

---

## 1. The project in one page

**Problem.** Agentic LLM sessions alternate between generation and tool calls, and each tool result is appended to the context. Tool outputs vary a lot in length. A validation check returns a few tokens; a file read or search returns thousands, which is effectively a full prefill. In prefill/decode (P/D) disaggregated serving, later-turn tool outputs are normally prefilled on the **decode** instance (D) against its cached prefix. A long tool output there causes the same prefill-decode interference that disaggregation was meant to remove: other requests decoding on D see slower tokens (TPOT inflation).

**Obvious fix (reactive).** Wait for the tool to return, read its length, and send long outputs to the **prefill** instance (P). The catch: P doesn't hold the session's prefix KV cache, so the prefix KV must move from D to P **after** the tool returns, which puts the transfer on the critical path.

**Our idea (speculative pre-staging).** While the tool is still running, predict whether its output will be long. If so, move the session's prefix KV from D to P during the tool wait. When the tool returns, route on the **real** length:

- real length ≥ L\* and prefix staged → prefill on P (transfer already hidden), send only the new KV back to D
- real length ≥ L\* but not staged → reactive choice (offload with transfer on the critical path, or inline on D)
- real length < L\* → prefill inline on D; cancel any staged copy (cost: wasted bandwidth only)

The prediction only decides **whether to pre-stage**. It never decides the final route, so a wrong prediction costs bandwidth, never correctness. L\* is the crossover length where offloading beats inline prefill; Step 3 measures it.

**Contributions.** (1) a lightweight tool-output length predictor (argument caps → per-tool history → small classifier); (2) a cost-aware router that decides when to pre-stage; (3) evaluation on real vLLM with SWE-bench / TraceLab / tau-bench traces, including unseen workloads.

**Background.** An earlier attempt used the Vidur simulator; results were too sensitive to simulator assumptions, so the project moved to a real vLLM implementation.

## 2. Overall plan and timeline

| Step | What | Dates (2026) |
|---|---|---|
| 0 | Lock setup: model, GPUs, pinned vLLM version, SLOs | Nov 26 to Dec 1 |
| **1** | **Trace pipeline + replayer** (this handoff) | **Nov 26 to Dec 1** |
| **2** | **Disaggregated baselines on vLLM** (this handoff) | **Nov 26 to Dec 1** |
| 3 | Profile cost curves: interference, KV transfer time, L\*, win region. **Gate 1: Dec 2** | Nov 30 to Dec 2 |
| 4 | KV pre-staging mechanism (D → P during tool wait) | Dec 1 to Dec 6 |
| 5 | Router policies + cost model. **Gate 2: oracle beats reactive by Dec 7** | Dec 3 to Dec 7 |
| 6 | Predictor (offline from traces, in parallel) | Dec 1 to Dec 8 |
| 7 | Experiments | Dec 8 to Dec 13 |
| 8 | Write-up | Dec 12 to Dec 17 |

Steps 1 and 2 are on the critical path for everything else: Step 3 profiling, the Step 5 router, and all of Step 7 run through the replayer and router you build now. **Speed matters, but so does getting the interfaces right.**

### Policies the system will eventually compare

The router you build in Step 2 must make these easy to add later.

| Policy | Where a later-turn tool output prefills | Prefix KV pre-staged? | Built in |
|---|---|---|---|
| Colocated | Same server does everything | n/a | **Step 2** (proposed; cheap) |
| Baseline disaggregation | Always on D | No | **Step 2** |
| Always-offload | Always on P | No, pulled after the tool returns | **Step 2** |
| Reactive | By real length | No | Step 5 |
| Heuristic-speculative | By real length | Predictor tiers 0-1 decide | Step 5 |
| Learned-speculative | By real length | Predictor tiers 0-2 decide | Step 5 |
| Oracle-speculative | By real length | True length decides | Step 5 |

The Step 5 staging rule, for context (the router must expose the hooks for it):

$$
p_{\text{long}} \cdot \Delta_{\text{offload}} > (1 - p_{\text{long}}) \cdot C_{\text{waste}}, \qquad \hat{t}_{\text{tool}} \ge \alpha \cdot T_{\text{xfer}}(\text{prefix})
$$

## 3. Decisions already made

1. **Mechanism for D → P KV movement: vLLM NixlConnector with bidirectional KV transfer**, not LMCache. Recent vLLM has a multi-turn mode where P pulls existing KV blocks from D over RDMA and computes only the new tokens. Enable it with `"bidirectional_kv_xfer": true` in `kv_connector_extra_config` on **both** P and D. vLLM ships a reference stateful proxy, `disagg_proxy_multiturn.py`. Relevant knobs (defaults as documented): `kv_recompute_threshold` = 64 (below this many remote tokens, P recomputes locally), `decoder_kv_blocks_ttl` = 480 s, `kv_lease_duration` = 30 s. Documented limits: CUDA with a device-buffer KV cache only, and P's prompt must be an exact token prefix of D's sequence, otherwise pulled KV lands at the wrong positions and outputs are wrong.
   - **Everything stays inside vLLM.** No LMCache or other external KV store. If the early pull planned for Step 4 doesn't work, the fallback is having P recompute the prefix during the tool wait, which also needs nothing outside vLLM.
2. **"Always-offload" = stock bidirectional mode.** Every later-turn append goes to P, which pulls the prefix from D at request time (transfer on the critical path), then D pulls the new KV from P. This is a strong, credible baseline: "vLLM's own multi-turn disaggregation."
3. **"Baseline disaggregation" = the project's main baseline** (from the proposal): only the initial prompt is prefilled on P; every later tool output is prefilled on D using D's prefix cache.
4. **Replay traces, don't run live agents.** Tools are simulated by sleeping their latency; tool outputs come from recorded traces.
5. **Append the tokens the model actually generated, not the recorded assistant text.** Otherwise every turn misses the prefix cache. This is also required by the bidirectional mode's exact-prefix assumption. Work in token IDs end to end.
6. **Don't modify vLLM source in Steps 1-2.** Configure vLLM and control it from the router. Source changes, if any, belong to Step 4.
7. **Hardware target:** 2 GPUs in one node (1 P + 1 D), about 40 GB+ each (A40, A100, L40S or H100). Likely the U-M Great Lakes `engin1` account (2 GPUs/person, 48 GPU-hour running limit) on A40 (`spgpu`) or A100 nodes. Avoid V100s. Develop and debug on a tiny model (e.g., Qwen3-0.6B) on whatever GPU is available; timing results must come from the final hardware.
8. **Model:** one 7-8B GQA model, e.g., Llama-3.1-8B-Instruct or Qwen2.5-7B-Instruct, with a 32k context. (Llama-3.1-8B fp16 KV ≈ 128 KiB/token.)

## 4. Open questions (ask the user; don't guess)

- Which GPUs/cluster did the team actually get? Is NVLink present between the two GPUs?
- Which model is final?
- Which vLLM version is pinned? It must include NixlConnector bidirectional KV transfer (present in the v0.23 docs). Confirm the feature and all config keys in **that version's** docs and source before building on them.
- Which trace sources are available (see Step 1)? Does a TraceLab dataset exist publicly? Do any traces record tool latency?
- Is the colocated baseline in scope? It was proposed but not yet confirmed by the team; it's cheap, so build it unless told otherwise.

---

## 5. Step 1: Trace pipeline and replayer

### 5.1 Goal

Turn recorded agent trajectories into a common session format, then replay them against any serving endpoint (plain vLLM or our router) with realistic timing, while logging everything needed for later metrics.

### 5.2 Trace sources

- **SWE-bench agent trajectories.** Candidates to locate and verify: public SWE-agent or OpenHands trajectory datasets on Hugging Face (e.g., `nebius/SWE-agent-trajectories`, SWE-Gym/OpenHands trajectories). Check license, size, and whether tool calls, tool arguments and full observations are present.
- **TraceLab** (Zhu et al., "TraceLab: Characterizing Coding Agent Workloads for LLM Serving," arXiv 2606.30560). Find out whether its traces are released and in what format.
- **tau-bench.** Held-out third workload; the tau-bench repo may include historical trajectories. Low priority for Step 1, but the converter interface must make adding it easy.

Train/test plan later: train predictor on one benchmark, test on the other, hold out the third entirely. Keep `source` on every session.

### 5.3 Common session schema

One JSON object per session (JSONL file per source). Token lengths are computed with the **serving model's tokenizer**; record which tokenizer was used.

```json
{
  "session_id": "swe-agent:django__django-11099:run3",
  "source": "swe-bench/swe-agent",
  "tokenizer": "meta-llama/Llama-3.1-8B-Instruct",
  "system_prompt": "...",
  "initial_user": "...",
  "turns": [
    {
      "turn_idx": 0,
      "assistant_len_tokens": 212,
      "assistant_text": "...",            
      "tool": {
        "name": "str_replace_editor",
        "args": {"command": "view", "path": "/repo/x.py", "view_range": [1, 120]},
        "args_raw": "...",
        "output_text": "...",
        "output_len_tokens": 1834,
        "latency_s": null,
        "latency_source": "missing"
      }
    }
  ],
  "final_len_tokens": 140
}
```

- Keep raw tool arguments; the Step 6 predictor parses them (view ranges, `head -n`, `grep -m`, result limits, scaffold truncation limits).
- `latency_source` ∈ {`recorded`, `modeled`, `missing`}.
- `assistant_text` is kept for reference only; the replayer uses `assistant_len_tokens`.
- Drop or flag sessions whose total tokens exceed `max_model_len` minus a margin; report how many.

### 5.4 Tool latency

Tool latency is the window available to hide KV transfers, so it drives the project's results.

- Use recorded latency where it exists.
- Otherwise use a **per-tool latency model** loaded from a config file (distribution type + parameters per tool name, plus a default). Don't hard-code invented numbers; leave clearly marked placeholders the team will fill in.
- Support a global `latency_scale` factor (Step 7 sweeps 0.25×, 0.5×, 1×, 2×, 4×).
- Seed all sampling so runs are reproducible.

### 5.5 Replayer behavior

**Arrival modes:**
- Open loop: Poisson session arrivals at rate λ (main experiment mode).
- Closed loop: fixed N concurrent sessions (debugging and profiling).

**Per session:**

1. `tokens = chat_template(system_prompt, initial_user)` as **token IDs**.
2. For each turn:
   1. Send a request with `prompt` = `tokens` (token-ID prompt via `/v1/completions`), `max_tokens = assistant_len_tokens`, `ignore_eos = true`, fixed seed and temperature. Include session metadata (below).
   2. Stream the response; record per-token arrival times.
   3. Append the **generated token IDs** to `tokens`. Get the IDs directly from vLLM's response if the pinned version can return them (check the completions API options). Fallback: re-tokenize the generated text and **measure** prefix-cache hit rate, so any drift is quantified rather than hidden.
   4. Sleep `latency_s × latency_scale`. Record `t_tool_call` (stream end) and `t_tool_return`.
   5. Append the tool result, wrapped in the model's chat-template tool/observation segment, as token IDs.
3. Final generation with `max_tokens = final_len_tokens`.

**Session metadata sent with every request** (headers or an extra JSON field the router strips before forwarding to vLLM): `session_id`, `turn_idx`, `request_kind` ∈ {`initial`, `resume`, `final`}, `new_tokens` (tokens appended since the last request), and for resume requests, the tool name and `output_len_tokens`. Also send, as a separate event at tool-call time, `{session_id, tool_name, tool_args, predicted_latency}`. Step 2 policies ignore these; Step 5 needs them (the router predicts at tool-call time, before the output exists).

### 5.6 Logging (JSONL, one row per request)

`run_id, policy, session_id, source, turn_idx, request_kind, prompt_len, new_tokens, output_len, tool_name, tool_output_len, tool_latency_s, t_tool_return, t_send, t_first_token, t_last_token, token_times (or inter-token gaps), routed_to, error`

Derived metrics (put them in `analysis/`, not the replayer):
- **Resume TTFT** = `t_first_token − t_tool_return`
- **TPOT** per request
- **Session JCT**
- Throughput, and later SLO attainment against configurable targets

Also snapshot each vLLM server's Prometheus `/metrics` before and after a run (prefix-cache hit and query counters, queue depth). Check the exact metric names in the pinned version.

### 5.7 Exit criteria

- Converters produce schema-valid sessions for at least the SWE-bench source.
- 50 sessions replay end to end against one plain vLLM server.
- The replayed distribution of `new_tokens` on resume requests matches the trace's tool-output length distribution (plot both).
- Prefix-cache hit rate on resume requests is near 100% of the prefix (if not, fix tokenization before moving on).

---

## 6. Step 2: Disaggregated baselines on vLLM

### 6.1 Deployment

- **P:** vLLM server on GPU 0 (e.g., port 8100). **D:** vLLM server on GPU 1 (e.g., port 8200). Same model, same `max_model_len`, prefix caching on, chunked prefill on (check the pinned version's defaults).
- Both with NixlConnector, `kv_role: "kv_both"`, and `bidirectional_kv_xfer: true`, so one deployment serves all disaggregated policies; only the router policy changes between runs.
- Distinct `VLLM_NIXL_SIDE_CHANNEL_PORT` per instance (e.g., 5600 and 5601).
- **Colocated deployment** (separate launch script, same GPU count): two independent single-GPU vLLM servers with **session-affinity** routing (each session sticks to one server so its prefix cache is reused). Use this as the equal-GPU comparison rather than one tensor-parallel server.
- Put all launch commands in `deploy/` scripts driven by one config file. Pin versions in a lockfile.

### 6.2 Router

An async HTTP proxy (e.g., FastAPI + httpx with streaming passthrough). **Before writing it, read vLLM's reference proxies in the pinned version:** the disaggregated-serving example proxy (standard P → D flow using `kv_transfer_params` with `do_remote_decode` / `do_remote_prefill`) and `disagg_proxy_multiturn.py` (stateful per-conversation params for bidirectional transfer). Reuse their request/parameter conventions exactly; don't reinvent them.

**Per-session state:** the latest `kv_transfer_params` returned by D (needed for the bidirectional pull), turn count, and the last routing decision.

**Policy interface (design this carefully; Steps 4-5 plug into it):**

```python
class Policy:
    def on_tool_call(self, session, tool_event) -> None: ...      # Step 5: predict + maybe pre-stage
    def route(self, session, request) -> RoutePlan: ...           # where this request prefills/decodes
    def on_response(self, session, request, result) -> None: ...  # update state, log
```

**Step 2 policies:**

| Policy | Turn 1 (`initial`) | Later turns (`resume`, `final`) |
|---|---|---|
| `colocated` | Session's affinity server | Same server |
| `baseline_disagg` | P (KV out), then D pulls from P | Straight to D as a normal request; D's prefix cache covers the prefix, so D prefills only the new tokens |
| `always_offload` | P, then D | P with D's cached `remote_block_ids` (P pulls the prefix from D, prefills only new tokens), then D pulls the new KV from P |

Verify for `baseline_disagg` that a plain request (no `kv_transfer_params`) sent to a `kv_both` instance is simply served locally with prefix-cache hits.

The router logs its own JSONL: per request, the policy decision, the P and D phase timestamps, and any transfer-related fields the connector exposes.

### 6.3 Correctness checks (before any timing run)

1. **Output equivalence:** for ~5 sessions with greedy decoding and EOS enabled, outputs from `colocated`, `baseline_disagg` and `always_offload` should match (or differ only in rare late tokens from numerics). A systematic mismatch means KV landed in the wrong positions.
2. **Prefix hits:** D's prefix-cache hit counters confirm resume requests reuse the prefix under `baseline_disagg`; under `always_offload`, P computes only the new tokens (check P's prefill token counts).
3. **TTL/lease:** confirm D's blocks survive the longest tool wait under load (`decoder_kv_blocks_ttl`), and that expired or failed pulls are logged, not silently recomputed. Find the connector's load-failure policy option and set it to fail loudly during debugging.

### 6.4 Exit criteria

- All three Step 2 policies run the full replay (start with 50 SWE-bench sessions) without errors.
- Resume TTFT and D's TPOT are recorded for every request.
- Results vary by less than 5% across 3 runs of the same configuration.
- One command reproduces a run: `deploy → replay → analysis`.

---

## 7. Suggested repo layout

```
traces/        schema.py, convert_swe_agent.py, convert_tracelab.py, convert_taubench.py, stats.py
replayer/      replay.py, session.py, tokens.py (chat template + token-ID building), latency.py
router/        server.py, state.py, policies/{base,colocated,baseline_disagg,always_offload}.py
deploy/        config.yaml, launch_pd.sh, launch_colocated.sh, versions.lock
analysis/      metrics.py, plots.py
runs/          (gitignored) logs per run_id, with config snapshot
```

Every run writes its full config (model, vLLM version, policy, λ, latency_scale, seed, trace file hash) next to its logs.

## 8. Out of scope for this handoff

- The predictor (Step 6) and the reactive/speculative policies (Step 5): only leave the hooks.
- The pre-staging mechanism (Step 4): don't try to pre-pull KV yet. Note for later: the plan is to send P a warm-up request containing only the prefix during the tool wait, so P pulls it from D early, then check that the pulled blocks remain in P's prefix cache for the real request. If they don't, the fallback is the same warm-up request without D's block IDs, so P recomputes the prefix during the wait.
- Cost-curve profiling (Step 3), though the replayer's closed-loop mode and logging should make it easy.

## 9. Pitfalls

- **Tokenization drift** breaks both the prefix cache and the bidirectional mode's exact-prefix assumption. Token IDs everywhere; never round-trip through text if avoidable.
- **`ignore_eos`** generations can be repetitive. That's fine for systems measurement, since lengths match the trace, but don't use them for quality claims.
- **Long contexts:** SWE-bench sessions can exceed 32k tokens. Filter, and report what was filtered.
- **Silent prefix-cache misses** look like "disaggregation is slow." Always check hit counters.
- **vLLM disaggregation is marked experimental** and its APIs change between versions. Pin the version and read the pinned version's docs and examples, not `latest`.
- **GPU budget:** the Great Lakes shared account caps running GPU-hours. Debug on a tiny model; save the 8B model for real runs.
