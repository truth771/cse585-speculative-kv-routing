# CSE 585 Speculative Routing: Implementation Plan

Nov 26, 2026 · @Ruthesh

## Summary

We add tool-output length prediction and prefix-KV pre-staging to a 1-prefill + 1-decode vLLM deployment, with results in the Dec 17 final report. The route at tool return always uses the real output length. The predictor only decides whether to copy the session's prefix KV to the prefill GPU during the tool wait, so a wrong prediction costs bandwidth, never correctness.

The must-ship result is oracle-speculative vs. reactive vs. baseline disaggregation on SWE-bench traces, on real vLLM. Heuristic and learned predictors, cross-workload tests and GPU-hour comparisons build on top of that.

Two gates protect the schedule. By Dec 2, measured cost curves must show a win region worth chasing. By Dec 7, the oracle must beat reactive routing end to end. If either fails, switch to the fallbacks under Risks.

## System design

The router is the main new component. Everything else is stock vLLM; it only needs a code change if P doesn't keep the early-pulled prefix in its cache.

&#91;embedded content: system architecture · router and 2 vLLM instances linked by NIXL\]

Highlighted parts are what we build; the rest is stock vLLM disaggregation. One session moves through it like this:

1. Turn 1: the prompt prefills on P and its KV moves to D, as in standard disaggregation.
2. D decodes until the agent emits a tool call. The router sees the tool name and arguments.
3. During the tool wait the predictor runs. If it predicts long and the wait covers the transfer, P pulls the prefix KV from D over NIXL.
4. The tool returns with its real length. Short: prefill on D. Long: prefill on P, then D pulls only the new KV.
5. D resumes decoding with the full context.

## Implementation steps

Every step ends in something runnable and an exit check. Steps 1, 2 and 6 can run in parallel on separate tracks.

### Step 0: Lock the setup (1 day)

- **Model:** one 7-8B GQA model, such as Llama-3.1-8B-Instruct or Qwen2.5-7B-Instruct, with a 32k context. For Llama-3.1-8B in fp16, KV is about 128 KiB per token (32 layers × 8 KV heads × 128 dims × 2 for K and V × 2 bytes), so a 20k-token prefix is about 2.5 GiB to move.
- **Hardware:** at least 2 GPUs on one node (1 P, 1 D); 3 GPUs if you want a 1P:2D point. Write down the interconnect (NVLink or PCIe), since it sets transfer cost.
- **Versions:** pin one vLLM release that includes NixlConnector's bidirectional KV transfer. No upgrades mid-project.
- **SLOs:** define resume TTFT (tool return to first token) and TPOT targets from unloaded baseline runs, for example 2× the unloaded p50.
- **Exit:** a shared config file and a one-paragraph setup note everyone runs from.

### Step 1: Trace pipeline and replayer

- Convert SWE-bench agent trajectories (public SWE-agent or OpenHands runs) and TraceLab data into one schema per session: system prompt, then turns of {assistant output length, tool name, tool args, tool output text, tool latency}.
- Tool latency is the slack window, so it drives every result. Use recorded latency where it exists; otherwise fit a per-tool distribution and sweep it later.
- The replayer starts sessions with Poisson arrivals. Within a session it loops: generate (max\_tokens = recorded length, ignore\_eos on), sleep the tool latency, append the tool output, repeat.
- Append the tokens the model actually generated, not the recorded assistant text. Otherwise every turn misses the prefix cache and both baselines look artificially bad. Send token IDs directly to avoid retokenization drift.
- Log per call: tool return time, first-token time, per-token timestamps, route chosen, staged or not, bytes moved.
- **Exit:** 50 sessions replay against one plain vLLM instance, and the replayed tool-output length distribution matches the trace.

### Step 2: Disaggregated baselines on vLLM

- Stand up 1P + 1D with vLLM's NixlConnector, with bidirectional KV transfer (bidirectional\_kv\_xfer) enabled on both instances. Put your own router in front, starting from vLLM's disaggregated-serving proxies, including the multi-turn one (disagg\_proxy\_multiturn.py).
- **Baseline disaggregation:** turn 1 prefills on P and its KV moves to D. Every later tool output prefills on D against the cached prefix, with chunked prefill on.
- **Always-offload:** every tool output prefills on P, which pulls the prefix KV from D after the tool returns (on the critical path). This is vLLM's stock bidirectional multi-turn mode.
- **Exit:** both run the full replay, and resume TTFT and D's TPOT vary less than 5% across 3 runs.

### Step 3: Profile the cost curves (gate 1, Dec 2)

This step replaces the simulator assumptions that made the Vidur results unstable with measured numbers.

- **Interference:** on D with 8, 16 and 32 concurrent decodes, inject appends of 256 to 16k tokens. Measure TPOT inflation and the append's own TTFT.
- **Transfer:** prefix KV move time for 2k to 32k tokens, in both directions, through the connector you will use.
- **Offload prefill:** time for P to prefill L new tokens with a prefix hit, plus the time to send the new KV back to D.
- **Slack:** per-tool CDF of tool latency from the traces.
- From these, fit L\*, the output length where offloading beats inline prefill, and map the win region: speculation beats reactive only when the tool wait covers the prefix transfer and the output exceeds L\*.
- **Exit:** a win-region plot (tool latency × output length, shaded by expected gain, with trace density overlaid) and a written go/no-go.

### Step 4: KV pre-staging (the hard part)

The mechanism must copy a session's prefix KV from D to P during the tool wait, let P prefill only the new tool output, then return only the new KV to D.

- **Recommended path, early NIXL pull:** vLLM's bidirectional mode already lets P pull a session's KV from D over RDMA, but only when a request reaches P. To pre-stage, the router sends P a warm-up request during the tool wait: the session prefix, max\_tokens = 1, with D's cached remote\_block\_ids. P pulls the prefix early. When the tool returns, the real request (prefix + tool output) should hit P's prefix cache, so P prefills only the new tokens and D pulls just the new KV.
- **Verify first:** the blocks P pulled must stay in its prefix cache after the warm-up finishes and be reused by the next request. If they are freed or not reused, a small vLLM change is needed, or use the fallback.
- **Fallback, recompute on P:** send the same warm-up request without D's block IDs, so P recomputes the prefix during the tool wait instead of pulling it. It needs no connector work and doubles as an ablation (transfer vs. recompute).
- **Cancel path:** if the real output is short, drop the staged copy and count its bytes as wasted. Keep staged blocks on P evictable so mispredictions cannot starve real prefills.
- **Check hits:** read P's prefix-cache hit counters on every resume. A silent miss becomes a full recompute and hides the effect.
- **Exit:** for a long append, staged resume TTFT is close to P's prefill time alone, while reactive pays the transfer on top.

### Step 5: Router and cost model (gate 2, Dec 7)

- Two hooks in the proxy: on tool call (predict, then decide whether to stage) and on tool return (route on the real length).
- **At tool return:** output ≥ L\* and staged → prefill on P. Output ≥ L\* and not staged → reactive choice between offload with transfer on the critical path and inline, whichever the cost model prefers. Output < L\* → inline on D, cancelling any staged copy.
- **Staging rule:** stage when the expected gain beats the expected waste, the predicted tool wait covers the transfer, and P's queue is under a cap:

```latex
p_{\text{long}} \cdot \Delta_{\text{offload}} > (1 - p_{\text{long}}) \cdot C_{\text{waste}}, \qquad \hat{t}_{\text{tool}} \ge \alpha \cdot T_{\text{xfer}}(\text{prefix})
```

- Fit the gain, waste and transfer terms from the Step 3 curves. α below 1 allows partly hidden transfers.
- Implement four policies on the same hooks: reactive, oracle-speculative (predictor returns the true length), heuristic-speculative and learned-speculative.
- **Exit:** oracle beats reactive on resume-TTFT SLO attainment in the full SWE-bench replay.

### Step 6: Predictor (offline first, in parallel)

- **Tier 0, argument caps:** parse view ranges, head -n, grep -m, result limits and the agent scaffold's own truncation limits. A cap below L\* means short with certainty, which handles cold start.
- **Tier 1, per-tool history:** online counts of P(long | tool), plus recent output lengths for the same tool in this session.
- **Tier 2, classifier:** gradient-boosted trees or logistic regression over tool name, command verb (cat, grep, find, pytest, git diff), path extension, numeric args, turn index, prefix length and recent session lengths. Inference must stay under 1 ms.
- **Gating:** no cap and too little history → do not stage. Track rolling staging precision per tool and turn staging off for a tool when it drops below a threshold, until it recovers.
- **Generalization:** train on SWE-bench and test on TraceLab, and the reverse. Hold out a third workload (tau-bench, per the proposal) entirely.
- **Exit:** precision and recall at L\* per workload, plus a precision-recall curve.

### Step 7: Run the experiments

Run the matrix under Experiments. Script everything from the config so any figure can be regenerated with one command.

### Step 8: Write the report

Draft related work and design during Step 7. Final figures go in by Dec 15, leaving two days to edit.

## Experiments

Six policies run on the same replayer, hardware and SLOs. The oracle bounds what any predictor can gain, and always-offload shows the cost of moving KV with no hiding.

| Policy | Where tool output prefills | Prefix KV pre-staged? | Purpose |
| --- | --- | --- | --- |
| Baseline disaggregation | Always on D | No | Main baseline (DistServe-style) |
| Always-offload | Always on P | No, moved after return | vLLM's stock multi-turn mode; transfer always on the critical path |
| Reactive | By real length | No, moved after return | Strongest no-prediction baseline |
| Heuristic-speculative | By real length | Tiers 0-1 decide | Cheap predictor |
| Learned-speculative | By real length | Tiers 0-2 decide | Full system |
| Oracle-speculative | By real length | True length decides | Upper bound on prediction |

**Sweeps**

- **Load:** session arrival rate from light to past saturation. Report the highest rate that meets 90% SLO attainment (goodput).
- **Tool latency:** scale recorded waits by 0.25×, 0.5×, 1×, 2× and 4×. This traces where speculation stops paying, the map the proposal promises.
- **Predictor quality:** add noise to the oracle to plot gain against precision and recall.
- **Prefix length:** bucket results by session prefix length (under 8k, 8-16k, over 16k).
- **P:D ratio:** 1:1 vs. 1:2 for the GPU-hours comparison, if a third GPU is available.

**Metrics**

- Resume TTFT SLO attainment (tool return to first token) and TPOT SLO attainment for decodes sharing D.
- Session job completion time, p50 and p99.
- GPU-hours per completed session at equal SLO attainment.
- Predictor precision and recall at L\*.
- Wasted-transfer rate: staged bytes never used, divided by all staged bytes.

**Figures the report needs**

1. Win-region map from Step 3.
2. SLO attainment vs. load, all six policies, SWE-bench.
3. Gain vs. tool-latency scale.
4. Predictor precision-recall and wasted-transfer rate per workload.
5. Cross-workload and held-out results.

## Timeline and work split

Three tracks run in parallel from Nov 27 and join at the Dec 7 gate, leaving Dec 8-17 for experiments and writing.

&#91;embedded content: timeline · 8 steps, 2 gates, Nov 26 to Dec 17\]

The predictor (Step 6) is built offline from traces, so it never waits on the serving work.

| Track | Steps | Owns |
| --- | --- | --- |
| A: Serving and KV | 2, 4 | vLLM P/D setup with NIXL bidirectional transfer, pre-staging, prefix-hit checks |
| B: Traces and predictor | 1, 6 | Trace conversion, replayer, predictor tiers, cross-workload splits |
| C: Profiling and evaluation | 3, 5, 7 | Cost curves and L\*, router cost model, experiment scripts, figures |

Put one person on each track. Everyone writes the report, starting Dec 12.

## Risks and fallbacks

The biggest risk is Step 4. vLLM can pull KV from decode to prefill, but only when a request arrives. Pulling it early, during the tool wait, is unproven, so plan the fallback before you need it.

| Risk | Early signal | Fallback |
| --- | --- | --- |
| D-to-P pre-staging is slow or cannot be built in time | Step 3 transfer time exceeds the typical tool wait; Step 4 unfinished by Dec 6 | Recompute the prefix on P during the wait, or stage only for tools with long waits (test runs, builds) |
| Win region covers little of the trace | Step 3 map shows few calls past L\* with enough slack | Make the map the main result: where prediction pays and where reactive is enough |
| vLLM prototype not working end to end by Dec 7 | Gate 2 missed | Calibrated simulator using the measured Step 3 curves, plus vLLM microbenchmarks as validation |
| Traces lack tool latencies | Schema conversion in Step 1 | Per-tool latency model, with the 0.25× to 4× sweep as the robustness check |
| Silent prefix-cache misses | Hit counters below 100% on staged resumes | Check block size alignment and token IDs; fix before any timing run |
| Not enough GPUs | Cluster queue waits | Stay at 1P + 1D, cap context at 16k, cut the P:D ratio sweep |
| vLLM API changes | Upstream release mid-project | Pinned version from Step 0 |
