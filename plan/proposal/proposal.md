# Speculative Routing of Tool-Call Output for Disaggregated Agentic Serving

**CSE 585 Project Proposal**  

**Authors:** Ruthesh Thavamani ([truthesh@umich.edu](mailto:truthesh@umich.edu)), Eric Zhao ([erzhao@umich.edu](mailto:erzhao@umich.edu)), Hang Yeung ([yeungh@umich.edu](mailto:yeungh@umich.edu))

---

## Motivation

Agentic sessions interleave LLM turns with tool calls, appending each tool result to the context. Tool results are bimodal: a validation check returns a few tokens that fit in a decode step, while a search or file read returns thousands that resemble a full prefill. Long tool outputs can create the same resource conflicts as co-located prefill and decode, creating an opportunity to route long appends more effectively. When a tool returns, its output length is immediately known, so a natural approach is to wait for the result and then route by its size, keeping short appends on the decode instance that holds the session prefix and offloading long ones to a prefill instance.

This reactive approach never mispredicts, but routing cannot begin until the result exists, so for a long append the prefix-KV transfer lands on the critical path. Workload studies of production coding agents show why this case matters, finding that tool outputs are diverse and heavy-tailed in length [4]. There is an opportunity for a better routing system.

---

## Key Idea

We predict each tool call's return length during the tool wait and route the resume computation by size. A predicted short result stays inline on the decode instance, while a predicted long result is offloaded to a prefill-specialized instance, with the session's prefix KV transferred while the tool is still running. A wrong prediction costs little. If a long result is missed, we route it reactively as the baseline would. If a short result is predicted long, we cancel the transfer and lose only idle bandwidth.

The realized length is free to read the instant the tool returns, so routing reactively once the result arrives is the natural baseline. Prediction pays only because offloading needs the prefill instance to already hold the session's large cached prefix KV, whose transfer dominates the long path. Predicting "long" while the tool still runs lets us pre-stage that KV during the wait.

---

## Contributions

1. **A lightweight predictor** that classifies a pending tool call as short or long before it returns, from tool identity, arguments, and per-tool historical length.

2. **A cost-aware router** that chooses whether to pre-transfer the prefix KV to process the tool output on a prefill machine.

3. **An evaluation** on prefill/decode-disaggregation simulation and vLLM prototype if promising, including unseen workloads.

---

## Related Work

Prior work relies on foundational approaches such as Continuum (KV TTL) [3] for KV cache lifecycle management, DistServe [5] and Mooncake [7] for disaggregation, and Sarathi-Serve [6] for chunked prefill. LAPS [1] disaggregates long vs. short prefill pools, which is driven by a predicted length. PackServe [2] motivates the decode-starvation cost and supplies a colocated baseline. TraceLab [4] characterizes the heavy-tailed tool-call length distribution of our predictor targets. None predicts tool-result length to pre-stage the prefix KV during the wait, or maps where doing so beats routing reactively after the result returns.

---

## Building It

1. **Predictor:** Argument-derived length caps when available (read limits, result caps, ranges) to address cold starts. Then, per-tool empirical length and a small classifier over tool name, arguments, and recent session lengths for tool calls with extensive history. These all run off the critical path during the tool wait. Calls with neither a usable argument cap nor enough history route reactively until history accumulates, while tools whose predictions stop paying off drop back to reactive until their calibration recovers.

2. **Router:** At dispatch, weigh offload benefit (interference avoided) against cost (prefix-KV transfer + prefill queueing), and pre-stage the prefix KV when confidence and wait slack allow. Mispredictions fall back to inline, costing wasted transfer, never correctness.

---

## Evaluation

\* **Workloads:** SWE-bench and tau-bench. We replay recorded traces of these agents through the simulator (per-call output lengths and latencies) and validate a subset on a vLLM prototype if promising. We train on one benchmark and test on the other, and hold out a third agent workload entirely.

\* **Experiments:** Full-disaggregation, reactive routing based on output size, and output size prediction.

\* **Metrics:** TPOT/TTFT SLO attainment, job completion time, GPU-hours, predictor precision/recall, and wasted-transfer rate.

\* **Success:** Ideally, predict-and-pre-stage cuts SLO violations versus full-disaggregation at equal or lower GPU cost.

---

## References

\* **[1]** She et al. "LAPS: A Length-Aware-Prefill LLM Serving System." MLSys 2026. arXiv:2601.11589.

\* **[2]** "PackServe: SLO-Aware Request Scheduling for Agentic LLM Serving at Scale." arXiv:2609.33224.

\* **[3]** Li et al. "Continuum: Efficient and Robust Multi-Turn LLM Agent Scheduling with KV Cache Time-to-Live." arXiv:2511.02230.

\* **[4]** Zhu et al. "TraceLab: Characterizing Coding Agent Workloads for LLM Serving." arXiv:2606.30560.

\* **[5]** Zhong et al. "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving." OSDI 2024. arXiv:2401.09670.

\* **[6]** Agrawal et al. "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve." OSDI 2024. arXiv:2403.02310.

\* **[7]** Qin et al. "Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving." FAST 2025. arXiv:2407.00079.