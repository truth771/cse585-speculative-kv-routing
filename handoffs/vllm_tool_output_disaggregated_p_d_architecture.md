# vLLM Disaggregated Prefill/Decode: Tool Output Routing & Default Behavior

## 1. Executive Summary

In vLLM, **there is no autonomous, internal routing of tool execution or tool output across GPU workers**. vLLM is an inference engine, not an agent runtime.

When running with **Prefill/Decode (P/D) Disaggregation**:
1. **Tool Invocation Turn (Decode Phase):** A decode worker generates tool-call tokens. The proxy/frontend translates these tokens into OpenAI-compatible `tool_calls` payloads and sends `finish_reason: "tool_calls"` to the external client. The request lifecycle terminates immediately on the server.
2. **Tool Execution:** The external client or agent framework (e.g., LangChain, AutoGen, custom code) executes the tool function outside vLLM.
3. **Tool Output Turn (Prefill Phase):** The client sends a **new, stateless HTTP POST request** containing the appended `{"role": "tool", "content": ...}` message.
4. **Disaggregated Dispatch:** The proxy handles this as a brand-new turn, routing prompt evaluation to a prefill worker and streaming the generated KV blocks to a decode worker for the subsequent assistant response.

---

## 2. End-to-End Architectural Flow

```
+-----------------------------------------------------------------------------------------+
|                                    Client / Agent Loop                                  |
+--------+-----------------------------------------------------------------------^--------+
         |                                                                       |
         | 1. HTTP Request (Initial prompt or Tool Output)                       | 5. Output Stream
         v                                                                       |    (or finish: tool_calls)
+--------+-----------------------------------------------------------------------+--------+
|                                  Frontend / Gateway Router                              |
|                 (Proxy / Load Balancer, Tokenizer, Chat Template Parser)                |
+--------+-----------------------------------------------------------------------+--------+
         |                                                                       |
         | 2. Dispatch Prefill Tokens                                            | 4. Dispatch Decode Task
         v                                                                       v
+--------+--------------------+                         +------------------------+--------+
|      Prefill Worker         |                         |       Decode Worker             |
|   (Compute-Bound Nodes)     |                         |  (Memory-Bandwidth Bound Nodes) |
|                             |                         |                                 |
| - Computes KV Cache         |   3. KV Cache Transfer  | - Receives KV Cache             |
| - Prefix Cache Check (Hits) +------------------------>+ - Autoregressively Generates    |
|                             |   (RDMA / NCCL / Shared)|   Tokens (Emits Tool Call or    |
+-----------------------------+         Tier)           |   Final Assistant Text)         |
                                                        +---------------------------------+
```

---

## 3. Detailed Stage-by-Stage Breakdown

### Stage 1: Tool Call Generation (Decode Node)
* **Generation & Termination:** When a decode instance emits stop tokens or structured JSON/XML matching the active tool parser (`--tool-call-parser`), generation halts.
* **De-rendering:** The API router parses the raw tokens into standard JSON:
  ```json
  {
    "id": "chatcmpl-123",
    "choices": [
      {
        "finish_reason": "tool_calls",
        "message": {
          "role": "assistant",
          "tool_calls": [
            {
              "id": "call_abc123",
              "type": "function",
              "function": {
                "name": "get_weather",
                "arguments": "{\"location\": \"Detroit, MI\"}"
              }
            }
          ]
        }
      }
    ]
  }
  ```
* **Memory Release:** Once the response is sent to the client, the decode engine frees the active batch slot.

### Stage 2: External Client Execution
* vLLM remains completely agnostic to the tool's runtime environment, latency, or execution success.
* Execution happens strictly on the client/orchestration side.

### Stage 3: Tool Output Submission (New Turn)
The client posts back the conversation history appending the tool role:
```json
{
  "model": "meta-llama/Llama-3.1-70B-Instruct",
  "messages": [
    {"role": "user", "content": "What's the weather in Detroit?"},
    {"role": "assistant", "tool_calls": [{"id": "call_abc123", "type": "function", "function": {"name": "get_weather", "arguments": "{\"location\": \"Detroit, MI\"}"}}]},
    {"role": "tool", "tool_call_id": "call_abc123", "content": "{\"temperature\": \"38F\", \"condition\": \"Partly Cloudy\"}"}
  ]
}
```

### Stage 4: Prefill, Cache Transfer, and Resumed Decode
* **Tokenization:** The proxy uses the model's Jinja chat template to convert the multi-turn exchange into a raw sequence of token IDs.
* **Prefill Execution:**
  * **Default (Without Distributed Cache):** The prefill worker recomputes the entire prompt from scratch (system prompt + user query + assistant call + tool result).
  * **With Distributed Cache (Mooncake / LMCache):** The prefill worker identifies the shared prefix hash, loads the cached KV blocks for the previous turns, and only computes the KV states for the **delta** (the new tool message).
* **KV Transfer to Decode:** The computed KV blocks are transferred via the designated connector (e.g., NIXL, LMCache connector, Mooncake store) using RDMA/RoCE.
* **Resumed Decoding:** The decode instance loads the KV cache directly into GPU VRAM and begins emitting the final natural language answer.

---

## 4. Default vs. Optimized Configuration Matrix

| Aspect | Default Out-of-the-Box Behavior | Optimized / Production Setup |
| :--- | :--- | :--- |
| **Tool Execution** | External; client handles API/tool execution. | External (agent frameworks like LangGraph, AutoGen, Semantic Kernel). |
| **API State** | Stateless HTTP (`/v1/chat/completions`). | Stateless HTTP with session stickiness at the router/gateway level. |
| **Turn Context** | Full context re-prefilled from token 0. | **Prefix Caching** enabled (`--enable-prefix-caching`) across workers. |
| **Cross-Node KV Sharing** | Ephemeral point-to-point transfer per request. | Hierarchical KV pool (e.g., **Mooncake**, **LMCache**). |
| **Transfer Mechanism** | Pull/Push over standard RDMA/P2P (`NixlConnector`). | Unified memory RDMA fabric with direct GPU memory peering. |

---

## 5. Critical Caveat: Chat Template Drift

When passing tool results back into vLLM:
* **The Token Exactness Requirement:** Prefix caching relies on identical token hashes. If the client library formats the assistant message or tool output slightly differently than how the model generated it (e.g., adding a trailing space, altering whitespace in JSON, omitting reasoning tags `<thought>...</thought>`), the token hash fails to match.
* **Result:** A single changed token invalidates the entire cached sequence downstream, causing the prefill worker to recompute the entire prompt from token 0, significantly spiking Time-To-First-Token (TTFT).

---

## 6. Official Links & Documentation

To verify implementation details and track changes across vLLM releases:

* **vLLM Disaggregated Prefilling Documentation:**  
  [https://docs.vllm.ai/en/latest/features/disagg_prefill/](https://docs.vllm.ai/en/latest/features/disagg_prefill/)
* **vLLM Tool Calling & Auto Tool Choice:**  
  [https://docs.vllm.ai/en/latest/features/tool_calling/](https://docs.vllm.ai/en/latest/features/tool_calling/)
* **LMCache Documentation (Disaggregated Prefill Integration):**  
  [https://docs.lmcache.ai/mp/disaggregated_prefill.html](https://docs.lmcache.ai/mp/disaggregated_prefill.html)
* **Mooncake Architecture & vLLM Integration:**  
  [https://github.com/kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake)
* **Modular LLM Inference Handbook (Prefill-Decode Disaggregation):**  
  [https://github.com/modular/llm-inference-handbook/blob/main/docs/inference-optimization/prefill-decode-disaggregation.md](https://github.com/modular/llm-inference-handbook/blob/main/docs/inference-optimization/prefill-decode-disaggregation.md)