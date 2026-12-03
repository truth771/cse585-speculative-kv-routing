# 01 Math model: when tool-output routing pays

This plan defines the analytic cost model for resuming an agent session after a tool call on a disaggregated P/D deployment. The model argues three claims:

- Both static policies lose, in different regions of append length.
- Routing on the actual length (`reactive`) still pays the prefix KV transfer on the critical path.
- Predicting long tool outputs and staging KV during the tool wait closes part of that gap.

The model also says where these claims fail. The problem, global decisions and interfaces are in [00_master_plan.md](00_master_plan.md). The analysis follows the structure of NanoFlow §3 ([nanoflow/nanoflow.md](nanoflow/nanoflow.md)).

This plan produces the following for other workstreams:

| Output | Consumer | Section |
|---|---|---|
| Cost equations | 03, 04 | [2 Cost model](#2-cost-model) |
| Projected benefits and gate predictions | 04 | [3.3 Projected benefits](#33-projected-benefits-at-the-experiment-point), [3.4 Gate predictions](#34-gate-predictions) |
| Parameters that must be measured | 04 | [4 Validation](#4-validation-against-measurements) |
| Offload thresholds $L^*_0(b)$ and $L^*(b, m)$ | 03 | [7.1 Offload thresholds](#71-offload-thresholds) |
| Staging condition and waste ratio | 03 | [7.2 Staging condition](#72-staging-condition) |
| Required predictor precision and recall | 03 | [7.3 Required precision and recall](#73-required-precision-and-recall) |
| Predicted win region | 03, 04 | [7.4 Win region](#74-win-region) |

Measurement procedures belong to [04_benchmarking.md](04_benchmarking.md). Policy definitions belong to [03_policies.md](03_policies.md). Trace capture belongs to [02_agent_traces.md](02_agent_traces.md).

## Components

```mermaid
flowchart LR
    HF[(Model config.json)] --> K[constants.py]
    HW[(Spec sheets)] --> K
    TL[(TraceLab v0.0.1)] --> W[workload.py]
    PT[(Project traces, 02)] --> W
    MB[(Microbenchmarks, 04:<br/>A40 and 4090)] --> CAL[calibrate.py]
    K --> CAL
    C[cost.py] --- CAL
    C --- RG[regimes.py]
    C --- G[gap.py]
    C --- WR[winregion.py]
    K --> RG
    CAL -->|params| RG
    CAL -->|params| G
    CAL -->|params| WR
    W -->|resumes| RG
    W -->|resumes| G
    W -->|resumes| WR
    RG --> TH[(thresholds.yaml)]
    TH --> P03[Policies, 03]
    EX[(Experiment results, 04)] --> G
```

| Component | Owns | Interacts with |
|---|---|---|
| `constants.py` | Model and hardware constants, such as κ, $P_m$, $S_w$, $a$ and the spec-sheet rows | Feeds every analysis |
| `cost.py` | The equations in §2, as pure functions of a parameter set. It has no I/O. | Imported by every other script |
| `workload.py` | Turning TraceLab and project traces into per-resume records, truncated to the replay context | Feeds the regime, gap and win-region analyses |
| `calibrate.py` | Fitting cost parameters to measurements at each hardware point, and checking them on held-out points | Reads plan 04's CSVs and writes parameter files |
| `regimes.py` | Classification ratios, heatmaps, projections, the thresholds and the staging constants | Writes `thresholds.yaml` for plan 03 |
| `gap.py` | The oracle bound, per-policy gap, and precision and recall sweeps | Reads plan 04's experiment results for the end-to-end check |
| `winregion.py` | The win region over tool wait × append length | Uses resumes for the density overlay |

## 1 Key factors

One resume is the request that follows a tool return. Its cost depends on hardware, model, serving configuration, the workload, and the routing decision.

### 1.1 Notation

| Symbol | Meaning | Source |
|---|---|---|
| **Hardware** | | |
| $F$ | Peak dense BF16 FLOP/s of one instance | Spec sheet |
| $\eta_P, \eta_D$ | Fraction of $F$ achieved by prefill on P and by mixed batches on D | Fit |
| $B_{mem}$ | Memory bandwidth of one instance (bytes/s) | Spec sheet, then fit |
| $B_x$ | Effective P–D link bandwidth, per direction (bytes/s) | Measured (04) |
| $\tau_x$ | Fixed cost per KV transfer, such as the handshake, descriptors and notification | Measured (04) |
| $T_{ovh}$ | Fixed cost per engine iteration, such as launches, scheduling and sampling | Fit |
| **Model** | | |
| $P_m$ | Parameters touched per token, including the LM head. Dense FLOPs per token are $2P_m$. | `config.json` |
| $S_w$ | Weight bytes read per iteration | `config.json` |
| $N_{kv}$ | Number of layers that hold KV (every layer in a dense model) | `config.json` |
| $H_q, H_{kv}, d_h, s$ | Query heads, KV heads, head dimension and bytes per element | `config.json` |
| $\kappa$ | KV bytes per token: $2 N_{kv} H_{kv} d_h s$ | Derived |
| $\sigma$ | Fixed recurrent state per sequence. It is 0 for dense models and appears only in the hybrid comparison row. | Derived |
| $a$ | Attention FLOPs per query–key pair: $4 N_{kv} H_q d_h$ | Derived |
| **Serving** | | |
| $C$ | Chunked-prefill token budget per iteration (`max-num-batched-tokens`, 2048) | [`deploy/config.yaml`](../deploy/config.yaml) |
| $X_{max}$ | Replay context: vLLM's default max model length, 40,960 tokens | [00_master_plan.md](00_master_plan.md) |
| $\beta$ | KV block size in tokens | Pinned vLLM startup log (04) |
| $\theta_r$ | `kv_recompute_threshold`: below this many missing tokens P recomputes rather than pulls (64) | [`deploy/config.yaml`](../deploy/config.yaml) |
| $K_P, K_D$ | KV capacity of P and of D in tokens | Startup log (04) |
| $T_{rt}$ | Extra proxy and HTTP time of the two-hop offload path | Measured (04) |
| $Q_P$ | Queueing delay at P | Model (§2.6) or replay logs |
| $\epsilon_x$ | Fractional slowdown of D's iterations while a NIXL transfer reads or writes D's memory | Measured (04) |
| **Workload, per resume $i$** | | |
| $L_i$ | Append tokens: the tool output plus its chat-template wrapper | Traces |
| $W_i$ | Tool wait: from the end of the tool call to the tool return | Traces |
| $X_i$ | Session context held by D at the tool call | Traces |
| $d_i$ | Tokens of the next assistant output | Traces |
| $b_i$ | Other sequences decoding on D at the resume (the victims) | Replay logs or §8 |
| $\bar X$ | Mean context length of the victims | Replay logs or §8 |
| $H_i$ | Length of this session's valid prefix held by P | State in §2.3 |
| $M_i$ | Tokens P is missing: $X_i - H_i$ | State in §2.3 |
| **Decision and cost** | | |
| $r_i \in \{in, off\}$ | Route: inline on D, or offload to P | Policy (03) |
| $z_i \in \{0,1\}$ | Whether the prefix was staged on P during the wait | Policy (03) |
| $p_i$ | Predicted probability that $L_i \ge L^*_0$ | Predictor (03) |
| $t_{pred}$ | Time from the tool call until staging can start | Predictor (03) |
| $\lambda$ | Weight of victim delay relative to resume delay | Evaluation choice (§2.6) |
| $J_i$ | Cost of resume $i$ (§2.6) | Model |

### 1.2 Experiment point: Qwen3-1.7B on an A40

The experiment point is `Qwen/Qwen3-1.7B` on one A40 per instance, with P and D joined by PCIe Gen4. The values below come from the model's [`config.json`](https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/config.json). `constants.py` rereads them at the revision pinned in [`deploy/versions.lock`](../deploy/versions.lock).

- The model is dense, with 28 layers. Every layer holds KV, so $N_{kv} = 28$.
- Attention has 16 query heads, 8 KV heads and `head_dim` 128. Weights are BF16, so $s = 2$.
- `hidden_size` is 2,048, `intermediate_size` is 6,144 and `vocab_size` is 151,936. Word embeddings are tied.
- `max_position_embeddings` is 40,960, and `rope_scaling` is null.

$$\kappa = 2 \cdot 28 \cdot 8 \cdot 128 \cdot 2 = 114{,}688\ \text{bytes/token} = 112\ \text{KiB/token}$$

$$a = 4 \cdot 28 \cdot 16 \cdot 128 = 229{,}376\ \text{FLOPs per query–key pair}$$

The model is dense, so $\sigma = 0$.

**Parameters.** Each layer has 12.6M attention parameters and 37.7M MLP parameters, so 28 layers hold 1.409B. The tied 151,936 × 2,048 matrix adds 311M as the LM head. This gives $P_m \approx 1.72\text{B}$ and $S_w \approx 3.44$ GB. This is our count from config shapes; `constants.py` checks it against the safetensors header.

**Attention outweighs dense compute at long context.** At a 16k-token prefix, a prefill token costs $a \cdot 16{,}384 = 3.76$ GFLOPs of attention, against $2P_m = 3.44$ GFLOPs of dense compute. So $L_{free}$ (§2.1) and every prefill time include the attention term.

**Block size.** β is the block size that the pinned vLLM reports in its startup log. For a dense model it is vLLM's default. The model reads β from plan 04's record and assumes no value.

**KV capacity.** An A40 has 48 GB. At `gpu-memory-utilization` 0.90 and after 3.44 GB of weights, about 40 GB remains, so $K_P = K_D \approx 350\text{k}$ tokens before activation overhead. That is about 8 sessions at the full 40,960-token context, or about 21 sessions at 16k. The startup log gives the exact value.

**Context bound.** The replayer keeps each session's context within $X_{max} = 40{,}960$ tokens. So $X_i + L_i < 40{,}960$, and both $M_i$ and $L_i$ are below 40,960.

### 1.3 Comparison points

The comparison points show the regime structure beyond the experiment point. The values in the table are spec-sheet rooflines with $\eta = 1$, not measurements.

- $P_m$ counts the layers plus the LM head, from config shapes. A tied embedding counts once. Embedding lookups are not counted.
- Link bandwidths are theoretical per-direction values: PCIe Gen4 x16 (32 GB/s), A100 NVLink (300 GB/s), H100 NVLink (450 GB/s), and one 400 Gb/s RDMA NIC per GPU (50 GB/s).
- $T_x$(32k) is $\kappa \cdot 32{,}768 / B_x$ with $\tau_x = 0$.
- Γ is defined in §3.1. It uses dense FLOPs only. At long prefixes, recomputing a token also costs attention, so the effective ratio is lower still.
- Values are per GPU. For tensor parallelism of degree N, $F$, $B_{mem}$ and $B_x$ all scale by N. Γ does not change, and absolute times divide by N.

| Model | Shape | $P_m$ | κ | Hardware, link | $S_w/B_{mem}$ (ms) | $2P_m/F$ (µs/token) | $\kappa/B_x$ (µs/token) | Γ | $T_x$(32k) |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 28 L, 16 Q, 8 KV, 128, h 1024, i 3072, tied | 0.60B | 112 KiB | A40, PCIe Gen4 | 1.7 | 8.0 | 3.6 | 0.45 | 117 ms |
| **Qwen3-1.7B** | 28 L, 16 Q, 8 KV, 128, h 2048, i 6144, tied | 1.72B | 112 KiB | **A40, PCIe Gen4** | 4.9 | 23.0 | 3.6 | 0.16 | 117 ms |
| Qwen3-1.7B | as above | 1.72B | 112 KiB | RTX 4090, no link | 3.4 | 20.8 | n/a | n/a | n/a |
| Qwen3-4B | 36 L, 32 Q, 8 KV, 128, h 2560, i 9728, tied | 4.02B | 144 KiB | A40, PCIe Gen4 | 11.6 | 53.7 | 4.6 | 0.086 | 151 ms |
| Qwen3-8B | 36 L, 32 Q, 8 KV, 128, h 4096, i 12288, untied | 7.57B | 144 KiB | A40, PCIe Gen4 | 21.7 | 101 | 4.6 | 0.046 | 151 ms |
| Qwen3.5-0.8B | Hybrid: 6 full-attention layers, 2 KV, 256 | 0.75B | 12 KiB | A40, PCIe Gen4 | 2.2 | 10.0 | 0.38 | 0.038 | 13 ms |
| Llama-3.1-8B | 32 L, 32 Q, 8 KV, 128, h 4096, i 14336, untied | 7.50B | 128 KiB | A100, NVLink | 7.5 | 48 | 0.44 | 0.0091 | 14 ms |
| Llama-3.1-8B | as above | 7.50B | 128 KiB | H100, RDMA 400G | 4.5 | 15 | 2.6 | 0.17 | 86 ms |
| Llama-3.1-70B | 80 L, 64 Q, 8 KV, 128, h 8192, i 28672, untied | 69.5B | 320 KiB | H100, NVLink | 41 | 141 | 0.73 | 0.0052 | 24 ms |
| Llama-3.1-70B | as above | 69.5B | 320 KiB | H100, RDMA 400G | 41 | 141 | 6.6 | 0.047 | 215 ms |

Qwen3.5-0.8B is the small-KV example. Only its 6 full-attention layers hold KV. It also keeps a fixed recurrent state per sequence, σ ≈ 9.6 MiB with a BF16 state or 18.6 MiB with an FP32 state. A transfer that carries the state adds 0.3 to 0.6 ms over PCIe Gen4 to $T_x$.

The RTX 4090 row gives single-instance quantities only. Its P and D share one GPU, so it has no P/D link.

Sources:

- A40: 696 GB/s, 149.7 dense BF16 TFLOPS, PCIe Gen4 64 GB/s bidirectional, from the [NVIDIA A40 datasheet](https://images.nvidia.com/content/Solutions/data-center/a40/nvidia-a40-datasheet.pdf).
- RTX 4090: 1,008 GB/s and 165.2 dense BF16 TFLOPS with FP32 accumulate, from the [NVIDIA Ada GPU architecture whitepaper](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf).
- A100 (312 TFLOPS, 2.0 TB/s) and H100 (989 TFLOPS, 3.35 TB/s) follow NanoFlow Table 1.
- Model shapes come from each model's Hugging Face `config.json`. `constants.py` keeps the source links.

## 2 Cost model

The model is per resume and first order. It treats each resume's effect on other sessions as additive, and models load only through $b$ and $Q_P$.

### 2.1 Iteration time

An engine iteration runs $n$ new prefill tokens over a prefix of $X$ tokens, plus $b$ decode tokens with mean context $\bar X$. Following NanoFlow's Equations 1 and 2, the time is the larger of compute and memory time plus a fixed overhead:

$$T_{it}(n, X, b) = T_{ovh} + \max\left(\frac{2P_m(n+b) + a\,n\,(X + n/2)}{\eta F},\ \frac{S_w + b\,\kappa \bar X + \kappa(X+n)}{B_{mem}}\right)$$

- The decode baseline is $T_{dec} = T_{it}(0, X, b)$. It covers the $b$ victims plus the resuming session at context $X$, which joins D's decode batch under every route. It is memory-bound at the batch sizes studied.
- Decode attention compute is negligible next to its memory traffic.
- **Free prefill.** Prefill tokens added to a memory-bound decode iteration cost almost nothing until compute catches up with memory time. Each prefill token costs dense and attention FLOPs:

$$L_{free}(b, X) \approx \frac{\eta F\, (T_{dec} - T_{ovh}) - 2P_m b}{2P_m + a X}$$

### 2.2 Inline resume on D

vLLM chunks a long append. Each iteration on D carries $c = C - b$ prefill tokens alongside the $b$ decodes, so the append takes $n_{ch}(L) = \lceil L / c \rceil$ iterations. Chunk $k$ has $c_k$ tokens and starts at prefix $X_k = X + (k-1)c$.

$$T^{in}_{res}(L) = \sum_{k=1}^{n_{ch}(L)} T_{it}(c_k, X_k, b)$$

$$V^{in}(L) = b \cdot \Delta T(L), \qquad \Delta T(L) = \sum_{k=1}^{n_{ch}(L)} \left[T_{it}(c_k, X_k, b) - T_{dec}\right]$$

$V^{in}$ is the total delay that the inline prefill adds to the victims. It is the cost that `decode_inline` pays. During the append, each victim sees an inter-token gap of $T_{it}(c_k, X_k, b)$ in place of $T_{dec}$. The decode slowdown of an append is the mean of $T_{it}(c_k, X_k, b) / T_{dec}$ over its chunks.

### 2.3 Missing prefix and transfer

P keeps its own prefix cache, so an offloaded resume moves only the tokens P lacks. Per session, the model tracks $H$, the length of the valid prefix P holds. P can reuse only whole blocks, so $H$ is a multiple of β.

| Event | Update to $H$ |
|---|---|
| Offload of resume $i$ | $H \leftarrow \beta \lfloor (X_i + L_i)/\beta \rfloor$ |
| Staging during wait $i$ | $H \leftarrow \beta \lfloor X_i/\beta \rfloor$ |
| Inline resume | Unchanged |
| P evicts the session's blocks | $H \leftarrow 0$ |

After each turn, $X_{i+1} = X_i + L_i + d_i$. The tokens P is missing at resume $i$ are $M_i = X_i - H$. The context bound in §1.2 caps $M_i$ below 40,960.

- **`upstream_offload`.** P prefilled the previous resume, so $M_i$ is the last assistant output plus wrapper tokens, rounded up to a block. When this is below $\theta_r$, P recomputes it. A large pull happens only after an eviction.
- **Inline turns.** Each inline turn grows $M$ by $L_i + d_i$. Under `reactive`, $M_i$ is everything appended since the last offload.
- **D's held blocks.** D holds a session's blocks for P to pull until `decoder_kv_blocks_ttl` expires. Plan 04 sets the TTL above every replayed wait, so the model assumes every pull finds its blocks. Held blocks count against $K_D$ (§8).

A transfer of $n$ tokens costs:

$$T_x(n) = \tau_x + \frac{\kappa n + \sigma}{B_x}$$

$\sigma = 0$ at the experiment point. The D→P move of $M$ tokens costs $T_x(M)$ when $M \ge \theta_r$. Otherwise P adds the $M$ tokens to its own prefill.

### 2.4 Offload resume on P

With $e$ seconds of D→P transfer exposed on the critical path:

$$T^{off}_{res}(L, M, e) = T_{rt} + Q_P + e + T^P_{it}\!\left(L + M\,[M<\theta_r],\ X,\ 0\right) + T_x(L) + T_{dec}$$

$T^P_{it}$ is $T_{it}$ with $\eta_P$. A long prefill on P is also chunked, which the sum in §2.2 handles with $b = 0$. The terms after $e$ are P's prefill, D's pull of the $L$ new tokens, and D's first decode step.

The exposure $e$ depends on what happened during the wait:

| Situation | Exposure $e$ |
|---|---|
| No staging, $M \ge \theta_r$ (`reactive`) | $T_x(M)$ |
| Staged, finishes before the tool returns | $0$ |
| Staged, still running at tool return | $\left(t_{pred} + T_x(M) - W\right)^+$ |
| Free staging (oracle bound, §5) | $0$ |

Offload also slows D's iterations slightly while the transfers run:

$$V^{off} = b\,\epsilon_x \left[T_x(M) + T_x(L)\right]$$

### 2.5 Staging

Staging moves $M$ tokens during the wait. When the append turns out long, it removes the exposure. When the append is short, the move is wasted:

$$C_{waste}(M) = T_x(M)\left(\lambda\, b\, \epsilon_x + \rho_x\right) + q_{ev}\, \mathbb{E}\left[T_x(M')\right]$$

- The first term is D's slowdown while P reads D's memory. P's DMA reads take about $B_x / B_{mem}$ of D's memory bandwidth, so $\epsilon_x \lesssim 32/696 \approx 0.05$ at the experiment point.
- $\rho_x$ is the link utilization from critical-path transfers. Under fluid sharing, the staged bytes delay those transfers by about $\rho_x T_x(M)$.
- The last term is P cache pressure. $q_{ev}$ is the probability that the staged blocks evict another session's prefix from P before that session reuses it. $M'$ is that session's resulting missing length. $q_{ev}$ grows with the total context of live sessions relative to $K_P$. With $K_P \approx 350\text{k}$ tokens, eviction is realistic once more than about 20 sessions at 16k are live.

The warm-up request that triggers staging also runs a short iteration on P. It adds to $\rho_P$ in §2.6.

A wasted staging still brings P's copy up to date, which lowers the next $M$. `gap.py` captures this credit through the state update in §2.3 rather than as a separate term.

### 2.6 Cost of a resume

$$J_i = T_{res,i} + \lambda\, V_i$$

With $\lambda = 1$, $J_i$ is the first-order increase in the total completion time of all sessions caused by resume $i$. This is the default. Plan 04's metrics are SLO-based, so `regimes.py` also reports an SLO variant. It replaces $V$ with $b$ times the number of iterations whose inter-token gap exceeds the TPOT SLO.

P's queueing delay uses the Pollaczek–Khinchine M/G/1 mean. The service-time moments come from the offloads and warm-ups that the policy sends to P:

$$Q_P = \frac{\rho_P\, \mathbb{E}[S^2]}{2\,\mathbb{E}[S]\,(1-\rho_P)}, \qquad \rho_P = \Lambda_P\, \mathbb{E}[S]$$

Here $\Lambda_P$ is the arrival rate of requests at P and $S$ is P's service time per request. This term is what makes `upstream_offload` degrade with load, because it sends every resume to P.

## 3 Workload classification and projections

### 3.1 Classification ratios

NanoFlow classifies workloads with the ratio $T_R$. This model uses two ratios, one for each decision the router makes.

**Offload advantage ratio.** This ratio decides inline versus offload once the prefix is on P:

$$\Phi(L, b) = \frac{J^{in}(L)}{J^{off}(L, M{=}0)}$$

- $\Phi < 1$ means inline wins, which is where `upstream_offload` loses.
- $\Phi > 1$ means offload wins, which is where `decode_inline` loses.
- For appends that fit in one chunk and are below $L_{free}$, $\Phi \approx T_{dec}/J^{off} < 1$.
- For large $L$:

$$\Phi \to \frac{T_{it}(c) + \lambda b\,(T_{it}(c) - T_{dec})}{c\,\left((2P_m + aX)/\eta_P F + \kappa/B_x\right)}$$

Without victims ($b = 0$) and with equal GPUs, this limit is about 1. Offload pays mainly by removing victim delay.

**Exposure ratio.** This ratio decides how much staging can save over `reactive`:

$$R_x(L, M) = \frac{T_x(M)}{J^{off}(L, 0)} \approx \Gamma \cdot \frac{M}{L} + \frac{\tau_x}{J^{off}(L,0)}, \qquad \Gamma = \frac{\kappa\, \eta_P F}{2 P_m B_x}$$

Γ is a constant for each model and hardware pair, like NanoFlow's $Compute/MemBW$ factor. It compares moving one token's KV with recomputing it. The table in §1.3 shows Γ below 1 on every link, so moving KV is always cheaper than recomputing it. Staging still matters, though:

- $M/L$ can be large when P lacks most of a long session while the append is a few thousand tokens.
- $\tau_x$ adds a fixed cost to every transfer.

### 3.2 Heatmaps

`regimes.py` draws two heatmaps in NanoFlow's style. Every cell respects the 40,960-token context bound.

- **Φ heatmap.** Rows are the P/D comparison points from §1.3 plus the calibrated A40 point. Columns are append buckets based on TraceLab Figure 2, capped at the context: 10–100, 100–1k, 1k–4k, 4k–10k and 10k–40,960. Panels are $b \in \{4, 16, 64\}$, each at the largest $\bar X$ in {4k, 16k} with $b \bar X \le K_D$. Each column also shows its step share and token share from §8. The expected shape: Φ < 1 in the buckets that hold over 90% of steps, and Φ > 1 in the buckets that hold most append tokens. If this holds, both static policies lose on a large part of the workload.
- **$R_x$ heatmap.** It has the same rows. Columns are $(L, M)$ points with $L + M < 40{,}960$: (1k, 8k), (2k, 32k), (4k, 8k), (4k, 32k) and (8k, 32k). Further columns give the median long resume under `reactive` from TraceLab and from each project benchmark. Cells above about 0.1 mark where prediction can pay.

T-M2 adds the single-instance quantities ($T_{dec}$, $L_{free}$ and the decode slowdown) for the calibrated A40 and 4090 points.

### 3.3 Projected benefits at the experiment point

These are predictions for Qwen3-1.7B on the A40. §4 compares them with measurements. They rest on these assumptions, which calibration replaces:

- spec-sheet roofline with $\eta = 1$;
- $T_{ovh} = 3$ ms per iteration;
- $T_{rt} = 5$–$10$ ms, with 7.5 ms as the point value;
- $\tau_x = 0$, $\epsilon_x = 0$, $Q_P = 0$ and $\lambda = 1$;
- $B_x = 32$ GB/s;
- the reference load $b = 16$ victims at $\bar X = X = 16\text{k}$, and also at 4k.

Real η is below 1, so measured compute times will be longer. That raises the slowdown and stall values and lowers the staging share.

**Iteration times at $b = 16$.**

| Quantity | $X = \bar X = 4\text{k}$ | $X = \bar X = 16\text{k}$ |
|---|---|---|
| $T_{dec}$, memory-bound | 19 ms | 54 ms |
| One 2,032-token chunk at prefix $X$ | 66 ms | 105 ms (47 ms dense, 54 ms attention) |
| $L_{free}$ | about 540 tokens | about 1,000 tokens |

**Short-append saving of routing over `upstream_offload`.** A short append below $L_{free}$ rides free on D, while offload pays the two hops, P's prefill and the pull:

$$J^{off}(L, 0) - J^{in}(L) \approx T_{rt} + T^P_{it}(L, X, 0) + T_x(L)$$

At 16k context this is about 36 ms for a 512-token append (33–38 ms over the $T_{rt}$ range). It is about 18 ms for a 128-token append, where P's iteration is memory-bound.

**Decode slowdown during a long inline append.** For a 16k-token append, using §2.2:

| Context | Chunks | Mean slowdown | Stall per victim, $\Delta T(16\text{k})$ | Victim delay $V^{in}$ |
|---|---|---|---|---|
| 4k | 9 | 4.2× | 0.55 s | 8.8 s |
| 16k | 9 | 2.2× | 0.59 s | 9.5 s |

The slowdown is larger at short context because $T_{dec}$ is shorter. The stall changes little, because a shorter context lowers both the chunk time and $T_{dec}$.

**Staging gain over `reactive`.** When the wait covers the transfer, staging removes $T_x(M)$ from a long resume's TTFT. Take a 4k-token long resume where P holds nothing, so $X = M$. The share of `reactive`'s TTFT that staging removes is $T_x(M) / \left(T^{off}_{res}(L, M, 0) + T_x(M)\right)$:

| Missing prefix $M$ | $T_x(M)$ | `reactive` TTFT | Share removed |
|---|---|---|---|
| 8k | 29 ms | 270 ms | 11% |
| 32k | 117 ms | 515 ms | 23% |

**Sensitivity to model size.** The same projections for the other Qwen3 sizes on the A40, at $b = 16$ and 16k context unless noted:

| Quantity | Qwen3-0.6B | Qwen3-1.7B | Qwen3-4B |
|---|---|---|---|
| $L_{free}$ | 1,390 | 1,030 | 580 |
| Short-append saving, $L = 512$ | 28 ms | 36 ms | 72 ms |
| Slowdown, 16k append, 16k context | 1.8× | 2.2× | 3.9× |
| Slowdown, 16k append, 4k context | 3.3× | 4.2× | 6.5× |
| Stall per victim, 16k append | 0.37 s | 0.59 s | 1.9 s |
| $T_x$, 8k / 32k missing | 29 / 117 ms | 29 / 117 ms | 38 / 151 ms |
| Share of a 4k long resume, 8k / 32k missing | 14% / 26% | 11% / 23% | 7% / 15% |

A larger model raises interference and the short-append saving, but lowers the staging share, because its prefill grows faster than its KV per token.

### 3.4 Gate predictions

**Interference is measurable.** At $b = 16$ and 16k context, each chunk of a long append raises the victims' inter-token gap from 54 ms to about 105 ms, and a 16k append does this for 9 iterations. At 4k context the gap rises from 19 ms to 66 ms. Appends below $L_{free}$ (about 1,000 tokens at 16k, 540 at 4k) should show no measurable interference. The roofline predicts that the gate passes for appends of 2k tokens or more at either context.

**Staging gains are measurable over `reactive`.** The gain per long resume is $\min(T_x(M), (W - t_{pred})^+)$: 29 ms at 8k missing and 117 ms at 32k, or 11% to 23% of the resume's TTFT. Most tool waits exceed these times (§7.4). The predictions are:

- In a controlled test with fixed $M \in \{8\text{k}, 32\text{k}\}$, the gain is measurable when TTFT varies across repeats by less than about 5%. The gate should pass there.
- In replay, the mean gain is diluted by the share of long resumes and by the distribution of $M$ under `reactive`. $M$ is large only after several inline turns since the last offload. The replay gain may fall below run-to-run noise.
- A measured $B_x$ below 32 GB/s, such as transfers staged through host memory, or a large $\tau_x$, raises the gain in proportion.

`regimes.py` recomputes both predictions with calibrated parameters and the project traces' $M$ distribution.

## 4 Validation against measurements

Plan 04 owns how each quantity is measured. This section lists what the model needs and what it compares.

### 4.1 Parameters that must be measured

The A40 point needs every row. The 4090 point needs only the single-instance rows, because its P and D share one GPU. Grid points are limited by the context bound and by KV capacity: $X + n \le 40{,}960$ and $b \bar X \le K_D$.

| Symbol | Quantity | Points the fit needs | Hardware points |
|---|---|---|---|
| $T_{dec}(b, \bar X)$ | Decode iteration time | $b \in \{1, 4, 16, 64\}$, $\bar X \in \{2\text{k}, 8\text{k}, 32\text{k}\}$ | A40, 4090 |
| $T_{it}(n, X, b)$ | Mixed iteration time | $n \in \{64, 256, 1\text{k}, C-b\}$, the same $b$ and $X$ | A40, 4090 |
| $T^P_{it}(n, X, 0)$ | Prefill with a prefix hit | $n \in \{256, 2\text{k}, 8\text{k}, 16\text{k}, 32\text{k}\}$, $X \in \{0, 8\text{k}, 24\text{k}\}$ | A40, 4090 |
| β, $K_P$, $K_D$ | Block size and KV capacity | Startup log | A40, 4090 |
| $\tau_x, B_x$ | Transfer time in both directions | $n \in \{64, 1\text{k}, 8\text{k}, 32\text{k}\}$ tokens | A40 |
| $T_{rt}$ | Extra time of the two-hop offload path, with no transfer | Offload of a tiny append | A40 |
| $\epsilon_x$ | Slowdown of D's iterations during a transfer | $b = 16$, transfers of 8k and 32k | A40 |
| Retention | Whether a staged prefix is still reused after a wait of $W$ | $W \in \{1, 10, 60\}$ s | A40 |
| $t_{pred}$ | Predictor latency | From plan 03 | Proxy host |

### 4.2 Comparisons

Plan 04 supplies the microbenchmark CSVs under `runs/micro/`. `calibrate.py` is the only place parameters are fitted. At each hardware point, it fits by least squares on half of the points and predicts the other half:

- **A40:** $\eta_P$, $\eta_D$, $T_{ovh}$, $B_{mem}$, $B_x$, $\tau_x$, $T_{rt}$ and $\epsilon_x$.
- **4090:** $\eta_D$, $\eta_P$, $T_{ovh}$ and $B_{mem}$. No transfer parameters are fitted, because P and D share one GPU.

The 4090 fit tests whether the roofline's hardware scaling holds between two GPUs. Only the A40 parameters feed `thresholds.yaml`.

The validation table follows NanoFlow Table 2. Rows marked A40 have no 4090 column.

| Row | Spec projection (§3.3) | Calibrated prediction | Measured | Error |
|---|---|---|---|---|
| $T_{dec}$ at each $(b, \bar X)$ | | | | |
| $T_{it}(n)$, $L_{free}$ and $\Delta T(L)$ for $L \in \{256, 1\text{k}, 4\text{k}, 16\text{k}\}$ | | | | |
| Decode slowdown and stall per victim at 4k and 16k context | | | | |
| $T^P_{it}(L)$ | | | | |
| $T_x(M)$ for both directions (A40) | | | | |
| Short-append saving over `upstream_offload` (A40) | | | | |
| Inline, offload, reactive and staged resume TTFT in the controlled interference test (A40) | | | | |
| Victim inter-token gap during the overlap | | | | |

**Acceptance.** The calibrated model must reach a median absolute error of at most 15% on held-out iteration and transfer points, and at most 20% on resume TTFT. If a term misses, `cost.py` replaces it with piecewise-linear interpolation of the measured curve. The fit and the error are reported. The roofline is used only for the comparison points and the §3.3 projections.

**End-to-end check.** After plan 04's experiment matrix, `gap.py` predicts each policy's mean $J$ and its gap to `oracle` on the same traces and load. The check compares the predicted and measured policy rankings and gap sizes.

## 5 Optimal bound

The bound is per-resume oracle routing with free staging. Every resume takes the cheaper route, and the missing prefix reaches P in zero time at zero cost:

$$J^{opt} = \sum_i \min\left(J^{in}_i(L_i),\ J^{off}_i(L_i, M{=}0, e{=}0)\right)$$

This bound applies to any policy that chooses inline or offload per resume and may stage during waits. Under the per-resume model, any such policy pays at least the minimum of the two routes, plus nonnegative exposure and waste.

The bound includes the $Q_P$ produced by its own offload set, so it is not reachable when P is congested. The `oracle` policy in plan 03 differs from this bound: it stages for real, so it still pays exposure when $W < t_{pred} + T_x(M)$, and it pays P's real queueing.

## 6 Gap to optimal for each policy

`gap.py` runs each session's resumes in order and applies the state update from §2.3 for each policy. Eviction uses an LRU model of P's cache with capacity $K_P$. Sessions are interleaved by timestamps built from $W$ and the modeled turn times. Each policy's gap is $J^{\pi} - J^{opt}$, split into four loss terms:

| Policy | Misrouted resumes | Exposed transfer | Wasted staging | P queueing |
|---|---|---|---|---|
| `upstream_offload` | Short appends sent to P: $J^{off} - J^{in}$ for $L < L^*_0$ | Rare. It occurs only after an eviction. | None | Highest, since every resume goes to P |
| `decode_inline` | Long appends kept on D: $J^{in} - J^{off}$ for $L \ge L^*_0$ | None | None | None |
| `reactive` | Appends with $L^*_0 \le L < L^*(b, M)$, kept inline because $T_x(M)$ is on the critical path | $T_x(M)$ on each offload | None | Same set as `oracle` |
| `predictive` | Missed long appends, routed as in `reactive` | $(t_{pred}+T_x-W)^+$ on caught long appends; $T_x(M)$ on missed ones | $C_{waste}$ for each false positive | Similar to `oracle` |
| `oracle` | None | $(t_{pred}+T_x-W)^+$ only | None | Its own offload set |

The analysis runs on TraceLab first, at the experiment and comparison points. It then adds the project traces at the experiment point once plan 02 delivers them. Each result is reported per source.

## 7 What the model motivates

### 7.1 Offload thresholds

Plan 03 routes with two thresholds:

- $L^*_0(b)$ applies when the prefix is staged on P.
- $L^*(b, m)$ applies when $m$ tokens must move on the critical path.

Linearize §2 for $L$ above $L_{free}$, at prefix $X$:

- $t_D = (2P_m + aX)/(\eta_D F)$ is the marginal cost of a prefill token on D.
- $s_{off} = (2P_m + aX)/(\eta_P F) + \kappa/B_x$ is the cost of a token on the offload path.
- $F_{off} = T_{rt} + Q_P + T_{ovh} + \tau_x + T_{dec}$ is the fixed cost of offloading.

When the prefix is already on P:

$$L^*_0(b) \approx L_{free}(b) + \frac{F_{off} - T_{dec} + s_{off}\,L_{free}(b)}{(1+\lambda b)\,t_D - s_{off}}$$

This applies when $(1 + \lambda b)\, t_D > s_{off}$. Otherwise $L^*_0 = \infty$, which means offload never pays. When $T_x(m)$ is on the critical path, as in `reactive`:

$$L^*(b, m) \approx L^*_0(b) + \frac{T_x(m)}{(1+\lambda b)\,t_D - s_{off}}$$

For $m < \theta_r$, P recomputes the missing tokens, and $L^*(b, m) = L^*_0(b)$. The approximation holds while $L^* \le c$. Above $c$, the slope follows §3.1's limit of Φ. `regimes.py` solves the exact piecewise equations numerically.

Three consequences follow:

- $L^*_0$ tracks $L_{free}$ once victims are present, because each prefill token above $L_{free}$ delays all $b$ victims.
- With no victims and equal GPUs, $L^*_0$ is unbounded.
- The value of $L^*$ depends strongly on λ. `thresholds.yaml` gives both thresholds under both the λ = 1 objective and the SLO objective.

**Worked values.** With the §3.3 assumptions, the exact equations give:

| $b$ | Context | $L^*_0(b)$ | $L^*(b, 8\text{k})$ |
|---|---|---|---|
| 4 | 16k | about 540 | about 690 |
| 16 | 16k | about 1,120 | about 1,150 |
| 16 | 4k | about 610 | n/a, since $M \le X$ |

With $\lambda b = 16$, the victim term dominates. An 8k transfer on the critical path then moves the threshold only slightly, so `reactive` still offloads most long appends and pays $T_x(M)$ on each.

**Published file.** `regimes.py` writes `analysis/model/thresholds.yaml` from the calibrated A40 parameters. Plan 03's proxy reads it. It holds, per objective:

- a grid of $b$ values and $L^*_0(b)$ at each;
- the slope $(1+\lambda b)\,t_D - s_{off}$ at each $b$, so that $L^*(b, m) = L^*_0(b) + T_x(m)/\text{slope}(b)$, plus the $L^*$ value above which this linear form fails;
- the transfer-time function: $\tau_x$, $B_x$, κ and $\theta_r$, with $T_x(m) = \tau_x + \kappa m / B_x$ for $m \ge \theta_r$;
- the waste ratio $c_w$ at each $b$ (§7.2);
- the context $X = \bar X$ at which the thresholds were evaluated, set to the project traces' median.

The proxy interpolates linearly in $b$ and clamps at the grid ends.

### 7.2 Staging condition

At the tool call, $L$ is unknown. Staging lowers expected cost exactly when:

$$p\; \mathbb{E}_W\!\left[\Delta_{off}(L, M, W)\right] > (1-p)\; C_{waste}(M)$$

The gain from staging a long append is the reactive cost minus the staged cost:

$$\Delta_{off}(L, M, W) = \min\left(J^{in}(L),\ J^{off}(L, M, T_x(M))\right) - J^{off}\left(L, M, (t_{pred} + T_x(M) - W)^+\right)$$

Usually `reactive` would offload anyway, and then the gain is the hidden part of the transfer:

$$\Delta_{off} = \min\left(T_x(M),\ (W - t_{pred})^+\right)$$

Write $c_w = C_{waste}/T_x(M)$ for the waste per second of transfer. The condition then becomes:

$$\mathbb{E}_W\!\left[\min\left(1, \frac{(W - t_{pred})^+}{T_x(M)}\right)\right] > \frac{1-p}{p}\, c_w$$

- A rule of the form "stage when the predicted wait is at least α times the transfer time" has $\alpha = \frac{1-p}{p} c_w$. α is not a free knob.
- A wait shorter than the transfer still pays when the waste is low.
- When the wait covers the transfer, the condition reduces to $p > c_w/(1 + c_w)$, independent of $M$.

**Worked value.** At $b = 16$, $\lambda = 1$, $\epsilon_x = 0.046$, $\rho_x = 0.02$ and $q_{ev} = 0$, the waste ratio is $c_w = 16 \cdot 0.046 + 0.02 = 0.76$. When the wait covers the transfer, staging pays for $p > 0.43$.

`thresholds.yaml` publishes $c_w$ and $T_x(\cdot)$ for plan 03.

### 7.3 Required precision and recall

Consider staging decisions labelled at $L^*_0$, with precision π and recall ρ. Let $N_L$ be the number of long resumes. Let $\bar\Delta$ be the mean of $\Delta_{off}$ over long resumes, and $\bar C_w$ the mean waste over short ones. The gain of `predictive` over `reactive` is:

$$G(\pi, \rho) = \rho\, N_L \left[\bar\Delta - \frac{1-\pi}{\pi}\, \bar C_w\right]$$

The predictor breaks even at precision:

$$\pi_{min} = \frac{\bar C_w}{\bar\Delta + \bar C_w}$$

The fraction of the `reactive`-to-`oracle` gap that it closes is:

$$f = \rho\left[1 - \frac{1-\pi}{\pi}\cdot\frac{\bar C_w}{\bar\Delta}\right]$$

Staging on every tool call is a predictor with precision $p_L$, the share of long resumes, and recall 1. A learned predictor is therefore needed only when:

$$\frac{\bar C_w}{\bar\Delta} > \frac{p_L}{1 - p_L}$$

Otherwise staging always is near the oracle.

**Evaluation at the experiment point.** When waits cover the transfer, $\bar C_w / \bar\Delta \approx c_w$.

- $L^*_0 \approx 1{,}100$ tokens at $b = 16$ and 16k context. TraceLab puts over 90% of steps under 1k tokens, so $p_L \approx 0.05$–$0.10$, and the right side is 0.05–0.11.
- The victim term alone gives $c_w = 16\,\epsilon_x$. It exceeds 0.11 once $\epsilon_x > 0.7\%$, against the bound of about 5% in §2.5.
- Staging always keeps every live session's prefix on P. With $K_P \approx 350\text{k}$ tokens, that fails beyond about 20 sessions at 16k context, so $q_{ev}$ rises with load and adds to $c_w$.

The model therefore predicts that a learned predictor is needed at the experiment point, unless $\epsilon_x$ measures below about 0.7% and P has no cache pressure at the tested load. `gap.py` plots contours of $f$ over (π, ρ) with the line $\pi = \pi_{min}$. The plot marks staging always and plan 03's offline predictor accuracy.

### 7.4 Win region

`winregion.py` plots the predictive gain over the tool wait $W$ and the append length $L$, with the trace density overlaid. The gain is the cost of the best of `reactive`, `upstream_offload` and `decode_inline`, minus the cost of `oracle`. $M$ and $b$ are fixed per panel at trace medians.

The region is bounded below by $L^*_0$ and on the left by $W = t_{pred}$. The gain saturates at $W = t_{pred} + T_x(M)$. Panels show the calibrated A40 point and the Llama-3.1-8B point over 400G RDMA. The second panel shows the structure when $T_x$ is large relative to prefill.

At the A40 point with theoretical PCIe Gen4 bandwidth, $T_x(M) \le \tau_x + 147$ ms for any $M$ below 40,960 tokens. In TraceLab Figure 8, the 10–100 ms bin alone holds 38% of Claude calls, and most calls of both providers fall in bins above it. So most waits cover the whole transfer, and the gain per long resume is about $T_x(M)$.

## 8 Workload data

**TraceLab first.** `workload.py` loads `uw-syfi/TraceLab` at release `v0.0.1`. It downloads the data into the gitignored `data/` directory.

- Per-tool records give the tool name, `input_chars`, `result_chars` and `tool_wall_latency_ms`.
- Per-step records give `prefix_tokens`, `newly_append_tokens` and `output_tokens`, which supply $X$ and $d$.
- Only steps triggered by tool results become resumes. For parallel calls, $W$ is the maximum latency and $L$ is the sum of the outputs. For sequential calls, $W$ is the sum.
- Characters become tokens as $L = r_{ct} \cdot \text{result\_chars} + w$:
  - $r_{ct}$ is the Qwen3 tokens-per-character ratio, measured per tool category on plan 02's traces.
  - $w$ is the template wrapper size.
  - Until plan 02's traces exist, $r_{ct}$ is swept, and results are labelled provisional.
- Every session is truncated to 40,960 tokens the way the replayer truncates. The replayer keeps turns while the context plus the final generation fits, and drops the first turn that would overflow and every turn after it. TraceLab's median prefix is about 126k tokens, so most TraceLab sessions keep only their early turns. The truncated share is reported.
- When no replay logs exist, the decode batch $b$ comes from TraceLab §7.4's duty-cycle relation. With $N$ concurrent sessions, $b \approx N\, T_{gen}/(T_{gen} + \bar W)$. D's capacity bounds the load: the victims' context plus the held blocks of sessions waiting on tools must fit in $K_D \approx 350\text{k}$ tokens.

**Project traces second.** Plan 02's session JSONL ([`traces/schema.py`](../traces/schema.py)) supplies the exact values:

| Quantity | Field |
|---|---|
| $L$ | `output_len_tokens` |
| $W$ | `latency_s` or `wait_s` |
| $d$ | `assistant_len_tokens` |

$X$ is accumulated from these lengths. SWE-bench Verified and BrowseComp-Plus are analysed separately.

## 9 Report figures and tables

| ID | Content | Script |
|---|---|---|
| T-M1 | Notation (§1.1) | Written by hand |
| T-M2 | Model and hardware constants: κ, $P_m$, Γ, $T_{dec}$, $L_{free}$ and $L^*_0$ for each point, with single-instance columns for the 4090 | `constants.py`, `regimes.py` |
| F-M1 | CDFs of $L$ and $W$ with each bucket's token share, marking $L^*_0$ and $t_{pred} + T_x$ (TraceLab and project traces) | `workload.py` |
| F-M2 | Φ heatmap (§3.2) | `regimes.py` |
| F-M3 | $R_x$ heatmap (§3.2) | `regimes.py` |
| T-M3 | Projected, calibrated and measured costs (§3.3, §4.2) | `calibrate.py` |
| F-M4 | Win region over $W$ × $L$ (§7.4) | `winregion.py` |
| F-M5 | Gap to optimal for each policy, stacked by loss term, for each data source (§6) | `gap.py` |
| F-M6 | Fraction of the gap closed over precision and recall, with $\pi_{min}$ and staging always (§7.3) | `gap.py` |
| T-M4 | $L^*_0(b)$, the $L^*(b, m)$ slope, $c_w$ and $T_x$ parameters handed to plan 03 | `regimes.py` |
| T-M5 | Predicted versus measured policy gaps from the experiment matrix | `gap.py` |

## 10 Scripts and steps

Every script lives in `analysis/model/` and runs as `python -m analysis.model.<name>`. Outputs go to the gitignored `runs/model/`. The one exception is `analysis/model/thresholds.yaml`. It is committed, so the proxy finds it on every machine. Unit tests live in `tests/test_model_cost.py`.

| Script | Inputs | Outputs |
|---|---|---|
| `constants.py` | Qwen3-1.7B `config.json` at the pinned revision (via `transformers.AutoConfig`); comparison-model shapes and spec-sheet rows, kept in the file with source links | `runs/model/constants.json`, T-M2 constant columns |
| `cost.py` | A parameter set (dataclass) | Library: $T_{it}$, $T_{res}$, $V$, $T_x$, $J$, $L_{free}$, $L^*_0$, $L^*$, $\Delta_{off}$, $C_{waste}$ |
| `workload.py` | TraceLab v0.0.1, project session JSONL, $r_{ct}$ | `runs/model/resumes_<source>.csv` (session, index, tool, $L$, $W$, $X$, $d$), F-M1 |
| `calibrate.py` | Plan 04 microbenchmark CSVs under `runs/micro/` (format defined by 04), `constants.json` | `runs/model/params_a40.yaml`, `runs/model/params_4090.yaml`, T-M3. This is the only place parameters are fitted. |
| `regimes.py` | Constants, parameters (spec or calibrated), resumes | F-M2, F-M3, T-M2, T-M4, §3.3 projections, `analysis/model/thresholds.yaml` |
| `gap.py` | Resumes, parameters, plan 03 predictor scores, plan 04 experiment results | `runs/model/gap_<source>.csv`, F-M5, F-M6, T-M5 |
| `winregion.py` | Parameters, resumes | F-M4 |

| Step | Work | Exit check |
|---|---|---|
| 1 | `constants.py` | κ = 114,688 B and $a$ = 229,376 for Qwen3-1.7B. Qwen3-4B gives 147,456 B, Qwen3.5-0.8B 12,288 B, Llama-3.1-8B 131,072 B and Llama-3.1-70B 327,680 B. $P_m$ for Qwen3-1.7B matches the safetensors parameter count within 1%. |
| 2 | `cost.py` and tests | Limit cases hold:<br>• $B_x \to \infty$ and $\tau_x = 0$ make `reactive` equal to the bound.<br>• $b = 0$ with equal GPUs gives $L^*_0 = \infty$.<br>• $J$ is monotone in $L$ and $M$.<br>• $L \le L_{free}$ gives $\Delta T \approx 0$.<br>The §3.3 projections and §7 worked values are reproduced from the spec parameters. |
| 3 | `workload.py` on TraceLab | Reproduces TraceLab Figure 8 call shares within 1 point, and the Bash median of about 400 ms with a p95 over 1 min. Before truncation, the tool-result step shares match Figure 2's ordering: over 90% of steps under 1k tokens, and most tokens from steps of 10k or more. The truncated share at 40,960 tokens is reported. |
| 4 | `regimes.py` with spec parameters | F-M2, F-M3 and T-M2 drafted. |
| 5 | `gap.py` and `winregion.py` on TraceLab | The bound is at most every policy's cost on every resume. F-M4 to F-M6 are drafted. |
| 6 | `calibrate.py` with plan 04's microbenchmarks at both hardware points | §4.2 acceptance is met at each point, or the misses are documented and replaced by interpolation. `thresholds.yaml` is committed from the A40 parameters for plan 03. |
| 7 | Rerun steps 4 and 5 with calibrated A40 parameters and project traces | Every figure has both data sources, the provisional $r_{ct}$ is replaced, and §3.4's predictions are restated with calibrated values. |
| 8 | End-to-end check against plan 04's matrix | T-M5 is filled in, and the predicted and measured policy rankings are compared. |

## Open questions

1. **Link bandwidth and $\tau_x$.** The projections assume 32 GB/s and $\tau_x = 0$. The RunPod pod's measured bandwidth depends on whether UCX uses GPU peer access or stages through host memory. This sets $T_x$ and so the size of the staging gain.
2. **Retention of staged blocks.** Whether P still reuses an early-staged prefix after the wait is plan 04's gate. If it fails, staging gains nothing at any precision.
3. **The weight λ.** $L^*$ depends strongly on $\lambda b$. `thresholds.yaml` provides thresholds for total completion time (λ = 1) and for TPOT SLO attainment. [04_benchmarking.md](04_benchmarking.md) chooses which one the experiments use through `cost.objective`.
4. **The size of $\epsilon_x$.** It sets most of $c_w$ at $b = 16$, and so decides whether a learned predictor beats staging always (§7.3).
5. **Context dependence of the thresholds.** $L^*_0$ at $b = 16$ is about 1,120 tokens at 16k context and about 610 at 4k. Plan 03's interface takes only $b$ and $m$, so `thresholds.yaml` evaluates at the median context. If the measured spread matters, plan 03 needs a context argument.
6. **Character-to-token ratio.** $r_{ct}$ needs plan 02's Qwen3 traces. Until they exist, TraceLab results are provisional.
