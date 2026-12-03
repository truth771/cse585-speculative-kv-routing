# 01 Math model: when tool-output routing pays

This plan defines the analytic cost model for resuming an agent session after a tool call on a disaggregated P/D deployment. The model argues three claims:

- Both static policies lose, in different regions of append length.
- Routing on the actual length (`reactive`) still pays for the missing prefix on the critical path. P pulls the tokens D's handle covers and recomputes the tokens appended during inline turns.
- Predicting long tool outputs and staging the prefix on P during the tool wait closes part of that gap.

Each claim is a per-resume result. Workload data only weights the claims and is shown as overlays (§8). The model also says where the claims fail. The problem, global decisions and interfaces are in [00_master_plan.md](00_master_plan.md). The analysis follows the structure of NanoFlow §3 ([nanoflow/nanoflow.md](nanoflow/nanoflow.md)).

This plan produces the following for other workstreams:

| Output | Consumer | Section |
|---|---|---|
| Cost equations | 03, 04 | [2 Cost model](#2-cost-model) |
| Projected benefits and gate predictions | 04 | [3.3 Projected benefits](#33-projected-benefits-at-the-experiment-point), [3.4 Gate predictions](#34-gate-predictions) |
| Parameters that must be measured | 04 | [4 Validation](#4-validation-against-measurements) |
| Offload thresholds $L^*_0(b)$ and $L^*(b, m_h, m_r)$ | 03 | [7.1 Offload thresholds](#71-offload-thresholds) |
| Staging condition and waste ratios | 03 | [7.2 Staging condition](#72-staging-condition) |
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
    C --- SN[sensitivity.py]
    K --> RG
    CAL -->|params| RG
    CAL -->|params| G
    CAL -->|params| WR
    CAL -->|params| SN
    W -->|resumes| RG
    W -->|resumes| G
    W -->|resumes| WR
    W -->|fitted shapes| SN
    RG --> TH[(thresholds.yaml)]
    TH --> P03[Policies, 03]
    EX[(Experiment results, 04)] --> G
```

| Component | Owns | Interacts with |
|---|---|---|
| `constants.py` | Model and hardware constants, such as κ, $P_m$, $S_w$, $a$ and the spec-sheet rows | Feeds every analysis |
| `cost.py` | The equations in §2, as pure functions of a parameter set. It has no I/O. | Imported by every other script |
| `workload.py` | Per-resume records from project traces and TraceLab, the TraceLab tool filter, $r_{ct}$, the distribution fits for §8.4, and the session bootstrap | Feeds the regime, gap, win-region and sensitivity analyses |
| `calibrate.py` | Fitting cost parameters to measurements at each hardware point, and checking them on held-out points | Reads plan 04's CSVs and writes parameter files |
| `regimes.py` | Classification ratios, heatmaps, projections, the thresholds, the staging constants and the λ sensitivity | Writes `thresholds.yaml` for plan 03 |
| `gap.py` | Per-policy replay of sessions through §2.3's state, the oracle bound, per-policy gap, and precision and recall sweeps | Reads plan 04's experiment results for the end-to-end check |
| `winregion.py` | The win region over tool wait x append length | Uses resumes for the density overlay |
| `sensitivity.py` | The parametric sweep of workload shape (§8.4) | Generates synthetic sessions and runs them through `gap.py`'s replay |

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
| $C$ | Chunked-prefill token budget per iteration (`max-num-batched-tokens`, 2048) | `deploy/config.yaml` |
| $X_{max}$ | Replay context: vLLM's default max model length, 40,960 tokens | [00_master_plan.md](00_master_plan.md) |
| $\beta$ | KV block size in tokens | Pinned vLLM startup log (04) |
| $\theta_r$ | `kv_recompute_threshold`: below this many handle-covered tokens, P recomputes rather than pulls (64) | `deploy/config.yaml` |
| $K_P, K_D$ | KV capacity of P and of D in tokens | Startup log (04) |
| $T_{rt}$ | Extra proxy and HTTP time of the two-hop offload path | Measured (04) |
| $Q_P$ | Queueing delay at P | Model (§2.6) or replay logs |
| $\rho_P$ | Utilization of P | Model (§2.6) or replay logs |
| $\epsilon_x$ | Fractional slowdown of D's iterations while a NIXL transfer reads or writes D's memory | Measured (04) |
| **Workload, per resume $i$** | | |
| $L_i$ | Append tokens: the tool output plus its chat-template wrapper | Traces |
| $W_i$ | Tool wait: from the end of the tool call to the tool return | Traces |
| $X_i$ | Session context held by D at the tool call | Traces |
| $d_i$ | Tokens of the next assistant output | Traces |
| $b_i$ | Other sequences decoding on D at the resume (the victims) | Replay logs or §8.5 |
| $\bar X$ | Mean context length of the victims | Replay logs or §8.5 |
| $p_L$ | Share of resumes with $L \ge L^*_0$ | Traces, swept in §8.4 |
| **Prefix state, per resume $i$** | | |
| $H_i$ | Length of this session's valid prefix held by P | State in §2.3 |
| $G_i$ | Context length covered by D's latest valid handle for the session, or 0 without one | State in §2.3 |
| $M_{h,i}$ | Missing tokens the handle covers, which P pulls: $(G_i - H_i)^+$ | State in §2.3 |
| $M_{r,i}$ | Missing tokens no handle covers, which P recomputes: $X_i - \max(H_i, G_i)$ | State in §2.3 |
| $M_i$ | All tokens P is missing: $M_{h,i} + M_{r,i} = X_i - H_i$ | State in §2.3 |
| **Decision and cost** | | |
| $r_i \in \{in, off\}$ | Route: inline on D, or offload to P | Policy (03) |
| $z_i \in \{0,1\}$ | Whether the prefix was staged on P during the wait | Policy (03) |
| $p_i$ | Predicted probability that $L_i \ge L^*_0$ | Predictor (03) |
| $t_{pred}$ | Time from the tool call until staging can start | Predictor (03) |
| $T^P_{rc}(M_r)$ | P's prefill time for the $M_r$ tokens at their prefix, including attention | Model (§2.3), fit (04) |
| $T_{miss}(M_h, M_r)$ | Critical-path time to bring P's prefix up to date | Model (§2.3) |
| $\lambda$ | Weight of victim delay relative to resume delay. Routing uses 1. | §2.6 |
| $J_i$ | Cost of resume $i$ (§2.6) | Model |

### 1.2 Experiment point: Qwen3-1.7B on an A40

The experiment point is `Qwen/Qwen3-1.7B` on one A40 per instance, with P and D joined by PCIe Gen4. The values below come from the model's `config.json`, which `constants.py` rereads at the revision pinned in `deploy/versions.lock`.

- The model is dense, with 28 layers. Every layer holds KV, so $N_{kv} = 28$.
- Attention has 16 query heads, 8 KV heads and `head_dim` 128. Weights are BF16, so $s = 2$.
- `hidden_size` is 2,048, `intermediate_size` is 6,144 and `vocab_size` is 151,936. Word embeddings are tied.
- `max_position_embeddings` is 40,960, and `rope_scaling` is null.

$$\kappa = 2 \cdot 28 \cdot 8 \cdot 128 \cdot 2 = 114{,}688\ \text{bytes/token} = 112\ \text{KiB/token}$$

$$a = 4 \cdot 28 \cdot 16 \cdot 128 = 229{,}376\ \text{FLOPs per query–key pair}$$

The model is dense, so $\sigma = 0$.

**Parameters.** Each layer has 12.6M attention parameters and 37.7M MLP parameters, so 28 layers hold 1.409B. The tied 151,936 x 2,048 matrix adds 311M as the LM head. This gives $P_m \approx 1.72\text{B}$ and $S_w \approx 3.44$ GB. This is our count from config shapes; `constants.py` checks it against the safetensors header.

**Attention outweighs dense compute at long context.** At a 16k-token prefix, a prefill token costs $a \cdot 16{,}384 = 3.76$ GFLOPs of attention, against $2P_m = 3.44$ GFLOPs of dense compute. So $L_{free}$ (§2.1), every prefill time and every recompute time include the attention term.

**Block size.** β is the effective KV block size that the pinned vLLM reports in its startup log. The model reads β from plan 04's record and assumes no value.

**KV capacity.** An A40 has 48 GB. At `gpu-memory-utilization` 0.90 and after 3.44 GB of weights, about 40 GB remains, so $K_P = K_D \approx 350\text{k}$ tokens before activation overhead. That is about 8 sessions at the full 40,960-token context, or about 21 sessions at 16k. The startup log gives the exact value.

**Context bound.** The replayer keeps each session's context within $X_{max} = 40{,}960$ tokens. So $X_i + L_i < 40{,}960$ and $M_{h,i} + M_{r,i} \le X_i$.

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

- A40: 696 GB/s, 149.7 dense BF16 TFLOPS, PCIe Gen4 64 GB/s bidirectional (NVIDIA A40 datasheet).
- RTX 4090: 1,008 GB/s and 165.2 dense BF16 TFLOPS with FP32 accumulate (NVIDIA Ada GPU architecture whitepaper).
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

### 2.3 Missing prefix: pulled and recomputed parts

P keeps its own prefix cache, so an offloaded resume needs only the tokens P lacks. Those tokens reach P in two ways:

- **Pulled ($M_h$).** D returns a transfer handle only for requests that P initiated (`P>D`, `D>P>D`, `Pstaged>D`). At the pinned vLLM, a request sent directly to D without `kv_transfer_params` returns no handle. A handle therefore covers the context only up to the end of the last P-initiated request's response. P pulls the covered tokens it lacks.
- **Recomputed ($M_r$).** Tokens appended during later `D`-routed turns have no handle. P must recompute them.

These match plan 03's `m_h` and `m_r`. The proxy's values are upper bounds, because it does not see P's evictions. The model's values are exact under its state.

**State.** Per session, the model tracks $H$, the length of the valid prefix P holds, and $G$, the context length that D's latest valid handle covers ($G = 0$ without a valid handle). P can reuse only whole blocks, so $H$ is a multiple of β.

| Event | Update to $H$ | Update to $G$ |
|---|---|---|
| Offload of resume $i$ (`P>D`, `D>P>D`, `Pstaged>D`) | $\beta \lfloor (X_i + L_i)/\beta \rfloor$ | $X_{i+1}$: D's new handle covers the prompt and the response |
| `pull` warm-up during wait $i$ | $\beta \lfloor X_i/\beta \rfloor$ | 0: the warm-up consumes the handle |
| `recompute` warm-up during wait $i$ | $\beta \lfloor X_i/\beta \rfloor$ | Unchanged |
| Inline resume (`D`) | Unchanged | Unchanged: D returns no handle |
| The handle reaches plan 03's validity limit (`proxy.d_handle_ttl_s`) | Unchanged | 0 |
| P evicts the session's blocks, or loses a staged prefix | 0 | Unchanged |

After each turn, $X_{i+1} = X_i + L_i + d_i$. At resume $i$:

$$M_{h,i} = (G_i - H_i)^+, \qquad M_{r,i} = X_i - \max(H_i, G_i)$$

- **`upstream_offload`.** Every turn goes through P, so $G$ tracks the last response. $M_h$ is about the last assistant output, rounded to a block, and $M_r$ is only template tokens. When $M_h < \theta_r$, P recomputes it. A large pull happens only after an eviction.
- **`reactive` after inline turns.** $M_h$ is the last P-routed turn's output, which is small. Each inline turn adds its $L_i + d_i$ to $M_r$. So $M_r$ dominates.
- **D's held blocks.** D holds the blocks behind a handle for P to pull until `decoder_kv_blocks_ttl` expires. Plan 04 sets the TTL above every replayed wait. A handle can still expire across a run of inline turns, which the state table models. Held blocks count against $K_D$ (§8.5).

**Transfer.** A transfer of $n$ tokens costs:

$$T_x(n) = \tau_x + \frac{\kappa n + \sigma}{B_x}$$

$\sigma = 0$ at the experiment point.

**Recompute.** P recomputes the $M_r$ tokens at their place in the context, from prefix $X - M_r$ to $X$. Its time is P's chunked prefill with $b = 0$, as in §2.2:

$$T^P_{rc}(M_r) = \sum_{k} T^P_{it}\!\left(c_k,\ X - M_r + (k-1)C,\ 0\right)$$

$T^P_{it}$ is $T_{it}$ with $\eta_P$. For thresholds and staging decisions, the model uses a linear per-token cost fitted from plan 04's prefill microbenchmark:

$$t_{rc}(X) = t_{rc,0} + t_{rc,1} X, \qquad T^P_{rc}(m) \approx m\, t_{rc}(X)$$

The roofline gives $t_{rc,0} = 2P_m/(\eta_P F) + T_{ovh}/C$ and $t_{rc,1} = a/(\eta_P F)$: 24.5 µs and 1.53 ns per token of prefix at the experiment point. Evaluating at the end of the context overstates the cost of tokens that sit earlier, by about 15% for $m = 8\text{k}$ at $X = 16\text{k}$.

**Missing-prefix cost.** In vLLM, P's pull completes before P schedules the prefill, so the two parts add on the critical path:

$$T_{miss}(M_h, M_r) = \begin{cases} T_x(M_h) + T^P_{rc}(M_r) & M_h \ge \theta_r \\ T^P_{rc}(M_h + M_r) & M_h < \theta_r \end{cases}$$

**A recomputed token costs far more than a pulled one.** Recomputing a token at prefix $X$ costs about $(2P_m + aX)/(\eta_P F)$. Pulling it costs $\kappa/B_x$. From dense FLOPs alone the ratio is $1/\Gamma \approx 6.4$ at the experiment point (§3.1). Attention raises it with context:

| Prefix $X$ | Recompute (µs/token) | Pull (µs/token) | Ratio |
|---|---|---|---|
| 4k | 29.3 | 3.58 | 8.2 |
| 16k | 48.1 | 3.58 | 13.4 |
| 32k | 73.2 | 3.58 | 20.4 |

So when $M_r$ is a large part of $M$, $T_{miss}$ is much larger than $T_x(M)$, and so is what staging can hide.

### 2.4 Offload resume on P

With $e$ seconds of missing-prefix time exposed on the critical path:

$$T^{off}_{res}(L, e) = T_{rt} + Q_P + e + T^P_{pf}(L, X) + T_x(L) + T_{dec}$$

$T^P_{pf}(L, X)$ is P's chunked prefill of the $L$ new tokens at prefix $X$, the sum in §2.2 with $b = 0$ and $\eta_P$. The terms after $e$ are P's prefill, D's pull of the $L$ new tokens, and D's first decode step.

The exposure $e$ depends on what happened during the wait:

| Situation | Exposure $e$ |
|---|---|
| No staging (`reactive`, `upstream_offload`) | $T_{miss}(M_h, M_r)$ |
| Staged, finishes before the tool returns | $0$ |
| Staged, still running at tool return | $\left(t_{pred} + T_{stage} - W\right)^+$ |
| Free staging (oracle bound, §5) | $0$ |

$T_{stage}$ is the warm-up's duration. It is $T_{miss}(M_h, M_r)$ for a `pull` warm-up and $T^P_{rc}(M_h + M_r)$ for a `recompute` warm-up (plan 03's staging modes).

Offload also slows D's iterations slightly while the transfers run. Recompute runs on P and does not touch D:

$$V^{off} = b\,\epsilon_x \left[T_x(M_h) + T_x(L)\right]$$

### 2.5 Staging

Staging brings P's prefix up to date during the wait. When the append turns out long, it removes the exposure. When the append is short, the work is wasted:

$$C_{waste}(M_h, M_r) = c_{w,x}\, T_x(M_h) + c_{w,rc}\, T^P_{rc}(M_r) + q_{ev}\, \mathbb{E}\left[T_{miss}(M_h', M_r')\right]$$

- **Transfer waste.** $c_{w,x} = \lambda\, b\, \epsilon_x + \rho_x$.
  - The first term is D's slowdown while P reads D's memory. P's DMA reads take about $B_x / B_{mem}$ of D's memory bandwidth, so $\epsilon_x \lesssim 32/696 \approx 0.05$ at the experiment point.
  - $\rho_x$ is the link utilization from critical-path transfers. Under fluid sharing, the staged bytes delay those transfers by about $\rho_x T_x(M_h)$.
- **Recompute waste.** A wasted recompute costs P compute, not link time. It adds $T^P_{rc}(M_r)$ of work to P, which raises $\rho_P$ and delays the P requests queued behind it. Under §2.6's M/G/1 model, the first-order delay per second of added work is:

$$c_{w,rc} = \Lambda_P\, \frac{\partial Q_P}{\partial \rho_P} = \frac{\rho_P\,(1 + v_S^2)}{2\,(1 - \rho_P)^2}$$

  Here $v_S$ is the coefficient of variation of P's service time. $c_{w,rc}$ is near 0 on an idle P and grows quickly near saturation. A `recompute` warm-up puts $M_h$ into this term as well.
- **P cache pressure.** $q_{ev}$ is the probability that the staged blocks evict another session's prefix from P before that session reuses it. $(M_h', M_r')$ is that session's resulting missing prefix. $q_{ev}$ grows with the total context of live sessions relative to $K_P$. With $K_P \approx 350\text{k}$ tokens, eviction is realistic once more than about 20 sessions at 16k are live.

The warm-up's own one-token iteration adds a little more to $\rho_P$.

Staging pays only if P still holds the staged blocks at the resume. `gap.py` treats a staged prefix as lost with the probability that plan 04's retention microbenchmark measures at the resume's $W$ and load. A lost prefix is an eviction in the state table of §2.3.

A wasted staging still brings P's copy up to date, which lowers the next $M_r$. `gap.py` captures this credit through the state update in §2.3, not as a separate term.

### 2.6 Cost of a resume

$$J_i = T_{res,i} + \lambda\, V_i$$

With $\lambda = 1$, $J_i$ is the first-order increase in the total completion time of all sessions caused by resume $i$. Routing uses $\lambda = 1$, which is plan 03's `cost.objective: completion_time`. Plan 04 reports results relative to the baseline policies, so $J$ is the only cost the model defines. `regimes.py` reports a λ sensitivity analysis (§7.1).

P's queueing delay uses the Pollaczek–Khinchine M/G/1 mean. The service-time moments come from the offloads and warm-ups that the policy sends to P. Service times include the recompute of $M_r$:

$$Q_P = \frac{\rho_P\, \mathbb{E}[S^2]}{2\,\mathbb{E}[S]\,(1-\rho_P)}, \qquad \rho_P = \Lambda_P\, \mathbb{E}[S]$$

Here $\Lambda_P$ is the arrival rate of requests at P and $S$ is P's service time per request. This term is what makes `upstream_offload` degrade with load, because it sends every resume to P.

## 3 Per-resume claims, classification and projections

The necessity argument rests on four per-resume results. Each is a function of $(L, M_h, M_r, W, b)$ at a given context:

1. **Short appends lose under offload.** For $L \le L_{free}$, offload costs $J^{off}(L, 0) - J^{in}(L) \approx T_{rt} + T^P_{pf}(L, X) + T_x(L) > 0$ more than inline. `upstream_offload` pays this on every short append.
2. **Long inline appends stall the victims.** For $L > L_{free}$, each chunk delays all $b$ victims, so $V^{in}(L) = b\,\Delta T(L)$ grows about linearly in $L - L_{free}$. Above $L^*_0(b)$, inline costs more than offload. `decode_inline` pays this on every long append.
3. **`reactive` exposes $T_{miss}$.** Each long resume that `reactive` offloads pays $T_{miss}(M_h, M_r)$ on the critical path. When $T_{miss}$ lifts $L^*(b, M_h, M_r)$ above $L$, `reactive` keeps the append inline and pays claim 2's stall.
4. **Staging hides $\min\left(T_{miss}, (W - t_{pred})^+\right)$** on each correctly predicted long resume. Each false prediction costs $C_{waste}(M_h, M_r)$.

Claims 1 and 2 show that both static policies lose on any workload that contains both short and long appends. Claim 3 holds whenever a long append follows inline turns, which `reactive` produces whenever short appends precede a long one. Claim 4 bounds what staging recovers. Workload data only says how often each case occurs (§8).

### 3.1 Classification ratios

NanoFlow classifies workloads with the ratio $T_R$. This model uses two ratios, one for each decision the router makes.

**Offload advantage ratio.** This ratio decides inline versus offload once the prefix is on P:

$$\Phi(L, b) = \frac{J^{in}(L)}{J^{off}(L, 0)}$$

- $\Phi < 1$ means inline wins, which is where `upstream_offload` loses.
- $\Phi > 1$ means offload wins, which is where `decode_inline` loses.
- For appends that fit in one chunk and are below $L_{free}$, $\Phi \approx T_{dec}/J^{off} < 1$.
- For large $L$:

$$\Phi \to \frac{T_{it}(c) + \lambda b\,(T_{it}(c) - T_{dec})}{c\,\left((2P_m + aX)/\eta_P F + \kappa/B_x\right)}$$

Without victims ($b = 0$) and with equal GPUs, this limit is about 1. Offload pays mainly by removing victim delay.

**Exposure ratio.** This ratio decides how much staging can save over `reactive`:

$$R_x(L, M_h, M_r) = \frac{T_{miss}(M_h, M_r)}{J^{off}(L, 0)} \approx \Gamma \cdot \frac{M_h}{L} + \frac{M_r}{L} + \frac{\tau_x}{J^{off}(L,0)}, \qquad \Gamma = \frac{\kappa\, \eta_P F}{2 P_m B_x}$$

Γ is a constant for each model and hardware pair, like NanoFlow's $Compute/MemBW$ factor. It compares moving one token's KV with recomputing its dense FLOPs. The $M_h$ coefficient is at most Γ, because $J^{off}$ per token also includes attention. The $M_r$ coefficient is about 1, because a recomputed token costs about as much on P as a token of the append.

The table in §1.3 shows Γ below 1 on every link, so pulling KV is always cheaper than recomputing it. Staging still matters:

- $M_r/L$ is large when several inline turns precede a long append of a few thousand tokens. This term does not shrink with a faster link.
- $M_h/L$ can be large when P lacks most of a long session, such as after an eviction.
- $\tau_x$ adds a fixed cost to every transfer.

### 3.2 Heatmaps

`regimes.py` draws two heatmaps in NanoFlow's style. Cells at the experiment point respect the 40,960-token context bound.

- **Φ heatmap.** Rows are the P/D comparison points from §1.3 plus the calibrated A40 point. Columns are append buckets based on TraceLab Figure 2: 10–100, 100–1k, 1k–4k, 4k–10k and 10k–40,960. Panels are $b \in \{4, 16, 32\}$, plan 04's load points, each at the largest $\bar X$ in {4k, 16k} with $b \bar X \le K_D$.
  - The model predicts Φ < 1 below $L^*_0$ and Φ > 1 above it.
  - Each column carries the bucket's step share and token share as overlays: from each project benchmark with a bootstrap interval, and from untruncated TraceLab (§8.3). TraceLab's last bucket counts every append of 10k tokens or more.
- **$R_x$ heatmap.** It has the same rows. Columns are $(L; M_h, M_r)$ points with $L + M_h + M_r < 40{,}960$: (1k; 8k, 0), (1k; 0, 8k), (4k; 8k, 0), (4k; 0, 8k), (4k; 32k, 0) and (4k; 0, 32k). Further columns give the median long resume under `reactive` for each project benchmark, from `gap.py`'s replay. Cells above about 0.1 mark where prediction can pay.

T-M2 adds the single-instance quantities ($T_{dec}$, $L_{free}$ and the decode slowdown) for the calibrated A40 and 4090 points.

### 3.3 Projected benefits at the experiment point

These are predictions for Qwen3-1.7B on the A40. §4 compares them with measurements. They rest on these assumptions, which calibration replaces:

- spec-sheet roofline with $\eta = 1$;
- $T_{ovh} = 3$ ms per iteration;
- $T_{rt} = 5$–$10$ ms, with 7.5 ms as the point value;
- $\tau_x = 0$, $\epsilon_x = 0$, $Q_P = 0$ and $\lambda = 1$;
- $B_x = 32$ GB/s;
- the reference load $b = 16$ victims at $\bar X = X = 16\text{k}$, and also at 4k.

Real η is below 1, so measured compute times will be longer. That raises the slowdown, the stall and $T^P_{rc}$. It lowers the staging share for pulled tokens and raises it for recomputed tokens.

**Iteration times at $b = 16$.**

| Quantity | $X = \bar X = 4\text{k}$ | $X = \bar X = 16\text{k}$ |
|---|---|---|
| $T_{dec}$, memory-bound | 19 ms | 54 ms |
| One 2,032-token chunk at prefix $X$ | 66 ms | 105 ms (47 ms dense, 54 ms attention) |
| $L_{free}$ | about 540 tokens | about 1,000 tokens |

**Short-append saving of routing over `upstream_offload`.** A short append below $L_{free}$ rides free on D, while offload pays the two hops, P's prefill and the pull (claim 1). At 16k context this is about 36 ms for a 512-token append (33–38 ms over the $T_{rt}$ range). It is about 18 ms for a 128-token append, where P's iteration is memory-bound.

**Decode slowdown during a long inline append.** For a 16k-token append, using §2.2:

| Context | Chunks | Mean slowdown | Stall per victim, $\Delta T(16\text{k})$ | Victim delay $V^{in}$ |
|---|---|---|---|---|
| 4k | 9 | 4.2x | 0.55 s | 8.8 s |
| 16k | 9 | 2.2x | 0.59 s | 9.5 s |

The slowdown is larger at short context because $T_{dec}$ is shorter. The stall changes little, because a shorter context lowers both the chunk time and $T_{dec}$.

**Staging gain over `reactive`.** When the wait covers the staging time, staging removes $T_{miss}(M_h, M_r)$ from a long resume's TTFT. Take a 4k-token long resume at $b = 16$ and $\bar X = 16\text{k}$, where P holds nothing else of the session, so $X = M_h + M_r$. Then:

- `reactive` TTFT is $T^{off}_{res}(L, T_{miss})$ and staged TTFT is $T^{off}_{res}(L, 0)$, from §2.4;
- $T_{miss} = T_x(M_h) + T^P_{rc}(M_r)$, with $T^P_{rc}$ from the chunk sum in §2.3;
- the share removed is $T_{miss} / T^{off}_{res}(L, T_{miss})$.

| Pulled $M_h$ | Recomputed $M_r$ | $T_{miss}$ | `reactive` TTFT | Staged TTFT | Share removed |
|---|---|---|---|---|---|
| 8k | 0 | 29 ms | 270 ms | 240 ms | 11% |
| 32k | 0 | 117 ms | 515 ms | 398 ms | 23% |
| 0 | 8k | 252 ms | 491 ms | 240 ms | 51% |
| 0 | 32k | 1.62 s | 2.02 s | 398 ms | 80% |

Under `reactive`, the recomputed rows are the common case, because every inline turn since the last offload adds to $M_r$ (§2.3). The pulled rows apply under `upstream_offload` after an eviction. They are also the whole story if plan 04's direct-D probe finds a way to obtain handles.

**Sensitivity to model size.** The same projections for the other Qwen3 sizes on the A40, at $b = 16$ and 16k context unless noted:

| Quantity | Qwen3-0.6B | Qwen3-1.7B | Qwen3-4B |
|---|---|---|---|
| $L_{free}$ | 1,390 | 1,030 | 580 |
| Short-append saving, $L = 512$ | 28 ms | 36 ms | 72 ms |
| Slowdown, 16k append, 16k context | 1.8x | 2.2x | 3.9x |
| Slowdown, 16k append, 4k context | 3.3x | 4.2x | 6.5x |
| Stall per victim, 16k append | 0.37 s | 0.59 s | 1.9 s |
| $T_x$, 8k / 32k pulled | 29 / 117 ms | 29 / 117 ms | 38 / 151 ms |
| Share of a 4k long resume, 8k / 32k pulled | 14% / 26% | 11% / 23% | 7% / 14% |
| $T^P_{rc}$, 8k / 32k recomputed | 129 ms / 1.13 s | 252 ms / 1.62 s | 584 ms / 3.92 s |
| Share of a 4k long resume, 8k / 32k recomputed | 42% / 77% | 51% / 80% | 54% / 81% |

A larger model raises interference and the short-append saving. It lowers the staging share for pulled tokens, because its prefill grows faster than its KV per token. The share for recomputed tokens stays high at every size, because recompute grows with prefill.

### 3.4 Gate predictions

**Interference is measurable.** At $b = 16$ and 16k context, each chunk of a long append raises the victims' inter-token gap from 54 ms to about 105 ms, and a 16k append does this for 9 iterations. At 4k context the gap rises from 19 ms to 66 ms. Appends below $L_{free}$ (about 1,000 tokens at 16k, 540 at 4k) should show no measurable interference. The roofline predicts that the gate passes for appends of 2k tokens or more at either context.

**Staging gains are measurable over `reactive`.** The gain per long resume is $\min\left(T_{miss}(M_h, M_r), (W - t_{pred})^+\right)$. With pulled tokens only, it is 29 ms at 8k and 117 ms at 32k, or 11% to 23% of the resume's TTFT. With recomputed tokens, it is 252 ms at 8k and 1.6 s at 32k, or 51% to 80%. The predictions are:

- In a controlled test with fixed $(M_h, M_r)$ and a wait that covers $T_{miss}$, the gain is measurable when TTFT varies across repeats by less than about 5%. The pulled-only 8k point is the hardest case. Every point with $M_r \ge 4\text{k}$ should pass by a wide margin.
- The gate's `resume` microbenchmark needs a session with `D`-routed turns since its last P turn for $M_r$ to be nonzero (§4.1). A pull on return directly after a P-routed turn measures only the pulled rows.
- In replay, each long resume's gain depends on how many inline tokens precede it and on whether $W$ covers $T_{miss}$. An $M_r$ of 4k at 16k context already gives about 0.19 s. A wait shorter than $t_{pred} + T_{miss}$ caps the gain at $W - t_{pred}$. The mean gain is then diluted by the share of long resumes.
- A measured $B_x$ below 32 GB/s, or a large $\tau_x$, raises the pulled part. An $\eta_P$ below 1 raises the recomputed part by $1/\eta_P$.

`regimes.py` recomputes these predictions with calibrated parameters and the $(M_h, M_r)$ distribution of the project traces under `reactive`, with bootstrap intervals (§8.6).

## 4 Validation against measurements

Plan 04 owns how each quantity is measured. This section lists what the model needs and what it compares.

### 4.1 Parameters that must be measured

The A40 point needs every row. The 4090 point needs only the single-instance rows, because its P and D share one GPU. Grid points are limited by the context bound and by KV capacity: $X + n \le 40{,}960$ and $b \bar X \le K_D$.

| Symbol | Quantity | Points the fit needs | Hardware points |
|---|---|---|---|
| $T_{dec}(b, \bar X)$ | Decode iteration time | $b \in \{1, 4, 16, 32, 64\}$, $\bar X \in \{2\text{k}, 8\text{k}, 32\text{k}\}$ | A40, 4090 |
| $T_{it}(n, X, b)$ | Mixed iteration time | $n \in \{64, 256, 1\text{k}, C-b\}$, the same $b$ and $X$ | A40, 4090 |
| $T^P_{it}(n, X, 0)$ | Prefill with a prefix hit | $n \in \{256, 2\text{k}, 8\text{k}, 16\text{k}, 32\text{k}\}$, $X \in \{0, 8\text{k}, 24\text{k}\}$ | A40, 4090 |
| $T^P_{rc}$, $t_{rc,0}$, $t_{rc,1}$ | Recompute cost of $M_r$. Fitted from the prefill microbenchmark above as $T^P_{pf}(n, X) \approx n\,(t_{rc,0} + t_{rc,1}(X + n/2))$ plus a fixed term. | The prefill points | A40, 4090 |
| β, $K_P$, $K_D$ | Block size and KV capacity | Startup log | A40, 4090 |
| $\tau_x, B_x$ | Transfer time in both directions | $n \in \{64, 1\text{k}, 8\text{k}, 32\text{k}\}$ tokens | A40 |
| $T_{rt}$ | Extra time of the two-hop offload path, with no transfer | Offload of a tiny append | A40 |
| $\epsilon_x$ | Slowdown of D's iterations during a transfer | $b = 16$, transfers of 8k and 32k | A40 |
| $T_{miss}(M_h, M_r)$ | Resume TTFT of a pull on return after `D`-routed turns, and of the staged route | $M_h \approx 1\text{k}$; $M_r \in \{0, 4\text{k}, 16\text{k}\}$; $b \in \{0, 16\}$ | A40 |
| $Q_P(\rho_P)$, $v_S$ | P queueing delay against utilization | $\rho_P$ from 0.2 to 0.9 | A40 |
| Retention | Whether a staged prefix is still reused after a wait $W$: unloaded, with $b = 16$ victims on D, and with a concurrent prefill stream on P | $W \in \{1, 10, 60\}$ s | A40 |
| Direct-D handle | Whether any request form sent directly to D returns a handle that covers the whole context (plan 04's direct-D probe). If one does, $M_r = 0$. | Probe | Where plan 04 runs G1 |
| $t_{pred}$ | Predictor latency | From plan 03 | Proxy host |

### 4.2 Comparisons

Plan 04 supplies the microbenchmark CSVs under `runs/micro/`. `calibrate.py` is the only place parameters are fitted. At each hardware point, it fits by least squares on half of the points and predicts the other half:

- **A40:** $\eta_P$, $\eta_D$, $T_{ovh}$, $B_{mem}$, $t_{rc,0}$, $t_{rc,1}$, $B_x$, $\tau_x$, $T_{rt}$, $\epsilon_x$ and $v_S$.
- **4090:** $\eta_D$, $\eta_P$, $T_{ovh}$, $B_{mem}$, $t_{rc,0}$ and $t_{rc,1}$. No transfer parameters are fitted, because P and D share one GPU.

The 4090 fit tests whether the roofline's hardware scaling holds between two GPUs. Only the A40 parameters feed `thresholds.yaml`.

The validation table follows NanoFlow Table 2. Rows marked A40 have no 4090 column.

| Row | Spec projection (§3.3) | Calibrated prediction | Measured | Error |
|---|---|---|---|---|
| $T_{dec}$ at each $(b, \bar X)$ | | | | |
| $T_{it}(n)$, $L_{free}$ and $\Delta T(L)$ for $L \in \{256, 1\text{k}, 4\text{k}, 16\text{k}\}$ | | | | |
| Decode slowdown and stall per victim at 4k and 16k context | | | | |
| $T^P_{it}(L)$ and $T^P_{rc}(M_r)$ | | | | |
| $T_x(M_h)$ for both directions (A40) | | | | |
| $T_{miss}(M_h, M_r)$ for each $M_r$ point (A40) | | | | |
| Short-append saving over `upstream_offload` (A40) | | | | |
| Inline, offload, reactive and staged resume TTFT in the controlled interference test (A40) | | | | |
| Victim inter-token gap during the overlap | | | | |

**Acceptance.** The calibrated model must reach a median absolute error of at most 15% on held-out iteration and transfer points, and at most 20% on resume TTFT. If a term misses, `cost.py` replaces it with piecewise-linear interpolation of the measured curve. The fit and the error are reported. The roofline is used only for the comparison points and the §3.3 projections.

**End-to-end check.** After plan 04's experiment matrix, `gap.py` predicts each policy's mean $J$ and its gap to `oracle` on the same traces and load. The check compares the predicted and measured policy rankings and gap sizes, each with its bootstrap interval.

## 5 Optimal bound

The bound is per-resume oracle routing with free staging. Every resume takes the cheaper route, and the missing prefix reaches P in zero time at zero cost:

$$J^{opt} = \sum_i \min\left(J^{in}_i(L_i),\ J^{off}_i(L_i, e{=}0)\right)$$

This bound applies to any policy that chooses inline or offload per resume and may stage during waits. Under the per-resume model, any such policy pays at least the minimum of the two routes, plus nonnegative exposure and waste.

The bound includes the $Q_P$ produced by its own offload set, so it is not reachable when P is congested. The `oracle` policy in plan 03 differs from this bound: it stages for real, so it still pays exposure when $W < t_{pred} + T_{stage}$, and it pays P's real queueing, including its warm-up recomputes.

## 6 Gap to optimal for each policy

`gap.py` runs each session's resumes in order and applies the state update from §2.3 for each policy. So $M_h$ and $M_r$ accumulate according to that policy's own routing. Eviction uses an LRU model of P's cache with capacity $K_P$. Sessions are interleaved by timestamps built from $W$ and the modeled turn times. Each policy's gap is $J^{\pi} - J^{opt}$, split into four loss terms:

| Policy | Misrouted resumes | Exposed missing prefix | Wasted staging | P queueing |
|---|---|---|---|---|
| `upstream_offload` | Short appends sent to P: $J^{off} - J^{in}$ for $L < L^*_0$ | $T_{miss}(M_h, 0)$ with $M_h$ about one assistant output, often below $\theta_r$. Large only after an eviction. | None | Highest, since every resume goes to P |
| `decode_inline` | Long appends kept on D: $J^{in} - J^{off}$ for $L \ge L^*_0$ | None | None | None |
| `reactive` | Appends with $L^*_0 \le L < L^*(b, M_h, M_r)$, kept inline because $T_{miss}$ is on the critical path | $T_{miss}(M_h, M_r)$ on each offload, mostly the recompute of $M_r$ | None | Same offload set as `oracle`, plus the recompute of $M_r$ in each offload |
| `predictive` | Missed long appends, routed as in `reactive` | $(t_{pred}+T_{stage}-W)^+$ on caught long appends; $T_{miss}$ on missed ones | $C_{waste}$ for each false positive | `oracle`'s, plus wasted recomputes |
| `oracle` | None | $(t_{pred}+T_{stage}-W)^+$ only | None | Its own offload set and warm-ups |
| `stage_always` | As `oracle` | $(t_{pred}+T_{stage}-W)^+$ only | $C_{waste}$ for every short output | Its offload set plus a warm-up at every tool call |

Each data source runs at the points it fits (§8.1). Project traces run at the experiment point, with a bootstrap interval on every gap. TraceLab runs at the comparison points. The parametric sessions of §8.4 run at both. Each result is reported per source.

## 7 What the model motivates

### 7.1 Offload thresholds

Plan 03 routes with two thresholds:

- $L^*_0(b)$ applies when the prefix is staged on P.
- $L^*(b, m_h, m_r)$ applies when $m_h$ tokens must be pulled and $m_r$ recomputed on the critical path.

Linearize §2 for $L$ above $L_{free}$, at prefix $X$:

- $t_D = (2P_m + aX)/(\eta_D F)$ is the marginal cost of a prefill token on D.
- $s_{off} = (2P_m + aX)/(\eta_P F) + \kappa/B_x$ is the cost of a token on the offload path.
- $F_{off} = T_{rt} + Q_P + T_{ovh} + \tau_x + T_{dec}$ is the fixed cost of offloading.

When the prefix is already on P:

$$L^*_0(b) \approx L_{free}(b) + \frac{F_{off} - T_{dec} + s_{off}\,L_{free}(b)}{(1+\lambda b)\,t_D - s_{off}}$$

This applies when $(1 + \lambda b)\, t_D > s_{off}$. Otherwise $L^*_0 = \infty$, which means offload never pays. When the missing prefix is on the critical path, as in `reactive`:

$$L^*(b, m_h, m_r) \approx L^*_0(b) + \frac{T_{miss}(m_h, m_r)}{\text{slope}(b)}, \qquad \text{slope}(b) = (1+\lambda b)\,t_D - s_{off}$$

The approximation holds while $L^* \le c$. Above $c$, the slope follows §3.1's limit of Φ. `regimes.py` solves the exact piecewise equations numerically.

Four consequences follow:

- $L^*_0$ tracks $L_{free}$ once victims are present, because each prefill token above $L_{free}$ delays all $b$ victims.
- With no victims and equal GPUs, $L^*_0$ is unbounded.
- Recomputed tokens move $L^*$ far more than pulled ones, by the ratio in §2.3. After a run of inline turns, `reactive` keeps medium appends inline and pays the victim stall that offloading would avoid. A staged resume uses $L^*_0$, so staging removes this loss too.
- Routing uses $\lambda = 1$. `regimes.py` also reports $L^*_0$, $L^*$ and the waste ratios at $\lambda \in \{0, 0.5, 1\}$ as a sensitivity analysis (T-M6). Only $\lambda = 1$ goes to plan 03. At $b = 16$ and 16k context, $L^*_0$ is about 1,200 at $\lambda = 0.5$. At $\lambda = 0$ with equal GPUs, offload never pays.

**Worked values.** With the §3.3 assumptions, the exact equations give:

| $b$ | Context | $L^*_0(b)$ | $L^*(b, 8\text{k}, 0)$ | $L^*(b, 0, 8\text{k})$ |
|---|---|---|---|---|
| 4 | 16k | about 540 | about 690 | about 2,690 |
| 16 | 16k | about 1,120 | about 1,150 | about 1,560 |
| 16 | 4k | about 600 | n/a, since $M \le X$ | n/a |
| 32 | 4k | about 930 | n/a | n/a |

At $b = 16$, an 8k pull moves the threshold by about 40 tokens, while an 8k recompute moves it by about 440. `reactive` still offloads most long appends and pays $T_{miss}$ on each. At $b = 4$, the slope is shallower, and 8k recomputed tokens move the threshold past one chunk.

**Published file.** `regimes.py` writes `analysis/model/thresholds.yaml` from the calibrated A40 parameters at $\lambda = 1$. Plan 03's proxy reads it through `final_thresholds(b, m_h, m_r)` and `should_stage`. It holds:

- `objective: completion_time` and $\lambda = 1$, so the proxy can check that its `cost.objective` matches;
- a grid of $b$ values and $L^*_0(b)$ at each;
- slope(b) at each $b$, plus the $L^*$ value above which the linear form fails;
- the transfer function: $\tau_x$, $B_x$, κ and $\theta_r$, with $T_x(m) = \tau_x + \kappa m / B_x$;
- the recompute cost: $t_{rc,0}$ and $t_{rc,1}$, with $T^P_{rc}(m) = m\,(t_{rc,0} + t_{rc,1} X_{eval})$;
- the waste ratios $c_{w,x}(b)$ and $c_{w,rc}(b)$ at each $b$ (§7.2);
- the evaluation context $X_{eval}$, at which $L^*_0$, the slope and $T^P_{rc}$ are evaluated. It is the median context at resumes in the project traces.

From these, the proxy computes $T_{miss}(m_h, m_r)$ as in §2.3, then $L^*(b, m_h, m_r) = L^*_0(b) + T_{miss}(m_h, m_r)/\text{slope}(b)$. It interpolates linearly in $b$ and clamps at the grid ends.

### 7.2 Staging condition

At the tool call, $L$ is unknown. Staging lowers expected cost exactly when:

$$p\; \mathbb{E}_W\!\left[\Delta_{off}(L, M_h, M_r, W)\right] > (1-p)\; C_{waste}(M_h, M_r)$$

The gain from staging a long append is the reactive cost minus the staged cost:

$$\Delta_{off} = \min\left(J^{in}(L),\ J^{off}(L, T_{miss})\right) - J^{off}\left(L, (t_{pred} + T_{stage} - W)^+\right)$$

When `reactive` would offload anyway, and staging uses `pull`, the gain is the hidden part of the missing-prefix time:

$$\Delta_{off} = \min\left(T_{miss}(M_h, M_r),\ (W - t_{pred})^+\right)$$

Write $\bar c_w = C_{waste}(M_h, M_r)/T_{miss}(M_h, M_r)$ for the waste per second of hidden time. It blends $c_{w,x}$ and $c_{w,rc}$ by the pulled and recomputed shares of $T_{miss}$. The condition then becomes:

$$\mathbb{E}_W\!\left[\min\left(1, \frac{(W - t_{pred})^+}{T_{miss}}\right)\right] > \frac{1-p}{p}\, \bar c_w$$

- A rule of the form "stage when the predicted wait is at least α times the staging time" has $\alpha = \frac{1-p}{p} \bar c_w$. α is not a free knob.
- A wait shorter than the staging time still pays when the waste is low.
- When the wait covers the staging time, the condition reduces to $p > \bar c_w/(1 + \bar c_w)$.

**Worked value.** Take $b = 16$, $\lambda = 1$, $\epsilon_x = 0.046$, $\rho_x = 0.02$, $\rho_P = 0.2$, $v_S = 1$ and $q_{ev} = 0$.

- $c_{w,x} = 16 \cdot 0.046 + 0.02 = 0.76$ and $c_{w,rc} = 0.2/0.8^2 = 0.31$.
- When the wait covers the staging time, staging a pulled prefix pays for $p > 0.43$, and staging a recomputed prefix pays for $p > 0.24$.
- At $\rho_P = 0.5$, $c_{w,rc} = 2.0$, and the recompute bound rises to $p > 0.67$.

$\rho_P$ at each $b$ in `thresholds.yaml` comes from `gap.py`'s replay of the project traces under `reactive` at that $b$.

### 7.3 Required precision and recall

Consider staging decisions labelled at $L^*_0$, with precision π and recall ρ. Let $N_L$ be the number of long resumes. Let $\bar\Delta$ be the mean of $\Delta_{off}$ over long resumes, and $\bar C_w$ the mean waste over short ones. The gain of `predictive` over `reactive` is:

$$G(\pi, \rho) = \rho\, N_L \left[\bar\Delta - \frac{1-\pi}{\pi}\, \bar C_w\right]$$

The predictor breaks even at precision:

$$\pi_{min} = \frac{\bar C_w}{\bar\Delta + \bar C_w}$$

The fraction of the `reactive`-to-`oracle` gap that it closes is:

$$f = \rho\left[1 - \frac{1-\pi}{\pi}\cdot\frac{\bar C_w}{\bar\Delta}\right]$$

Staging on every tool call is a predictor with precision $p_L$ and recall 1. A learned predictor is therefore needed only when:

$$\frac{\bar C_w}{\bar\Delta} > \frac{p_L}{1 - p_L}$$

Otherwise staging always is near the oracle. Plan 03's `stage_always` policy is this predictor, so [04_benchmarking.md](04_benchmarking.md) measures the condition directly by pairing `predictive` against it.

**Evaluation at the experiment point.** When waits cover the staging time, $\bar C_w / \bar\Delta \approx \bar c_w$.

- At $b = 16$, $\bar c_w$ lies between 0.31 (recomputed, $\rho_P = 0.2$) and 0.76 (pulled) from §7.2. A learned predictor is then needed when $p_L$ is below about 0.24 to 0.43.
- The victim term alone gives $c_{w,x} = 16\,\epsilon_x$. At $p_L = 0.1$, it exceeds $p_L/(1-p_L)$ once $\epsilon_x > 0.7\%$, against the bound of about 5% in §2.5.
- Staging always sends a warm-up to P at every tool call. Each one recomputes the session's $M_r$, which raises $\rho_P$ and so $c_{w,rc}$.
- Staging always also keeps every live session's prefix on P. With $K_P \approx 350\text{k}$ tokens, that fails beyond about 20 sessions at 16k context, so $q_{ev}$ rises with load and adds to $\bar c_w$.

The verdict depends on the workload only through $p_L$. The sweep in §8.4 reports it for $p_L$ from 0.01 to 0.4. As an overlay, TraceLab Figure 2 puts over 90% of steps under 1k tokens, so $p_L$ near $L^*_0 \approx 1{,}100$ is about 0.05 to 0.10, well inside the region where a learned predictor is needed. The project traces' $p_L$ is reported with its bootstrap interval.

`gap.py` plots contours of $f$ over (π, ρ) with the line $\pi = \pi_{min}$. The plot marks staging always and plan 03's offline predictor accuracy, both with bootstrap intervals.

### 7.4 Win region

`winregion.py` plots the predictive gain over the tool wait $W$ and the append length $L$. The gain is the cost of the best of `reactive`, `upstream_offload` and `decode_inline`, minus the cost of `oracle`. $M_h$, $M_r$ and $b$ are fixed per panel.

The region is bounded below by $L^*_0$ and on the left by $W = t_{pred}$. The gain saturates at $W = t_{pred} + T_{miss}(M_h, M_r)$. Panels:

- the calibrated A40 point at the project traces' median $(M_h, M_r)$ of long resumes under `reactive`;
- the calibrated A40 point with pulled tokens only, for comparison;
- the Llama-3.1-8B point over 400G RDMA, which shows the structure when $T_x$ is large relative to prefill.

At the A40 point with theoretical PCIe Gen4 bandwidth, $T_x(M_h) \le \tau_x + 147$ ms for any $M_h$ below 40,960 tokens. $T^P_{rc}(M_r)$ reaches about 1.9 s at $M_r = 36\text{k}$. So the saturation point lies within the range of ordinary tool waits, and whether $W$ covers $T_{miss}$ is a property of the workload. The project traces' density of $(W, L)$ is overlaid with its bootstrap band. TraceLab's density is a labelled overlay only, because its waits include approval and network time (§8.3).

## 8 Workload data

### 8.1 Role of workload data

The necessity argument rests on the per-resume claims in §3. Workload data sets how often each case occurs. It enters aggregates as weights and figures as overlays. Three sources play distinct roles:

| Source | Role | Points |
|---|---|---|
| Project traces (plan 02) | The only source of $L$, $W$, $X$, $M_h$, $M_r$ and $d$ at the experiment point | Experiment point |
| TraceLab v0.0.1, untruncated | Production-like overlay, and the workload at the comparison points | Comparison points, overlays |
| Parametric sessions (§8.4) | Sensitivity of the aggregate conclusions to workload shape | Both |

### 8.2 Project traces

Plan 02's session JSONL (`traces/schema.py`) supplies the experiment point:

| Quantity | Source |
|---|---|
| $L$ | The turn's appended segment from `replayer.session.plan_session`, the same value plan 03 uses as `n` |
| $W$ | The wait the replayer applies: `Turn.wait_s`, or the turn's `Observation.latency_s` values combined as in `replayer/latency.py` |
| $d$ | `Turn.assistant_len_tokens` |
| $X$ | `initial_len_tokens` plus the appended segments and assistant outputs before the tool call |
| $M_h$, $M_r$ | `gap.py`'s replay of each session through each policy's routing and the state update in §2.3 |

SWE-bench Verified and BrowseComp-Plus are analysed separately. The sessions are the evaluation halves from plan 03's split, which plan 04 replays.

**Character-to-token ratio.** $r_{ct}$ converts TraceLab's character counts to Qwen3 tokens. It is one global ratio, $\sum$ `output_len_tokens` / $\sum$ `output_chars` over all project-trace observations. TraceLab's tool names do not map onto mini-SWE-agent's command words, so no per-tool ratio is used. As a sensitivity check, the TraceLab overlays are recomputed with each benchmark's own ratio and the change is reported. Until plan 02's traces exist, $r_{ct}$ is swept over a bracket, and TraceLab results are labelled provisional.

### 8.3 TraceLab

`workload.py` loads `uw-syfi/TraceLab` at release `v0.0.1` into the gitignored `data/` directory. The field names below are to be verified against the v0.0.1 schema in step 3.

- Per-tool records give the tool name, `input_chars`, `result_chars`, `tool_wall_latency_ms` and, where present, `tool_internal_latency_ms`.
- Per-step records give `prefix_tokens`, `newly_append_tokens` and `output_tokens`, which supply $X$ and $d$.
- Only steps triggered by tool results become resumes. For parallel calls, $W$ is the maximum latency and $L$ is the sum of the outputs. For sequential calls, $W$ is the sum.
- Characters become tokens as $L = r_{ct} \cdot \text{result\_chars} + w$, where $w$ is the template wrapper size.

**No truncation.** TraceLab sessions are used at their full length. Truncating to 40,960 tokens would keep only each session's early steps, and TraceLab Table 9 shows that early steps are dominated by large appends. Truncation would therefore bias the long-append share upward. TraceLab's contexts exceed the experiment point's bound, so TraceLab is used only at the comparison points and as an overlay.

**Tool filter.** Some tool waits are not tool execution. Steps that include these tools are left out of the $W$ statistics:

- human interaction, such as `AskUserQuestion`;
- sub-agents, such as `Agent`, `spawn_agent` and `wait_agent`;
- `write_stdin`, whose wait is for an interactive process.

Their appends still enter the context, so they still count in the $L$ shares. The filtered share of steps is reported per tool.

**Wait source.** $W$ uses `tool_internal_latency_ms` where present, and `tool_wall_latency_ms` otherwise. Both still include approval and network time. So TraceLab's waits are not used as the experiment point's $W$.

### 8.4 Parametric sensitivity

`sensitivity.py` tests whether the aggregate conclusions hold across workload shapes. It generates synthetic sessions and runs them through `gap.py`'s per-policy replay, so $M_h$ and $M_r$ accumulate under each policy's routing.

Each session draws its turns independently:

- **Append length $L$.** A mixture. With probability $1 - p_L$, a short append from a log-normal below $L^*_0$. With probability $p_L$, a long append from a Pareto tail above $L^*_0$ with index $\alpha$, capped by the context.
- **Wait $W$.** Log-normal with median $m_W$ and log-spread $s_W$.
- **Missing prefix.** $M$ is set by the session shape: the number of turns per session and the median short append, which set how fast $M_r$ grows between offloads. $d$ is drawn from the project traces' empirical distribution.

The grid:

| Parameter | Values |
|---|---|
| $p_L$ | 0.01, 0.02, 0.05, 0.1, 0.2, 0.4 |
| $\alpha$ | 0.8, 1.2, 2.0 |
| $m_W$ | 0.05, 0.2, 1, 5 s |
| $s_W$ | 0.5, 1.5 |
| Turns per session | 10, 30, 100, ending early at the context bound |
| Median short append | 50, 200, 800 tokens |
| $b$ | 4, 16, 32 |

`workload.py` fits the same parameters to each project benchmark and to filtered, untruncated TraceLab. The fitted points must lie inside the grid. The figures mark them.

For each grid point, `sensitivity.py` reports:

- the policy ranking by mean $J$;
- each policy's gap to the bound, split by loss term;
- the fraction of the `reactive`-to-`oracle` gap that staging always closes;
- whether a learned predictor is needed (§7.3).

F-M7 shows these against $p_L$, faceted by $\alpha$ and $m_W$. T-M7 states the parameter range over which each conclusion holds.

### 8.5 Decode batch

$b$ and $\bar X$ come from plan 04's replay logs at its load points, $b \in \{4, 16, 32\}$. Without logs, $b$ comes from TraceLab §7.4's duty-cycle relation. With $N$ concurrent sessions, $b \approx N\, T_{gen}/(T_{gen} + \bar W)$. D's capacity bounds the load: the victims' context plus the held blocks of sessions waiting on tools must fit in $K_D \approx 350\text{k}$ tokens.

### 8.6 Uncertainty

Every aggregate computed from project traces carries a 95% bootstrap confidence interval. This covers shares, $p_L$, gaps, mean gains, precision and recall, and the win-region density. `workload.py` resamples sessions with replacement, 2,000 times, and reports percentile intervals. It resamples whole sessions, because resumes within a session are correlated through $X$, $M_h$ and $M_r$. Each evaluation half holds only about 5 to 25 sessions per benchmark, so the intervals are wide. Conclusions cite the interval, not the point estimate.

## 9 Report figures and tables

| ID | Content | Script |
|---|---|---|
| T-M1 | Notation (§1.1) | Written by hand |
| T-M2 | Model and hardware constants: κ, $P_m$, Γ, $T_{dec}$, $L_{free}$, $t_{rc}$ and $L^*_0$ for each point, with single-instance columns for the 4090 | `constants.py`, `regimes.py` |
| F-M1 | CDFs of $L$ and $W$ with each bucket's token share, marking $L^*_0$ and $t_{pred} + T_{miss}$. Project traces with bootstrap bands; TraceLab as a labelled overlay. | `workload.py` |
| F-M2 | Φ heatmap (§3.2) | `regimes.py` |
| F-M3 | $R_x$ heatmap (§3.2) | `regimes.py` |
| T-M3 | Projected, calibrated and measured costs (§3.3, §4.2) | `calibrate.py` |
| F-M4 | Win region over $W$ x $L$ (§7.4) | `winregion.py` |
| F-M5 | Gap to optimal for each policy, stacked by loss term, for each data source, with bootstrap intervals for project traces (§6) | `gap.py` |
| F-M6 | Fraction of the gap closed over precision and recall, with $\pi_{min}$ and staging always (§7.3) | `gap.py` |
| T-M4 | $L^*_0(b)$, slope(b), $c_{w,x}$, $c_{w,rc}$, $T_x$ and $t_{rc}$ parameters, and $X_{eval}$ handed to plan 03 | `regimes.py` |
| T-M5 | Predicted versus measured policy gaps from the experiment matrix | `gap.py` |
| T-M6 | λ sensitivity: $L^*_0$, $L^*$ and the waste ratios at $\lambda \in \{0, 0.5, 1\}$ (§7.1) | `regimes.py` |
| F-M7 | Policy ranking, gap sizes and the learned-predictor verdict across the parametric sweep, with fitted workload points marked (§8.4) | `sensitivity.py` |
| T-M7 | Parameter ranges over which each aggregate conclusion holds (§8.4) | `sensitivity.py` |

## 10 Scripts and steps

Every script lives in `analysis/model/` and runs as `python -m analysis.model.<name>`. Outputs go to the gitignored `runs/model/`. The one exception is `analysis/model/thresholds.yaml`. It is committed, so the proxy finds it on every machine. Unit tests live in `tests/test_model_cost.py`.

| Script | Inputs | Outputs |
|---|---|---|
| `constants.py` | Qwen3-1.7B `config.json` at the pinned revision (via `transformers.AutoConfig`); comparison-model shapes and spec-sheet rows, kept in the file with source links | `runs/model/constants.json`, T-M2 constant columns |
| `cost.py` | A parameter set (dataclass) | Library: $T_{it}$, $T_{res}$, $V$, $T_x$, $T^P_{rc}$, $T_{miss}$, $J$, $L_{free}$, $L^*_0$, $L^*$, $\Delta_{off}$, $C_{waste}$ |
| `workload.py` | TraceLab v0.0.1, project session JSONL | `runs/model/resumes_<source>.csv` (session, index, tool, $L$, $W$, $X$, $d$), `runs/model/workload_fits.yaml` (§8.4 parameters per source with intervals), $r_{ct}$, F-M1. Library: the session bootstrap. |
| `calibrate.py` | Plan 04 microbenchmark CSVs under `runs/micro/` (format defined by 04), `constants.json` | `runs/model/params_a40.yaml`, `runs/model/params_4090.yaml`, T-M3. This is the only place parameters are fitted. |
| `regimes.py` | Constants, parameters (spec or calibrated), resumes | F-M2, F-M3, T-M2, T-M4, T-M6, §3.3 projections, `analysis/model/thresholds.yaml` |
| `gap.py` | Resumes, parameters, plan 03 predictor scores, plan 04 experiment results | `runs/model/gap_<source>.csv`, F-M5, F-M6, T-M5. Library: the per-policy replay. |
| `winregion.py` | Parameters, resumes | F-M4 |
| `sensitivity.py` | Parameters, `workload_fits.yaml`, the §8.4 grid | `runs/model/sensitivity.csv`, F-M7, T-M7 |

| Step | Work | Exit check |
|---|---|---|
| 1 | `constants.py` | κ = 114,688 B and $a$ = 229,376 for Qwen3-1.7B. Qwen3-4B gives 147,456 B, Qwen3.5-0.8B 12,288 B, Llama-3.1-8B 131,072 B and Llama-3.1-70B 327,680 B. $P_m$ for Qwen3-1.7B matches the safetensors parameter count within 1%. |
| 2 | `cost.py` and tests | Limit cases hold:<br>• $B_x \to \infty$, $\tau_x = 0$ and $M_r = 0$ make `reactive` equal to the bound.<br>• $b = 0$ with equal GPUs gives $L^*_0 = \infty$.<br>• $J$ is monotone in $L$, $M_h$ and $M_r$.<br>• $L \le L_{free}$ gives $\Delta T \approx 0$.<br>• $M_h < \theta_r$ moves $M_h$ into the recompute term.<br>The §3.3 projections and §7 worked values are reproduced from the spec parameters. |
| 3 | `workload.py` on TraceLab | Field names are verified against the v0.0.1 schema. Before the tool filter, it reproduces TraceLab Figure 8 call shares within 1 point, and the Bash median of about 400 ms with a p95 over 1 min. The tool-result step shares match Figure 2's ordering: over 90% of steps under 1k tokens, and most tokens from steps of 10k or more. The filtered share per tool is reported. |
| 4 | `regimes.py` with spec parameters | F-M2, F-M3, T-M2 and T-M6 drafted. |
| 5 | `gap.py`, `winregion.py` and `sensitivity.py` on parametric sessions, and on TraceLab at the comparison points | The bound is at most every policy's cost on every resume. F-M4 to F-M7 are drafted. The sweep grid contains TraceLab's fitted point. |
| 6 | `calibrate.py` with plan 04's microbenchmarks at both hardware points | §4.2 acceptance is met at each point, or the misses are documented and replaced by interpolation. `thresholds.yaml` is committed from the A40 parameters for plan 03. |
| 7 | Rerun steps 4 and 5 with calibrated A40 parameters and project traces | $r_{ct}$ is measured, with per-source sensitivity. Every project-trace aggregate has a bootstrap interval. The sweep grid contains each project benchmark's fitted point. §3.4's predictions are restated with calibrated values. |
| 8 | End-to-end check against plan 04's matrix | T-M5 is filled in, and the predicted and measured policy rankings are compared. |

## Open questions

1. **Link bandwidth and $\tau_x$.** The projections assume 32 GB/s and $\tau_x = 0$. The RunPod pod's measured bandwidth depends on whether UCX uses GPU peer access or stages through host memory. This sets the pulled part of $T_{miss}$.
2. **The size of $\epsilon_x$.** It sets most of $c_{w,x}$ at $b = 16$, and so decides whether a learned predictor beats staging always for pulled prefixes (§7.3).
3. **Context dependence of the thresholds.** $L^*_0$ at $b = 16$ is about 1,120 tokens at 16k context and about 600 at 4k. $T^P_{rc}$ also grows with context. Plan 03's interface takes only $b$, $m_h$ and $m_r$, so `thresholds.yaml` evaluates at $X_{eval}$. If the measured spread on the A40s matters, plan 03 needs a context argument.
4. **Handles for direct D requests.** If plan 04's direct-D probe finds a request form that makes D return a handle covering the whole context, every missing token can be pulled and $M_r = 0$. $T_{miss}$ then reduces to $T_x(M)$, and the staging gain falls to the pulled rows of §3.3.
