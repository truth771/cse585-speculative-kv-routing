# 01 Math model: when tool-output routing pays

This plan defines the per-resume cost model for resuming an agent session after a tool call on a disaggregated P/D deployment. Its outputs and consumers are listed in the interface table of [00_master_plan.md](00_master_plan.md). The sections follow section 3 of Zhu et al., "NanoFlow: Towards Optimal Large Language Model Serving Throughput" ([arXiv 2408.12757](https://arxiv.org/abs/2408.12757)).

## Components

```mermaid
flowchart LR
    HF[(Pinned model config)] --> S[spec.py]
    HW[(Hardware specs)] --> S
    S -->|spec parameters| RT[routing_table.py]
    S -->|spec parameters| G[gap.py]
    TL[(TraceLab JSONL)] --> TA[tracelab.py]
    TA -->|optional bucket shares| TH
    TA -->|replay windows| G
    C[cost.py] --> N[solver.py]
    C --> TH
    C --> G
    N --> RT
    N --> G
    RT --> TY[(thresholds.yaml)]
    RT --> TH[thresholds.py]
    TH --> TR[(Heatmaps and projections)]
    G --> RP[gap_reports.py]
    RP --> GR[(Reference replay reports)]
    TY -.-> P03[Policies, 03]
    MB[(A100 microbenchmarks, 04)] -.-> CAL[calibrate.py]
    C -.-> CAL
    CAL -.->|fitted parameters| TH
    CAL -.->|fitted parameters| G
    PT[(Held-out project traces, 03)] -.-> G
    G -.->|project reactive replay| TH
    EX[(Experiment results, 04)] -.-> G
```

Solid lines show the spec implementation. Dotted lines show downstream use,
calibration and project replay.

| Component | Owns | Interacts with |
|---|---|---|
| `cost.py` | Parameter types and pure cost equations | Imported by the spec, solver and analysis modules |
| `spec.py` | Pinned runtime model shape and uncalibrated hardware and serving assumptions | Loads the checked-in config subset and supplies parameters to the analysis scripts |
| `solver.py` | Exact offload thresholds for a single context and load | Uses the chunked costs without loading trace or reporting dependencies |
| `tracelab.py` | Raw append buckets and context-fitting tool-return windows for the reference run | Reads the public TraceLab release for `thresholds.py` and `gap.py` |
| `routing_table.py` | The routing-table schema, construction and atomic publication | Uses the solver and spec parameters without trace or plotting dependencies |
| `thresholds.py` | The threshold CLI, classification heatmaps and projections | Publishes the routing table with or without TraceLab reports |
| `gap.py` | The replay CLI, per-policy replay and free-staging bound | Passes validated replay rows to `gap_reports.py` |
| `gap_reports.py` | Replay CSVs and figures | Aggregates replay results and computes fixed-state projections |
| `paths.py` | File conflict checks, temporary output storage, and atomic file replacement | Used by both CLIs and the routing-table writer |
| `calibrate.py` | Fitting $\eta_P$, iteration overhead, memory bandwidth, $\eta_D$, link rate and transfer overhead, and the offload round trip, then checking held-out resume points | Reads the prefill, interference, resume and transfer CSVs from plan 04's microbenchmarks and writes a JSON result with parameters, fit errors and checks |

## 1 Key factors

A resume is the request that follows a tool return.

### 1.1 Notation

| Symbol | Meaning | Source |
|---|---|---|
| **Hardware** | | |
| $F$ | Peak dense BF16 FLOP/s of one instance | Spec sheet |
| $\eta_P, \eta_D$ | Fraction of $F$ achieved by prefill on P and by mixed batches on D | Fit |
| $B_{mem}$ | Memory bandwidth of one instance (bytes/s) | Spec sheet, then fit |
| $B_x$ | Effective P-D link bandwidth, per direction (bytes/s) | Measured (04) |
| $\tau_x$ | Fixed cost per KV transfer: handshake, descriptors and notification | Measured (04) |
| $T_{ovh}$ | Fixed cost per engine iteration: launches, scheduling and sampling | Fit |
| **Model** | | |
| $P_m$ | Parameters touched per token, including the LM head. Dense FLOPs per token are $2P_m$. | `config.json` |
| $S_w$ | Weight bytes read per iteration | `config.json` |
| $N_{kv}$ | Number of layers that hold KV | `config.json` |
| $H_q, H_{kv}, d_h, s$ | Query heads, KV heads, head dimension and bytes per element | `config.json` |
| $\kappa$ | KV bytes per token: $2 N_{kv} H_{kv} d_h s$ | Derived |
| $a$ | Attention FLOPs per query-key pair: $4 N_{kv} H_q d_h$ | Derived |
| **Serving** | | |
| $C$ | Chunked-prefill token budget per iteration (`max-num-batched-tokens`, 2048) | `deploy/config.yaml` |
| $X_{max}$ | Context limit: 40,960 tokens | [00_master_plan.md](00_master_plan.md) |
| $\beta$ | KV block size in tokens | vLLM startup log (04) |
| $\theta_r$ | `kv_recompute_threshold`: below this many handle-covered tokens, P recomputes rather than pulls (64) | `deploy/config.yaml` |
| $K_P, K_D$ | KV capacity of P and of D in tokens | Startup log (04) |
| $T_{rt}$ | Extra proxy and HTTP time of the two-hop offload path | Measured (04) |
| $Q_P, \rho_P$ | Queueing delay and utilization of P | Section 2.6 |
| $\epsilon_x$ | Fractional slowdown of D's iterations while a NIXL transfer reads or writes D's memory | Measured (04) |
| **Workload, per resume $i$** | | |
| $L_i$ | Tokens in the replayed observation segment, including its chat-template wrapper | Section 8.1 |
| $W_i$ | Wait applied between an assistant turn and its resume | Section 8.1 |
| $X_i$ | Session context held by D at the tool call | Traces |
| $d_i$ | Tokens of the next assistant output | Traces |
| $b$ | Decode batch on D: requests past their first token, excluding the resuming session (the victims) | Plan 03's decision logs |
| $\bar X$ | Mean context length of the victims | Replay logs |
| $p_L$ | Share of resumes with $L \ge L^*_0$ | Traces |
| **Prefix state, per resume $i$** | | |
| $H_i$ | Length of this session's valid prefix held by P | Section 2.3 |
| $G_i$ | Context length covered by D's latest valid handle for the session, or 0 without one | Section 2.3 |
| $M_{h,i}$ | Missing tokens the handle covers, which P pulls: $(G_i - H_i)^+$ | Section 2.3 |
| $M_{r,i}$ | Missing tokens no handle covers, which P recomputes: $X_i - \max(H_i, G_i)$ | Section 2.3 |
| **Decision and cost** | | |
| $p_i$ | Predicted probability that $L_i \ge L^*_0$ | Predictor (03) |
| $t_{pred}$ | Time from the tool call until staging can start | Predictor (03) |
| $T^P_{rc}(M_r)$ | P's prefill time for the $M_r$ tokens at their prefix | Section 2.3 |
| $T_{miss}(M_h, M_r)$ | Critical-path time to bring P's prefix up to date | Section 2.3 |
| $J_i$ | Cost of resume $i$ | Section 2.6 |

### 1.2 Experiment point: Qwen3-1.7B on an A100 SXM

The experiment point is `Qwen/Qwen3-1.7B` on one NVIDIA A100 SXM4 80GB per instance.
P and D run on two GPUs of one HGX board joined by NVLink 3. `spec.py` reads the
[pinned config](../analysis/model/qwen3_1_7b.json), which contains the model
dimensions and the checkpoint revision published in the routing YAML.
The revision matches `deploy/versions.lock`.

- 28 dense layers, all holding KV, so $N_{kv} = 28$.
- 16 query heads, 8 KV heads, `head_dim` 128, BF16 weights ($s = 2$).
- `hidden_size` 2,048, `intermediate_size` 6,144, `vocab_size` 151,936, tied embeddings.

$$\kappa = 2 \cdot 28 \cdot 8 \cdot 128 \cdot 2 = 114{,}688\ \text{bytes/token} = 112\ \text{KiB/token}$$

$$a = 4 \cdot 28 \cdot 16 \cdot 128 = 229{,}376\ \text{FLOPs per query-key pair}$$

**Parameters.** The 28 layers hold 1.409B parameters, and the tied 151,936 x 2,048 matrix adds 311M as the LM head. So $P_m \approx 1.72\text{B}$ and $S_w \approx 3.44$ GB. The pinned checkpoint stores the embedding and LM head separately; subtracting the duplicate 311,164,928 elements from the stored 2,031,739,904 elements leaves 1,720,574,976 unique runtime weights.

**Attention term.** At a 16k prefix, attention costs 3.76 GFLOPs per prefill token against 3.44 GFLOPs of dense compute. Every prefill and recompute time therefore includes the attention term.

**KV capacity.** At `gpu-memory-utilization` 0.90, each instance holds about 626,000 tokens of KV (the workers report 626,624), so $K_P = K_D \approx 626\text{k}$ tokens. `spec.py` uses 626,000. The startup log gives the exact value.

**Context bound.** $X_i + L_i < 40{,}960$, so $M_{h,i} + M_{r,i} \le X_i$.

### 1.3 Comparison points

Values are spec-sheet rooflines per GPU with $\eta = 1$. Link bandwidths are theoretical per direction. $T_x$(32k) is $\kappa \cdot 32{,}768 / B_x$ with $\tau_x = 0$. $\Gamma$ is defined in section 3.1.

| Model | Hardware, link | $P_m$ | $\kappa$ | $S_w/B_{mem}$ (ms) | $2P_m/F$ (us/token) | $\kappa/B_x$ (us/token) | $\Gamma$ | $T_x$(32k) |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | A40, PCIe Gen4 | 0.60B | 112 KiB | 1.7 | 8.0 | 3.6 | 0.45 | 117 ms |
| Qwen3-1.7B | A40, PCIe Gen4 | 1.72B | 112 KiB | 4.9 | 23.0 | 3.6 | 0.16 | 117 ms |
| **Qwen3-1.7B** | **A100 SXM, NVLink 3** | 1.72B | 112 KiB | 1.7 | 11.0 | 0.38 | 0.035 | 12.5 ms |
| Qwen3-4B | A40, PCIe Gen4 | 4.02B | 144 KiB | 11.6 | 53.7 | 4.6 | 0.086 | 151 ms |
| Qwen3-8B | A40, PCIe Gen4 | 7.57B | 144 KiB | 21.7 | 101 | 4.6 | 0.046 | 151 ms |
| Llama-3.1-8B | H100, RDMA 400G | 7.50B | 128 KiB | 4.5 | 15 | 2.6 | 0.17 | 86 ms |

Sources:

- A100: A100 SXM4 80GB datasheet. 2,039 GB/s, 312 dense BF16 TFLOPS, NVLink 3 at 600 GB/s total, 300 GB/s per direction.
- A40: NVIDIA A40 datasheet. 696 GB/s, 149.7 dense BF16 TFLOPS, PCIe Gen4 32 GB/s per direction.
- H100: NanoFlow Table 1, with one 400 Gb/s NIC per GPU (50 GB/s).
- Model shapes: Hugging Face configs for [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json),
  [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json),
  [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json), and
  [Llama-3.1-8B](https://huggingface.co/meta-llama/Llama-3.1-8B/blob/main/config.json).

## 2 Cost model

The model is per resume and first order. Each resume's effect on other sessions is additive, and load enters only through $b$ and $Q_P$.

### 2.1 Iteration time

An engine iteration runs $n$ new prefill tokens over a prefix of $X$ tokens, plus $b$ decode tokens with mean context $\bar X$. Following NanoFlow's Equations 1 and 2:

$$T_{it}(n, X, b) = T_{ovh} + \max\left(\frac{2P_m(n+b) + a\,n\,(X + n/2)}{\eta F},\ \frac{S_w + b\,\kappa \bar X + \kappa(X+n)}{B_{mem}}\right)$$

- The decode baseline is $T_{dec} = T_{it}(0, X, b)$. It counts the victims' decode compute and KV reads, plus the resuming session's KV read as a common first-order memory cost. Fit decode-only sweep points with $X = 0$ and $b$ equal to the measured stream count.
- $L_{free}$ is the number of prefill tokens a memory-bound decode iteration absorbs before compute time reaches memory time:

$$L_{free}(b, X) \approx \frac{\eta F\, (T_{dec} - T_{ovh}) - 2P_m b}{2P_m + a X}$$

### 2.2 Inline resume on D

vLLM chunks a long append. Each iteration on D carries $c = C - b$ prefill tokens alongside the $b$ decodes, so the append takes $\lceil L / c \rceil$ iterations. Chunk $k$ has $c_k$ tokens and starts at prefix $X_k = X + (k-1)c$.

$$T^{in}_{res}(L) = \sum_{k} T_{it}(c_k, X_k, b)$$

$$V^{in}(L) = b \cdot \Delta T(L), \qquad \Delta T(L) = \sum_{k} \left[T_{it}(c_k, X_k, b) - T_{dec}\right]$$

$V^{in}$ is the total delay the inline prefill adds to the victims. The decode slowdown is the mean of $T_{it}(c_k, X_k, b) / T_{dec}$ over the chunks.

### 2.3 Missing prefix: pulled and recomputed parts

P keeps its own prefix cache, so an offloaded resume needs only the tokens P lacks:

- **Pulled ($M_h$).** The model assumes P-initiated requests export a D handle and plain direct-D requests leave its coverage unchanged. P can pull missing tokens within the handle's reported coverage. [Handle ownership](03_policies.md#d-handle-ownership) and [hardware probe](04_benchmarking.md#g1-standard-pd)
- **Recomputed ($M_r$).** P recomputes missing tokens not covered by a
  valid handle. These can come from later `D`-routed turns, a cold start,
  or handle expiry.

These are [plan 03's](03_policies.md) `m_h` and `m_r`. For the same handle
coverage, the proxy can underestimate missing tokens when P has evicted blocks.

**State.** Per session, the model tracks $H$ and $G$. P reuses only whole blocks, so $H$ is a multiple of $\beta$.

| Event | Update to $H$ | Update to $G$ |
|---|---|---|
| Offload of resume $i$ (`P>D`, `D>P>D`, `Pstaged>D`) | $\beta \lfloor (X_i + L_i)/\beta \rfloor$ | $X_{i+1}$ in simulation. Use reported handle coverage when analyzing hardware logs. |
| Warm-up launches and pulls from D | Unchanged | 0: the pull consumes the handle |
| Warm-up launches without a pull | Unchanged | Unchanged |
| Valid warm-up completes | $\beta \lfloor X_i/\beta \rfloor$ | Unchanged |
| Inline resume (`D`) | Unchanged | Unchanged |
| The handle passes `proxy.d_handle_ttl_s` | Unchanged | 0 |
| P evicts the session's blocks | 0 | Unchanged |

After each turn, $X_{i+1} = X_i + L_i + d_i$. At resume $i$:

$$M_{h,i} = (G_i - H_i)^+, \qquad M_{r,i} = X_i - \max(H_i, G_i)$$

Under `upstream_offload`, $M_h$ is about the last assistant output and $M_r$ is only template tokens. Under `reactive`, each inline turn adds its $L_i + d_i$ to $M_r$.

**Transfer.** A transfer of $n > 0$ tokens costs $T_x(n) = \tau_x + \kappa n / B_x$. With no transfer, $T_x(0) = 0$.

**Recompute.** P recomputes the $M_r$ tokens at their place in the context, from prefix $X - M_r$ to $X$. Its time is P's chunked prefill with $b = 0$ and $\eta_P$, as in section 2.2. The model uses that exact cost; the [proxy lookup](#71-offload-thresholds) integrates a linear per-token fit over the recomputed positions:

$$T^P_{rc}(m) \approx m\,\left(t_{rc,0} + t_{rc,1}\left(X - \frac{m}{2}\right)\right)$$

The fit equals the exact cost when $m$ is a whole number of compute-bound prefill chunks, because the attention term sums exactly over any split of the suffix. Otherwise it underestimates. It charges a partial final chunk only its share of one iteration's overhead. A suffix below about 110 tokens is memory-bound. Its exact cost is close to one full iteration, about 5.6 ms at the experiment point. The roofline gives $t_{rc,0} = 2P_m/(\eta_P F) + T_{ovh}/C$ and $t_{rc,1} = a/(\eta_P F)$, corresponding to 12.5 us and 0.735 ns per token of prefix at the experiment point.

At a fixed ending context, increasing the recomputed suffix can shift chunk
boundaries and slightly lower the roofline estimate. The replay keeps that
chunking, but floors staged append prefill at the fully cached cost to
preserve the free-staging bound.

**Missing-prefix cost.** P's pull completes before P schedules the prefill, so the two parts add on the critical path:

$$T_{miss}(M_h, M_r) = \begin{cases} T_x(M_h) + T^P_{rc}(M_r) & M_h \ge \theta_r \\ T^P_{rc}(M_h + M_r) & M_h < \theta_r \end{cases}$$

Recomputing a token at prefix $X$ costs about $(2P_m + aX)/(\eta_P F)$, and pulling it costs $\kappa/B_x$. At the experiment point the ratio is 37 at a 4k prefix, 60 at 16k and 92 at 32k.

### 2.4 Offload resume on P

With $e$ seconds of missing-prefix time exposed on the critical path:

$$T^{off}_{res}(L, e) = T_{rt} + Q_P + e + T^P_{pf}(L, X) + T_x(L) + T_{dec}$$

$T^P_{pf}(L, X)$ is P's chunked prefill of the $L$ new tokens at prefix $X$. The last two terms are D's pull of the new tokens and D's first decode step.

| Situation | Exposure $e$ |
|---|---|
| No staging (`reactive`, `upstream_offload`) | $T_{miss}(M_h, M_r)$ |
| Staged, finished before the tool returns | $0$ |
| Staged, still running at tool return | $\left(t_{pred} + T_{stage} - W\right)^+$ |

$T_{stage}$ is $T_{miss}(M_h, M_r)$ for a `pull` warm-up and $T^P_{rc}(M_h + M_r)$ for a `recompute` warm-up (plan 03's staging modes).

Transfers slow D's iterations. Let $n_{\mathrm{pull}}$ be the prefix tokens
actually pulled, zero for recompute-only refreshes and warm-ups:

$$V^{off} = b\,\epsilon_x \left[T_x(n_{\mathrm{pull}}) + T_x(L)\right]$$

### 2.5 Staging waste

Staging for an append that turns out short wastes work:

$$C_{waste}(M_h, M_r) = c_{w,x}\, T_x(M_h) + c_{w,rc}\, T^P_{rc}(M_r) + q_{ev}\, \mathbb{E}\left[T_{miss}(M_h', M_r')\right]$$

- **Transfer waste.** $c_{w,x} = b\, \epsilon_x + \rho_x$. The first term is D's slowdown while P reads D's memory, with $\epsilon_x \lesssim B_x / B_{mem}$. $\rho_x$ is the link utilization from critical-path transfers, which the staged bytes delay.
- **Recompute waste.** A wasted recompute delays the requests queued behind it on P. Under the M/G/1 model in section 2.6, the delay per second of added work is:

$$c_{w,rc} = \frac{\rho_P\,(1 + v_S^2)}{2\,(1 - \rho_P)^2}$$

  $v_S$ is the coefficient of variation of P's service time. A `recompute` warm-up puts $M_h$ into this term as well.
- **P cache pressure.** $q_{ev}$ is the probability that the staged blocks evict another session's prefix before that session reuses it, leaving it a missing prefix $(M_h', M_r')$.

The [spec replay](#82-tracelab) models eviction directly. The plan 04 retention
measurements will inform calibrated replay. An unused warm-up can still
update P's cache if the warm-up remains valid.

### 2.6 Cost of a resume

$$J_i = T_{res,i} + V_i$$

$J_i$ is the first-order increase in the total completion time of all sessions caused by resume $i$. This is the `completion_time` objective, which weights victim delay equally with resume delay ($\lambda = 1$).

P's queueing delay is the Pollaczek-Khinchine M/G/1 mean over the offloads and warm-ups the policy sends to P:

$$Q_P = \frac{\rho_P\, \mathbb{E}[S^2]}{2\,\mathbb{E}[S]\,(1-\rho_P)}, \qquad \rho_P = \Lambda_P\, \mathbb{E}[S]$$

$\Lambda_P$ is the arrival rate at P. $S$ is P's service time per request, including any recompute of $M_r$.

## 3 Per-resume claims, classification and projections

Each claim is a function of $(L, M_h, M_r, W, b)$ at a given context:

1. **Short appends lose under offload.** For $L \le L_{free}$, offload costs about $T_{rt} + T^P_{pf}(L, X) + T_x(L)$ more than inline. `upstream_offload` pays this on every short append.
2. **Long inline appends stall the victims.** For $L > L_{free}$, $V^{in}(L)$ grows about linearly in $L - L_{free}$. Above $L^*_0(b)$, inline costs more than offload. `decode_inline` pays this on every long append.
3. **`reactive` exposes $T_{miss}$.** Each long resume that `reactive` offloads pays $T_{miss}(M_h, M_r)$ on the critical path. When $T_{miss}$ lifts $L^*(b, M_h, M_r)$ above $L$, `reactive` keeps the append inline and pays claim 2's stall.
4. **Staging hides $\min\left(T_{miss}, (W - t_{pred})^+\right)$** on each correctly predicted long resume. Each false prediction costs $C_{waste}(M_h, M_r)$.

### 3.1 Classification ratios

**Offload advantage ratio.** It decides inline versus offload once the prefix is on P:

$$\Phi(L, b) = \frac{J^{in}(L)}{J^{off}(L, 0)}$$

$\Phi < 1$ means inline wins. $\Phi > 1$ means offload wins.

**Exposure ratio.** It bounds what staging can save over `reactive`:

$$R_x(L, M_h, M_r) = \frac{T_{miss}(M_h, M_r)}{J^{off}(L, 0)} \approx \Gamma \cdot \frac{M_h}{L} + \frac{M_r}{L} + \frac{\tau_x}{J^{off}(L,0)}, \qquad \Gamma = \frac{\kappa\, \eta_P F}{2 P_m B_x}$$

$\Gamma$ is a constant per model and hardware pair. It compares moving one token's KV with recomputing its dense FLOPs.

### 3.2 Heatmaps

`thresholds.py` draws two heatmaps, with panels $b \in \{4, 16\}$ at $\bar X = 16\text{k}$:

- **$\Phi$ heatmap.** Rows are the comparison points. Columns use TraceLab Figure 2's lower bucket edges (10, 100, 1k and 10k), with the last bucket capped at 40,960. Step and token shares pool providers. The project version will add the calibrated A100 point and use project-trace shares.
- **$R_x$ heatmap.** The same rows. Columns are $(L; M_h, M_r)$ points: (1k; 8k, 0), (1k; 0, 8k), (4k; 8k, 0), (4k; 0, 8k), (4k; 32k, 0) and (4k; 0, 32k). Cells above 0.1 are marked. The project version will also show each benchmark's median long resume under `reactive`.

### 3.3 Projected benefits at the experiment point

These projections use the spec-sheet roofline with $\eta = 1$, $T_{ovh} = 3$ ms, $T_{rt} = 7.5$ ms, $B_x = 300$ GB/s, and $\tau_x = \epsilon_x = Q_P = 0$. Victims and the resuming session are at 16k context.

**Decode and interference.**

| Quantity | $b = 4$ | $b = 16$ |
|---|---|---|
| $T_{dec}$ | 9.3 ms | 20 ms |
| One full chunk ($C - b$ tokens) | 52 ms | 52 ms |
| $L_{free}$ | about 270 tokens | about 740 tokens |
| Short-append saving in $J$ over ready offload, $L = 128$ | 13 ms | 13 ms |
| Short-append saving in $J$ over ready offload, $L = 512$ | -6 ms | 22 ms |
| Mean decode slowdown, 16k append (9 chunks) | 6.1x | 2.8x |
| Stall per victim, $\Delta T(16\text{k})$ | 0.43 s | 0.34 s |
| Victim delay $V^{in}(16\text{k})$ | 1.7 s | 5.4 s |

**Staged versus unstaged offload.** Take a 4k-token resume where P holds
nothing of the session, so $X = M_h + M_r$. If the unstaged route offloads,
the fully hidden share of its TTFT is $T_{miss} / T^{off}_{res}(L, T_{miss})$.
This comparison isolates refresh work. The projection CSV also reports the
route that minimizes the reactive objective and the signed TTFT difference
against that route.

| $M_h$ | $M_r$ | $T_{miss}$ | Unstaged / staged offload TTFT, $b = 4$ | Share, $b = 4$ | Unstaged / staged offload TTFT, $b = 16$ | Share, $b = 16$ |
|---|---|---|---|---|---|---|
| 8k | 0 | 3.1 ms | 103 / 100 ms | 3% | 114 / 111 ms | 3% |
| 32k | 0 | 12.5 ms | 188 / 175 ms | 7% | 199 / 186 ms | 6% |
| 0 | 8k | 127 ms | 227 / 100 ms | 56% | 238 / 111 ms | 53% |
| 0 | 32k | 804 ms | 979 / 175 ms | 82% | 990 / 186 ms | 81% |

### 3.4 Gate predictions

**Interference is measurable.** Each chunk of a long append raises the victims' inter-token gap from 20 ms to about 52 ms at $b = 16$, and from 9 ms to about 52 ms at $b = 4$. Appends below $L_{free}$ show no measurable interference. The gate passes for appends of 2k tokens or more at either load point.

**Staging can reduce TTFT when reactive offloads.** In the matched-pull
case, staging hides $\min(T_{miss}, (W - t_{pred})^+)$ of the refresh.
The table gives the fully hidden limit for the controlled offload comparison.
When reactive instead chooses inline, TTFT and the completion objective can
move in opposite directions: at $b=4$, $M_r=32\text{k}$, inline takes 166 ms
and staged offload takes 175 ms, but staged offload avoids victim delay.
The hardware gate must measure the actual route comparison.

## 4 Validation against measurements

Plan 04 owns the [measurement grid](04_benchmarking.md#microbenchmarks). Validation uses the A100 measurements.

### 4.1 Parameters that must be measured

| Symbol | Quantity | Source |
|---|---|---|
| $T_{dec}(b, \bar X)$ | Decode iteration time | Decode sweep |
| $T_{it}(n, X, b)$ | Mixed iteration time | Interference sweep |
| $T^P_{it}(n, X, 0)$, $t_{rc,0}$, $t_{rc,1}$ | Prefill with a prefix hit and the recompute fit | Prefill sweep |
| $\beta$, $K_P$, $K_D$ | Block size and KV capacity | Startup log |
| $\tau_x, B_x$ | Transfer time in both directions | Transfer sweep |
| $T_{rt}$ | Extra time of the two-hop offload path | Offload of a tiny append |
| $\epsilon_x$ | Slowdown of D's iterations during a transfer | Transfer interference sweep |
| $T_{miss}(M_h, M_r)$ | Exposed prefix refresh on the resume path | Resume-by-route sweep |
| $Q_P(\rho_P)$, $v_S$ | P queueing delay against utilization | P queueing sweep |
| Retention | Whether a staged prefix is still reused after a wait $W$ | Retention sweep |
| $t_{pred}$ | Predictor latency | From plan 03 |

### 4.2 Comparisons

`calibrate.py` is the only place parameters are fitted. It reads plan 04's CSVs under `runs/micro/a100/`. It groups repeats by measurement point and fixes a train/validation partition before fitting, with coverage across relevant loads, lengths and transfer directions. Fit the iteration, recompute and transfer coefficients using the corresponding sweeps. Estimate round-trip overhead, transfer interference and service-time variation from their dedicated measurements. Keep all repeats of a point in the same partition. Report transfer fit errors separately by direction, even when the serving table uses one effective transfer curve.

The validation table follows NanoFlow Table 2:

| Row | Spec projection (section 3.3) | Calibrated prediction | Measured | Error |
|---|---|---|---|---|
| $T_{dec}$ at each $(b, \bar X)$ | | | | |
| $T_{it}(n)$, $L_{free}$ and $\Delta T(L)$ for $L \in \{256, 1\text{k}, 4\text{k}, 16\text{k}\}$ | | | | |
| Decode slowdown and stall per victim | | | | |
| $T^P_{it}(L)$ and $T^P_{rc}(M_r)$ | | | | |
| $T_x(M_h)$ in both directions | | | | |
| $T_{miss}(M_h, M_r)$ for each $M_r$ point | | | | |
| Short-append saving over `upstream_offload` | | | | |
| Inline, offload, reactive and staged resume TTFT | | | | |
| Victim inter-token gap during the overlap | | | | |

**Acceptance.** Report median absolute percentage error on positive held-out measurements. The targets are at most 15% for decode, mixed and P-prefill iteration times and for each transfer direction, and at most 20% for resume TTFT. If a target is missed, report the affected range and diagnose the cause before publishing the E1 table. Any change to the model or serving table needs its own validation on points withheld from the revised fit.

**End-to-end check.** Use `gap.py` for modeled policy gaps to the free-staging bound. Compare predictions with measured runs using `analysis.compare` and the [simulator](07_simulator.md).

## 5 Optimal bound

The bound is per-resume oracle routing with free staging. Every resume takes the cheaper route, and the missing prefix reaches P in zero time at zero cost:

$$J^{opt} = \sum_i \min\left(J^{in}_i(L_i),\ J^{off}_i(L_i, e{=}0)\right)$$

The free-staging lower bound sets $Q_P$ to zero. A projection with policy-dependent queueing can be reported separately as a modeled policy cost. Plan 03's `oracle` pays any exposed warm-up time.

## 6 Gap to optimal for each policy

The TraceLab spec replay is described in section 8. The project-trace replay
is deferred until the trace and experiment inputs are available. Both use the
state update in section 2.3 so $M_h$ and $M_r$ reflect each policy's routing.

- Eviction uses an LRU model of P's cache with capacity $K_P$.
- Sessions are interleaved by timestamps built from $W$ and the modeled turn times.
- The project evaluation uses the Copilot workload and the load points in [plan 06](06_measure_first.md).

Each policy's gap $J^{\pi} - J^{opt}$ splits into four loss terms:

| Policy | Misrouted resumes | Exposed missing prefix | Wasted staging | P queueing |
|---|---|---|---|---|
| `upstream_offload` | Short appends sent to P | $T_{miss}(M_h, 0)$, large only after an eviction | None | Highest: every resume goes to P |
| `decode_inline` | Long appends kept on D | None | None | None |
| `reactive` | $L^*_0 \le L < L^*(b, M_h, M_r)$, kept inline | $T_{miss}(M_h, M_r)$ on each offload | None | `oracle`'s offload set, plus each $M_r$ recompute |
| `stage_always` | As `oracle` | $(t_{pred}+T_{stage}-W)^+$ | $C_{waste}$ for every short output | Its offloads plus a warm-up at every tool call |
| `predictive` | Missed long appends, routed as in `reactive` | $(t_{pred}+T_{stage}-W)^+$ on caught long appends, $T_{miss}$ on missed ones | $C_{waste}$ per false positive | `oracle`'s, plus wasted recomputes |
| `oracle` | Can stay inline when offload would win with free staging | Exposed staging or unstaged refresh | Unused warm-up if state changes after launch | Its offloads and warm-ups |

## 7 What the model motivates

### 7.1 Offload thresholds

Plan 03 routes with two thresholds:

- $L^*_0(b)$ applies when the prefix is staged on P.
- $L^*(b, m_h, m_r)$ applies when $m_h$ tokens must be pulled and $m_r$ recomputed on the critical path.

Linearize section 2 for $L$ above $L_{free}$, at prefix $X$:

- $t_D = (2P_m + aX)/(\eta_D F)$ is the marginal cost of a prefill token on D.
- $s_{off} = (2P_m + aX)/(\eta_P F) + \kappa/B_x$ is the cost of a token on the offload path.
- $F_{off} = T_{rt} + Q_P + T_{ovh} + \tau_x + T_{dec}$ is the fixed cost of offloading.

When the prefix is already on P:

$$L^*_0(b) \approx L_{free}(b) + \frac{F_{off} - T_{dec} + s_{off}\,L_{free}(b)}{\text{slope}(b)}, \qquad \text{slope}(b) = (1+b)\,t_D - s_{off}$$

When $\text{slope}(b) \le 0$, this linear approximation gives no finite crossover. When the missing prefix is on the critical path:

$$L^*(b, m_h, m_r) \approx L^*_0(b) + \frac{T_{miss}(m_h, m_r)}{\text{slope}(b)}$$

The linear form is a one-chunk approximation. The published table uses the
exact chunked equations at all append sizes.

**Worked values.** With the section 3.3 assumptions at 16k context, the exact equations give:

| $b$ | $L^*_0(b)$ | $L^*(b, 8\text{k}, 0)$ | $L^*(b, 0, 8\text{k})$ |
|---|---|---|---|
| 4 | about 540 | about 690 | about 2,690 |
| 16 | about 1,120 | about 1,150 | about 1,560 |

**Published file.** `thresholds.py` writes `analysis/model/thresholds.yaml`
from spec parameters. The serving design uses `final_thresholds(b, m_h, m_r)`
and `should_stage` to consume it. Section 10 lists the work needed before
publishing calibrated parameters.

`solver.py` finds the first integer append at or above which offload is never
more expensive than inline over the legal range. Checking for a sustained
crossing matters because P and D can start new chunks at different lengths.
`thresholds.py` tabulates these crossings over $b$ and $T_{miss}$; the proxy
never applies the linear threshold formula. The spec file uses this format:

```yaml
objective: completion_time      # lambda = 1. The proxy rejects any other value.
params: spec                    # spec, or a100 after calibration.
model_revision: 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
x_eval_tokens: 16384            # Fixed reference context for the spec file.
transfer:
  tau_x_s: 0.0
  b_x_bytes_per_s: 300000000000.0
  kappa_bytes_per_token: 114688
  theta_r_tokens: 64
recompute:
  t_rc0_s_per_token: 1.25e-5
  t_rc1_s_per_token_per_context_token: 7.35e-10
t_miss_grid_s: [0.0, 0.00313, 0.17636]
by_b:                           # One row per integer b from 0 to 16; b = 0, 4 and 16 shown.
  - b: 0
    l_star_tokens: [.inf, .inf, .inf]
    c_w_x: 0.02
    c_w_rc: 0.31
  - b: 4
    l_star_tokens: [452, 485, 2542]
    c_w_x: 0.20
    c_w_rc: 0.31
  - b: 16
    l_star_tokens: [810, 819, 1273]
    c_w_x: 0.76
    c_w_rc: 0.31
```

- `l_star_tokens[i]` is $L^*(b)$ when the missing prefix costs `t_miss_grid_s[i]`. Its first entry, at $T_{miss} = 0$, is $L^*_0(b)$. An unreachable crossing is published as `.inf`. Every spec crossing at $b = 0$ is unreachable, so threshold-based policies keep valid resumes on D at that load.
- Rows start at $b = 0$ and cover every integer $b$ up to the largest modeled load, so the proxy reads an observed $b$ from its own row.
- The grid covers both the exact time to recompute 40,960 tokens and the proxy's recompute estimate on every legal missing prefix. The example shows only the worked points. Recomputing the last 8k tokens of a 16k prefix costs 176 ms; the 127 ms in section 3.3 is for a full 8k prefix recomputed from zero.
- The spec table uses $\rho_P = 0.2$ for the recompute waste coefficient (section 7.2).

The proxy computes $T_{miss}(m_h, m_r)$ from `transfer` and `recompute` as in section 2.3, with $X = \max(X_{eval}, m_h + m_r)$: the table assumes the reference prefix, and a longer missing span implies a longer prefix. At the worked points this reproduces the grid's exact times. The proxy then interpolates `l_star_tokens` linearly in $T_{miss}$ and in $b$, and uses the last row for any larger $b$. The sustained-crossing guarantee applies to exact grid entries at their modeled load and exposure. Interpolation and the integrated recompute fit are approximations; in particular, interpolating across a chunk boundary can underestimate the exact threshold.

### 7.2 Staging condition

At the tool call, $L$ is unknown. In the two-outcome approximation, let $p$ be the probability of a long append and average the saving over long appends and their waits:

$$p\; \mathbb{E}\!\left[\Delta_{off}(L, M_h, M_r, W) \mid L \ge L^*_0\right] > (1-p)\; C_{waste}(M_h, M_r)$$

The gain from staging a long append is the reactive cost minus the staged cost:

$$\Delta_{off} = \min\left(J^{in}(L),\ J^{off}(L, T_{miss})\right) - J^{off}\left(L, (t_{pred} + T_{stage} - W)^+\right)$$

When `reactive` would offload anyway and staging uses `pull`, this is $\min\left(T_{miss}, (W - t_{pred})^+\right)$. Write $\bar c_w = C_{waste}/T_{miss}$ for the waste per second of hidden time. It blends $c_{w,x}$ and $c_{w,rc}$ by the pulled and recomputed shares of $T_{miss}$. The condition becomes:

$$\mathbb{E}_W\!\left[\min\left(1, \frac{(W - t_{pred})^+}{T_{miss}}\right)\right] > \frac{1-p}{p}\, \bar c_w$$

When the wait covers the staging time, it reduces to $p > \bar c_w/(1 + \bar c_w)$.

**Worked values.** Take $\epsilon_x = 0.046$, $\rho_x = 0.02$, $\rho_P = 0.2$, $v_S = 1$ and $q_{ev} = 0$, with waits that cover the staging time:

| $b$ | $c_{w,x}$ | $c_{w,rc}$ | Stage a pulled prefix when | Stage a recomputed prefix when |
|---|---|---|---|---|
| 4 | 0.20 | 0.31 | $p > 0.17$ | $p > 0.24$ |
| 16 | 0.76 | 0.31 | $p > 0.43$ | $p > 0.24$ |

At $\rho_P = 0.5$, $c_{w,rc} = 2.0$ and the recompute bound rises to $p > 0.67$.

The live rule estimates its gain against unstaged offload because the append length and reactive route are unknown at tool time. It subtracts any extra time of the chosen warm-up mode and averages over the empirical wait history. [Serving implementation](../proxy/cost.py)

The spec table uses $\rho_P = 0.2$ for the staging waste coefficient in every row. Build provisional routing thresholds from the measured parameters. Replay `reactive` on the training half of each workload at its confirmed baseline pilot arrival rate. Use the mean of the two workload utilization estimates at each target load to set the shared table's waste coefficients. Report both estimates and the shared value as a model assumption. Reactive uses the offload cutoffs independently of the staging waste coefficients.

### 7.3 Required precision and recall

Label staging decisions at $L^*_0$, with precision $\pi$ and recall $\rho$. Let $N_L$ be the number of long resumes, $\bar\Delta$ the mean of $\Delta_{off}$ over them, and $\bar C_w$ the mean waste over short ones. The gain of `predictive` over `reactive` is:

$$G(\pi, \rho) = \rho\, N_L \left[\bar\Delta - \frac{1-\pi}{\pi}\, \bar C_w\right]$$

The predictor breaks even at $\pi_{min} = \bar C_w/(\bar\Delta + \bar C_w)$. The fraction of the `reactive`-to-`oracle` gap it closes is:

$$f = \rho\left[1 - \frac{1-\pi}{\pi}\cdot\frac{\bar C_w}{\bar\Delta}\right]$$

**Comparison with always staging.** An always-positive classifier has precision
$p_L$ and recall 1. Under the same per-resume assumptions, a predictor beats it
when $G(\pi,\rho) > G(p_L,1)$. Always staging loses to reactive when:

$$\frac{\bar C_w}{\bar\Delta} > \frac{p_L}{1 - p_L}$$

When waits cover the staging time, $\bar C_w / \bar\Delta \approx \bar c_w$. In
the section 7.2 cases, always staging loses to reactive when $p_L$ falls below
the corresponding break-even probability. Staging on every tool call can
also raise P utilization and increase cache pressure. The spec replay models
the latter with LRU; policy-dependent queueing awaits calibration.

[04_benchmarking.md](04_benchmarking.md) measures the verdict directly by
pairing `predictive` against `stage_always`. The TraceLab F-M6 uses
the fixed-state comparison described in section 8.

### 7.4 Win region

F-M4 plots the positive difference between the cheapest unstaged route and
hypothetical staged offload. It holds $M_h$, $M_r$ and $b$ fixed in each panel
and varies tool wait $W$ and append length $L$. It does not replay the oracle.

The per-prefix ready-route crossover bounds the region from below. The
projection treats the prefix as ready at the first emission and stages only
when $W > t_{pred}$. Gain saturates at $W = t_{pred} + T_{stage}$, which can
differ from $t_{pred} + T_{miss}$ in recompute mode. The spec panels show the
TraceLab reference density. The planned project panels are:

- the calibrated A100 point at the project traces' median $(M_h, M_r)$ of long resumes under `reactive`;
- the calibrated A100 point with pulled tokens only, if it helps explain the project result.

The hardware comparison points in section 1.3 are reference projections.

## 8 Workload data

Workload data enters aggregates as weights and figures as overlays.

### 8.1 Project traces

Use the converted Azure GitHub Copilot trace ([plan 06](06_measure_first.md#quick-copilot-test)) for the project workload.

| Quantity | Source |
|---|---|
| $L$ | The turn's appended segment from `replayer.session.plan_session`, the same value plan 03 uses as `n` |
| $W$ | Recorded between-call wait from the trace, applied at the experiment's replay scale |
| $d$ | The next request's generation length in the replay plan, including the final request when applicable |
| $X$ | The planned prompt length before the observation segment, including the assistant generation that caused the tool call |
| $M_h$, $M_r$ | `gap.py`'s replay through each policy's routing (section 6) |
| $b$, $\bar X$ | Decode load from proxy decision and load records, and mean context length from overlapping victim requests |

SWE-bench Verified and BrowseComp-Plus are analysed separately, on the evaluation halves of plan 03's split.

### 8.2 TraceLab

The release of Zhu et al., "TraceLab: Characterizing Coding Agent Workloads for LLM Serving" ([arXiv 2606.30560](https://arxiv.org/abs/2606.30560)), supplies the raw append
distribution and a reference replay. Many contexts exceed 40,960 tokens.
Tool wall waits can include approval and network time. Neither input
represents the experiment workload.

#### Append buckets and replay eligibility

F-M2 uses raw append counts and token sums across the full release. Each
cell uses the geometric midpoint of the part of its bucket that fits the
modeled prefix. Share denominators include rounds outside the plotted range.

Replay uses consecutive tool-only rounds whose call and result IDs match.
The preceding prompt plus assistant output estimates the prefix; subtracting
that prefix from the current prompt estimates the append. Missing timing,
overlapping waits, unmatched tool results, user messages, nonpositive growth,
and context overflow break windows without altering the raw append buckets.
Replay requires room for a first output token.

#### Replay clock

The observed wait spans the first emission to the last result. The latest
tool emission or timestamped assistant text or reasoning event gives a lower
bound on when the full response prefix is ready. Staging starts no earlier
than that bound and the configured prediction delay.

Subsequent turns anchor prefix readiness at modeled response completion and
use only the remaining observed wait. The replay approximates post-first-token
decode time using the final context length.

Trace timestamps retain their integer microseconds. The replay uses finer
integer ticks for modeled durations so Unix timestamp rounding does not
reorder events. When already queued events share a tick, replay applies cache
updates and turn transitions before tool returns, then launches warm-ups. A
return can therefore inform a prediction made at the same time. Within a
kind, ties use source window order, independent of turn outcomes. Events
cannot precede their own causes.

#### Routing, prediction, and F-M6

Replay routes using the per-resume cost at the actual prefix. The
fixed-context threshold labels history and evaluates classifier performance;
it does not choose the route.

The reference predictor uses past observations from the same provider and
falls back to provider-wide history when a tool has too few observations or
the fixed-context threshold is unreachable.
It uses only tools emitted by launch and does not see the current append or
result time. It scores past append and wait pairs against the launch state:
the gain over the cheaper unstaged route, or negative waste if unused.

The replay oracle uses the actual append and wait, but only the cache and
handle state available at launch.

F-M6 prices hypothetical staging on the reactive timeline. It assumes the
launch state survives and does not model changes to other resumes. It prices
the reactive route at tool return, after any handle expiry or cache eviction.
The projection uses the mean signed cost change in each target class. If
both classes are present but the positive-class mean cannot normalize the
gain, F-M6 shows signed gain in seconds.

In the CSV, `mean_waste_s` is the negative of the mean gain for the negative
class, so it can be negative. If staging hurts positives and helps negatives,
gain requires precision below the reported break-even point. The overlay
measures executed stages against the same target. It is not a measurement of
the serving predictor.

#### Staging and cache assumptions

No window starts with its own cached P blocks or a D transfer handle.
An unfinished warm-up depends on the cached blocks present at launch.
Eviction invalidates that dependency even if a later request refills the cache.

A long resume joins a reusable stage even if it is still running and holds
the blocks until completion. A completed, unjoined warm-up is reusable only
while its aligned prefix remains cached.

Warm-up prepares only whole blocks. A staged offload prefills the
partial-block tail together with the append, but transfers only the append
to D. The bound assumes a fully ready prefix.

The reference uses fixed victim load, 16-token blocks, and a 450 s handle
TTL. Route costs use zero P queueing and zero D transfer slowdown. Unused
stages use the waste coefficients from section 7.2. LRU eviction changes
later prefix costs without a separate retention penalty.

## 9 Report figures and tables

| ID | Content | Script |
|---|---|---|
| T-M1 | Notation (section 1.1) | Written by hand |
| T-M2 | Constants: $\kappa$, $P_m$, $\Gamma$, $T_{dec}$, $L_{free}$, $t_{rc}$ and $L^*_0$ for each point | `thresholds.py` |
| F-M1 | CDFs of $L$ and $W$ by TraceLab provider, with token shares and reference thresholds | `gap.py` |
| F-M2 | $\Phi$ heatmap (section 3.2) | `thresholds.py` |
| F-M3 | $R_x$ heatmap (section 3.2) | `thresholds.py` |
| T-M3 | Projected, calibrated and measured costs (section 4.2; deferred) | `calibrate.py` |
| T-M4 | Routing grid and exact-model worked thresholds (section 7.1) | `thresholds.py` |
| F-M4 | Win region over $W$ x $L$ (section 7.4) | `gap.py` |
| F-M5 | Gap to optimal for each policy, stacked by loss term (section 6) | `gap.py` |
| F-M6 | Fixed-state gain over precision and recall, with the always-positive classifier and executed stages (section 8) | `gap.py` |
| T-M5 | Predicted versus measured results from replay trials | [Plan 06](06_measure_first.md) |

## 10 Verification and remaining work

The [run guide](../analysis/model/README.md) lists the spec commands.
The spec checks cover:

- The model shape and unique checkpoint parameters in section 1.2.
- The worked projections, chunk boundaries, and subthreshold pulls.
- The free-staging limit when transfer is free and P needs no recompute.
- The absence of an offload crossing on equal GPUs without decode victims.
- The cost bound and loss decomposition for every replayed resume.

The project evaluation still needs:

1. Fit `runs/model/params_a100.yaml` using the A100 microbenchmarks. Check the
   fit against section 4.2 and document any interpolation used.
2. Use the in-flight session counts that plan 06 sets to replay the training traces under
   `reactive` and publish the calibrated routing table. Record its parameter
   and measurement digests, serving settings and modeled load range. Evaluate
   the predictor against that table and score G5 from the recorded sweep.
3. Use the replay trial results to compare predicted and measured policy costs and rankings.

## Open questions

1. **Link bandwidth and $\tau_x$.** The projections assume 300 GB/s and $\tau_x = 0$. The measured bandwidth depends on whether UCX uses NVLink peer access or stages through host memory. This sets the pulled part of $T_{miss}$.
2. **The size of $\epsilon_x$.** It sets most of $c_{w,x}$ at $b = 16$, so it decides whether `predictive` beats `stage_always` for pulled prefixes (section 7.3).
