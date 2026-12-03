# 01 Math model: when tool-output routing pays

This plan defines the analytic cost model for resuming an agent session after a tool call on a disaggregated P/D deployment. The model argues three claims:

- Both static policies lose, in different regions of append length.
- Routing on the actual length (`reactive`) still pays for the missing prefix on the critical path. P pulls the tokens D's handle covers and recomputes the tokens appended during inline turns.
- Predicting long tool outputs and staging the prefix on P during the tool wait closes part of that gap.

Each claim is a per-resume result. Workload data only weights the claims (§8). The problem, global decisions and interfaces are in [00_master_plan.md](00_master_plan.md). The analysis follows the structure of NanoFlow §3 ([nanoflow/nanoflow.md](nanoflow/nanoflow.md)).

This plan produces the following for other workstreams:

| Output | Consumer | Section |
|---|---|---|
| Cost equations | 03, 04 | §2 |
| Projected benefits and gate predictions | 04 | §3.3, §3.4 |
| Parameters that must be measured | 04 | §4.1 |
| Offload thresholds $L^*_0(b)$ and $L^*(b, m_h, m_r)$ | 03 | §7.1 |
| Staging condition and waste ratios | 03 | §7.2 |
| Required predictor precision and recall | 03, 04 | §7.3 |
| Predicted win region | 04 | §7.4 |

Measurement procedures belong to [04_benchmarking.md](04_benchmarking.md). Policy definitions belong to [03_policies.md](03_policies.md). Trace capture belongs to [02_agent_traces.md](02_agent_traces.md).

## Components

```mermaid
flowchart LR
    HF[(Model config.json)] --> C[cost.py]
    HW[(Spec sheets)] --> C
    MB[(A40 microbenchmarks, 04)] --> CAL[calibrate.py]
    C --- CAL
    C --- TH[thresholds.py]
    C --- G[gap.py]
    CAL -->|params| TH
    CAL -->|params| G
    PT[(Project traces, 02)] --> G
    G -->|reactive replay| TH
    TH --> TY[(thresholds.yaml)]
    TY --> P03[Policies, 03]
    EX[(Experiment results, 04)] --> G
```

| Component | Owns | Interacts with |
|---|---|---|
| `cost.py` | Model and hardware constants, and the equations in §2 as pure functions of a parameter set. It has no I/O. | Imported by every other script |
| `calibrate.py` | Fitting cost parameters to the A40 measurements and checking them on held-out points | Reads plan 04's CSVs and writes the parameter file |
| `thresholds.py` | Classification ratios, heatmaps, projections, the thresholds and the staging constants | Writes `thresholds.yaml` for plan 03 |
| `gap.py` | Per-policy replay of sessions through §2.3's state, the oracle bound, per-policy gap, the win region and the predictor requirement | Reads project traces and plan 04's experiment results |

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
| $N_{kv}$ | Number of layers that hold KV | `config.json` |
| $H_q, H_{kv}, d_h, s$ | Query heads, KV heads, head dimension and bytes per element | `config.json` |
| $\kappa$ | KV bytes per token: $2 N_{kv} H_{kv} d_h s$ | Derived |
| $a$ | Attention FLOPs per query–key pair: $4 N_{kv} H_q d_h$ | Derived |
| **Serving** | | |
| $C$ | Chunked-prefill token budget per iteration (`max-num-batched-tokens`, 2048) | `deploy/config.yaml` |
| $X_{max}$ | Context limit: 40,960 tokens | [00_master_plan.md](00_master_plan.md) |
| $\beta$ | KV block size in tokens | vLLM startup log (04) |
| $\theta_r$ | `kv_recompute_threshold`: below this many handle-covered tokens, P recomputes rather than pulls (64) | `deploy/config.yaml` |
| $K_P, K_D$ | KV capacity of P and of D in tokens | Startup log (04) |
| $T_{rt}$ | Extra proxy and HTTP time of the two-hop offload path | Measured (04) |
| $Q_P, \rho_P$ | Queueing delay and utilization of P | §2.6 |
| $\epsilon_x$ | Fractional slowdown of D's iterations while a NIXL transfer reads or writes D's memory | Measured (04) |
| **Workload, per resume $i$** | | |
| $L_i$ | Append tokens: the tool output plus its chat-template wrapper | Traces |
| $W_i$ | Tool wait: from the end of the tool call to the tool return | Traces |
| $X_i$ | Session context held by D at the tool call | Traces |
| $d_i$ | Tokens of the next assistant output | Traces |
| $b$ | Decode batch on D: requests past their first token, excluding the resuming session (the victims) | Plan 03's `load` records |
| $\bar X$ | Mean context length of the victims | Replay logs |
| $p_L$ | Share of resumes with $L \ge L^*_0$ | Traces |
| **Prefix state, per resume $i$** | | |
| $H_i$ | Length of this session's valid prefix held by P | §2.3 |
| $G_i$ | Context length covered by D's latest valid handle for the session, or 0 without one | §2.3 |
| $M_{h,i}$ | Missing tokens the handle covers, which P pulls: $(G_i - H_i)^+$ | §2.3 |
| $M_{r,i}$ | Missing tokens no handle covers, which P recomputes: $X_i - \max(H_i, G_i)$ | §2.3 |
| **Decision and cost** | | |
| $p_i$ | Predicted probability that $L_i \ge L^*_0$ | Predictor (03) |
| $t_{pred}$ | Time from the tool call until staging can start | Predictor (03) |
| $T^P_{rc}(M_r)$ | P's prefill time for the $M_r$ tokens at their prefix | §2.3 |
| $T_{miss}(M_h, M_r)$ | Critical-path time to bring P's prefix up to date | §2.3 |
| $J_i$ | Cost of resume $i$ | §2.6 |

### 1.2 Experiment point: Qwen3-1.7B on an A40

The experiment point is `Qwen/Qwen3-1.7B` on one A40 per instance, with P and D joined by PCIe Gen4. `cost.py` reads the model's `config.json` at the revision pinned in `deploy/versions.lock`:

- 28 dense layers, all holding KV, so $N_{kv} = 28$.
- 16 query heads, 8 KV heads, `head_dim` 128, BF16 weights ($s = 2$).
- `hidden_size` 2,048, `intermediate_size` 6,144, `vocab_size` 151,936, tied embeddings.

$$\kappa = 2 \cdot 28 \cdot 8 \cdot 128 \cdot 2 = 114{,}688\ \text{bytes/token} = 112\ \text{KiB/token}$$

$$a = 4 \cdot 28 \cdot 16 \cdot 128 = 229{,}376\ \text{FLOPs per query–key pair}$$

**Parameters.** The 28 layers hold 1.409B parameters, and the tied 151,936 x 2,048 matrix adds 311M as the LM head. So $P_m \approx 1.72\text{B}$ and $S_w \approx 3.44$ GB.

**Attention outweighs dense compute at long context.** At a 16k-token prefix, a prefill token costs $a \cdot 16{,}384 = 3.76$ GFLOPs of attention, against $2P_m = 3.44$ GFLOPs of dense compute. So every prefill and recompute time includes the attention term.

**KV capacity.** At `gpu-memory-utilization` 0.90, after 3.44 GB of weights, about 40 GB remains on an A40. So $K_P = K_D \approx 350\text{k}$ tokens, or about 21 sessions at 16k. The startup log gives the exact value.

**Context bound.** $X_i + L_i < 40{,}960$, so $M_{h,i} + M_{r,i} \le X_i$.

### 1.3 Comparison points

The comparison points show the regime structure beyond the experiment point. Values are spec-sheet rooflines with $\eta = 1$, per GPU. Link bandwidths are theoretical per direction. $T_x$(32k) is $\kappa \cdot 32{,}768 / B_x$ with $\tau_x = 0$. Γ is defined in §3.1.

| Model | Hardware, link | $P_m$ | κ | $S_w/B_{mem}$ (ms) | $2P_m/F$ (µs/token) | $\kappa/B_x$ (µs/token) | Γ | $T_x$(32k) |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | A40, PCIe Gen4 | 0.60B | 112 KiB | 1.7 | 8.0 | 3.6 | 0.45 | 117 ms |
| **Qwen3-1.7B** | **A40, PCIe Gen4** | 1.72B | 112 KiB | 4.9 | 23.0 | 3.6 | 0.16 | 117 ms |
| Qwen3-4B | A40, PCIe Gen4 | 4.02B | 144 KiB | 11.6 | 53.7 | 4.6 | 0.086 | 151 ms |
| Qwen3-8B | A40, PCIe Gen4 | 7.57B | 144 KiB | 21.7 | 101 | 4.6 | 0.046 | 151 ms |
| Llama-3.1-8B | H100, RDMA 400G | 7.50B | 128 KiB | 4.5 | 15 | 2.6 | 0.17 | 86 ms |

The Llama row is the expensive-transfer example. Sources: the NVIDIA A40 datasheet (696 GB/s, 149.7 dense BF16 TFLOPS, PCIe Gen4 32 GB/s per direction), NanoFlow Table 1 for the H100, one 400 Gb/s NIC per GPU (50 GB/s), and each model's Hugging Face `config.json`.

## 2 Cost model

The model is per resume and first order. It treats each resume's effect on other sessions as additive, and models load only through $b$ and $Q_P$.

### 2.1 Iteration time

An engine iteration runs $n$ new prefill tokens over a prefix of $X$ tokens, plus $b$ decode tokens with mean context $\bar X$. Following NanoFlow's Equations 1 and 2:

$$T_{it}(n, X, b) = T_{ovh} + \max\left(\frac{2P_m(n+b) + a\,n\,(X + n/2)}{\eta F},\ \frac{S_w + b\,\kappa \bar X + \kappa(X+n)}{B_{mem}}\right)$$

- The decode baseline is $T_{dec} = T_{it}(0, X, b)$. It covers the $b$ victims plus the resuming session, which joins D's decode batch under every route. It is memory-bound at the batch sizes studied.
- **Free prefill.** Prefill tokens added to a memory-bound decode iteration cost almost nothing until compute catches up with memory time:

$$L_{free}(b, X) \approx \frac{\eta F\, (T_{dec} - T_{ovh}) - 2P_m b}{2P_m + a X}$$

### 2.2 Inline resume on D

vLLM chunks a long append. Each iteration on D carries $c = C - b$ prefill tokens alongside the $b$ decodes, so the append takes $\lceil L / c \rceil$ iterations. Chunk $k$ has $c_k$ tokens and starts at prefix $X_k = X + (k-1)c$.

$$T^{in}_{res}(L) = \sum_{k} T_{it}(c_k, X_k, b)$$

$$V^{in}(L) = b \cdot \Delta T(L), \qquad \Delta T(L) = \sum_{k} \left[T_{it}(c_k, X_k, b) - T_{dec}\right]$$

$V^{in}$ is the total delay that the inline prefill adds to the victims. During the append, each victim's inter-token gap is $T_{it}(c_k, X_k, b)$ in place of $T_{dec}$. The decode slowdown is the mean of $T_{it}(c_k, X_k, b) / T_{dec}$ over the chunks.

### 2.3 Missing prefix: pulled and recomputed parts

P keeps its own prefix cache, so an offloaded resume needs only the tokens P lacks. They reach P in two ways:

- **Pulled ($M_h$).** D returns a transfer handle only for requests that P initiated (`P>D`, `D>P>D`, `Pstaged>D`). A request sent directly to D returns no handle at vLLM 0.34.0. So a handle covers the context up to the end of the last P-initiated request's response, and P pulls the covered tokens it lacks.
- **Recomputed ($M_r$).** Tokens appended during later `D`-routed turns have no handle, so P recomputes them.

These are plan 03's `m_h` and `m_r`. The proxy's values are upper bounds, because it does not see P's evictions.

**State.** Per session, the model tracks $H$ and $G$. P reuses only whole blocks, so $H$ is a multiple of β.

| Event | Update to $H$ | Update to $G$ |
|---|---|---|
| Offload of resume $i$ (`P>D`, `D>P>D`, `Pstaged>D`) | $\beta \lfloor (X_i + L_i)/\beta \rfloor$ | $X_{i+1}$ |
| `pull` warm-up during wait $i$ | $\beta \lfloor X_i/\beta \rfloor$ | 0: the warm-up consumes the handle |
| `recompute` warm-up during wait $i$ | $\beta \lfloor X_i/\beta \rfloor$ | Unchanged |
| Inline resume (`D`) | Unchanged | Unchanged |
| The handle passes `proxy.d_handle_ttl_s` | Unchanged | 0 |
| P evicts the session's blocks | 0 | Unchanged |

After each turn, $X_{i+1} = X_i + L_i + d_i$. At resume $i$:

$$M_{h,i} = (G_i - H_i)^+, \qquad M_{r,i} = X_i - \max(H_i, G_i)$$

- Under `upstream_offload`, every turn goes through P. $M_h$ is about the last assistant output, and $M_r$ is only template tokens.
- Under `reactive`, each inline turn adds its $L_i + d_i$ to $M_r$, so $M_r$ dominates.

**Transfer.** A transfer of $n$ tokens costs $T_x(n) = \tau_x + \kappa n / B_x$.

**Recompute.** P recomputes the $M_r$ tokens at their place in the context, from prefix $X - M_r$ to $X$. Its time is P's chunked prefill with $b = 0$ and $\eta_P$, as in §2.2. Thresholds and staging decisions use a linear per-token fit:

$$T^P_{rc}(m) \approx m\,(t_{rc,0} + t_{rc,1} X)$$

The roofline gives $t_{rc,0} = 2P_m/(\eta_P F) + T_{ovh}/C$ and $t_{rc,1} = a/(\eta_P F)$: 24.5 µs and 1.53 ns per token of prefix at the experiment point.

**Missing-prefix cost.** P's pull completes before P schedules the prefill, so the two parts add on the critical path:

$$T_{miss}(M_h, M_r) = \begin{cases} T_x(M_h) + T^P_{rc}(M_r) & M_h \ge \theta_r \\ T^P_{rc}(M_h + M_r) & M_h < \theta_r \end{cases}$$

**A recomputed token costs far more than a pulled one.** Recomputing a token at prefix $X$ costs about $(2P_m + aX)/(\eta_P F)$. Pulling it costs $\kappa/B_x$. At the experiment point:

| Prefix $X$ | Recompute (µs/token) | Pull (µs/token) | Ratio |
|---|---|---|---|
| 4k | 29.3 | 3.58 | 8.2 |
| 16k | 48.1 | 3.58 | 13.4 |
| 32k | 73.2 | 3.58 | 20.4 |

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

Transfers slightly slow D's iterations. Recompute runs on P and does not touch D:

$$V^{off} = b\,\epsilon_x \left[T_x(M_h) + T_x(L)\right]$$

### 2.5 Staging waste

Staging removes the exposure when the append turns out long. When the append is short, the work is wasted:

$$C_{waste}(M_h, M_r) = c_{w,x}\, T_x(M_h) + c_{w,rc}\, T^P_{rc}(M_r) + q_{ev}\, \mathbb{E}\left[T_{miss}(M_h', M_r')\right]$$

- **Transfer waste.** $c_{w,x} = b\, \epsilon_x + \rho_x$. The first term is D's slowdown while P reads D's memory, with $\epsilon_x \lesssim B_x / B_{mem} \approx 0.05$. $\rho_x$ is the link utilization from critical-path transfers, which the staged bytes delay.
- **Recompute waste.** A wasted recompute adds work to P and delays the requests queued behind it. Under §2.6's M/G/1 model, the delay per second of added work is:

$$c_{w,rc} = \frac{\rho_P\,(1 + v_S^2)}{2\,(1 - \rho_P)^2}$$

  $v_S$ is the coefficient of variation of P's service time. A `recompute` warm-up puts $M_h$ into this term as well.
- **P cache pressure.** $q_{ev}$ is the probability that the staged blocks evict another session's prefix before that session reuses it, leaving it a missing prefix $(M_h', M_r')$. It grows once the live sessions' context approaches $K_P$.

Staging pays only if P still holds the staged blocks at the resume. `gap.py` treats a staged prefix as evicted with the probability plan 04's retention microbenchmark measures. A wasted staging still updates P's copy, which lowers the next $M_r$; the state update in §2.3 captures this.

### 2.6 Cost of a resume

$$J_i = T_{res,i} + V_i$$

$J_i$ is the first-order increase in the total completion time of all sessions caused by resume $i$. Routing uses this objective, `completion_time`, which weights victim delay equally with resume delay ($\lambda = 1$).

P's queueing delay is the Pollaczek–Khinchine M/G/1 mean over the offloads and warm-ups the policy sends to P:

$$Q_P = \frac{\rho_P\, \mathbb{E}[S^2]}{2\,\mathbb{E}[S]\,(1-\rho_P)}, \qquad \rho_P = \Lambda_P\, \mathbb{E}[S]$$

$\Lambda_P$ is the arrival rate at P and $S$ is P's service time per request, including any recompute of $M_r$. This term makes `upstream_offload` degrade with load.

## 3 Per-resume claims, classification and projections

The argument rests on four per-resume results. Each is a function of $(L, M_h, M_r, W, b)$ at a given context:

1. **Short appends lose under offload.** For $L \le L_{free}$, offload costs about $T_{rt} + T^P_{pf}(L, X) + T_x(L)$ more than inline. `upstream_offload` pays this on every short append.
2. **Long inline appends stall the victims.** For $L > L_{free}$, each chunk delays all $b$ victims, so $V^{in}(L)$ grows about linearly in $L - L_{free}$. Above $L^*_0(b)$, inline costs more than offload. `decode_inline` pays this on every long append.
3. **`reactive` exposes $T_{miss}$.** Each long resume that `reactive` offloads pays $T_{miss}(M_h, M_r)$ on the critical path. When $T_{miss}$ lifts $L^*(b, M_h, M_r)$ above $L$, `reactive` keeps the append inline and pays claim 2's stall.
4. **Staging hides $\min\left(T_{miss}, (W - t_{pred})^+\right)$** on each correctly predicted long resume. Each false prediction costs $C_{waste}(M_h, M_r)$.

Claims 1 and 2 show that both static policies lose on any workload with both short and long appends. Claim 3 holds whenever a long append follows inline turns. Claim 4 bounds what staging recovers.

### 3.1 Classification ratios

NanoFlow classifies workloads with one ratio. This model uses two, one for each routing decision.

**Offload advantage ratio.** It decides inline versus offload once the prefix is on P:

$$\Phi(L, b) = \frac{J^{in}(L)}{J^{off}(L, 0)}$$

$\Phi < 1$ means inline wins, which is where `upstream_offload` loses. $\Phi > 1$ means offload wins, which is where `decode_inline` loses. Without victims and with equal GPUs, Φ stays near 1 for large $L$, so offload pays mainly by removing victim delay.

**Exposure ratio.** It decides how much staging can save over `reactive`:

$$R_x(L, M_h, M_r) = \frac{T_{miss}(M_h, M_r)}{J^{off}(L, 0)} \approx \Gamma \cdot \frac{M_h}{L} + \frac{M_r}{L} + \frac{\tau_x}{J^{off}(L,0)}, \qquad \Gamma = \frac{\kappa\, \eta_P F}{2 P_m B_x}$$

Γ is a constant per model and hardware pair, like NanoFlow's compute-to-bandwidth factor. It compares moving one token's KV with recomputing its dense FLOPs. Γ is below 1 at every comparison point, so pulling is always cheaper than recomputing. Staging still matters because $M_r/L$ is large when several inline turns precede a long append, and this term does not shrink with a faster link.

### 3.2 Heatmaps

`thresholds.py` draws two heatmaps in NanoFlow's style, with panels $b \in \{4, 16\}$ at $\bar X = 16\text{k}$:

- **Φ heatmap.** Rows are the comparison points plus the calibrated A40 point. Columns are TraceLab Figure 2's append buckets: 10–100, 100–1k, 1k–10k and 10k–40,960. Each column is annotated with its step and token share from the project traces.
- **$R_x$ heatmap.** The same rows. Columns are $(L; M_h, M_r)$ points: (1k; 8k, 0), (1k; 0, 8k), (4k; 8k, 0), (4k; 0, 8k), (4k; 32k, 0) and (4k; 0, 32k), plus each benchmark's median long resume under `reactive` from `gap.py`'s replay. Cells above about 0.1 mark where prediction can pay.

### 3.3 Projected benefits at the experiment point

These projections use the spec-sheet roofline with $\eta = 1$, $T_{ovh} = 3$ ms, $T_{rt} = 7.5$ ms, $B_x = 32$ GB/s, and $\tau_x = \epsilon_x = Q_P = 0$. Victims and the resuming session are at 16k context. §4 compares them with measurements. Real η is below 1, which raises every compute time.

**Decode and interference.**

| Quantity | $b = 4$ | $b = 16$ |
|---|---|---|
| $T_{dec}$ | 21 ms | 54 ms |
| One full chunk ($C - b$ tokens) | 105 ms | 104 ms |
| $L_{free}$ | about 380 tokens | about 1,050 tokens |
| Short-append saving over `upstream_offload`, $L = 128$ | 19 ms | 18 ms |
| Short-append saving over `upstream_offload`, $L = 512$ | 5 ms | 36 ms |
| Mean decode slowdown, 16k append (9 chunks) | 5.4x | 2.2x |
| Stall per victim, $\Delta T(16\text{k})$ | 0.85 s | 0.58 s |
| Victim delay $V^{in}(16\text{k})$ | 3.4 s | 9.3 s |

**Staging gain over `reactive`.** Take a 4k-token long resume where P holds nothing of the session, so $X = M_h + M_r$. `reactive` TTFT is $T^{off}_{res}(L, T_{miss})$, staged TTFT is $T^{off}_{res}(L, 0)$, and the share removed is $T_{miss} / T^{off}_{res}(L, T_{miss})$.

| $M_h$ | $M_r$ | $T_{miss}$ | `reactive` / staged TTFT, $b = 4$ | Share, $b = 4$ | `reactive` / staged TTFT, $b = 16$ | Share, $b = 16$ |
|---|---|---|---|---|---|---|
| 8k | 0 | 29 ms | 236 / 207 ms | 12% | 268 / 239 ms | 11% |
| 32k | 0 | 117 ms | 482 / 365 ms | 24% | 515 / 397 ms | 23% |
| 0 | 8k | 252 ms | 458 / 207 ms | 55% | 491 / 239 ms | 51% |
| 0 | 32k | 1.62 s | 1.99 s / 365 ms | 82% | 2.02 s / 397 ms | 80% |

Under `reactive`, the recomputed rows are the common case. The pulled rows apply under `upstream_offload` after an eviction.

### 3.4 Gate predictions

**Interference is measurable.** Each chunk of a long append raises the victims' inter-token gap from 54 ms to about 104 ms at $b = 16$, and from 21 ms to about 105 ms at $b = 4$. Appends below $L_{free}$ show no measurable interference. The gate passes for appends of 2k tokens or more at either load point.

**Staging gains are measurable over `reactive`.** The gain per long resume is $\min\left(T_{miss}(M_h, M_r), (W - t_{pred})^+\right)$, which is 11% to 24% of TTFT for pulled tokens and 51% to 82% for recomputed tokens.

- In the controlled `resume` microbenchmark, the gain is measurable when TTFT varies across repeats by less than about 5%. The pulled-only 8k point is the hardest case. Every point with $M_r \ge 4\text{k}$ passes by a wide margin.
- $M_r$ is nonzero only for a session with `D`-routed turns since its last P turn.

## 4 Validation against measurements

Plan 04 owns how each quantity is measured. Validation uses the A40 measurements only.

### 4.1 Parameters that must be measured

Grid points satisfy $X + n \le 40{,}960$ and $b \bar X \le K_D$.

| Symbol | Quantity | Points the fit needs |
|---|---|---|
| $T_{dec}(b, \bar X)$ | Decode iteration time | $b \in \{1, 4, 16, 32, 64\}$, $\bar X \in \{2\text{k}, 8\text{k}, 32\text{k}\}$ |
| $T_{it}(n, X, b)$ | Mixed iteration time | $n \in \{64, 256, 1\text{k}, C-b\}$, the same $b$ and $X$ |
| $T^P_{it}(n, X, 0)$, $t_{rc,0}$, $t_{rc,1}$ | Prefill with a prefix hit, and the recompute fit | $n \in \{256, 2\text{k}, 8\text{k}, 16\text{k}, 32\text{k}\}$, $X \in \{0, 8\text{k}, 24\text{k}\}$ |
| β, $K_P$, $K_D$ | Block size and KV capacity | Startup log |
| $\tau_x, B_x$ | Transfer time in both directions | $n \in \{64, 1\text{k}, 8\text{k}, 32\text{k}\}$ tokens |
| $T_{rt}$ | Extra time of the two-hop offload path | Offload of a tiny append |
| $\epsilon_x$ | Slowdown of D's iterations during a transfer | $b = 16$, transfers of 8k and 32k |
| $T_{miss}(M_h, M_r)$ | Resume TTFT of a pull on return after `D`-routed turns, and of the staged route | $M_h \approx 1\text{k}$; $M_r \in \{0, 4\text{k}, 16\text{k}\}$; $b \in \{0, 16\}$ |
| $Q_P(\rho_P)$, $v_S$ | P queueing delay against utilization | $\rho_P$ from 0.2 to 0.9 |
| Retention | Whether a staged prefix is still reused after a wait $W$ | $W \in \{1, 10, 60\}$ s |
| $t_{pred}$ | Predictor latency | From plan 03 |

### 4.2 Comparisons

`calibrate.py` is the only place parameters are fitted. It reads plan 04's CSVs under `runs/micro/a40/`, fits $\eta_P$, $\eta_D$, $T_{ovh}$, $B_{mem}$, $t_{rc,0}$, $t_{rc,1}$, $B_x$, $\tau_x$, $T_{rt}$, $\epsilon_x$ and $v_S$ by least squares on half of the points, and predicts the other half.

The validation table follows NanoFlow Table 2:

| Row | Spec projection (§3.3) | Calibrated prediction | Measured | Error |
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

**Acceptance.** The calibrated model reaches a median absolute error of at most 15% on held-out iteration and transfer points, and at most 20% on resume TTFT. A term that misses is replaced in `cost.py` by piecewise-linear interpolation of the measured curve, and the fit and error are reported.

**End-to-end check.** After plan 04's E1 runs, `gap.py` predicts each policy's mean $J$ and its gap to `oracle` on the same traces and load. It compares the predicted and measured policy rankings and gap sizes against plan 04's intervals.

## 5 Optimal bound

The bound is per-resume oracle routing with free staging. Every resume takes the cheaper route, and the missing prefix reaches P in zero time at zero cost:

$$J^{opt} = \sum_i \min\left(J^{in}_i(L_i),\ J^{off}_i(L_i, e{=}0)\right)$$

Any policy that chooses inline or offload per resume and stages during waits pays at least this, plus nonnegative exposure and waste. The bound includes the $Q_P$ of its own offload set. Plan 03's `oracle` policy stages for real, so it still pays exposure when $W < t_{pred} + T_{stage}$ and pays P's real queueing.

## 6 Gap to optimal for each policy

`gap.py` runs each session's resumes in order and applies §2.3's state update under each policy's routing, so $M_h$ and $M_r$ accumulate as that policy produces them. Eviction uses an LRU model of P's cache with capacity $K_P$. Sessions are interleaved by timestamps built from $W$ and the modeled turn times. Each policy's gap $J^{\pi} - J^{opt}$ splits into four loss terms:

| Policy | Misrouted resumes | Exposed missing prefix | Wasted staging | P queueing |
|---|---|---|---|---|
| `upstream_offload` | Short appends sent to P | $T_{miss}(M_h, 0)$, large only after an eviction | None | Highest: every resume goes to P |
| `decode_inline` | Long appends kept on D | None | None | None |
| `reactive` | $L^*_0 \le L < L^*(b, M_h, M_r)$, kept inline | $T_{miss}(M_h, M_r)$ on each offload | None | `oracle`'s offload set, plus each $M_r$ recompute |
| `stage_always` | As `oracle` | $(t_{pred}+T_{stage}-W)^+$ | $C_{waste}$ for every short output | Its offloads plus a warm-up at every tool call |
| `predictive` | Missed long appends, routed as in `reactive` | $(t_{pred}+T_{stage}-W)^+$ on caught long appends, $T_{miss}$ on missed ones | $C_{waste}$ per false positive | `oracle`'s, plus wasted recomputes |
| `oracle` | None | $(t_{pred}+T_{stage}-W)^+$ | None | Its offloads and warm-ups |

`gap.py` runs on the project traces' evaluation halves at the experiment point, at $b = 4$ and $b = 16$.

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

$$L^*_0(b) \approx L_{free}(b) + \frac{F_{off} - T_{dec} + s_{off}\,L_{free}(b)}{\text{slope}(b)}, \qquad \text{slope}(b) = (1+b)\,t_D - s_{off}$$

When slope(b) ≤ 0, $L^*_0 = \infty$ and offload never pays. When the missing prefix is on the critical path:

$$L^*(b, m_h, m_r) \approx L^*_0(b) + \frac{T_{miss}(m_h, m_r)}{\text{slope}(b)}$$

The linear form holds while $L^* \le C - b$. Above one chunk, `thresholds.py` solves the exact piecewise equations numerically.

Consequences:

- $L^*_0$ tracks $L_{free}$ once victims are present, because each prefill token above $L_{free}$ delays all $b$ victims.
- Recomputed tokens move $L^*$ far more than pulled ones, by the ratio in §2.3. After a run of inline turns, `reactive` keeps medium appends inline and pays the victim stall. A staged resume uses $L^*_0$, so staging removes this loss too.

**Worked values.** With the §3.3 assumptions at 16k context, the exact equations give:

| $b$ | $L^*_0(b)$ | $L^*(b, 8\text{k}, 0)$ | $L^*(b, 0, 8\text{k})$ |
|---|---|---|---|
| 4 | about 540 | about 690 | about 2,690 |
| 16 | about 1,120 | about 1,150 | about 1,560 |

At $b = 16$, an 8k pull moves the threshold by about 40 tokens and an 8k recompute by about 440, so `reactive` still offloads most long appends and pays $T_{miss}$ on each. At $b = 4$, the slope is shallower, and 8k recomputed tokens move the threshold past one chunk.

**Published file.** `thresholds.py` writes `analysis/model/thresholds.yaml` from the calibrated A40 parameters. Plan 03's proxy reads it through `final_thresholds(b, m_h, m_r)` and `should_stage`. It holds:

- `objective: completion_time` (λ = 1); the proxy rejects a file with any other objective;
- a grid of $b$ values with $L^*_0(b)$ and slope(b) at each, plus the $L^*$ value above which the linear form fails;
- the transfer function: $\tau_x$, $B_x$, κ and $\theta_r$, with $T_x(m) = \tau_x + \kappa m / B_x$;
- the recompute cost: $t_{rc,0}$, $t_{rc,1}$ and $X_{eval}$, with $T^P_{rc}(m) = m\,(t_{rc,0} + t_{rc,1} X_{eval})$;
- the waste ratios $c_{w,x}(b)$ and $c_{w,rc}(b)$ at each $b$ (§7.2).

$X_{eval}$ is the median context at resumes in the project traces. $L^*_0$, the slope and $T^P_{rc}$ are all evaluated there. The proxy computes $T_{miss}(m_h, m_r)$ as in §2.3, then $L^*(b, m_h, m_r) = L^*_0(b) + T_{miss}(m_h, m_r)/\text{slope}(b)$. It interpolates linearly in $b$ and clamps at the grid ends.

### 7.2 Staging condition

At the tool call, $L$ is unknown. Staging lowers expected cost exactly when:

$$p\; \mathbb{E}_W\!\left[\Delta_{off}(L, M_h, M_r, W)\right] > (1-p)\; C_{waste}(M_h, M_r)$$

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

At $\rho_P = 0.5$, $c_{w,rc} = 2.0$ and the recompute bound rises to $p > 0.67$. $\rho_P$ at each $b$ in `thresholds.yaml` comes from `gap.py`'s replay of the project traces under `reactive`.

### 7.3 Required precision and recall

Label staging decisions at $L^*_0$, with precision π and recall ρ. Let $N_L$ be the number of long resumes, $\bar\Delta$ the mean of $\Delta_{off}$ over them, and $\bar C_w$ the mean waste over short ones. The gain of `predictive` over `reactive` is:

$$G(\pi, \rho) = \rho\, N_L \left[\bar\Delta - \frac{1-\pi}{\pi}\, \bar C_w\right]$$

The predictor breaks even at $\pi_{min} = \bar C_w/(\bar\Delta + \bar C_w)$. The fraction of the `reactive`-to-`oracle` gap it closes is:

$$f = \rho\left[1 - \frac{1-\pi}{\pi}\cdot\frac{\bar C_w}{\bar\Delta}\right]$$

**When a predictor is needed.** `stage_always` is a predictor with precision $p_L$ and recall 1. `predictive` beats it only when:

$$\frac{\bar C_w}{\bar\Delta} > \frac{p_L}{1 - p_L}$$

When waits cover the staging time, $\bar C_w / \bar\Delta \approx \bar c_w$. From §7.2, a learned predictor is needed when $p_L$ is below about 0.17 to 0.24 at $b = 4$, and below about 0.24 to 0.43 at $b = 16$. Two effects raise $\bar c_w$ for `stage_always` beyond these values:

- Its warm-up at every tool call recomputes each session's $M_r$ on P, which raises $\rho_P$ and so $c_{w,rc}$.
- It keeps every live session's prefix on P, so $q_{ev}$ rises once live contexts approach $K_P$.

The project traces' $p_L$ decides the verdict. [04_benchmarking.md](04_benchmarking.md) measures it directly by pairing `predictive` against `stage_always`. `gap.py` plots contours of $f$ over (π, ρ) with the line $\pi = \pi_{min}$, marking `stage_always` and plan 03's offline predictor accuracy.

### 7.4 Win region

`gap.py` plots the predictive gain over the tool wait $W$ and the append length $L$. The gain is the cost of the best of `reactive`, `upstream_offload` and `decode_inline`, minus the cost of `oracle`. $M_h$, $M_r$ and $b$ are fixed per panel.

The region is bounded below by $L^*_0$ and on the left by $W = t_{pred}$. The gain saturates at $W = t_{pred} + T_{miss}(M_h, M_r)$. Panels:

- the calibrated A40 point at the project traces' median $(M_h, M_r)$ of long resumes under `reactive`;
- the calibrated A40 point with pulled tokens only;
- the Llama-3.1-8B point over 400G RDMA, where $T_x$ is large relative to prefill.

At the A40 point, $T_x(M_h) \le \tau_x + 147$ ms for any $M_h$, and $T^P_{rc}(M_r)$ reaches about 1.9 s at $M_r = 36\text{k}$. So the saturation point lies within ordinary tool waits. The project traces' density of $(W, L)$ is overlaid.

## 8 Workload data

Workload data sets how often each per-resume case occurs. It enters aggregates as weights and figures as overlays.

### 8.1 Project traces

Plan 02's session JSONL (`traces/schema.py`) is the only source of workload values at the experiment point:

| Quantity | Source |
|---|---|
| $L$ | The turn's appended segment from `replayer.session.plan_session`, the same value plan 03 uses as `n` |
| $W$ | The wait the replayer applies, from `replayer/latency.py` |
| $d$ | `Turn.assistant_len_tokens` |
| $X$ | `initial_len_tokens` plus the appended segments and assistant outputs before the tool call |
| $M_h$, $M_r$ | `gap.py`'s replay through each policy's routing (§6) |
| $b$, $\bar X$ | Plan 04's `load` records at the load points $b = 4$ and $b = 16$ |

SWE-bench Verified and BrowseComp-Plus are analysed separately, on the evaluation halves of plan 03's split.

### 8.2 TraceLab

TraceLab ([tracelab/tracelab.md](tracelab/tracelab.md)) characterizes production Claude Code and Codex sessions. The model cites its published numbers only:

- **Table 8.** The median step appends 857 tokens (Claude) and 886 (Codex) on a prefix of 126k and 116k. The p90 append is 5.3k and 8.3k.
- **Table 9.** Appends shrink as the prefix grows. Past a 32k prefix, the median append is under 1k tokens.
- **Figure 2.** About 40% of steps append 1k to 10k tokens, and steps of 10k or more carry most append tokens. So TraceLab's $p_L$ at $L^*_0(16) \approx 1{,}100$ is about 0.4.
- **Figures 8 and 9.** Tool latency is long-tailed. For Claude, 70% of calls finish under 1 s, while calls over 1 min are 4.9% of calls and 92% of tool time. Claude's Bash median is below 1 s.

TraceLab's contexts far exceed 40,960 tokens and its steps include user turns and initial prefills, so its shares are reference points, not experiment-point inputs. Its latencies include approval and network time, so they overstate replayed tool waits.

## 9 Report figures and tables

| ID | Content | Script |
|---|---|---|
| T-M1 | Notation (§1.1) | Written by hand |
| T-M2 | Constants: κ, $P_m$, Γ, $T_{dec}$, $L_{free}$, $t_{rc}$ and $L^*_0$ for each point | `thresholds.py` |
| F-M1 | CDFs of $L$ and $W$ per benchmark with token shares, marking $L^*_0$ and $t_{pred} + T_{miss}$ | `gap.py` |
| F-M2 | Φ heatmap (§3.2) | `thresholds.py` |
| F-M3 | $R_x$ heatmap (§3.2) | `thresholds.py` |
| T-M3 | Projected, calibrated and measured costs (§4.2) | `calibrate.py` |
| T-M4 | Values handed to plan 03 in `thresholds.yaml` (§7.1) | `thresholds.py` |
| F-M4 | Win region over $W$ x $L$ (§7.4) | `gap.py` |
| F-M5 | Gap to optimal for each policy, stacked by loss term (§6) | `gap.py` |
| F-M6 | Fraction of the gap closed over precision and recall, with $\pi_{min}$ and `stage_always` (§7.3) | `gap.py` |
| T-M5 | Predicted versus measured policy gaps from E1 | `gap.py` |

## 10 Scripts and steps

Every script lives in `analysis/model/` and runs as `python -m analysis.model.<name>`. Outputs go to the gitignored `runs/model/`. The exception is `analysis/model/thresholds.yaml`, which is committed so the proxy finds it on every machine. Unit tests live in `tests/test_model_cost.py`.

| Script | Inputs | Outputs |
|---|---|---|
| `cost.py` | Qwen3-1.7B `config.json` at the pinned revision; comparison-model shapes and spec-sheet rows kept in the file with source links | Library: constants, $T_{it}$, $T_{res}$, $V$, $T_x$, $T^P_{rc}$, $T_{miss}$, $J$, $L_{free}$, $L^*_0$, $L^*$, $\Delta_{off}$, $C_{waste}$ |
| `calibrate.py` | Plan 04's CSVs under `runs/micro/a40/` | `runs/model/params_a40.yaml`, T-M3 |
| `thresholds.py` | Parameters (spec or calibrated), $\rho_P$ and $X_{eval}$ from `gap.py` | F-M2, F-M3, T-M2, T-M4, §3.3 projections, `analysis/model/thresholds.yaml` |
| `gap.py` | Project traces, parameters, plan 03 predictor scores, plan 04 E1 results | `runs/model/gap_<benchmark>.csv`, F-M1, F-M4, F-M5, F-M6, T-M5 |

| Step | Work | Exit check |
|---|---|---|
| 1 | `cost.py` and tests | κ = 114,688 B and $a$ = 229,376 for Qwen3-1.7B. $P_m$ matches the safetensors parameter count within 1%. Limit cases hold: $B_x \to \infty$, $\tau_x = 0$ and $M_r = 0$ make `reactive` equal the bound; $b = 0$ with equal GPUs gives $L^*_0 = \infty$; $J$ is monotone in $L$, $M_h$ and $M_r$; $M_h < \theta_r$ moves $M_h$ into the recompute term. The §3.3 and §7 worked values are reproduced from spec parameters. |
| 2 | `thresholds.py` with spec parameters | F-M2, F-M3 and T-M2 drafted. A spec-parameter `thresholds.yaml` with $\rho_P = 0.2$ and $X_{eval} = 16\text{k}$ is committed so plan 03's functional runs can start. |
| 3 | `gap.py` on the project traces with spec parameters | The bound is at most every policy's cost on every resume. F-M1 and F-M4 to F-M6 drafted. |
| 4 | `calibrate.py` on plan 04's A40 microbenchmarks | §4.2 acceptance is met, or the misses are replaced by interpolation and documented. |
| 5 | Rerun steps 2 and 3 with calibrated parameters | `thresholds.yaml` is committed from the calibrated parameters and the replayed $\rho_P$. §3.4's predictions are restated with calibrated values. |
| 6 | End-to-end check against E1 | T-M5 is filled in, and predicted and measured policy rankings are compared. |

## Open questions

1. **Link bandwidth and $\tau_x$.** The projections assume 32 GB/s and $\tau_x = 0$. The RunPod pod's measured bandwidth depends on whether UCX uses GPU peer access or stages through host memory. This sets the pulled part of $T_{miss}$.
2. **The size of $\epsilon_x$.** It sets most of $c_{w,x}$ at $b = 16$, and so decides whether `predictive` beats `stage_always` for pulled prefixes (§7.3).
