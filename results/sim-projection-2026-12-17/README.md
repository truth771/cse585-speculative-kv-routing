# Simulated staging gains across models and layouts

This archive holds the simulator projection study: repeats of the live Qwen3-8B trials, and a grid of models from 8B to 405B and P/D layouts at 1 to 8 sessions per GPU, each with `reactive` and `oracle` over 8 seeds. [plan/07_simulator.md](../../plan/07_simulator.md#projections) defines the method. [sim/README.md](../../sim/README.md#projections) gives the commands.

Produced on top of commit `ed248f8` with the uncommitted simulator and `sim.projection` changes, from [`study.yaml`](study.yaml):

```bash
O=runs/sim/projection/study
uv run python -m sim.projection validate --out $O
uv run python -m sim.projection grid --out $O
uv run python -m sim.projection sensitivity --out $O
uv run python -m sim.projection analyze --out $O
```

| File | Contents |
|---|---|
| `validation.md`, `validation_trials.json` | Live staged-turn medians against simulated repeats of the same trial pairs |
| `report.md`, `points.json` | Every grid and sensitivity point: baseline health, staged-turn effect, phase split, evicted warm-ups, all-resume effects, verdict |
| `sensitivity.json` | Per sensitivity point, the variants whose staged-turn median changes sign |

## Metric

A staged turn is a resume that `reactive` offloads through P and `oracle` stages. The staged-turn median is the median paired TTFT change of those turns, pooled over seeds, with a 95% interval from resampling whole seeds. It is the per-turn effect of staging and the one the live trial READMEs report. The share of resumes staged and the geometric-mean TTFT change over all resumes show how much of it reaches all resumes.

## Validation against live runs

| Trial | Live (turns) | Simulated, ms [95% CI] (turns) | Live `capacity_ok` |
|---|---:|---:|---|
| c16 | −42 (11) | −70 [−121, −24] (48) | true |
| c22 | −78 (16) | −20 [−49, −1] (112) | false |
| c22 preempt | −102 (18) | −21 [−64, −14] (112) | false |

On the live layout at 4 sessions per GPU, the grid's anchor (`a100-qwen3-8b-1p1-3d1`, the c16 load) gives −34 ms [−63, −23]. The live c16 value lies inside both intervals.

At c22 the simulator also predicts a gain, but a smaller one than live. Both live c22 values pair against one `reactive` run, which failed the capacity gate (mean decoder KV 57%, peak 99.8%). The grid's overload check excludes the anchor at the nearest load for the same reason. Staging dispositions, the P-phase time of offloaded resumes and the share missing at least 1,000 prefix tokens on P match live at both loads ([sim/README.md](../../sim/README.md#staged-turns-over-seeds)).

## Results at healthy loads

Every healthy point but two at the lightest load shows a staged-turn gain whose interval excludes zero. In every point the gain is in the P phase and the D phase is unchanged.

| Model | Layout (GPUs) | Load (/GPU) | Staged-turn median, ms [95% CI] | All-resume geomean change [95% CI] |
|---|---|---:|---:|---:|
| Qwen3-8B, A100 (live layout) | 1 P + 3 D (4) | 4 | −34 [−63, −23] | +0.5% [−1.0, +2.1] |
| Qwen3-8B, H100 | 2 P + 6 D (8) | 8 | −22 [−27, −18] | −0.7% [−1.6, +0.2] |
| Qwen3-30B-A3B | 4 TP1 P + TP4 D (8) | 8 | −13 [−16, −11] | −1.0% [−1.5, −0.4] |
| Qwen3-32B | 2 TP2 P + TP4 D (8) | 4 | −46 [−54, −38] | −2.0% [−3.6, −0.5] |
| Llama-3.3-70B FP8 | 4 TP1 P + TP4 D (8) | 4 | −55 [−65, −48] | −1.8% [−3.6, 0.0] |
| Llama-3.3-70B FP8 | 2 TP2 P + TP4 D (8) | 6 | −42 [−53, −31] | −3.1% [−5.1, −1.2] |
| Llama-3.3-70B FP8 | TP4 P + TP4 D (8) | 6 | −22 [−26, −18] | −2.1% [−3.0, −1.1] |
| Llama-3.3-70B FP8 | 4 TP2 P + TP8 D (16) | 6 | −47 [−53, −41] | −3.4% [−5.0, −1.8] |
| Qwen3-235B-A22B FP8 | TP4 P + TP4 D (8) | 8 | −19 [−24, −14] | −1.4% [−2.7, 0.0] |
| Qwen3-235B-A22B FP8 | 2 TP4 P + TP8 D (16) | 8 | −17 [−20, −14] | −1.4% [−2.3, −0.5] |

- **Model size.** The per-turn gain is largest for dense models whose prefill is slow per token: 32B and 70B with TP1 or TP2 prefill workers gain 40 to 55 ms. A TP4 prefill worker computes the same prefix faster, so it gains about 20 ms. The mixture-of-experts models gain 10 to 20 ms, because their prefill uses only the active experts.
- **Load.** The gain grows with load while the baseline is healthy. On the 2 TP2 70B layout it goes from −27 ms at 2 sessions per GPU to −42 ms at 6.
- **All resumes.** Only 0.1 to 18.5% of resumes are staged, so the all-resume geometric-mean change at healthy points stays between +1.0% and −3.4%.
- **Overload.** Past the reactive baseline's knee, staged turns gain hundreds of milliseconds by skipping P's queue at the expense of other resumes (for example −357 ms on the 4 TP1 70B layout at 8 sessions per GPU, with the all-resume geomean +1.5%). These points are excluded and not claimed.

## Returns on staged turns

Most staged turns miss only a few hundred prefix tokens on P, the last decode output, and gain 5 to 40 ms. The 20 to 45% that miss 500 tokens or more carry 65 to 90% of the total gain. The mean change per staged turn is therefore the return per turn. At c16 it is −194 ms simulated against −164 ms live.

Mean TTFT change per staged turn at the highest healthy load of each dense layout, with a seed-bootstrap interval, and the median by missing prefix:

| Model | Layout (GPUs) | Load (/GPU) | Mean per staged turn, ms [95% CI] | Share of its TTFT | Median, 500–5k missing | Median, ≥5k missing |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-8B, A100 (live layout) | 1 P + 3 D (4) | 4 | −194 [−334, −110] | −13% | −145 | −1.6 s |
| Qwen3-8B, H100 | 2 P + 6 D (8) | 8 | −111 [−142, −83] | −14% | −49 | −0.5 s |
| Qwen3-32B | 2 TP2 P + TP4 D (8) | 4 | −219 [−273, −173] | −19% | −98 | −1.2 s |
| Llama-3.3-70B FP8 | 4 TP1 P + TP4 D (8) | 4 | −292 [−354, −211] | −19% | −178 | −2.4 s |
| Llama-3.3-70B FP8 | 2 TP2 P + TP4 D (8) | 6 | −278 [−319, −235] | −23% | −108 | −1.5 s |
| Llama-3.3-70B FP8 | 4 TP2 P + TP8 D (16) | 6 | −362 [−411, −316] | −26% | −112 | −1.7 s |
| Mistral-Large-2 123B FP8 | 2 TP2 P + TP4 D (8) | 3 | −173 [−223, −118] | −14% | −186 | −2.1 s |
| Mistral-Large-2 123B FP8 | 4 TP2 P + TP8 D (16) | 3 | −300 [−358, −249] | −23% | −194 | −2.4 s |
| Llama-3.1-405B FP8 | 2 TP4 P + TP8 D (16) | 1 | −302 [−476, −145] | −18% | −261 | −3.4 s |
| Llama-3.1-405B FP8 | TP8 P + TP8 D (16) | 1 | −121 [−168, −84] | −12% | −156 | −2.0 s |

- **Per-token return grows with model size.** A turn missing 500 to 5,000 tokens gains about 50 ms on 8B (H100), 100 to 180 ms on 70B, about 190 ms on 123B and 160 to 260 ms on 405B. A turn missing more than 5,000 tokens gains 0.5 s on 8B and 2 to 3.4 s on 123B and 405B.
- **The mean per staged turn does not keep rising.** Larger models need larger tensor-parallel groups, which hold more prefix cache and miss less, and they saturate at fewer sessions per GPU, where P evicts less. 405B stays healthy only at 1 session per GPU. With one TP4 prefill worker it is overloaded even there: the routing table offloads every append over about 250 tokens and one TP4 group cannot keep up.

## Sensitivity

Five points (the live layout at 4 sessions per GPU, Qwen3-32B and two 70B layouts, and Qwen3-235B) were rerun with one unfitted assumption changed: compute efficiency halved, link rate 0.25x and 4x, decode step overhead 0.5x and 2x, no per-token request overhead, tool waits 0.5x and 2x, and warm-up overhead 0.3 s. All 50 points keep a gain whose interval excludes zero, between −9 and −79 ms. Halving compute efficiency raises the gain the most, because each missing prefix token costs more to recompute.

## Limits

- The batch-time model is fitted on one GPU and one model. Other models and GPUs are roofline extrapolations, optimistic for mixture-of-experts and FP8 kernels.
- Validation uses the archived Qwen3-8B trials, one seed each. The simulator is conservative at c22, where live values exceed its interval.
- Mean and tail effects of staging are not reproduced and are not claimed.
