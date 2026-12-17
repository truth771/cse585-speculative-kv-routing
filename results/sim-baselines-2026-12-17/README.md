# Simulated policy and P/D-split baselines (Qwen3-8B, 4 A100 GPUs)

This archive evaluates placement, routing, and P/D-split baselines that were not all run live on the 4-GPU A100 Qwen3-8B setup:

- `decode_inline`: all tool-return resumes run inline on decode (`D`); initial turns still prefill on `P` → `D`.
- `upstream_offload`: every turn offloads through `P` → `D` (without decode-to-prefill handles, matching the live always-offload trial).
- `reactive`: length- and load-aware route on return (primary baseline).
- `oracle`: speculative staging with `preserve_reactive_routing: true` (matching `trials-c16-same-route`).
- `predictive_empirical` / `predictive_gbdt`: `predictive` staging with cold-start online `baseline_empirical` or `classic_gbdt` (`min_history: 20`, `online_adapt: true`, `preserve_reactive_routing: true`, no pretraining checkpoint).

Each policy is simulated across 8 seeds (`0..7`, matching [sim-projection-2026-12-17](../sim-projection-2026-12-17/README.md)) at `c16` (16 concurrent sessions, 10-minute open-loop replay of `data/traces/copilot-2026-06-02-qwen3-8b.jsonl`, scoring window `[180, 600]` s) on two 4-GPU layouts:

- `1p3d`: 1 prefill GPU (`P`) + 3 decode GPUs (`D`, `D2`, `D3`) — the live A100 layout.
- `2p2d`: 2 prefill GPUs (`P`, `D3` as `kv_producer` with `priority` scheduling) + 2 decode GPUs (`D`, `D2`).

## Reproduction

```bash
uv run --locked python -m sim.baselines \
    --seeds 0 1 2 3 4 5 6 7 \
    --out runs/sim/baselines \
    --archive results/sim-baselines-2026-12-17
```

| File | Contents |
|---|---|
| `summary.json` | Per-seed and 8-seed aggregated metrics, paired vs-`reactive` comparisons, and paired `2p2d` vs `1p3d` comparisons |
| `baselines.csv` | Flat CSV of 8-seed aggregated standalone and paired metrics per `(layout, policy)` |

## Results (8-seed means, 95% seed intervals)

| Layout | Policy | Resume TTFT p50 | Mean | p90 | TPOT p50 | Output tok/s | D KV avg (peak) | Preempts (8 seeds) | vs `reactive` geomean [95% CI] |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| `1p3d` | `decode_inline` | 220.3 ms | 381.2 ms | 792.5 ms | 20.38 ms | 307.1 | 36.8% (95.0%) | 1 | −5.6% [−8.3%, −2.9%] |
| `1p3d` | `upstream_offload` | 19422.6 ms | 19225.6 ms | 28136.9 ms | 17.90 ms | 151.3 | 14.8% (81.1%) | 0 | +6630.1% [+4319.7%, +8940.5%] |
| `1p3d` | `reactive` | 220.7 ms | 538.4 ms | 1227.9 ms | 20.08 ms | 307.4 | 36.0% (94.6%) | 2 | baseline |
| `1p3d` | `oracle` | 222.1 ms | 529.9 ms | 1218.8 ms | 20.16 ms | 307.1 | 35.9% (96.4%) | 2 | +0.1% [−1.3%, +1.4%] |
| `1p3d` | `predictive_empirical` | 222.7 ms | 535.7 ms | 1215.5 ms | 20.08 ms | 307.4 | 35.9% (96.0%) | 2 | +0.3% [−2.8%, +3.4%] |
| `1p3d` | `predictive_gbdt` | 223.2 ms | 525.3 ms | 1179.4 ms | 20.09 ms | 307.3 | 35.9% (94.7%) | 0 | −1.3% [−2.3%, −0.2%] |
| `2p2d` | `decode_inline` | 329.6 ms | 1257.2 ms | 3537.1 ms | 23.93 ms | 266.7 | 61.3% (99.9%) | 277 | +2.1% [−8.4%, +12.5%] |
| `2p2d` | `upstream_offload` | 902.2 ms | 1688.7 ms | 4103.6 ms | 21.51 ms | 286.5 | 51.2% (99.5%) | 8 | +123.8% [+101.7%, +145.9%] |
| `2p2d` | `reactive` | 377.0 ms | 1221.8 ms | 3190.2 ms | 22.86 ms | 273.5 | 58.9% (99.9%) | 206 | baseline |
| `2p2d` | `oracle` | 348.6 ms | 1166.0 ms | 2958.0 ms | 22.84 ms | 275.7 | 58.8% (99.9%) | 164 | −2.9% [−7.7%, +1.9%] |
| `2p2d` | `predictive_empirical` | 356.6 ms | 1163.2 ms | 3030.2 ms | 22.79 ms | 276.1 | 58.9% (99.8%) | 177 | −3.8% [−8.1%, +0.4%] |
| `2p2d` | `predictive_gbdt` | 356.4 ms | 1194.3 ms | 3114.6 ms | 22.78 ms | 274.6 | 58.9% (99.9%) | 194 | −2.3% [−8.8%, +4.2%] |

### Staging activity and staged-turn effect (vs `reactive`, 8 seeds)

| Layout | Policy | Warm-ups dispatched / seed | Used / seed | Unused / seed | Wasted tokens / seed | Staged turns (8 seeds) | Staged-turn median [95% CI] | P / D phase median |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `1p3d` | `oracle` | 21.2 | 15.9 | 3.6 | 10,602 | 48 | −28.0 ms [−61.0, −19.1] | −28.5 / −0.5 ms |
| `1p3d` | `predictive_empirical` | 22.8 | 5.8 | 14.2 | 10,997 | 14 | −19.0 ms [−64.5, +179.4] | −20.2 / +3.0 ms |
| `1p3d` | `predictive_gbdt` | 31.6 | 6.9 | 22.1 | 19,943 | 21 | −20.6 ms [−23.5, −3.8] | −10.3 / −2.1 ms |
| `2p2d` | `oracle` | 51.6 | 42.1 | 5.9 | 14,732 | 153 | −52.4 ms [−82.4, −37.0] | −50.0 / −3.5 ms |
| `2p2d` | `predictive_empirical` | 80.8 | 21.2 | 46.4 | 28,414 | 73 | −32.4 ms [−65.6, −17.3] | −24.4 / −1.5 ms |
| `2p2d` | `predictive_gbdt` | 87.1 | 26.5 | 50.4 | 32,659 | 100 | −33.3 ms [−53.0, −15.8] | −20.8 / +0.3 ms |

### Tool-call funnel and skip-reason breakdown (8-seed means per seed)

Every `tool_call` event in `proxy.jsonl` records why a warm-up was or was not started. Among calls whose expected/actual result exceeded the offload cutoff (`above_threshold`), skipped calls split cleanly between `wait_too_short` and `p_inflight_cap` (`m_zero = 0` in all runs):

| Layout | Policy | Tool calls / seed | Above cutoff / seed | Staged / seed | Skipped: `wait_too_short` | Skipped: `p_inflight_cap` | Seed-0 check (`tc / above / staged / short / p_busy`) |
|---|---|---:|---:|---:|---:|---:|---|
| `1p3d` | `oracle` | 558.4 | 53.9 | 21.2 | 22.8 (69.7%) | 9.9 (30.3%) | 471 / 54 / 22 / 24 / 8 |
| `1p3d` | `predictive_empirical` | 558.6 | 91.2 | 22.8 | 59.5 (86.9%) | 9.0 (13.1%) | 471 / 75 / 17 / 55 / 3 |
| `1p3d` | `predictive_gbdt` | 558.4 | 92.2 | 31.6 | 47.9 (79.0%) | 12.8 (21.0%) | 471 / 73 / 25 / 39 / 9 |
| `2p2d` | `oracle` | 502.6 | 101.2 | 51.6 | 40.8 (82.1%) | 8.9 (17.9%) | 423 / 83 / 47 / 28 / 8 |
| `2p2d` | `predictive_empirical` | 504.2 | 202.8 | 80.8 | 106.4 (87.2%) | 15.6 (12.8%) | 425 / 188 / 60 / 120 / 8 |
| `2p2d` | `predictive_gbdt` | 501.8 | 193.0 | 87.1 | 89.8 (84.8%) | 16.1 (15.2%) | 428 / 163 / 52 / 105 / 6 |

*(Compare simulated seed 0 on `1p3d`/`oracle` — 471 tool calls, 54 above cutoff, 22 staged, 32 skipped [24 `wait_too_short`, 8 `p_inflight_cap`] — with the live `trials-c16-same-route` seed-0 run: 470 tool calls, 53 above cutoff, 19 staged, 34 skipped.)*

### Rebalanced `2p2d` vs `1p3d` (same policy, paired over 8 seeds)

| Policy | Pairs | Paired TTFT median [95% CI] | All-resume geomean change [95% CI] | All-resume mean change [95% CI] |
|---|---:|---:|---:|---:|
| `decode_inline` | 2,015 | +10.1 ms [+8.2, +13.6] | +106.3% [+69.9%, +142.8%] | +230.8% [+170.5%, +291.2%] |
| `upstream_offload` | 1,129 | −22070.6 ms [−24866.6, −12354.1] | −91.5% [−100.1%, −82.8%] | −90.4% [−96.7%, −84.1%] |
| `reactive` | 2,141 | +11.0 ms [+9.0, +14.4] | +87.3% [+64.6%, +109.9%] | +172.9% [+120.1%, +225.6%] |
| `oracle` | 2,156 | +11.1 ms [+9.0, +13.3] | +82.6% [+65.1%, +100.2%] | +168.2% [+121.3%, +215.1%] |
| `predictive_empirical` | 2,173 | +9.5 ms [+7.5, +11.5] | +79.1% [+59.3%, +98.8%] | +157.0% [+106.7%, +207.4%] |
| `predictive_gbdt` | 2,153 | +10.0 ms [+8.8, +12.6] | +84.3% [+70.1%, +98.4%] | +169.8% [+133.0%, +206.6%] |

## Key takeaways & limits

1. **`decode_inline` beats `reactive` on resume TTFT at light decoder load (`1p3d`, `c16`).** Because decoders average only `b ≈ 2.0` active requests and 36.8% KV usage, keeping every resume on `D` cuts resume TTFT by −5.6% geomean (−29% mean, 381 vs 538 ms) while raising median TPOT by only 0.30 ms (20.38 vs 20.08 ms) and keeping throughput flat (307.1 vs 307.4 tok/s). Note that `decode_inline` still dedicates 1 GPU to `P` for initial turns (`~65` initial prefills/seed) and that `reactive` operates without decode-to-prefill handles.
2. **Shifting a GPU from decode to prefill (`2p2d`) rescues `upstream_offload` but hurts every adaptive policy at `c16`.** `upstream_offload` drops from 19.4 s to 0.90 s median TTFT and jumps from 151 to 287 tok/s. Every other policy suffers because 2 decoders at `c16` hit 59–61% mean KV (99.9% peak) and 164–277 preemptions across 8 seeds, nearly doubling geomean resume TTFT (+79% to +106%) and cutting throughput by ~10–13%. Under this heavier decoder pressure, `decode_inline` loses its TTFT edge and shows the worst TPOT (23.93 ms p50, 35.85 ms p90) and preemption count (277).
3. **Online `predictive` staging matches `reactive` on steady-state throughput and TPOT, with lower precision than `oracle`.** Without pretraining, `baseline_empirical` and `classic_gbdt` use 25% and 22% of dispatched warm-ups on `1p3d` (vs 75% for `oracle`), producing small staged-turn gains (−19 to −21 ms) on the few qualifying turns without degrading TPOT or throughput.
4. **Simulator caveat on `2p2d`.** Like the live `c22` trials in [sim/README.md](../../sim/README.md#validation), `2p2d` at `c16` runs near decoder KV saturation (~59–61% mean KV, heavy preemptions), where the simulator overstates preemptions relative to live vLLM; `2p2d` numbers should be read directionally rather than as exact live tail predictions.
