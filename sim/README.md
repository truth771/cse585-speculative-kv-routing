# Simulator

The simulator replays agent sessions through the proxy's routing and staging logic on simulated vLLM workers. It needs no GPUs and simulates a 10-minute trial in a few seconds, after about a minute of session planning. It writes the same run directory as `deploy.run`, so `analysis.metrics` and `analysis.compare` work on simulated runs unchanged.

[plan/07_simulator.md](../plan/07_simulator.md) describes the design and what is not modeled. The engine is a trimmed fork of Microsoft Vidur in [vidur/](vidur/README.md).

## Setup

`uv sync` installs the fork as an editable package. Simulated runs need the converted session trace that the configuration names. The Qwen3-8B trials use the same conversion as the [trial runbook](../README.md#adaptive-routing-and-oracle-recompute-trials), written to the path their configurations expect:

```bash
uv run --locked python -m traces.convert_copilot "data/external/raw/azure-copilot-agent-2026/date=2026-06-02" \
    --max-wait-s 60 -o data/traces/copilot-2026-06-02-qwen3-8b.jsonl
```

Planning tokenizes prompts with the configured model's tokenizer. Add `--set paths.hf_home=null` when the configured cache directory does not exist on the local machine.

## Run

Repeat an archived trial with its resolved configuration:

```bash
R=results/copilot-vastai-8b-2026-12-05/trials-c16/20261206-040232-pd-oracle-ls1-s0
uv run python -m sim.run --config $R/config.yaml --set paths.hf_home=null --out runs/sim/c16-oracle
```

Or build a run from the base configuration and an environment overlay, as `deploy.run` does:

```bash
uv run python -m sim.run --env vastai --policy reactive --set replay.max_in_flight=16 --set paths.hf_home=null
```

The output directory must not exist. The default is `runs/sim/RUN_ID`. Besides the live run files, it contains `plan_report.json` and `analysis/summary.json`. Use `--plan-only` to check the settings and session plan without simulating.

Simulator settings live under `sim` in [defaults.yaml](defaults.yaml). A run's configuration or `--set sim.KEY=VALUE` overrides them. Set `sim.kv_capacity_tokens.NAME` for a worker whose KV capacity differs from the default, for example `--set sim.kv_capacity_tokens.P=67344` for the `trials-c16-1p7d` runs, where P runs at a GPU memory utilization of 0.65 and holds half the KV of the other trials.

A layout is the set of workers under `deployments.pd.instances`: `kv_role: kv_producer` marks a prefill worker and `kv_role: kv_consumer` a decoder. Unlike the live deployment, the simulator accepts several prefill workers. For example, these overrides turn the four-GPU layout into two prefill and two decode workers:

```bash
--set deployments.pd.instances.D3.kv_role=kv_producer \
--set deployments.pd.instances.D3.serve_args.scheduling-policy=priority
```

The simulator rejects configurations that use features it does not model, such as decode-to-prefill KV handles, admission control or background decodes.

Like the live proxy, the simulator puts each new session on the decoder and prefill worker holding the least open context. That depends on when sessions grow, so two policies on the same sessions place some of them differently, which adds noise to their paired comparison. To pair a run with an earlier one on the same placement, set `sim.placement_from` to the earlier run's directory:

```bash
--set sim.placement_from=runs/sim/c16-reactive
```

## Calibration

Model shape, compute and memory rates, the transfer fit and the offload round trip come from the calibration JSON named by `sim.calibration`. KV capacity, block size, token budget and scheduling policy come from the run configuration.

Two settings are fitted to live runs:

- `decode_overhead_s` is the fixed cost of each decode iteration.
- `request_overhead_s_per_token` is the part of a worker request's arrival delay that grows with prompt length.

`request_overhead_s` (4.6 ms) is the intercept of the client-minus-server TTFT gap in `results/measure-first-2026-12-05/a100/prefill/prefill.csv`.

`sim.calibrate` simulates a reference run over a grid and scores each point by the mean absolute relative error of the resume TTFT and TPOT medians and means. The current values come from the Qwen3-8B reactive trial at 16 sessions in flight:

```bash
uv run python -m sim.calibrate results/copilot-vastai-8b-2026-12-05/trials-c16/20261206-034956-pd-reactive-ls1-s0 \
    --decode-overhead-s 0.0075 0.008 0.0085 --request-overhead-s-per-token 5.5e-6 6e-6 6.5e-6 7e-6 \
    --set paths.hf_home=null
```

The best point, 7.5 ms and 6 µs per token, has a score of 0.004. Refit after changing the calibration JSON, the model or the hardware.

## Validation

`sim.validate` simulates archived runs with their own configurations and prints a Markdown comparison per run. It writes the simulated runs under `--out` and the comparison data to `validation.json`.

```bash
B=results/copilot-vastai-8b-2026-12-05
uv run python -m sim.validate $B/trials-c16/*-pd-{reactive,oracle,upstream_offload}-* $B/trials-c16-same-route/*-pd-* \
    $B/trials-c22/*-pd-* $B/trials-c22-preempt/*-pd-* --set paths.hf_home=null
uv run python -m sim.validate $B/trials-c16-1p7d/*-pd-* --set paths.hf_home=null --set sim.kv_capacity_tokens.P=67344 \
    --out runs/sim/validate-1p7d
```

The c16 `predictive` trial is left out because its predictor checkpoint is not in the repository. Results with the fitted settings above. Errors are simulated relative to live. Only the c16 reactive run was used for fitting.

| Trial | Policy | Resume TTFT p50 | Resume TTFT mean | Resume TTFT p90 | TPOT p50 | Output tok/s | Routes, live / simulated |
|---|---|---:|---:|---:|---:|---:|---|
| c16 | reactive | 0.0% | -0.4% | -15% | +0.9% | +0.3% | D 397, P>D 116 / D 402, P>D 111 |
| c16 | oracle | -0.4% | -12% | -24% | +1.4% | +0.2% | D 384, P>D 104, staged 23 / D 396, P>D 93, staged 25 |
| c16 | upstream_offload | +12% | +13% | +13% | +8.8% | -6.2% | P>D 272 / P>D 252 |
| c16 same-route | oracle | +1.0% | -10% | -22% | +1.5% | 0.0% | D 400, P>D 96, staged 16 / D 400, P>D 94, staged 19 |
| c16, P at 0.65 memory | reactive | -1.3% | -4.0% | -7.8% | +0.4% | +0.2% | D 396, P>D 112 / D 398, P>D 113 |
| c16, P at 0.65 memory | oracle | -0.8% | -7.1% | -15% | +0.6% | +0.9% | D 393, P>D 97, staged 16 / D 398, P>D 102, staged 12 |
| c22 | reactive | -13% | -39% | -45% | -5.3% | +11% | D 444, P>D 177 / D 508, P>D 175 |
| c22 | oracle | -19% | -31% | -36% | -4.6% | +9.5% | D 449, P>D 145, staged 32 / D 481, P>D 164, staged 30 |
| c22 preempt | oracle | -17% | -34% | -40% | -5.7% | +9.2% | D 451, P>D 147, staged 32 / D 494, P>D 161, staged 29 |

What the comparison shows:

- At 16 sessions in flight, medians, TPOT, throughput, route counts and staging dispositions match closely for every policy. Mean decoder KV usage is within 4%.
- Tails are short. The simulator underestimates the resume TTFT p90 by 8 to 24% and the TPOT p90 by about 10%.
- At 22 sessions in flight, the simulator is optimistic. Resume TTFT is too low, throughput is about 10% too high, and decoders preempt 11 to 16 times where the live run preempted once.
- Under `upstream_offload`, P is the bottleneck. The simulator is about 12% slow on resume TTFT and 6% low on throughput.
- The resume prefix hit ratio is not comparable for routes with a KV transfer. The simulator reports the decoder's local prefix hit, while live vLLM reports a much smaller per-request value. See [plan/07_simulator.md](../plan/07_simulator.md#goals-and-limits).

- The policy effect on mean resume TTFT over all resumes is not reproduced. At 16 sessions, live `oracle` is 10 to 12% slower than `reactive` and the simulator puts it about 1% faster; at 22 sessions, live `oracle` is 6 to 8% faster and the simulator puts it 0 to 7% slower. Means are driven by a few multi-second resumes.
- The policy effect on typical resumes is reproduced. At 16 sessions, the paired median change is 0 ms in the simulator and −0.5 ms live, and the geometric-mean ratio of paired resume TTFT is 0.97 to 1.02 over three simulated seeds against 0.986 live (1.012 live with P at 0.65 memory).

Use the simulator to compare policies and settings near the calibrated load. Report policy effects as paired medians, staged-subset medians or geometric-mean ratios. Check conclusions that depend on tail latency, means, or loads near decoder saturation against live runs.

### Paired policy effect on P-routed resumes

Every archived trial pair has a `paired.txt` from [`paired.py`](../results/copilot-vastai-2026-12-05/scripts/paired.py): the paired TTFT difference of resumes that both runs sent through P, scored in minutes 3 to 10, with session-bootstrap intervals. Running the same script on the simulated pair gives the comparison below. The Qwen3-1.7B trials use their own calibration and routing table, unchanged decode and request overheads, and the Qwen3-8B trace file. Both models share a tokenizer, so the trace has the same token counts. The model pin is overridden because the simulator takes the model shape from the calibration.

```bash
B=results/copilot-vastai-2026-12-05
uv run python -m sim.validate $B/trials-c*/*-pd-* --set paths.hf_home=null \
    --set model.name=Qwen/Qwen3-8B --set model.revision=b968826d9c46dd6066d109eabc6255188de91218 \
    --set replay.sessions_file=data/traces/copilot-2026-06-02-qwen3-8b.jsonl \
    --set sim.calibration=$B/vastai/model/calibration.json --set cost.thresholds_file=$B/vastai/model/thresholds.yaml \
    --set sim.kv_capacity_tokens.default=292304 --out runs/sim/validate-1p7b
uv run python $B/scripts/paired.py runs/sim/validate-1p7b/trials-c50-balanced/*-reactive-* \
    runs/sim/validate-1p7b/trials-c50-balanced/*-oracle-*
```

| Model | Trial | Live median, ms [95% CI] | Simulated median, ms | Live mean, ms [95% CI] | Simulated mean, ms |
|---|---|---:|---:|---:|---:|
| Qwen3-8B | c16 | −29 [−91, +2] | −31 | −93 [−309, +80] | −257 |
| Qwen3-8B | c22 | +29 [−46, +190] | +2 | +583 [+105, +1077] | +30 |
| Qwen3-8B | c22 preempt | −16 [−113, +208] | −4 | +123 [−201, +537] | +112 |
| Qwen3-1.7B | c42 round robin | −43 [−344, +52] | −7 | −91 [−749, +489] | +55 |
| Qwen3-1.7B | c50 balanced | +62 [+14, +216] | +9 | +281 [−29, +574] | +49 |
| Qwen3-1.7B | c50 bounded priority | +34 [+2, +112] | +5 | +181 [−12, +379] | −15 |
| Qwen3-1.7B | c50 idle cancel | −1 [−17, +28] | +4 | −1 [−163, +181] | +110 |

The simulated median is inside the live interval for five of seven pairs, and the simulated mean for six. The two median misses are the c50 trials where live staging was slower. Their proxy commits waited unconditionally for warm-ups, or left timed-out warm-ups running on P ([results README](../results/copilot-vastai-2026-12-05/README.md)). The simulator models the current proxy, which bounds the wait and cancels late warm-ups, and the trial that ran that proxy (idle cancel) matches. The c42 trials assigned decoders in rotation and overloaded them, and the simulator, which assigns by open context, puts reactive resume TTFT at a quarter of live.

### Staged turns over seeds

A live trial is one seed, and a staged-turn median rests on 11 to 18 turns, so the simulator repeats each live Qwen3-8B pair with eight seeds. Staged turns are resumes that `reactive` offloads through P and `oracle` stages. The live values come from the [trial README](../results/copilot-vastai-8b-2026-12-05/README.md).

```bash
uv run python -m sim.projection validate --out runs/sim/projection/study
uv run python -m sim.projection analyze --out runs/sim/projection/study
```

`validation.md` in the output directory lists each trial's live staged-turn median, the simulated seed medians, their mean with a 95% interval, the share of staged turns whose warmed prefix was evicted before the resume, and the median change of the P and D phases.

| Trial | Live staged-turn median, ms (turns) | Simulated median, ms [95% CI] (turns) | Simulated seed medians, ms | Warmed prefix evicted | P / D phase change, ms |
|---|---:|---:|---|---:|---:|
| c16 | −42 (11) | −70 [−121, −24] (48) | −121, −198, −37, −73, −17, −1688, −847, −43 | 4% | −66 / 0 |
| c22 | −78 (16) | −20 [−49, −1] (112) | −50, −22, +140, −15, −43, −53, +770, −55 | 21% | −27 / −2 |
| c22 preempt | −102 (18) | −21 [−64, −14] (112) | −12, −56, −65, −16, −149, −13, −6, −145 | 19% | −22 / −4 |

The interval resamples whole seeds. The simulator reproduces the c16 gain and puts every gain in the P phase. At c22 it is conservative: it predicts a gain, but the live values lie beyond its interval. Two of eight seeds come close to both live values (−43 and −149, −55 and −145), and both live values pair against the same `reactive` run. In 19 to 21% of staged turns at c22 the warmed prefix is evicted on P during a long tool wait, and each such turn is several hundred milliseconds slower. Live runs record no per-turn reuse, so that share is not checked against live.

The inputs of the staged-turn effect match live. For P-routed `reactive` resumes, the median P phase is 927 ms simulated against 926 ms live at c22. The share missing at least 1,000 prefix tokens on P is 23 to 38% over seeds against 25% live at c16, and 26 to 43% against 37% live at c22.

## Projections

`sim.projection` repeats the live trials, simulates the layouts, loads and sensitivity variants in [projection/study.yaml](projection/study.yaml) with `reactive` and `oracle`, then pairs and judges each point. The [plan](../plan/07_simulator.md#projections) defines the method and what a verdict means.

```bash
O=runs/sim/projection/study
uv run python -m sim.projection validate --out $O
uv run python -m sim.projection grid --out $O
uv run python -m sim.projection sensitivity --out $O
uv run python -m sim.projection analyze --out $O
```

`grid` and `sensitivity` write the calibrations and routing tables under `$O/inputs`. Every stage writes its runs under `$O/runs/LABEL/VARIANT/` and skips finished runs, so an interrupted sweep resumes. Each session plan takes about 10 GB of memory, and the runner holds at most four. `analyze` writes `validation.md`, `report.md`, `points.json` and `sensitivity.json`.

Each routing table has a row for every decode batch the sweep can reach, set with the `--max-load` option of `analysis.model.thresholds`. The proxy clamps larger batches to the last row, so a projection with a hand-written calibration must also check that `run_checks.share_above_table_b` in `analysis/summary.json` is 0.
