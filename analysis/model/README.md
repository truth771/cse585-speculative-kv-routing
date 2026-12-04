# Spec model and TraceLab reference run

The [math plan](../../plan/01_math_model.md) defines the equations and the
proxy's routing-table contract. This run uses spec parameters only and needs
no GPU, serving deployment, or model download.

## Run locally

Download `syfi_coding_trace.jsonl.gz` from
[TraceLab v0.0.1](https://github.com/uw-syfi/TraceLab/releases/tag/v0.0.1), licensed
CC BY 4.0, into `runs/model/`. Its SHA-256 is
`9d265eae69a31cae203848bea936f018148eed7ca8bf56050c5abe96da0b4e6b`.

```bash
uv sync
uv run python -m analysis.model.thresholds --tracelab runs/model/syfi_coding_trace.jsonl.gz
uv run python -m analysis.model.gap --tracelab runs/model/syfi_coding_trace.jsonl.gz
uv run pytest
```

Both modules accept `--output-dir`. `thresholds` also accepts `--thresholds`
to write the proxy file elsewhere. `gap` accepts `--prediction-s` and
`--stage-mode {pull,recompute}` to vary staging assumptions.

## Inputs and outputs

- `thresholds.py` writes the spec `thresholds.yaml` for the proxy at a 16,384-token
  reference context and P utilization of 0.2 for the waste coefficient. It
  prices each legal append with the exact chunked model and finds the first
  append after which offload remains cheaper over the legal range. The
  published table interpolates these crossings over exposure and load. A
  40,960-token threshold represents no feasible crossing at the evaluation
  context; the proxy clamps load to the published grid of 4 and 16.
- `thresholds.py` writes F-M2, F-M3, T-M2, T-M4, the TraceLab bucket shares, and
  the decode and staging projections under `runs/model/`. F-M2 uses raw TraceLab
  append counts and token sums across the full release, including out-of-range
  rows in the denominators. Each cell represents the geometric midpoint of the
  bucket clipped to fit the modeled prefix. F-M3 includes the fixed exposure
  cases; the project-trace medians await project replay.
- `gap.py` writes F-M1 and F-M4 through F-M6, a per-resume CSV, a policy
  summary by provider and load, and the predictor requirement under
  `runs/model/`. The run checks the free-staging bound and verifies that the
  four loss columns sum to the gap on every resume.

## Reference replay contract

Replay uses consecutive tool-only rounds whose recorded prompt and output
lengths fit 40,960 tokens. The previous prompt plus previous output estimates
the prefix; their difference from the current prompt estimates the append.
The wait spans the first tool emission to the last result and may include
approval or network time. Missing timings, unequal tool/result counts, user
messages, nonpositive growth and context overflow break windows. The reference
release yields 29,073 eligible resumes. Its token accounting differs from the
project model's chat template, so these results cannot validate the hardware
gates or determine the project predictor's operating point.

Each window starts with its prefix on D and no P cache or handle. The first
tool call uses its observed wall-clock start; subsequent calls follow modeled
turn times. P caches whole blocks under a session-level LRU; D handles expire
after 450 s. The replay routes against the exact per-resume cost to isolate
the model from lookup-table approximation. The reference predictor uses
prior observations from the same provider, with per-tool history and global
fallback, against the fixed-context long-append threshold. It is not the
Workstream 03 predictor.

The lower envelope and spec replay use zero P queueing. The spec cost also
assumes zero D transfer slowdown; the waste coefficients use the separate
worked assumptions in section 7.2. LRU eviction changes later refresh costs;
the run adds no fitted eviction probability or retention penalty. Calibrated
queueing, hardware retention, project traces, and E1 comparisons remain
outside this reference run.
