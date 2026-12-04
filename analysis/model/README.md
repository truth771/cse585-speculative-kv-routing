# Spec model and TraceLab reference run

The model estimates resume latency and decode interference for Qwen3-1.7B
on two A40s. It uses hardware specs, not fitted measurements, and needs no GPU,
serving deployment, or model download.

## Generate the routing table

From the repository root:

```bash
uv sync
uv run python -m analysis.model.thresholds
uv run pytest
```

The command writes `analysis/model/thresholds.yaml` for the proxy. Use
`--thresholds PATH` to write the table elsewhere. Neither this command nor
the tests require TraceLab.

## Generate the TraceLab reports

Put `syfi_coding_trace.jsonl.gz` from
[TraceLab v0.0.1](https://github.com/uw-syfi/TraceLab/releases/tag/v0.0.1) (CC BY 4.0)
in `runs/model/`. Its SHA-256 is
`9d265eae69a31cae203848bea936f018148eed7ca8bf56050c5abe96da0b4e6b`.

```bash
uv run python -m analysis.model.thresholds --tracelab runs/model/syfi_coding_trace.jsonl.gz
uv run python -m analysis.model.gap --tracelab runs/model/syfi_coding_trace.jsonl.gz
```

Both commands accept `--output-dir PATH` for reports, which default to
`runs/model/`. `thresholds --tracelab` also writes the routing YAML.
Use `gap --prediction-s SECONDS` to set the nonnegative launch delay
(default `0`). `--stage-mode {pull,recompute}` changes warm-ups, not
reactive prefix refreshes.

- `thresholds` writes F-M2, F-M3, T-M2, T-M4, append bucket shares, and decode
  and staging projections. F-M3 contains the fixed exposure cases; the
  project-trace medians require project replay.
- `gap` writes F-M1 and F-M4 through F-M6, a per-resume CSV, a provider and
  load summary, and the predictor requirement. It checks the free-staging
  bound and the loss breakdown on every resume.

Replay uses consecutive tool-only rounds whose prompt and output fit the
context limit. The wait spans the first tool call to the last result and may
include approval or network time. These reports do not validate hardware
gates or measure the serving predictor's operating point.
