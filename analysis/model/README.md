# Spec model and TraceLab reference run

The model estimates resume latency and decode interference for Qwen3-1.7B
on two A40s. It uses hardware specs, not fitted measurements, and needs no GPU,
serving deployment, or model download.

## Generate the routing table

From the repository root:

```bash
uv sync
uv run python -m analysis.model.thresholds
uv run pytest tests/test_model_*.py
```

`thresholds` writes `analysis/model/thresholds.yaml` for the proxy. Use
`--thresholds PATH` to write the table elsewhere. Generating the table and
running the tests do not require TraceLab.

The table applies to Qwen3-1.7B with a 40,960-token context. It does not apply
to the Qwen2.5 deployment profiles with a 32,768-token context.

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

Each command finishes rendering before it replaces any output. Replacement
is atomic per file, not across the whole report set.

Use `gap --prediction-s SECONDS` to set the nonnegative launch delay
(default `0`). `--stage-mode {pull,recompute}` changes warm-ups, not
reactive prefix refreshes.

- `thresholds` writes heatmaps for ready-prefix offload advantage (F-M2)
  and missing-prefix exposure (F-M3), model constants and worked thresholds
  (T-M2 and T-M4), append bucket shares, and decode and staging projections.
- `gap` writes the append and wait distributions (F-M1), staging win region
  (F-M4), policy gaps (F-M5), and predictor requirement (F-M6). The win
  region labels the share of resumes within each panel's plotted range.
  The predictor requirement is a fixed-state estimate; its red marker
  shows executed stages. Use the per-resume and aggregate CSVs for replayed
  policy costs.

These reports do not validate hardware gates or measure the serving
predictor's operating point.
