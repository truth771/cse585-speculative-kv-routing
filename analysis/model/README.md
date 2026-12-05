# Spec model and TraceLab reference run

The model estimates resume latency and decode interference for Qwen3-1.7B
on two NVIDIA A100 SXM4 80GB GPUs of one HGX board joined by NVLink. It uses
hardware specs, not fitted measurements, and needs no GPU, serving deployment,
or model download. Its comparison points also cover Qwen3 models on A40s and
Llama-3.1-8B on an H100.

## Generate the routing table

From the repository root:

```bash
uv sync
uv run python -m analysis.model.thresholds
uv run pytest tests/analysis/model
```

`thresholds` writes `analysis/model/thresholds.yaml` for the proxy. Use
`--thresholds PATH` to write the table elsewhere. Generating the table and
running the tests do not require TraceLab.

The table applies to the Qwen3-1.7B revision in `deploy/versions.lock` with
a 40,960-token context.
[Plan 01 section 7.1](../../plan/01_math_model.md#71-offload-thresholds)
defines its format.

## Fit the model to measurements

`calibrate` fits the cost parameters to one machine's microbenchmarks and
checks them on held-out points. `MICRO_DIR` holds the `prefill/`,
`interference/`, `transfer/`, `transfer_victims/` and `resume*/` CSV folders
written by `bench.micro`. The transfer fit uses at least two unloaded
sizes. The result contains the fitted parameters, staging-waste assumptions,
fit errors and checks.

```bash
uv run python -m analysis.model.calibrate MICRO_DIR --out PARAMS.json
uv run python -m analysis.model.thresholds --calibration PARAMS.json --thresholds TABLE.yaml
```

[Plan 01 section 4](../../plan/01_math_model.md#4-validation-against-measurements)
defines the fit and the checks.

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

Each command finishes rendering before it replaces any output. Use separate
output directories to keep multiple runs. Replacement is atomic per file, not
across the whole report set. `thresholds_run.json` and `gap_run.json` record
the input digest, model and code revisions, settings, and report hashes.

Use `gap --prediction-s SECONDS` to set the nonnegative launch delay
(default `0`). `--stage-mode {pull,recompute}` changes warm-ups, not
reactive prefix refreshes.

- `thresholds` writes heatmaps for ready-prefix offload advantage (F-M2)
  and missing-prefix exposure (F-M3), model constants and worked thresholds
  (T-M2 and T-M4), append bucket shares, and decode and staging projections.
  The worked thresholds use exact-model exposure; the proxy estimates exposure
  and interpolates the YAML grid.
- `gap` writes the append and wait distributions (F-M1), staging win region
  (F-M4), policy gaps (F-M5), and predictor requirement (F-M6). The win
  region labels the share of resumes within each panel's plotted range.
  The predictor requirement is a fixed-state estimate; its red marker
  shows executed stages. Use the per-resume and aggregate CSVs for replayed
  policy costs.

These reports do not validate hardware gates or measure the serving
predictor's operating point.

## Project-trace replay

`project_replay` replays held-out project sessions through the cost model in
two steps. `export` plans the sessions with the trace tokenizer and writes
token counts per turn, so it must run where the traces live. `run` needs only
that file:

```
uv run python -m analysis.model.project_replay export EVAL.jsonl --out turns.json
uv run python -m analysis.model.project_replay run turns.json --out replay.csv \
    --params calibration.json --b 4 16 --wait-scale 1 4 --prediction-s 0.05 --link-gbps 25
```

`run` writes one CSV row per setup, benchmark, wait scale, victim count and
policy, including `+handles` variants. Without `--params` it replays the spec
comparison points. The module docstring describes the turn file.
