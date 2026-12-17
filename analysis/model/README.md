# Cost model, calibration and routing tables

The cost model estimates resume latency and decode interference for a prefill/decode
pair. Its spec point models Qwen3-1.7B on two NVIDIA A100 SXM4 80GB GPUs joined by
NVLink without GPUs or model downloads; `calibrate` fits the same equations to live
microbenchmarks.

## Generate the spec routing table

From the repository root:

```bash
uv sync
uv run python -m analysis.model.thresholds
uv run pytest tests/analysis/model
```

`thresholds` writes `analysis/model/thresholds.yaml` for the proxy. Use
`--thresholds PATH` to write the table elsewhere. The spec table applies to the
Qwen3-1.7B snapshot in `analysis/model/qwen3_1_7b.json` with a 40,960-token context.

## Fit the model to measurements

`calibrate` fits the cost parameters to one machine's microbenchmarks and checks
them on held-out points. `MICRO_DIR` holds the `prefill/`, `interference/`,
`transfer/`, `transfer_victims/` and `resume*/` CSV folders written by `bench.micro`.
The transfer fit uses at least two unloaded sizes. The result contains the fitted
parameters, staging-waste assumptions, fit errors and checks.

```bash
uv run python -m analysis.model.calibrate MICRO_DIR --out PARAMS.json
uv run python -m analysis.model.thresholds --calibration PARAMS.json --thresholds TABLE.yaml
```
