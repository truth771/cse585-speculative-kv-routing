# Vast.ai runbook

Both profiles use 40 GB A100 SXM4 GPUs. P/D runs start exactly one prefill server on GPU 0 and one decode server on each remaining GPU. The proxy assigns new sessions round-robin and keeps each session's turns on the assigned decoder. The combined single-server reference uses GPU 0.

| Profile | Offer ID | Machine ID | Host ID | Workers | Listed USD/hour |
|---|---:|---:|---:|---|---:|
| `vastai` | 63424236 | 154120 | 155383 | 1 prefill, 3 decode | 2.158 |
| `vastai-2gpu` | 63442037 | 151680 | 155383 | 1 prefill, 1 decode | 1.094 |
| `vastai-2gpu` | 60014979 | 152119 | 155383 | 1 prefill, 1 decode | 1.360 |

These are listing snapshots for China, with bandwidth billed separately. Inspect the chosen offer for current availability, hardware and pricing.

## Component responsibilities

- The deployment config and overlays define GPU assignments and worker ports. The launcher and proxy validate that a P/D deployment has exactly one prefill worker and at least one decoder. [Two-GPU overlay](env/vastai-2gpu.yaml), [four-GPU overlay](env/vastai.yaml)
- The proxy owns session affinity and KV handles. Each decoder has its own load and admission state. Per-turn routing uses the assigned decoder's load, and replay summaries report mean load per decoder and peak KV usage across decoders.
- The benchmark defaults define where measurements and verdicts go. Calibration runs one pair, correctness checks cover every decoder, and replay runs the full deployment. [Benchmark profiles](../bench/environments.py)

## Inspect and rent

Register your SSH public key in the Vast.ai console and configure the SDK with `VAST_API_KEY` or its saved CLI credentials. The command checks for a verified on-demand offer with the requested number of GPUs, CUDA 13.0 or better, SSH port capacity and enough disk. It runs in an isolated Python environment to protect the serving dependencies. [Vast.ai CLI and SDK](https://cloud.vast.ai/cli/)

Set the GPU count and offer ID from the table. The example uses the first two-GPU offer.

```bash
GPU_COUNT=2
OFFER_ID=63442037
uv run --no-project --isolated --with vastai==1.14.0 \
    python -m deploy.vastai inspect --gpus "$GPU_COUNT" --offer-id "$OFFER_ID"
```

Choose a digest-pinned, SSH-compatible Linux image for x86-64 with Bash, Git, curl and a CUDA 13-capable base. Set your hourly limit after checking the live `dph_total` quote, which includes storage for the requested disk. The example allocates 80 GiB.

```bash
export BENCH_IMAGE='<image@sha256:...>'
MAX_HOURLY='<maximum USD/hour before bandwidth>'
uv run --no-project --isolated --with vastai==1.14.0 \
    python -m deploy.vastai rent --gpus "$GPU_COUNT" --offer-id "$OFFER_ID" --disk-gib 80 \
    --image "$BENCH_IMAGE" --max-hourly "$MAX_HOURLY" --yes
```

Use the returned `new_contract` as the instance ID. Check instance status and obtain the SSH command from Vast.ai. After a rental request times out, check the instance list before retrying.

```bash
uvx --from vastai==1.14.0 vastai show instances
uvx --from vastai==1.14.0 vastai ssh-url INSTANCE_ID
```

## Bootstrap and verify

Over SSH, get this repository at the commit you plan to benchmark. Export the repository URL and commit before invoking bootstrap. The rental command supplies `BENCH_IMAGE` and `BENCH_VAST_OFFER_ID` to the container. Export those values in the SSH session if the image did not expose them there. Vast.ai supplies `CONTAINER_ID`, which you can also set to the instance ID.

The commands below use the two-GPU profile. For four GPUs, set `BENCH_ENV=vastai`.

```bash
BENCH_ENV=vastai-2gpu
export BENCH_REPO_URL='<repo-url>'
export BENCH_COMMIT='<full-commit-sha>'
bash deploy/bootstrap.sh "$BENCH_ENV" --skip-bringup
source /workspace/bench.env
cd /workspace/repo

nvidia-smi
nvidia-smi topo -m
uv run --frozen python -m bench.link_probe --env "$BENCH_ENV"
uv run --frozen python -m bench.gates bringup --env "$BENCH_ENV"
```

Check that the container sees the expected number of 40 GB A100 SXM4 GPUs. Use the topology output to identify the links from GPU 0 to the decode GPUs. The CUDA copy probe checks peer access and data integrity for GPUs 0 and 1. Bring-up checks NIXL KV transfers in both directions between prefill and each decoder. Read the verdict at `runs/$BENCH_ENV/gates/bringup.json`. After the transfer sweep, the link gate reports the transport and transfer variability for the calibration pair.

To reorder the devices, set `CUDA_VISIBLE_DEVICES` to the allocated GPU UUIDs in prefill-first order before running the probe, gates and benchmarks. Keep that assignment for the whole measurement series.

## Measure and calibrate

Calibration microbenchmarks run P and the first decoder in isolation. The transfer and resume sweeps enable reverse KV transfer, as do the reverse-transfer correctness checks. Microbenchmarks read KV capacity from worker logs and report excluded grid points. Dry runs estimate 250,000 KV tokens per worker. Set `--assume-capacity` to use a measured capacity in a dry run. [Benchmarking sequence](../plan/04_benchmarking.md#ordered-steps)

```bash
uv run --frozen python -m bench.micro transfer --env "$BENCH_ENV"
uv run --frozen python -m bench.gates link --env "$BENCH_ENV"
```

After completing the calibration sweeps, publish thresholds from the Vast.ai measurements. Microbenchmarks use `runs/micro/$BENCH_ENV-a100-40gb/`, and each profile keeps thresholds, pilot rates and matrix attempts under its own `runs/$BENCH_ENV/` directory. Use fresh output directories for different instances or GPU assignments. The pilot and matrix use the whole deployment and target mean load per decoder. The matrix also needs the shared workload bundles. [Trace bundle preparation](../README.md#6-trace-bundles-and-dry-plan)

```bash
uv run --frozen python -m analysis.model.calibrate "runs/micro/$BENCH_ENV-a100-40gb" \
    --out "runs/$BENCH_ENV/model/calibration.json"
uv run --frozen python -m analysis.model.thresholds \
    --calibration "runs/$BENCH_ENV/model/calibration.json" --thresholds "runs/$BENCH_ENV/model/thresholds.yaml"
uv run --frozen python -m bench.matrix pilot pilot --env "$BENCH_ENV"
uv run --frozen python -m bench.matrix plan core --env "$BENCH_ENV"
```

Copy off the benchmark outputs and provenance before destroying the instance. The Vast.ai bootstrap leaves instance lifetime under your control. Destroy the instance when the batch is finished and confirm it has disappeared from `show instances`.

```bash
uvx --from vastai==1.14.0 vastai destroy instance INSTANCE_ID
```
