# Vast.ai runbook

The `vastai` profile targets offer **63424236** (machine 154120, host 155383, China), with four A100 SXM4 GPUs and 40 GB per GPU. P/D runs start one prefill server on GPU 0 and three decode servers on GPUs 1, 2 and 3. The proxy assigns new sessions round-robin and keeps each session's turns on the assigned decoder. The combined single-server reference uses GPU 0.

## Component responsibilities

- The Vast.ai overlay defines GPU assignments and worker ports. The launcher and proxy validate that a P/D deployment has exactly one prefill worker and at least one decoder. [Deployment overlay](env/vastai.yaml)
- The proxy owns session affinity and KV handles. Each decoder has its own load and admission state. Per-turn routing uses the assigned decoder's load, and replay summaries report mean load per decoder and peak KV usage across decoders.
- The benchmark defaults define where measurements and verdicts go. Calibration runs one pair, correctness checks cover every decoder, and replay runs the full deployment. [Benchmark profiles](../bench/environments.py)

## Inspect and rent

Register your SSH public key in the Vast.ai console and configure the SDK with `VAST_API_KEY` or its saved CLI credentials. Run the SDK in an isolated environment so its dependencies do not affect the pinned serving stack. The local command checks for a verified on-demand offer with four matching GPUs, CUDA 13.0 or better, SSH port capacity and enough disk. Supply `--offer-id` to select a replacement explicitly. [Vast.ai CLI and SDK](https://cloud.vast.ai/cli/)

```bash
uv run --no-project --isolated --with vastai==1.14.0 \
    python -m deploy.vastai inspect --offer-id 63424236
```

Choose a digest-pinned, SSH-compatible Linux image for x86-64 with Bash, Git, curl and a CUDA 13-capable base. The shared bootstrap installs the pinned serving environment and model. The example allocates 80 GiB of disk. The live `dph_total` quote includes the requested storage and the rental command compares it with your hourly limit before sending the request. Bandwidth is billed separately.

```bash
export BENCH_IMAGE='<image@sha256:...>'
uv run --no-project --isolated --with vastai==1.14.0 \
    python -m deploy.vastai rent --offer-id 63424236 --disk-gib 80 \
    --image "$BENCH_IMAGE" --max-hourly 2.25 --yes
```

Use the returned `new_contract` as the instance ID. Check instance status and obtain the SSH command from Vast.ai. After a rental request times out, check the instance list before retrying.

```bash
uvx --from vastai==1.14.0 vastai show instances
uvx --from vastai==1.14.0 vastai ssh-url INSTANCE_ID
```

## Bootstrap and verify

Over SSH, get this repository at the commit you plan to benchmark. Export the repository URL and commit before invoking bootstrap. The rental command supplies `BENCH_IMAGE` and `BENCH_VAST_OFFER_ID` to the container. Export those values in the SSH session if the image did not expose them there. Vast.ai supplies `CONTAINER_ID`, which you can also set to the instance ID.

```bash
export BENCH_REPO_URL='<repo-url>'
export BENCH_COMMIT='<full-commit-sha>'
bash deploy/bootstrap.sh vastai --skip-bringup
source /workspace/bench.env
cd /workspace/repo

nvidia-smi
nvidia-smi topo -m
uv run --frozen python -m bench.link_probe --env vastai
uv run --frozen python -m bench.gates bringup --env vastai
```

Check that the container sees four 40 GB A100 SXM4 GPUs. Use the topology output to identify the links from GPU 0 to GPUs 1, 2 and 3. The CUDA copy probe checks peer access and data integrity for GPUs 0 and 1. Bring-up checks NIXL KV transfers in both directions between prefill and each decoder. Read the verdict at `runs/vastai/gates/bringup.json`. After the transfer sweep, the link gate reports the transport and transfer variability for the calibration pair.

To reorder the devices, set `CUDA_VISIBLE_DEVICES` to all four GPU UUIDs in prefill-first order before running the probe, gates and benchmarks. Keep that assignment for the whole measurement series.

## Measure and calibrate

Follow the benchmarking sequence with `--env vastai`. Calibration microbenchmarks run P and the first decoder in isolation. The transfer and resume sweeps enable reverse KV transfer, as do the reverse-transfer correctness checks. Microbenchmarks read KV capacity from worker logs and report grid points excluded by the 40 GB cards. Dry runs estimate 250,000 KV tokens per worker. Set `--assume-capacity` to use a measured capacity in a dry run. Link, transfer and other microbenchmark data go under `runs/micro/vastai-a100-40gb/`. Use fresh output directories for different instances or GPU assignments. [Benchmarking sequence](../plan/04_benchmarking.md#ordered-steps)

```bash
uv run --frozen python -m bench.micro transfer --env vastai
uv run --frozen python -m bench.gates link --env vastai
```

After completing the calibration sweeps, publish thresholds from the Vast.ai measurements. The pilot and matrix use all three decode servers. The pilot targets mean load per decoder and checks capacity across all decoders. The default Vast.ai matrix uses `runs/vastai/load_points.yaml` and writes attempts under `runs/vastai/`. The matrix also needs the shared workload bundles. [Trace bundle preparation](../README.md#6-trace-bundles-and-dry-plan)

```bash
uv run --frozen python -m analysis.model.calibrate runs/micro/vastai-a100-40gb \
    --out runs/vastai/model/calibration.json
uv run --frozen python -m analysis.model.thresholds \
    --calibration runs/vastai/model/calibration.json --thresholds runs/vastai/model/thresholds.yaml
uv run --frozen python -m bench.matrix pilot pilot --env vastai
uv run --frozen python -m bench.matrix plan core --env vastai
```

Copy off the benchmark outputs and provenance before destroying the instance. The Vast.ai bootstrap leaves instance lifetime under your control. Destroy the instance when the batch is finished and confirm it has disappeared from `show instances`.

```bash
uvx --from vastai==1.14.0 vastai destroy instance INSTANCE_ID
```
