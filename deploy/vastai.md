# Vast.ai runbook

The profiles were written for 40 GB A100 SXM4 GPUs. The overlays also run on 80 GB A100 SXM4 GPUs, because vLLM sizes each worker's KV cache from the GPU it gets. P/D runs start exactly one prefill server on GPU 0 and one decode server on each remaining GPU. The proxy assigns each new session to the decoder whose open sessions hold the fewest context tokens, and keeps the session's turns on that decoder. The combined single-server reference uses GPU 0.

| Profile | Offer ID | Machine ID | Host ID | Workers | Listed USD/hour |
|---|---:|---:|---:|---|---:|
| `vastai` | 63424236 | 154120 | 155383 | 1 prefill, 3 decode | 2.158 |
| `vastai-2gpu` | 63442037 | 151680 | 155383 | 1 prefill, 1 decode | 1.094 |
| `vastai-2gpu` | 60014979 | 152119 | 155383 | 1 prefill, 1 decode | 1.360 |

These are listing snapshots for China, with bandwidth billed separately. Inspect the chosen offer for current availability, hardware and pricing.

The four-GPU profile needs NVLink between every GPU pair, so that each decoder pulls KV from P over NVLink. Listings do not show the layout: the `nvlink` and `bw_nvlink` fields matched on machines with different wiring. Machine 151680 on host 155383 has NVLink only within GPUs 0 and 1 and within GPUs 2 and 3, with the pairs on different CPU sockets (`SYS` between them). It suits the two-GPU profile but not the four-GPU one. An 8-GPU A100 SXM machine is usually an HGX board with NVSwitch, which links every pair. Check the topology as soon as SSH works, as described below.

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

`deploy.vastai` searches only verified offers, so it reports an unverified offer as unavailable. To rent an unverified offer, check it with the CLI and rent it directly with the same settings. Pick an image whose CUDA version does not exceed the offer's `cuda_max_good`. For example, `vastai/base-image:cuda-13.0.3-cudnn-devel-ubuntu24.04-py312-2026-11-20` has digest `sha256:16467fe13178efe3f17b0925a1e0f31afdfda572da8d6ce5d9d7f4602b27578e` and runs on hosts limited to CUDA 13.0.

```bash
uvx --from vastai==1.14.0 vastai search offers "machine_id=MACHINE_ID verified=any rentable=any" --storage 80
uvx --from vastai==1.14.0 vastai create instance "$OFFER_ID" --image "$BENCH_IMAGE" --disk 80 --ssh --direct \
    --label "kv-routing-$OFFER_ID" --env "-e BENCH_IMAGE=$BENCH_IMAGE -e BENCH_VAST_OFFER_ID=$OFFER_ID" --cancel-unavail
```

Use the returned `new_contract` as the instance ID. Check instance status and obtain the SSH command from Vast.ai. After a rental request times out, check the instance list before retrying.

```bash
uvx --from vastai==1.14.0 vastai show instances
uvx --from vastai==1.14.0 vastai ssh-url INSTANCE_ID
```

Scripted SSH and `scp` cannot answer a key passphrase prompt. If your key has a passphrase and no agent holds it, use a separate key without a passphrase and attach it to the instance.

```bash
ssh-keygen -q -t ed25519 -N "" -C vast-kv-routing -f ~/.ssh/vast_kv_routing
uvx --from vastai==1.14.0 vastai attach ssh INSTANCE_ID "$(cat ~/.ssh/vast_kv_routing.pub)"
ssh -i ~/.ssh/vast_kv_routing -o IdentitiesOnly=yes -p PORT root@HOST
```

Check the topology before installing anything. For the four-GPU profile, every pair must show `NV`. Destroy the instance if any pair shows `SYS`, `NODE`, `PHB`, `PXB` or `PIX`.

```bash
nvidia-smi --query-gpu=index,name,memory.total --format=csv
nvidia-smi topo -m
```

## Bootstrap and verify

Over SSH, get this repository at the commit you plan to benchmark. Export the repository URL and commit before invoking bootstrap. The rental command supplies `BENCH_IMAGE` and `BENCH_VAST_OFFER_ID` to the container. Export those values in the SSH session if the image did not expose them there. Vast.ai supplies `CONTAINER_ID`, which you can also set to the instance ID.

Bootstrap clones `BENCH_REPO_URL`, so the commit must be reachable from the instance. To benchmark commits that are not on the remote, copy a bundle of the branch and point `BENCH_REPO_URL` at it. The bundle has no `HEAD`, so take `bootstrap.sh` from the commit itself.

```bash
git bundle create repo.bundle main
scp -i ~/.ssh/vast_kv_routing -P PORT repo.bundle root@HOST:/workspace/inputs/
# On the instance:
git clone -q --bare /workspace/inputs/repo.bundle /tmp/bundle.git
git --git-dir=/tmp/bundle.git show "$BENCH_COMMIT:deploy/bootstrap.sh" > /workspace/bootstrap.sh
export BENCH_REPO_URL=/workspace/inputs/repo.bundle
```

Run bootstrap with `nohup` and a log file when the SSH session might drop. The commands below use the two-GPU profile. For four GPUs, set `BENCH_ENV=vastai`.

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

Check that the container sees the expected number of A100 SXM4 GPUs. Use the topology output to identify the links from GPU 0 to the decode GPUs. The CUDA copy probe checks peer access and data integrity for GPUs 0 and 1. Bring-up checks NIXL KV transfers in both directions between prefill and each decoder. Read the verdict at `runs/$BENCH_ENV/gates/bringup.json`. After the transfer sweep, the link gate reports the transport and transfer variability for the calibration pair.

To reorder the devices, set `CUDA_VISIBLE_DEVICES` to the allocated GPU UUIDs in prefill-first order before running the probe, gates and benchmarks. Keep that assignment for the whole measurement series.

## Measure and calibrate

Calibration microbenchmarks run P and the first decoder in isolation. The transfer and resume sweeps enable reverse KV transfer, as do the reverse-transfer correctness checks. Microbenchmarks read KV capacity from worker logs and report excluded grid points. Dry runs estimate 250,000 KV tokens per worker. Set `--assume-capacity` to use a measured capacity in a dry run. [Benchmarking sequence](../plan/04_benchmarking.md#ordered-steps)

```bash
uv run --frozen python -m bench.micro transfer --env "$BENCH_ENV"
uv run --frozen python -m bench.gates link --env "$BENCH_ENV"
```

On 80 GB GPUs, or on any instance other than the one a directory was measured on, pass `--out` to the microbenchmark and the same directory to the link gate with `--micro-dir`, for example `runs/micro/INSTANCE_ID-a100-80gb/transfer`. After completing the calibration sweeps, publish thresholds from the Vast.ai measurements. By default microbenchmarks use `runs/micro/$BENCH_ENV-a100-40gb/`, and each profile keeps thresholds, pilot rates and matrix attempts under its own `runs/$BENCH_ENV/` directory. Use fresh output directories for different instances or GPU assignments. The pilot and matrix use the whole deployment and target mean load per decoder. The matrix also needs the shared workload bundles. [Trace bundle preparation](../README.md#6-trace-bundles-and-dry-plan)

```bash
uv run --frozen python -m analysis.model.calibrate "runs/micro/$BENCH_ENV-a100-40gb" \
    --out "runs/$BENCH_ENV/model/calibration.json"
uv run --frozen python -m analysis.model.thresholds \
    --calibration "runs/$BENCH_ENV/model/calibration.json" --thresholds "runs/$BENCH_ENV/model/thresholds.yaml"
uv run --frozen python -m bench.matrix pilot pilot --env "$BENCH_ENV"
uv run --frozen python -m bench.matrix plan core --env "$BENCH_ENV"
```

## Quick Copilot test

[Plan 06](../plan/06_measure_first.md#quick-copilot-test) defines this test, its gates and its expected result. It runs on the four-GPU profile after bring-up and the transfer check. Copy the converted trace to the repository's `data/traces/` on the instance and compare its checksum with the plan.

```bash
ssh -i ~/.ssh/vast_kv_routing -p PORT root@HOST mkdir -p /workspace/repo/data/traces
scp -i ~/.ssh/vast_kv_routing -P PORT data/traces/copilot-2026-06-02.jsonl root@HOST:/workspace/repo/data/traces/
sha256sum /workspace/repo/data/traces/copilot-2026-06-02.jsonl
```

Set the number of sessions in flight so that the decoders are full: 36 on 40 GB GPUs and 90 on 80 GB GPUs. Use 30 or 75 if a decoder preempts. Run `reactive` first, check gates A and B in its run directory, then run `oracle` with the same concurrency and seed.

```bash
SESSIONS=36  # 90 on 80 GB GPUs
bash bench/reactive_oracle.sh reactive "$SESSIONS" 0
bash bench/reactive_oracle.sh oracle "$SESSIONS" 0
uv run --frozen python -m analysis.compare "runs/reactive-oracle/copilot/vastai-c$SESSIONS"
```

## Finish

Copy off the benchmark outputs and provenance before destroying the instance. `scp -r` works for whole run directories. The Vast.ai bootstrap leaves instance lifetime under your control. Destroy the instance when the batch is finished and confirm it has disappeared from `show instances`.

```bash
uvx --from vastai==1.14.0 vastai destroy instance INSTANCE_ID
```
