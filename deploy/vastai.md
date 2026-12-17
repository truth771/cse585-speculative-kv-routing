# Vast.ai runbook

The `vastai` overlay ([env/vastai.yaml](env/vastai.yaml)) assigns one prefill server to GPU 0 and one decode server to each of GPUs 1 to 3. It was written for 40 GB A100 SXM4 GPUs and also runs on 80 GB GPUs, because vLLM sizes each worker's KV cache from the GPU it gets. The combined single-server reference uses GPU 0.

The proxy assigns each new session to the decoder whose open sessions hold the fewest context tokens and keeps the session's turns on that decoder. Calibration microbenchmarks run P and the first decoder only. Replay runs the full deployment.

## Required topology

Every GPU pair must be connected by NVLink, so that each decoder pulls KV from P over NVLink. Listings do not show the wiring. An 8-GPU A100 SXM machine is usually an HGX board with NVSwitch, which links every pair. Verify the topology over SSH before installing anything, and destroy the instance if any pair shows `SYS`, `NODE`, `PHB`, `PXB` or `PIX`.

```bash
nvidia-smi --query-gpu=index,name,memory.total --format=csv
nvidia-smi topo -m
```

## Rent an instance

Register an SSH public key in the Vast.ai console and configure the [Vast.ai CLI](https://cloud.vast.ai/cli/). The examples run it through `uvx`, which keeps it out of the serving environment.

Pick an offer with four A100 SXM4 GPUs, CUDA 13.0 or better, SSH port capacity and at least 80 GiB of disk. Pick a digest-pinned, SSH-compatible x86-64 Linux image with Bash, Git, curl and a CUDA 13-capable base whose CUDA version does not exceed the offer's `cuda_max_good`.

```bash
export BENCH_IMAGE='<image@sha256:...>'
OFFER_ID='<offer-id>'
uvx --from vastai==1.14.0 vastai search offers "num_gpus=4 gpu_name=A100_SXM4 verified=any rentable=any" --storage 80
uvx --from vastai==1.14.0 vastai create instance "$OFFER_ID" --image "$BENCH_IMAGE" --disk 80 --ssh --direct \
    --label "kv-routing-$OFFER_ID" --env "-e BENCH_IMAGE=$BENCH_IMAGE -e BENCH_VAST_OFFER_ID=$OFFER_ID" --cancel-unavail
uvx --from vastai==1.14.0 vastai ssh-url INSTANCE_ID
```

Use the returned `new_contract` as the instance ID. After a rental request times out, run `vastai show instances` before retrying. Scripted SSH and `scp` cannot answer a key passphrase prompt, so use a key without a passphrase and attach it with `vastai attach ssh INSTANCE_ID "$(cat KEY.pub)"`.

## Set up the instance

Over SSH, export the repository URL and the full commit SHA, then run the bootstrap script. It installs `uv` and the serving environment, downloads the pinned model and records the environment in `runs/env-vastai-<instance>/`. The commit must be reachable from `BENCH_REPO_URL`; for local commits, `git bundle create repo.bundle main`, copy the bundle to the instance and point `BENCH_REPO_URL` at it.

```bash
export BENCH_REPO_URL='<repo-url>'
export BENCH_COMMIT='<full-commit-sha>'
bash deploy/bootstrap.sh vastai
source /workspace/bench.env
cd /workspace/repo
```

To reorder the devices, set `CUDA_VISIBLE_DEVICES` to the allocated GPU UUIDs in prefill-first order. Keep that assignment for the whole measurement series.

## Run a trial

Copy the converted Copilot trace to `data/traces/` on the instance and compare its checksum with [Plan 06](../plan/06_measure_first.md#quick-copilot-test), which defines the test and its expected result.

```bash
scp -i KEY -P PORT data/traces/copilot-2026-06-02.jsonl root@HOST:/workspace/repo/data/traces/
sha256sum data/traces/copilot-2026-06-02.jsonl
```

Set the number of sessions in flight so that the decoders are full: 36 on 40 GB GPUs and 90 on 80 GB GPUs (use 30 or 75 if a decoder preempts). Run `reactive` first, check its run directory, then run `oracle` with the same concurrency and seed.

```bash
SESSIONS=36
bash bench/reactive_oracle.sh reactive "$SESSIONS" 0
bash bench/reactive_oracle.sh oracle "$SESSIONS" 0
uv run --frozen python -m analysis.compare "runs/reactive-oracle/copilot/vastai-c$SESSIONS"
```

To calibrate the cost model on this instance, run the calibration sweeps ([Microbenchmarks](../plan/04_benchmarking.md#microbenchmarks)), then fit and publish the routing table. The sweeps write to `runs/micro/vastai-a100-40gb/<name>/` unless `--out` is given. Use a fresh directory for each instance or GPU assignment.

```bash
for sweep in prefill interference transfer resume; do
    uv run --frozen python -m bench.micro "$sweep" --env vastai
done
uv run --frozen python -m bench.micro transfer --env vastai --victims
uv run --frozen python -m analysis.model.calibrate runs/micro/vastai-a100-40gb --out runs/vastai/model/calibration.json
uv run --frozen python -m analysis.model.thresholds \
    --calibration runs/vastai/model/calibration.json --thresholds runs/vastai/model/thresholds.yaml
```

## Tear down

Copy off `runs/` with `scp -r` before destroying the instance, then destroy it and confirm it is gone from `show instances`.

```bash
uvx --from vastai==1.14.0 vastai destroy instance INSTANCE_ID
```
