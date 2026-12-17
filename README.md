# Tool-output-aware routing for disaggregated agent serving

This repository replays captured agent sessions against one vLLM prefill server and one or more decode servers. The proxy assigns each session to a decode server and decides where each resume runs. The benchmark tooling checks correctness, measures the hardware, and compares routing policies.

## Overview

| Component | Role |
|---|---|
| `deploy/` | Configuration, environment overlays, worker launch, run isolation and provenance |
| `bench/gates` | Hardware gates. Each gate writes `results/gates/<name>.json` |
| `bench/micro` | Microbenchmark sweeps that feed the cost-model calibration |
| `bench/matrix` | Input bundles, dry plans, the rate pilot and the experiment matrix |
| `analysis/` | Per-run metrics, paired comparisons, the cost-model comparison and report figures |
| `sim/` | Vidur-based simulator that replays sessions through the proxy logic without GPUs. [sim/README.md](sim/README.md) |

Environment overlays live in `deploy/env/`. Use `--env 4090` on the RTX 4090 host, `--env runpod` on the RunPod A100 pair, `--env vastai` for four 40 GB A100s or `--env vastai-2gpu` for two, and `--env mock` for local smoke runs. [Vast.ai runbook](deploy/vastai.md)

Gates are `bringup`, `nixl_same_gpu`, `pd_correctness`, `output_equivalence`, `functional_runs`, `retention`, `interference`, `link` and `staging_gain`. The `pd_correctness` checks are `prefix_cache`, `p_to_d`, `d_to_p`, `staged_reuse` and `direct_d_probe`.

Experiments are `smoke`, `pilot`, `pilot-full`, `core` (30 runs) and `full` (72 runs). They are defined in `bench/experiments.yaml`.

## Local development

```bash
uv sync
uv run --locked pytest -q
uv run --locked python -m scripts.check_style
uv run --locked python -m scripts.check_density .
uv run --locked --group capture ty check
```

The local environment has no GPU packages. Tests use mock workers from `tests/support/`.

## Local dry runs

Dry runs print worker commands and plans without starting anything.

```bash
uv run python -m deploy.launch up --env 4090 --deployment pd --dry-run
uv run python -m deploy.launch up --env runpod --deployment pd --dry-run
uv run python -m deploy.launch up --env vastai --deployment pd --dry-run
uv run python -m deploy.run --env runpod --policy upstream_offload \
    --sessions traces/fixtures/sample_sessions.jsonl \
    --set replay.rate=0.5 --set replay.num_sessions=null --dry-run
uv run python -m bench.micro resume --env runpod --dry-run
uv run python -m bench.gates pd_correctness --env runpod --dry-run
```

The matrix plan needs input bundles and a dry plan first. Without the calibrated table, add `--allow-uncalibrated`.

```bash
uv run python -m bench.matrix dryplan core --allow-uncalibrated
uv run python -m bench.matrix plan core --env runpod --allow-uncalibrated
```

## Mock smoke run

The smoke experiment replays gate and fixture sessions under every policy against mock workers.

```bash
uv run python -m bench.matrix run smoke --env mock
uv run python -m analysis.report smoke
```

## Decode admission

`proxy.admission` is off by default. Set it for a deployment that serves agentic token-ID completions. Set `decode_capacity_tokens` to the decode worker's reported KV capacity and `resume_reserve_tokens` to the headroom kept for existing-session resumes.

The proxy queues resumes ahead of new starts and reserves the block-rounded prompt and generation budget until decode finishes. Before it admits a new start, it also checks live decode KV usage. Agentic requests must set a positive integer `max_tokens`. Requests that exceed their token budget receive HTTP 400. Requests that wait longer than `wait_timeout_s` (default 90 seconds) receive HTTP 503.

Only agentic completions take reservations. Send other completion traffic to a separate worker pair so that it cannot use the reserved KV.

## 4090 host (`agent-box`)

Only one task may use `agent-box` at a time. Take the host lock before any GPU or Docker command:

```bash
ssh -o BatchMode=yes root@agent-box 'flock -n /var/lock/agent-box.lock -c "<command>"'
```

Before starting workers, confirm the host is idle. Both commands must print nothing:

```bash
nvidia-smi --query-compute-apps=pid --format=csv,noheader
docker ps -q
```

Gates stop their own workers on exit. Before releasing the lock, confirm `nvidia-smi` shows no compute processes. If the lock is held or unknown processes exist, stop and report; never stop another task's processes.

Typical sequence in `/root/cse585-bench` after `uv sync --group serve --frozen`:

```bash
uv run --frozen python -m bench.gates bringup --env 4090
uv run --frozen python -m bench.gates nixl_same_gpu --env 4090
uv run --frozen python -m bench.gates pd_correctness --env 4090
uv run --frozen python -m bench.gates output_equivalence --env 4090
uv run --frozen python -m bench.gates functional_runs --env 4090
```

The 4090 reports functional verdicts. Timing measurements come from the A100 environments.

## RunPod runbook

> **Execution policy:** Follow the cost, single-pod-before-matrix, and terminate-when-idle rules in [plan/04_benchmarking.md](plan/04_benchmarking.md#runpod-pod-with-2x-a100-sxm).

Run the steps in order, and terminate the pod when it is idle. On the pod, every command runs from `/workspace/repo` after `source /workspace/bench.env`.

### 1. Pod and template

- 2x A100 SXM4 80 GB on Secure Cloud, joined by NVLink.
- A 50 GB container disk, which holds `/workspace`. The environment and model install there, because a network volume's NFS path makes startup several times slower. A network volume is optional.
- A RunPod PyTorch base image pinned by digest. Serving packages come from `uv.lock`.
- SSH. Every service listens on 127.0.0.1.

Use `deploy/runpod/guard.py` to validate and provision pods with a boot-level hard TTL:

```bash
uv run python -m deploy.runpod.guard plan \
    --name bench-a100 --image <image@sha256:...> --max-hours 4
```

Set `BENCH_IMAGE` to the image digest so it is recorded with each run.

### 2. Bootstrap

```bash
export BENCH_REPO_URL=<repository URL>
export BENCH_COMMIT=<commit to benchmark>
bash deploy/runpod/bootstrap.sh
```

The script installs `uv` under `/workspace/bin`, checks out the commit in `/workspace/repo`, installs the serving environment, downloads the pinned model, records the environment, starts `deploy/runpod/watchdog.sh` detached, and runs the `bringup` gate. Use `--skip-bringup` to stop before the gate. It is safe to rerun. For long `tmux` runs, wrap commands with `bash deploy/runpod/run_guarded.sh --stop-on-exit -- <cmd>` so the pod stops automatically when the batch finishes.

### 3. Pre-flight, link probe and transfer checks

`nvidia-smi topo -m` must show `NV#` between GPU0 and GPU1. Run the link probe before any worker starts. It must report valid, which includes verifying the copied bytes in both directions. Terminate the pod if either check fails.

```bash
nvidia-smi topo -m
uv run --frozen python -m bench.link_probe --out runs/micro/a100/link --env runpod
```

Bring-up on RunPod also runs the cross-GPU transfer checks. To repeat them alone:

```bash
uv run --frozen python -m bench.gates pd_correctness --env runpod --checks p_to_d,d_to_p
```

NIXL pulls KV with RMA reads. `deploy/config.yaml` sets `UCX_CUDA_IPC_ENABLE_GET_ZCOPY` in `vllm.env`, because UCX enables `cuda_ipc` reads only when it detects NVLink. Check that `UCX_PROTO_INFO=y` shows `cuda_ipc` for CUDA-memory reads.

### 4. Microbenchmarks

Run long sweeps in `tmux`. Each writes a CSV under `runs/micro/a100/<name>/`. Copy the results off the pod over SSH after each sweep.

`--only KEY=V1,V2` restricts a sweep to the grid points whose KEY has one of the listed values. Values are parsed as YAML scalars, and the option can repeat to filter several keys.

```bash
uv run --frozen python -m bench.micro decode --env runpod
uv run --frozen python -m bench.micro interference --env runpod
uv run --frozen python -m bench.micro interference --env runpod --gate-points
uv run --frozen python -m bench.micro prefill --env runpod
uv run --frozen python -m bench.micro transfer --env runpod
uv run --frozen python -m bench.micro transfer --env runpod --victims
uv run --frozen python -m bench.micro resume --env runpod
uv run --frozen python -m bench.micro resume --env runpod --retention
uv run --frozen python -m bench.micro queue --env runpod
```

### 5. Gate scoring

These gates read the microbenchmark output and start no workers:

```bash
uv run --frozen python -m bench.gates retention
uv run --frozen python -m bench.gates interference
uv run --frozen python -m bench.gates link
```

`staging_gain` is scored after calibration (step 9). It is nonblocking: the matrix runs whatever its verdict. `output_equivalence` is also a reported sanity check that does not block the matrix; the timed runs rely on the work-accounting checks instead.

### 6. Trace bundles and dry plan

Build one bundle per workload from verified accepted traces. Bundles stay under `runs/inputs/`, outside git.

```bash
uv run --frozen python -m bench.matrix bundle swe \
    --accepted <run>/accepted/swebench-verified.jsonl \
    --validation <run>/validation/swebench-verified.json --sums <run>/SHA256SUMS
uv run --frozen python -m bench.matrix bundle bcp \
    --accepted <run>/accepted/browsecomp-plus.jsonl \
    --validation <run>/validation/browsecomp-plus.json --sums <run>/SHA256SUMS
uv run --frozen python -m bench.matrix dryplan core --allow-uncalibrated
```

The dry plan must plan every session with no drops. It reports coverage and the worker handle TTL for each workload.

### 7. Functional runs on a trace sample

Run this step only when the 4090 host could not run the trace sample. The fixture runs were validated on the 4090, so `--samples-only` checks just the sample.

```bash
uv run --frozen python -m bench.gates functional_runs --env runpod --samples-only \
    --sample swe=runs/inputs/swe/eval.jsonl --sample bcp=runs/inputs/bcp/eval.jsonl
```

### 8. Pilot

The pilot sweeps baseline arrival rates and writes `bench/load_points.yaml`. Use `pilot-full` when the full matrix is in scope.

```bash
uv run --frozen python -m bench.matrix pilot pilot --env runpod
```

#### Adaptive routing and oracle recompute trials

The trials replay Azure GitHub Copilot coding-agent sessions. Download the dataset's daily release into `data/external/raw/azure-copilot-agent-2026/` and convert it, capping tool and user waits at 60 seconds. Copy the output to the same path on the instance, since `data/` is not in git.

```bash
uv run --frozen python -m traces.convert_copilot "data/external/raw/azure-copilot-agent-2026/date=2026-06-02" \
    --max-wait-s 60 -o data/traces/copilot-2026-06-02.jsonl
```

The trial command takes a policy, the number of sessions in flight, and an arrival seed. It runs on the Vast.ai profile unless `BENCH_ENV` names another. Dry-run the launch plans locally before provisioning.

```bash
bash bench/reactive_oracle.sh upstream_offload 36 0 --set paths.hf_home=null --dry-run
bash bench/reactive_oracle.sh reactive 36 0 --set paths.hf_home=null --dry-run
bash bench/reactive_oracle.sh oracle 36 0 --set paths.hf_home=null --dry-run
```

On the prepared instance, omit the local override and `--dry-run`. Run the policies with the same concurrency and seed. Use 36 sessions in flight on 40 GB GPUs and 90 on 80 GB GPUs, so that the decoders are full. The [Vast.ai runbook](deploy/vastai.md#quick-copilot-test) covers renting, the topology check, and copying code and the trace to the instance. All disable D-to-P handle export and reuse; P-to-D transfer stays enabled. [Plan 06](plan/06_measure_first.md#adaptive-routing-and-oracle-recompute-comparison) defines the comparisons, warm-up, and scoring windows.

```bash
uv run --frozen python -m analysis.compare runs/reactive-oracle/copilot/vastai-c36  # vastai-c90 on 80 GB GPUs
```

The same-GPU probe, reverse-transfer P/D correctness checks, and `transfer` and `resume` microbenchmarks enable D-to-P transfer automatically. For other handle-specific diagnostics, enable it with `--set vllm.kv_transfer.kv_connector_extra_config.bidirectional_kv_xfer=true`.

### 9. Calibration handoff

Copy `runs/micro/a100/` and `bench/load_points.yaml` to the cost-model owner. They publish `analysis/model/thresholds.yaml` with `params: a100` and `runs/model/params_a100.yaml`. `uv run python -m analysis.model.calibrate MICRO_DIR --out PARAMS.json` fits the cost-model parameters from the microbenchmark output. Then score the staging gain:

```bash
uv run --frozen python -m bench.gates staging_gain --thresholds analysis/model/thresholds.yaml
```

### 10. Matrix

Run the core matrix in `tmux`. Use `full` for the 72-run matrix. A rerun reuses verified results and retries failed cells under fresh run IDs.

```bash
uv run --frozen python -m bench.matrix dryplan core
uv run --frozen python -m bench.matrix run core --env runpod
```

### 11. Report

```bash
uv run --frozen python -m analysis.report core
```

### 12. Copy results, then terminate the pod

Copy results to team storage over SSH before terminating the pod. Pod termination deletes the container disk.

```bash
ssh root@<pod> 'tar -C /workspace/repo -cz runs results' | tar -C <team storage> -xz
```

Archive raw runs as tarballs in team storage. The repository keeps only aggregated tables and figures under `results/`.

```bash
tar -C <team storage>/runs -czf <team storage>/runs-core.tar.gz core
```

Compare file counts or checksums between the pod and team storage. Terminate the pod only after the copy is verified.
