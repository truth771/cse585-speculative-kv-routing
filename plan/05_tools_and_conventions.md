# Tools and conventions

This document covers project conventions, the `uv` Python runtime, and access rules for the 4090 host (`agent-box`). Architecture and workstream ownership live in [00_master_plan.md](00_master_plan.md).

## Code and documentation conventions

[`AGENTS.md`](../AGENTS.md) is the single source for code design, boundary contracts, docstrings, comments, and Markdown writing standards. Tests live under `tests/`, separate from production modules.

## Python runtime (`uv`)

`uv` manages all Python environments from `pyproject.toml`, `uv.lock`, and `.python-version` (Python 3.12). Because `package = false`, modules run from the repository root with `uv run python -m <module>`.

| Use case | Command | Packages |
|---|---|---|
| Local development and unit/mock tests | `uv sync` then `uv run pytest` | Default `dev` group (no `torch` or GPU wheels) |
| Serving and benchmarking (`agent-box`, RunPod) | `uv sync --group serve --frozen` | Serving stack and model revision pinned in `deploy/versions.lock` |
| Trace capture (`agent-box`) | `uv sync --group serve --group capture --frozen` | Serving stack plus `mini-swe-agent==2.4.6` and `datasets` |

Use `--frozen` on GPU hosts so installed packages stay locked to `uv.lock`.

## 4090 host (`ssh root@agent-box`)

### Host profile and prerequisites

`agent-box` is an unprivileged Linux `x86_64` Incus container with one RTX 4090 (`24,564 MiB`, Compute Mode `Default`), 12 vCPUs, 64 GiB RAM, and a `250 GiB` idmapped Btrfs root filesystem.

- **Compiler headers:** `gcc` and `python3.12-dev` (`Python.h`) are required for Triton's `CudaUtils` JIT compilation when `vllm serve` starts (`nvcc` and `ninja` are not required; vLLM falls back cleanly when FlashInfer JIT kernels are absent).
- **Docker (for trace capture):** Trace capture ([02_agent_traces.md](02_agent_traces.md)) requires Docker Engine inside the container (`security.nesting=true` configured on the Incus container).

### Connection and paths

Run non-interactive commands over SSH and transfer files with `scp` or `rsync`:

```bash
ssh -o BatchMode=yes root@agent-box '<command>'
```

Keep `HF_HOME`, `UV_CACHE_DIR`, and `VLLM_CACHE_ROOT` on the root filesystem (not in `/tmp` or tmpfs) so model snapshots and `torch.compile` caches persist across runs.

### Exclusive single-task rule

**Only one task, agent, or session may use `agent-box` at a time.** Trace capture, gates, microbenchmarks, and ad-hoc probes share one 24 GB GPU, local ports (`8000`, `8100`, `8200`, `5600`, `5601`), and Docker state. They must never run concurrently.

1. **Acquire an exclusive lock** before any GPU or Docker command:

   ```bash
   ssh -o BatchMode=yes root@agent-box 'flock -n /var/lock/agent-box.lock -c "<command>"'
   ```

2. **Confirm the host is idle** before launching servers: `nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv` must show no compute processes, and `docker ps -q` must be empty when Docker is installed.
3. **Clean up on exit:** Terminate spawned `vllm`, proxy, and container processes in `try/finally` or `trap EXIT` blocks and confirm `nvidia-smi` is clear before releasing the lock.
4. **Do not interrupt active work:** If the lock is held or unexpected GPU/Docker processes exist, stop and report rather than killing another task's processes.
