# Trace capture run guide

Capture runs on `agent-box`. See the [design plan](../plan/02_agent_traces.md) for capture settings, acceptance, coverage, and the private handoff.

## Set up capture

Follow the [host prerequisites](../plan/05_tools_and_conventions.md#host-profile-and-prerequisites) and [exclusive-use rules](../plan/05_tools_and_conventions.md#exclusive-single-task-rule). Archive packing needs `tar` with `--zstd` support and `zstd` on `PATH`.

Keep the cache and run directories on persistent storage. Set `CAPTURE_ROOT` to the root in the capture profile, then run these commands from the repository root on `agent-box`:

```bash
export CAPTURE_ROOT=/root/cse585-traces/runs
export HF_HOME=/root/.cache/huggingface

uv sync --group serve --group capture --frozen
uv run --group serve --group capture --frozen python -m capture.pins fetch
flock -n /var/lock/agent-box.lock uv run --group serve --group capture --frozen python -m capture.sandbox build
```

## Launch and supervise an overnight run

Use the same run ID and checkout in each SSH session. Activate the capture environment so the runner can find `vllm`, and put the host's `zstd` on `PATH`:

```bash
source .venv/bin/activate
PROFILE=capture/profiles/linux-4090.yaml
RUN_ID=ws02-capture-01
RUN_DIR="/root/cse585-traces/runs/linux-4090/$RUN_ID"

# Start a new run through expansion.
python -m capture.job --profile "$PROFILE" --run-id "$RUN_ID" --detach

# Snapshot, periodic status, or detailed log. These do not launch anything.
python -m capture.job --profile "$PROFILE" --status "$RUN_ID"
python -m capture.job --profile "$PROFILE" --watch "$RUN_ID" --interval 60 --stall-after 1800
tail -F "$RUN_DIR/runner.log"

# Request graceful shutdown. Check until active=false before resuming.
python -m capture.job --profile "$PROFILE" --stop "$RUN_ID"

# Only if graceful shutdown is stuck:
python -m capture.job --profile "$PROFILE" --stop "$RUN_ID" --force

# Resume an inactive run under the same ID.
python -m capture.job --profile "$PROFILE" --resume "$RUN_ID" --detach
```

`--detach` puts the runner in its own session with no terminal input. SSH or the supervisor can disconnect without stopping it. The launcher passes the held host and job locks to the runner, so neither another launch nor a resume can overlap it. Omit `--detach` for a foreground run. `--until smoke` or `--until pilot` sets a planned endpoint. Resume keeps that endpoint unless `--until` advances it.

`--status` and `--watch` report lock ownership (`active`) and the current phase. They list open attempts, count closed-attempt outcomes, and report capture and archive results separately.

A live job is flagged `stalled` when it produces no phase change, ledger entry, or open-attempt event within the threshold. Set the threshold above normal silent periods for the workload.

`--watch` prints JSON snapshots and exits 0 on completion, 1 on failure or interruption, or 2 on a stall. A stall ends the watch and leaves the runner active. Disconnecting or stopping the watcher also leaves the job active.

Run capture tests with `uv run --locked --group capture pytest tests/capture tests/traces`. On Linux, `tests/capture/test_job.py` tests supervisor disconnect, both stop modes, resume and stall/error reporting without a GPU, Docker, or a model server.

## Capture a supplemental batch

From the updated checkout on `agent-box`, with the same environment as above, use a new run ID and name the completed source run:

```bash
python -m capture.job --profile capture/profiles/linux-4090.yaml \
  --run-id ws02-swe-extra-20 --supplement-from ws02-capture-01 \
  --benchmark swebench-verified --task-count 20 --detach
```

The runner takes the next 20 IDs in the source's frozen order. It skips every previously attempted task for that benchmark, including infrastructure failures. It reuses frozen SWE-bench image digests and resolves any missing ones for the selected tasks. The inputs must match the source's pins. Selection can go beyond the original cap but cannot exceed the remaining split.

For another disjoint batch, use the most recent completed supplemental run for that benchmark as the source. It carries forward the prior exclusions. Using the same source twice selects overlapping tasks.

The runner processes the full batch without stopping at the regular coverage targets. Only validated sessions are published, so the accepted count can be smaller than the task count. A batch with no accepted sessions fails. Its manifest records the source run, source manifest, task-list and ledger hashes, and the exclusions. The run has its own ledger, accepted JSONL and archive; it does not modify the source. `--resume NEW_RUN_ID --detach` continues an interrupted batch without reselecting tasks. Omit the selection flags and `--until` when resuming.

## Check an accepted file independently

Run the schema checker and replay CLI on the **accepted** file, without a model server. Set `RUN_DIR` to the capture run directory and `BENCHMARK` to `swebench-verified` or `browsecomp-plus`:

```bash
RUN_DIR=/path/to/run
BENCHMARK=swebench-verified
uv run --frozen python -m traces.schema check "$RUN_DIR/accepted/$BENCHMARK.jsonl"
uv run --frozen python -m replayer.replay --sessions "$RUN_DIR/accepted/$BENCHMARK.jsonl" --plan-only \
    --set model.tokenizer=Qwen/Qwen3-1.7B --set model.max_model_len=40960 \
    --set replay.margin_tokens=0 --set replay.num_sessions=null
```

Expect zero invalid rows, at least one planned session and `n_dropped == 0`. The planner requires a valid recorded wait for every kept turn. The CLI reports aggregate truncation. See the design plan for the per-session truncation rule and the separate raw-attempt and coverage checks. [Acceptance checks](../plan/02_agent_traces.md#acceptance-checks)
