# RunPod Pod Safety Tooling

This directory owns pod provisioning guardrails and in-pod dead-man's switches for the 2x A40 benchmark pods. Because A40 pods bill continuously while running, validate short runs before scaling up to the full matrix and terminate pods whenever they are idle.

## Components and ownership

| Component | Owns | Contract |
|---|---|---|
| `guard.py` | Local policy validation and RunPod REST v2 pod lifecycle calls | Rejects unpinned images, missing `/workspace` network volumes, unapproved GPUs, missing SSH, excessive TTLs, and creates past 4 active pods |
| `bootstrap.sh` | Idempotent `/workspace` setup, watchdog startup, and bring-up gate | Starts `watchdog.sh` detached and holds a 30-minute lease during setup |
| `watchdog.sh` | In-pod hard TTL and idle/lease shutdown loop | Stops or deletes `$RUNPOD_POD_ID` when `WATCHDOG_MAX_SECONDS` or `WATCHDOG_IDLE_SECONDS` elapses without a lease or active workload |
| `run_guarded.sh` | Per-command lease renewal and optional exit teardown | Refreshes `/tmp/pod-lease` while the child runs and preserves its exit code |

```mermaid
flowchart LR
    Local["guard.py (local)"] -->|validated create-pod + boot TTL| API["RunPod REST v2"]
    API -->|boots container| Boot["/start.sh + boot timer"]
    Boot --> Setup["bootstrap.sh"]
    Setup -->|launches detached| WD["watchdog.sh"]
    Batch["run_guarded.sh in tmux"] -->|refreshes /tmp/pod-lease| WD
    WD -->|TTL or idle expired| CTL["runpodctl pod stop/delete"]
```

For usage commands, see [the RunPod runbook](../../README.md#runpod-runbook).
