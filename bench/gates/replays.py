"""Replay sessions through the proxy under every policy for the equivalence and functional gates.

One P/D deployment serves every replay, and each replay is a ``deploy.run``
with ``--reuse-servers``. Replays use greedy decoding without ``ignore_eos``,
log generated token IDs, and route with the functional thresholds table.
Output equivalence is a reported sanity check that does not block later
work. It compares outputs with the first ``upstream_offload`` run;
a repeated ``upstream_offload`` run sets the noise floor. Functional runs require zero failed
requests, valid decision logs and no ``reuse_miss`` on staged resumes.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from analysis import equivalence
from bench.gate_sessions import gate_sessions
from bench.gates.deployment import gate_config, workers
from bench.gates.verdict import RESULTS_DIR
from common.config import REPO_ROOT
from common.util import read_jsonl, sha256_file
from proxy.policies import POLICIES
from proxy.records import validate_row
from replayer.options import ReplayOptions
from replayer.planning import build_plans
from traces.schema import write_sessions

FIXTURE_SESSIONS = REPO_ROOT / "traces" / "fixtures" / "sample_sessions.jsonl"
FUNCTIONAL_THRESHOLDS = REPO_ROOT / "bench" / "functional_thresholds.yaml"


def policy_order() -> list[str]:
    """Return every policy, with ``upstream_offload`` first and repeated last for the noise floor.

    Returns:
        The computed result.
    """
    names = ["upstream_offload", *[name for name in POLICIES if name != "upstream_offload"]]
    return [*names, "upstream_offload"]


def replay_policy(
    env: str | None,
    policy: str,
    sessions: Path,
    runs_dir: Path,
    run_id: str,
    overrides: list[str],
    *,
    reuse_servers: bool,
) -> dict[str, Any]:
    """Replay one sessions file through the proxy with ``deploy.run`` and return its status.

    Args:
        env: Env.
        policy: Policy.
        sessions: Sessions.
        runs_dir: Runs dir.
        run_id: Run id.
        overrides: Overrides.
        reuse_servers: Reuse servers.

    Returns:
        The computed result.
    """
    from deploy import run as deploy_run

    argv = [
        "--policy",
        policy,
        "--sessions",
        str(sessions),
        "--run-id",
        run_id,
        "--experiment",
        "gates",
        "--set",
        f"paths.runs_dir={runs_dir}",
        "--set",
        f"cost.thresholds_file={FUNCTIONAL_THRESHOLDS}",
    ]

    argv += [
        "--set",
        "replay.mode=closed",
        "--set",
        "replay.concurrency=1",
        "--set",
        "replay.num_sessions=null",
        "--set",
        "replay.margin_tokens=0",
        "--set",
        "replay.ignore_eos=false",
        "--set",
        "replay.log_token_ids=true",
        "--set",
        "replay.temperature=0.0",
        *[item for override in overrides for item in ("--set", override)],
    ]

    if env:
        argv += ["--env", env]
    if reuse_servers:
        argv.append("--reuse-servers")

    try:
        code = deploy_run.main(argv)
    except Exception as exc:  # noqa: BLE001 - the status file records the failure
        print(f"[gates] {run_id} failed: {exc}", file=sys.stderr)
        code = 1
    status_path = runs_dir / run_id / "run_status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {"ok": False}
    return {"run_id": run_id, "run_dir": runs_dir / run_id, "exit_code": code, "status": status}


def validate_decision_log(run_dir: Path) -> dict[str, Any]:
    """Validate every ``proxy.jsonl`` row and look for ``reuse_miss`` on staged resumes.

    Args:
        run_dir: Run dir.

    Returns:
        The computed result.
    """
    problems: list[str] = []
    staged = misses = 0
    path = run_dir / "proxy.jsonl"
    rows = list(read_jsonl(path)) if path.exists() else []
    for i, row in enumerate(rows, 1):
        problems += [f"row {i}: {p}" for p in validate_row(row)]
        if row.get("event") == "request" and row.get("route") == "Pstaged>D":
            staged += 1

            misses += bool(row.get("reuse_miss"))

    return {
        "n_rows": len(rows),
        "problems": problems[:50],
        "n_problems": len(problems),
        "staged_resumes": staged,
        "reuse_miss": misses,
        "routes": dict(pd.Series([r.get("route") for r in rows if r.get("event") == "request"]).value_counts()),
    }


def equivalence_verdict(runs: dict[str, list[Path]]) -> tuple[bool, dict[str, Any]]:
    """Compare each policy's outputs with the first ``upstream_offload`` run.

    Passes when no comparison has an early first divergence and each policy's
    share of sessions with a late divergence is at most that of the repeated
    ``upstream_offload`` run.

    Args:
        runs: Runs.

    Returns:
        The computed result.
    """
    reference, repeat = runs["upstream_offload"][0], runs["upstream_offload"][1]
    noise = equivalence.compare(reference, repeat)
    noise_share = noise["diverged"] / noise["sessions"]
    comparisons = {"upstream_offload (repeat)": noise}
    ok = noise["diverged_in_first_tokens"] == 0
    for policy, dirs in runs.items():
        if policy == "upstream_offload":
            continue

        result = equivalence.compare(reference, dirs[0])
        comparisons[policy] = result
        late_share = (result["diverged"] - result["diverged_in_first_tokens"]) / result["sessions"]
        ok &= result["diverged_in_first_tokens"] == 0 and late_share <= noise_share

    summary = {
        name: {k: c[k] for k in ("sessions", "identical", "diverged", "diverged_in_first_tokens", "verdict")}
        for name, c in comparisons.items()
    }
    return ok, {"noise_late_share": noise_share, "comparisons": summary}


def functional_worker_ttl(env: str | None, sessions_files: list[Path], overrides: list[str]) -> str:
    """Return the shortest worker TTL override that covers every input's longest wait plus 60 s.

    Each reused-worker replay waits for the previous run's handles to expire
    before its prefix-cache reset succeeds (see ``deploy.workers``), so the
    shortest valid TTL keeps runs isolated without restarting the workers.

    Args:
        env: Env.
        sessions_files: Sessions files.
        overrides: Overrides.

    Returns:
        The computed result.
    """
    longest = 0.0
    for path in sessions_files:
        cfg = gate_config(
            env,
            "pd",
            [*overrides, f"replay.sessions_file={path}", "replay.num_sessions=null", "replay.margin_tokens=0"],
        )

        plans, _ = build_plans(ReplayOptions.from_config(cfg, "ttl"))

        scale = float(cfg["replay"]["latency_scale"])

        longest = max([longest, *(turn.wait_s * scale for plan in plans for turn in plan.turns)])

    return f"vllm.kv_transfer.kv_connector_extra_config.decoder_kv_blocks_ttl={math.ceil(longest) + 61}"


def run_policy_replays(
    env: str | None, inputs: dict[str, Path], run_root: Path, overrides: list[str], policies: list[str]
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Launch P/D once and replay every input under every listed policy.

    Args:
        env: Env.
        inputs: Inputs.
        run_root: Run root.
        overrides: Overrides.
        policies: Policies.

    Returns:
        The computed result.
    """
    overrides = [*overrides, functional_worker_ttl(env, list(inputs.values()), overrides)]
    pd = gate_config(env, "pd", overrides)
    runs_dir = run_root / "runs"
    out: dict[str, dict[str, list[dict[str, Any]]]] = {name: {} for name in inputs}
    with workers(pd, run_root / "pd"):
        for name, sessions in inputs.items():
            for i, policy in enumerate(policies):
                run_id = f"{name}-{i:02d}-{policy}"

                out[name].setdefault(policy, []).append(
                    replay_policy(env, policy, sessions, runs_dir, run_id, overrides, reuse_servers=True)
                )

    return out


def run_output_equivalence(env: str | None, run_root: Path, overrides: list[str]) -> tuple[str, dict[str, Any]]:
    """Check output equivalence across all policies on fixture and gate sessions.

    Args:
        env: Env.
        run_root: Run root.
        overrides: Overrides.

    Returns:
        The computed result.
    """
    run_root.mkdir(parents=True, exist_ok=True)
    gate_file = run_root / "gate_sessions.jsonl"
    write_sessions(gate_file, gate_sessions())
    inputs = {"gate": gate_file, "fixture": FIXTURE_SESSIONS}
    runs = run_policy_replays(env, inputs, run_root, overrides, policy_order())

    results: dict[str, Any] = {}

    ok = True

    for name, by_policy in runs.items():
        failed = [r["run_id"] for rs in by_policy.values() for r in rs if not r["status"].get("ok")]

        try:
            equal, detail = equivalence_verdict({p: [r["run_dir"] for r in rs] for p, rs in by_policy.items()})
        except (OSError, ValueError) as exc:
            equal, detail = False, {"error": str(exc)}
        results[name] = {"runs": by_policy, "failed_runs": failed, "equivalence": detail, "ok": equal and not failed}
        ok &= results[name]["ok"]

    payload = {
        "env": env,
        "run_root": run_root,
        "thresholds_file": FUNCTIONAL_THRESHOLDS,
        "thresholds_sha256": sha256_file(FUNCTIONAL_THRESHOLDS),
        "inputs": {k: {"path": v, "sha256": sha256_file(v)} for k, v in inputs.items()},
        "results": results,
        "blocking": False,
    }

    return ("pass" if ok else "fail"), payload


def functional_verdict(runs: dict[str, list[dict[str, Any]]]) -> tuple[bool, dict[str, Any]]:
    """Apply the functional-run criteria to one input: zero failed requests, valid logs, no staged reuse miss.

    Args:
        runs: Runs.

    Returns:
        The computed result.
    """
    detail = {}
    ok = True
    for policy, rs in runs.items():
        for r in rs:
            log = validate_decision_log(Path(r["run_dir"]))
            status = r["status"]

            passed = (
                status.get("n_failed") == 0
                and status.get("drained") is True
                and log["n_problems"] == 0
                and log["reuse_miss"] == 0
            )
            detail[r["run_id"]] = {"policy": policy, "n_failed": status.get("n_failed"), "log": log, "ok": passed}
            ok &= passed

    return ok, detail


def run_functional_runs(
    env: str | None,
    run_root: Path,
    overrides: list[str],
    samples: dict[str, Path],
    sample_sessions: int,
    *,
    samples_only: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Validate the output-equivalence fixture runs, then replay each trace sample under every policy.

    Args:
        env: Environment overlay.
        run_root: Directory for the worker logs and replay runs.
        overrides: Extra ``--set`` overrides.
        samples: Trace sample files by workload name.
        sample_sessions: Sessions replayed from each sample.
        samples_only: Validate only the samples, for a host where the fixture runs passed elsewhere. The
            verdict records the choice.

    Returns:
        The verdict and the per-input results.
    """
    equivalence_path = RESULTS_DIR / "output_equivalence.json"
    payload: dict[str, Any] = {"env": env, "run_root": run_root, "inputs": {}, "samples_only": samples_only}
    ok = not samples_only or bool(samples)
    if not samples_only and equivalence_path.exists():
        equivalence = json.loads(equivalence_path.read_text())
        for name, result in (equivalence.get("results") or {}).items():
            passed, detail = functional_verdict(result["runs"])

            payload["inputs"][name] = {"source": "output_equivalence", "ok": passed, "runs": detail}
            ok &= passed

    elif not samples_only:
        payload["inputs"]["fixtures"] = {"ok": False, "error": "run bench.gates output_equivalence first"}

        ok = False

    if samples:
        sample_overrides = [*overrides, f"replay.num_sessions={sample_sessions}", "replay.concurrency=2"]
        policies = [p for p in policy_order()[:-1]]
        runs = run_policy_replays(env, samples, run_root, sample_overrides, policies)
        for name, by_policy in runs.items():
            passed, detail = functional_verdict(by_policy)

            payload["inputs"][name] = {
                "source": "sample",
                "path": samples[name],
                "sha256": sha256_file(samples[name]),
                "sessions": sample_sessions,
                "ok": passed,
                "runs": detail,
            }

            ok &= passed

    payload["workload_sample"] = bool(samples)
    return ("pass" if ok else "fail"), payload
