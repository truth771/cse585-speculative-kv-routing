"""Expand an experiment into cells and reuse or run each one.

A cell is a (workload, load point, seed, policy) tuple. All policies of one
workload, load point and seed replay the same session copies and planned
arrival offsets. The policy order rotates with the seed.

A cell reuses an earlier attempt only when all of these hold: the settings
and input digests match, replay had zero failures, the drain and required
checks passed, and the expected outputs exist. Failed attempts are kept.
A retry gets a fresh run ID under ``runs/<experiment>/``, of the form
``<experiment>-<workload>-<load point>-s<seed>-<policy>-a<N>``.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from bench.matrix.inputs import experiment, rate_for, staged_cutoff, verify_table
from common.config import REPO_ROOT, load_config, resolve_path
from common.util import sha256_file
from proxy.policies import COST_POLICIES

EXPECTED_OUTPUTS = ("requests.jsonl", "sessions.jsonl", "replay_summary.json", "analysis/summary.json")


@dataclass
class Cell:
    """One run of the matrix.

    Attributes:
        experiment: Experiment name.
        workload: Workload key.
        load_point: Load point name.
        seed: Replay seed.
        policy: Proxy policy.
        overrides: ``--set`` overrides that define the run.
    """

    experiment: str
    workload: str
    load_point: str
    seed: int

    policy: str

    overrides: list[str]

    @property
    def key(self) -> str:
        """Return the run ID prefix shared by every attempt of this cell."""
        return f"{self.experiment}-{self.workload}-{self.load_point}-s{self.seed}-{self.policy}"


def policy_order(policies: list[str], seed_index: int) -> list[str]:
    """Rotate the policy order by the seed's position so slow drift does not favor one policy.

    Args:
        policies: Policies.
        seed_index: Seed index.

    Returns:
        The computed result.
    """
    k = seed_index % len(policies)
    return policies[k:] + policies[:k]


def expand(
    spec: dict[str, Any], exp_name: str, plan: dict[str, Any], runs_root: Path, *, allow_uncalibrated: bool = False
) -> list[Cell]:
    """Expand an experiment into ordered cells with their overrides.

    Args:
        spec: Experiment definitions.
        exp_name: Experiment to expand.
        plan: Output of ``dryplan`` for the same experiment.
        runs_root: Parent of the experiment's run directory.
        allow_uncalibrated: Permit a non-calibrated table, for dry runs only.

    Returns:
        Cells ordered by workload, load point and seed, with policies rotated per seed.

    Raises:
        ValueError: Raised when this operation fails.
    """
    exp = experiment(spec, exp_name)
    table = resolve_path(exp.get("thresholds") or spec["thresholds"])
    targets = spec.get("targets") or {}
    replay = spec["replay"]
    cells = []
    load_names = list((exp.get("rates") or {}).keys()) or exp["load_points"]
    for workload in exp["workloads"]:
        inputs = plan["workloads"][workload]

        sessions = inputs["inputs"]["sessions"]

        count = (spec.get("session_counts") or {}).get(workload)

        for load_point in load_names:
            rate = rate_for(spec, exp, workload, load_point)

            bucket = staged_cutoff(table, targets[load_point]) if table and load_point in targets else None

            for seed_index, seed in enumerate(exp["seeds"]):
                for policy in policy_order(exp["policies"], seed_index):
                    history = inputs["inputs"].get("history") if policy == "predictive" else None

                    overrides = [
                        "deployment=pd",
                        f"proxy.policy={policy}",
                        f"replay.sessions_file={sessions}",
                        "replay.mode=open",
                        f"replay.rate={rate}",
                        f"replay.seed={seed}",
                        f"replay.num_sessions={'null' if count is None else count}",
                    ]

                    overrides += [
                        f"replay.allow_repeat={'true' if count is not None else 'false'}",
                        f"replay.margin_tokens={replay['margin_tokens']}",
                        f"replay.latency_scale={replay['latency_scale']}",
                        f"replay.filler_seed={replay['filler_seed']}",
                        f"model.max_model_len={replay['max_model_len']}",
                        "replay.temperature=0.0",
                        "replay.ignore_eos=true",
                    ]

                    overrides += [
                        f"cost.thresholds_file={table}",
                        f"predictor.history_file={history or 'null'}",
                        f"analysis.append_bucket_tokens={'null' if bucket is None or math.isinf(bucket) else bucket}",
                        "vllm.kv_transfer.kv_connector_extra_config.decoder_kv_blocks_ttl="
                        f"{inputs['decoder_kv_blocks_ttl']}",
                        f"paths.runs_dir={runs_root / exp_name}",
                        *(exp.get("overrides") or []),
                    ]

                    cells.append(Cell(exp_name, workload, load_point, seed, policy, overrides))

    if exp.get("require_calibrated") and not allow_uncalibrated:
        if table is None:
            raise ValueError(f"{exp_name} requires a calibrated thresholds table")
        verify_table(table, load_config(), True)
    return cells


def settings_digest(cfg: dict[str, Any]) -> str:
    """Hash a resolved configuration, ignoring the run ID.

    Args:
        cfg: Cfg.

    Returns:
        The computed result.
    """
    clean = {k: v for k, v in cfg.items() if k != "run_id"}
    return hashlib.sha256(json.dumps(clean, sort_keys=True, default=str).encode()).hexdigest()


def cell_config(cell: Cell, env: str | None) -> dict[str, Any]:
    """Resolve a cell's configuration exactly as ``deploy.run`` will.

    Args:
        cell: Cell.
        env: Env.

    Returns:
        The computed result.
    """
    return load_config(overrides=cell.overrides, env=env)


def attempts(cell: Cell, runs_root: Path) -> list[Path]:
    """Return the cell's earlier attempt directories, oldest first.

    Args:
        cell: Cell.
        runs_root: Runs root.

    Returns:
        The computed result.
    """
    exp_dir = runs_root / cell.experiment
    found = [p for p in exp_dir.glob(f"{cell.key}-a*") if p.is_dir() and p.name[len(cell.key) + 2 :].isdigit()]
    return sorted(found, key=lambda p: int(p.name[len(cell.key) + 2 :]))


def reusable(run_dir: Path, digest: str, input_digests: dict[str, str]) -> tuple[bool, str]:
    """Decide whether an earlier attempt can stand for this cell.

    Args:
        run_dir: Run dir.
        digest: Digest.
        input_digests: Input digests.

    Returns:
        Whether it can be reused and the reason when it cannot.
    """
    status_path, meta_path = run_dir / "run_status.json", run_dir / "run_meta.json"
    if not status_path.exists() or not meta_path.exists():
        return False, "no run_status.json"
    status, meta = json.loads(status_path.read_text()), json.loads(meta_path.read_text())
    if meta.get("settings_digest") != digest:
        return False, "settings changed"
    if meta.get("cell_input_digests") != input_digests:
        return False, "input digests changed"

    if not status.get("ok"):
        return False, f"failed checks: {status.get('error') or status.get('stage')}"
    if status.get("n_failed") != 0 or status.get("drained") is not True:
        return False, "replay failures or no drain"
    missing = [name for name in EXPECTED_OUTPUTS if not (run_dir / name).exists()]
    if missing:
        return False, f"missing outputs {missing}"
    return True, "reusable"


def cell_inputs(cell: Cell, plan: dict[str, Any], cfg: dict[str, Any]) -> dict[str, str]:
    """Return the digests of the inputs this cell applies.

    Args:
        cell: Cell.
        plan: Plan.
        cfg: Cfg.

    Returns:
        The computed result.
    """
    digests = dict(plan["workloads"][cell.workload]["digests"])
    if cell.policy != "predictive":
        digests.pop("history", None)
    if cell.policy in COST_POLICIES:
        table = resolve_path(cfg["cost"]["thresholds_file"])
        if table is not None:
            digests["thresholds"] = sha256_file(table)
    return digests


@dataclass
class Decision:
    """What to do with one cell.

    Attributes:
        cell: The cell.
        run_id: Run ID of the reused attempt or the new one.
        reuse: Whether an earlier attempt is reused.
        reason: Why the newest earlier attempt was not reused, if any.
        digest: Settings digest of the resolved configuration.
        inputs: Input digests of the cell.
        cfg: Resolved configuration.
    """

    cell: Cell
    run_id: str
    reuse: bool
    reason: str
    digest: str
    inputs: dict[str, str]
    cfg: dict[str, Any]


def decide(cell: Cell, env: str | None, plan: dict[str, Any], runs_root: Path) -> Decision:
    """Reuse a verified attempt or choose the next fresh run ID.

    Args:
        cell: Cell.
        env: Env.
        plan: Plan.
        runs_root: Runs root.

    Returns:
        The computed result.
    """
    cfg = cell_config(cell, env)
    digest = settings_digest(cfg)
    inputs = cell_inputs(cell, plan, cfg)
    previous = attempts(cell, runs_root)
    reason = "no earlier attempt"
    for run_dir in reversed(previous):
        ok, why = reusable(run_dir, digest, inputs)

        if ok:
            return Decision(cell, run_dir.name, True, "reusable", digest, inputs, cfg)
        reason = why
        break

    index = (int(previous[-1].name[len(cell.key) + 2 :]) + 1) if previous else 1
    return Decision(cell, f"{cell.key}-a{index}", False, reason, digest, inputs, cfg)


def execute(decision: Decision, runs_root: Path) -> dict[str, Any]:
    """Run one cell with ``deploy.run`` in a subprocess and return its status.

    Args:
        decision: Decision.
        runs_root: Runs root.

    Returns:
        The computed result.
    """
    cell = decision.cell
    pending = runs_root / cell.experiment / ".pending"
    pending.mkdir(parents=True, exist_ok=True)
    config_path = pending / f"{decision.run_id}.yaml"
    meta_path = pending / f"{decision.run_id}.meta.json"
    config_path.write_text(yaml.safe_dump(decision.cfg, sort_keys=False))

    meta_path.write_text(
        json.dumps(
            {
                "cell": {
                    "workload": cell.workload,
                    "load_point": cell.load_point,
                    "seed": cell.seed,
                    "policy": cell.policy,
                },
                "settings_digest": decision.digest,
                "cell_input_digests": decision.inputs,
            }
        )
    )

    argv = [
        sys.executable,
        "-m",
        "deploy.run",
        "--config",
        str(config_path),
        "--run-id",
        decision.run_id,
        "--experiment",
        cell.experiment,
        "--meta-file",
        str(meta_path),
    ]

    print(f"[matrix] {decision.run_id}: start", flush=True)
    code = subprocess.run(argv, cwd=REPO_ROOT).returncode
    status_path = runs_root / cell.experiment / decision.run_id / "run_status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {"ok": False, "error": f"exit {code}"}
    print(f"[matrix] {decision.run_id}: ok={status.get('ok')} exit={code}", flush=True)
    return status


def run_cells(
    cells: list[Cell], env: str | None, plan: dict[str, Any], runs_root: Path, *, dry_run: bool, retries: int = 1
) -> list[dict[str, Any]]:
    """Reuse or run every cell, retrying failed cells under fresh run IDs.

    Args:
        cells: Cells.
        env: Env.
        plan: Plan.
        runs_root: Runs root.
        dry_run: Dry run.
        retries: Retries.

    Returns:
        The computed result.
    """
    results = []
    for cell in cells:
        for attempt in range(retries + 1):
            decision = decide(cell, env, plan, runs_root)
            if decision.reuse or dry_run:
                status = {"ok": decision.reuse, "planned": not decision.reuse}
                break
            status = execute(decision, runs_root)

            if status.get("ok") or attempt == retries:
                break

        results.append(
            {
                "cell": cell.key,
                "run_id": decision.run_id,
                "reuse": decision.reuse,
                "reason": decision.reason,
                "ok": status.get("ok"),
            }
        )

        print(f"[matrix] {decision.run_id}: {'reuse' if decision.reuse else 'run'} ({decision.reason})", flush=True)

    return results
