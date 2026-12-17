"""Read experiment definitions and verify the inputs a run depends on.

A workload's inputs are either a private bundle (``split.json``,
``history.jsonl``, ``eval.jsonl`` and ``bundle.json``), a generated set of gate
sessions, or a checked-in sessions file. A bundle is usable only when the
held-out export and the history match the digests in its split manifest, and
its planner settings match the experiments' shared replay settings. A routing
table is usable only for the pinned model revision and the workers'
``kv_recompute_threshold``. The core and full matrices also require the calibrated A100 table.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from common.config import REPO_ROOT, load_yaml, read_model_pin, resolve_path
from common.util import sha256_file

EXPERIMENTS = REPO_ROOT / "bench" / "experiments.yaml"


@dataclass
class Workload:
    """Resolved inputs for one workload.

    Attributes:
        name: Workload key, such as ``swe``.
        sessions: Session JSONL the replayer reads.
        history: Training-half history for ``predictive``, if any.
        split: Split manifest, for bundle workloads.
        digests: SHA-256 of every input file by role.
    """

    name: str

    sessions: Path

    history: Path | None = None

    split: Path | None = None
    digests: dict[str, str] = field(default_factory=dict)


def load_experiments(path: Path = EXPERIMENTS) -> dict[str, Any]:
    """Read the experiment definitions.

    Args:
        path: Path.

    Returns:
        The computed result.
    """
    return load_yaml(path)


def experiment(spec: dict[str, Any], name: str) -> dict[str, Any]:
    """Return one experiment's definition.

    Args:
        spec: Spec.
        name: Name.

    Returns:
        The computed result.

    Raises:
        ValueError: If the experiment is not defined.
    """
    experiments = spec.get("experiments") or {}
    if name not in experiments:
        raise ValueError(f"unknown experiment {name!r}; defined: {sorted(experiments)}")
    return experiments[name]


def verify_bundle(bundle_dir: Path, settings: dict[str, Any]) -> Workload:
    """Check a bundle's digests and planner settings against its split manifest.

    Args:
        bundle_dir: Directory with ``split.json``, ``history.jsonl``, ``eval.jsonl`` and ``bundle.json``.
        settings: The experiments' shared replay settings.

    Returns:
        The workload inputs with their digests.

    Raises:
        ValueError: If a file is missing, a digest differs, or the split used other planner settings.
    """
    split_path, history, eval_path = bundle_dir / "split.json", bundle_dir / "history.jsonl", bundle_dir / "eval.jsonl"

    for path in (split_path, history, eval_path, bundle_dir / "bundle.json"):
        if not path.is_file():
            raise ValueError(f"bundle file missing: {path}")

    split = json.loads(split_path.read_text())

    bundle = json.loads((bundle_dir / "bundle.json").read_text())

    digests = {"sessions": sha256_file(eval_path), "history": sha256_file(history), "split": sha256_file(split_path)}

    if digests["sessions"] != split.get("eval_sha256"):
        raise ValueError(f"{eval_path} does not match eval_sha256 in {split_path}")
    if digests["history"] != split.get("history_sha256"):
        raise ValueError(f"{history} does not match history_sha256 in {split_path}")
    if bundle.get("source_sha256") != split.get("source_sha256"):
        raise ValueError(f"{bundle_dir}: bundle source digest does not match the split manifest")

    planner = split.get("planner") or {}
    for key in ("max_model_len", "margin_tokens", "filler_seed"):
        if key in planner and planner[key] != settings[key]:
            raise ValueError(f"{split_path}: planner {key}={planner[key]} but experiments use {settings[key]}")
    return Workload(bundle_dir.name, eval_path, history, split_path, digests)


def resolve_workload(spec: dict[str, Any], name: str, inputs_dir: Path) -> Workload:
    """Resolve a workload's sessions, verifying bundles and generating gate sessions.

    Args:
        spec: Spec.
        name: Name.
        inputs_dir: Inputs dir.

    Returns:
        The computed result.

    Raises:
        ValueError: Raised when this operation fails.
    """
    entry = (spec.get("workloads") or {}).get(name)
    if entry is None:
        raise ValueError(f"unknown workload {name!r}")
    if "bundle" in entry:
        workload = verify_bundle(resolve_path(entry["bundle"]) or Path(entry["bundle"]), spec["replay"])
        workload.name = name
        return workload

    if entry.get("generated") == "gate_sessions":
        from bench.gate_sessions import gate_sessions
        from traces.schema import write_sessions

        path = inputs_dir / "gate_sessions.jsonl"
        inputs_dir.mkdir(parents=True, exist_ok=True)
        write_sessions(path, gate_sessions())
        return Workload(name, path, digests={"sessions": sha256_file(path)})
    path = resolve_path(entry["sessions"])

    if path is None or not path.is_file():
        raise ValueError(f"workload {name}: sessions file not found: {entry.get('sessions')}")
    return Workload(name, path, digests={"sessions": sha256_file(path)})


def verify_table(path: Path, cfg: dict[str, Any], require_calibrated: bool) -> dict[str, Any]:
    """Check a routing table against the serving pins and worker settings.

    Args:
        path: Path.
        cfg: Cfg.
        require_calibrated: Require calibrated.

    Returns:
        The computed result.

    Raises:
        ValueError: If the table does not load, names another model revision, disagrees with
            ``kv_recompute_threshold``, or is not calibrated when required.
    """
    from proxy.cost import CostModel

    model = CostModel.load(path)
    data = load_yaml(path)
    _, revision = read_model_pin()
    if data.get("model_revision") not in (None, revision):
        raise ValueError(f"{path}: model_revision {data.get('model_revision')} is not the pinned {revision}")
    threshold = cfg["vllm"]["kv_transfer"]["kv_connector_extra_config"].get("kv_recompute_threshold", 64)

    if model.theta_r_tokens != threshold:
        raise ValueError(f"{path}: theta_r_tokens {model.theta_r_tokens} != kv_recompute_threshold {threshold}")
    if require_calibrated and data.get("params") != "a100":
        raise ValueError(f"{path}: params is {data.get('params')!r}; the policy matrix needs the calibrated a100 table")

    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "params": data.get("params"),
        "max_b": model.batch_sizes[-1],
    }


def staged_cutoff(path: Path, b: int) -> float:
    """Return ``L*_0(b)`` from a routing table, the fixed resume bucket boundary.

    Args:
        path: Path.
        b: B.

    Returns:
        The computed result.
    """
    from proxy.cost import CostModel

    return CostModel.load(path).final_thresholds(b, 0, 0)[0]


def load_points(spec: dict[str, Any]) -> dict[str, Any]:
    """Read the confirmed pilot rates, or an empty mapping before the pilot.

    Args:
        spec: Spec.

    Returns:
        The computed result.
    """
    path = resolve_path(spec.get("load_points_file"))
    return load_yaml(path) if path and path.is_file() else {}


def rate_for(spec: dict[str, Any], exp: dict[str, Any], workload: str, load_point: str) -> float:
    """Return a cell's arrival rate from the experiment's fixed rates or the pilot output.

    Args:
        spec: Spec.
        exp: Exp.
        workload: Workload.
        load_point: Load point.

    Returns:
        The computed result.

    Raises:
        ValueError: If the pilot has not confirmed this workload and load point.
    """
    if load_point in (exp.get("rates") or {}):
        return float(exp["rates"][load_point])
    confirmed = ((load_points(spec).get("workloads") or {}).get(workload) or {}).get(load_point) or {}
    if confirmed.get("rate") is None:
        raise ValueError(f"no confirmed rate for {workload}/{load_point}; run the pilot first")
    return float(confirmed["rate"])
