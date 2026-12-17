"""Validate benchmark prompts and freeze task order from public identifiers.

Prompt loading checks the two test splits and returns text keyed by benchmark
and task ID. Selection uses only those IDs and the capture salt. The runner
adds image pins for selected tasks and persists the ordered list without
prompt text.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

from common.util import read_jsonl, sha256_file

SWE = "swebench-verified"
BCP = "browsecomp-plus"
BENCHMARKS = (SWE, BCP)
SUPPLEMENT = "supplement"
_TASK_CAP = 102
_TASK_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
Stage = Literal["smoke", "pilot", "expansion", "supplement"]


@dataclass(frozen=True)
class SupplementRequest:
    """Specify a validated supplemental batch.

    Attributes:
        source_run_id: Completed run in the same capture root and host profile.
        benchmark: Benchmark whose frozen order to use.
        task_count: Positive number of previously unattempted tasks to select.
    """

    source_run_id: str
    benchmark: str
    task_count: int


@dataclass(frozen=True)
class Task:
    """Identify one frozen benchmark task.

    Attributes:
        task_id: Benchmark identifier, safe to use as a directory name.
        stage: First stage in which the task can start, or None beyond the cap.
        image: Immutable image reference, if assigned by the runner.
    """

    task_id: str
    stage: Stage | None
    image: str | None = None


def _validate_id(value: object, seen: set[str]) -> str:
    """Validate id.

    Args:
        value: Value.
        seen: Seen.

    Returns:
        The computed result.

    Raises:
        ValueError: Raised when this operation fails.
    """
    if not isinstance(value, str) or not _TASK_ID.fullmatch(value):
        raise ValueError(f"task IDs must be safe path components; got {value!r}")
    if value in seen:
        raise ValueError(f"task IDs must be unique; duplicate {value!r}")

    seen.add(value)

    return value


def freeze(benchmark: str, task_ids: Iterable[str], salt: str) -> list[Task]:
    """Order unique task IDs by salted SHA-256 and assign stages.

    Args:
        benchmark: One of the two capture benchmarks.
        task_ids: Unique identifiers using letters, digits, dots, underscores or hyphens, starting with a
            letter or digit.
        salt: Selection salt from the capture pins.

    Returns:
        All tasks in deterministic order, including tasks outside the capture cap.

    Raises:
        ValueError: If identifiers or the benchmark violate the input contract.
    """
    if benchmark not in BENCHMARKS:
        raise ValueError(f"unknown benchmark {benchmark!r}")
    seen: set[str] = set()
    ids = [_validate_id(task_id, seen) for task_id in task_ids]
    ids.sort(key=lambda task_id: (hashlib.sha256(f"{salt}:{benchmark}:{task_id}".encode()).digest(), task_id))
    pilot_end = 12 if benchmark == SWE else 22

    tasks: list[Task] = []

    for i, task_id in enumerate(ids):
        stage: Stage | None

        if i < 2:
            stage = "smoke"

        elif i < pilot_end:
            stage = "pilot"

        elif i < _TASK_CAP:
            stage = "expansion"

        else:
            stage = None

        tasks.append(Task(task_id, stage))

    return tasks


def supplemental_tasks(
    source: Path, benchmark: str, count: int, inputs: dict[str, Any], task_ids: Iterable[str]
) -> tuple[list[Task], dict[str, Any]]:
    """Select the next unused tasks from a completed run and return selection provenance.

    The source owns the order. The ledger, including failed attempts, and any
    exclusions inherited by that run own which tasks have already been tried.

    Args:
        source: Directory of the completed run.
        benchmark: Benchmark to select from.
        count: Number of additional tasks to select.
        inputs: Verified input pins and digests for the new run.
        task_ids: IDs in the current benchmark split.

    Returns:
        The frozen order with the new batch marked, and provenance for its manifest.

    Raises:
        ValueError: If the source is incompatible or has too few unused tasks.
    """
    status_path = source / "status.json"
    if not status_path.is_file() or json.loads(status_path.read_text())["status"] != "complete":
        raise ValueError(f"supplement source must be a completed capture: {source.name}")
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text())

    if manifest["run_id"] != source.name or manifest["host_label"] != source.parent.name:
        raise ValueError("supplement source manifest does not match its run directory")

    if manifest["pins"] != inputs["pins"] or manifest["input_sha256"] != inputs["sha256"]:
        raise ValueError("supplement source and current capture use different pinned inputs")

    inherited = manifest.get("supplement")

    if inherited and inherited["benchmark"] != benchmark:
        raise ValueError("a supplemental source must use the same benchmark")

    task_path = source / "tasks" / f"{benchmark}.json"

    task_digest = sha256_file(task_path)

    if task_digest != manifest["task_list_sha256"][benchmark]:
        raise ValueError("supplement source task list does not match its manifest")

    seen: set[str] = set()
    ordered = [
        Task(_validate_id(row["task_id"], seen), None, row["image"]) for row in json.loads(task_path.read_text())
    ]
    if seen != set(task_ids):
        raise ValueError("supplement source task list does not match the current test split")
    ledger_path = source / "ledger.jsonl"
    excluded = set(inherited["excluded_task_ids"]) if inherited else set()

    excluded.update(
        row["task_id"] for row in read_jsonl(ledger_path) if row["event"] == "start" and row["benchmark"] == benchmark
    )
    if not excluded <= seen:
        raise ValueError("supplement source contains attempts outside its frozen task list")
    remaining = [task.task_id for task in ordered if task.task_id not in excluded]

    if not 0 < count <= len(remaining):
        raise ValueError(
            f"requested {count} supplemental tasks; {len(remaining)} unused tasks available for {benchmark}"
        )
    selected = set(remaining[:count])

    return [replace(task, stage=SUPPLEMENT) if task.task_id in selected else task for task in ordered], {
        "source_manifest_sha256": sha256_file(manifest_path),
        "source_task_list_sha256": task_digest,
        "source_ledger_sha256": sha256_file(ledger_path),
        "excluded_task_ids": sorted(excluded),
    }


def _prompt_rows(
    rows: Iterable[dict[str, Any]], benchmark: str, id_field: str, prompt_field: str
) -> list[tuple[str, str]]:
    """Prompt rows.

    Args:
        rows: Rows.
        benchmark: Benchmark.
        id_field: Id field.
        prompt_field: Prompt field.

    Returns:
        The computed result.

    Raises:
        ValueError: Raised when this operation fails.
    """
    entries = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{benchmark} task rows must be objects")
        value = row.get(id_field)
        # Integer BrowseComp-Plus IDs share a namespace with string IDs.

        if benchmark == BCP and type(value) is int:
            value = str(value)
        task_id = _validate_id(value, seen)
        prompt = row.get(prompt_field)
        if not isinstance(prompt, str):
            raise ValueError(f"{benchmark} task {task_id!r} must have a string {prompt_field}")
        entries.append((task_id, prompt))

    if len(entries) < _TASK_CAP:
        raise ValueError(f"{benchmark} test split needs at least {_TASK_CAP} tasks; got {len(entries)}")
    return entries


def load_prompts(paths: dict[str, str], benchmarks: tuple[str, ...] = BENCHMARKS) -> dict[str, dict[str, str]]:
    """Load task text without ordering or selecting tasks.

    Args:
        paths: Verified input paths, including the SWE-bench snapshot and the decrypted BrowseComp-Plus
            query file.
        benchmarks: Benchmarks to load in capture order.

    Returns:
        Prompt text keyed by benchmark and normalized task ID. Each split has
        at least 102 tasks with unique, path-safe IDs and string prompts.

    Raises:
        ValueError: If a split has a malformed row, duplicate ID, or too few tasks.
    """
    prompts = {}
    for benchmark in benchmarks:
        if benchmark == SWE:
            from datasets import load_dataset

            shards = sorted(str(path) for path in Path(paths["swebench"]).glob("data/test-*.parquet"))
            rows = load_dataset(
                "parquet", data_files=shards, split="train", columns=["instance_id", "problem_statement"]
            )

            prompts[SWE] = dict(_prompt_rows(rows, SWE, "instance_id", "problem_statement"))

        elif benchmark == BCP:
            prompts[BCP] = dict(_prompt_rows(read_jsonl(paths["queries"]), BCP, "query_id", "query"))

        else:
            raise ValueError(f"unknown benchmark {benchmark!r}")

    return prompts


def serialize(tasks: list[Task]) -> list[dict[str, Any]]:
    """Return the frozen task list as JSON-ready rows without prompt text.

    Args:
        tasks: Tasks in selection order, with any image pins supplied by the runner.

    Returns:
        One row per task, including tasks outside the capture cap.
    """
    return [asdict(task) for task in tasks]
