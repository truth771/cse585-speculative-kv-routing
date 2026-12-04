"""Freeze benchmark order using only each task's public identifier.

Task files record stage assignment for all IDs and image pins for the selected
SWE-bench tasks. Task text is loaded separately and stays outside the manifest.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from common.util import read_jsonl

SWE = "swebench-verified"
BCP = "browsecomp-plus"
BENCHMARKS = (SWE, BCP)
_TASK_CAP = 102
_TASK_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
Stage = Literal["smoke", "pilot", "expansion"]


@dataclass(frozen=True)
class Task:
    """Identify one frozen benchmark task.

    Attributes:
        task_id: Benchmark identifier, safe to use as a directory name.
        stage: First stage in which the task can start, or None beyond the cap.
        image: Immutable image reference for a selected task.
    """

    task_id: str
    stage: Stage | None
    image: str | None = None


def _validate_id(value: object, seen: set[str]) -> str:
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
        task_ids: Unique identifiers using letters, digits, dots, underscores or hyphens,
            starting with a letter or digit.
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
    return [
        Task(task_id, "smoke" if i < 2 else "pilot" if i < pilot_end else "expansion" if i < _TASK_CAP else None)
        for i, task_id in enumerate(ids)
    ]


def _prompt_rows(
    rows: Iterable[dict[str, Any]], benchmark: str, id_field: str, prompt_field: str
) -> list[tuple[str, str]]:
    entries = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{benchmark} task rows must be objects")
        value = row.get(id_field)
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


def load_prompts(paths: dict[str, str]) -> dict[str, dict[str, str]]:
    """Return prompts keyed by unique task IDs from splits large enough for the capture cap."""
    from datasets import load_dataset

    shards = sorted(str(path) for path in Path(paths["swebench"]).glob("data/test-*.parquet"))
    swe = load_dataset("parquet", data_files=shards, split="train", columns=["instance_id", "problem_statement"])
    swe_prompts = _prompt_rows(swe, SWE, "instance_id", "problem_statement")
    bcp_prompts = _prompt_rows(read_jsonl(paths["queries"]), BCP, "query_id", "query")
    return {SWE: dict(swe_prompts), BCP: dict(bcp_prompts)}


def serialize(tasks: list[Task]) -> list[dict[str, Any]]:
    """Return the JSON rows of a frozen task list."""
    return [asdict(task) for task in tasks]
