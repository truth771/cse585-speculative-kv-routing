"""Freeze benchmark order using only each task's public identifier.

Task files record stage assignment for all IDs and image pins for the selected
SWE-bench tasks. Task text is loaded separately and stays outside the manifest.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from common.util import read_jsonl

SWE = "swebench-verified"
BCP = "browsecomp-plus"
BENCHMARKS = (SWE, BCP)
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


def freeze(benchmark: str, task_ids: Iterable[str], salt: str) -> list[Task]:
    """Order unique task IDs by salted SHA-256 and assign stages.

    Args:
        benchmark: One of the two capture benchmarks.
        task_ids: Unique, nonempty path-component identifiers.
        salt: Selection salt from the capture pins.

    Returns:
        All tasks in deterministic order, including tasks outside the capture cap.

    Raises:
        ValueError: If identifiers or the benchmark violate the input contract.
    """
    if benchmark not in BENCHMARKS:
        raise ValueError(f"unknown benchmark {benchmark!r}")
    ids = list(task_ids)
    if len(set(ids)) != len(ids) or any(not i or i in {".", ".."} or "/" in i or "\\" in i for i in ids):
        raise ValueError("task IDs must be unique, nonempty path components")
    ids.sort(key=lambda task_id: (hashlib.sha256(f"{salt}:{benchmark}:{task_id}".encode()).digest(), task_id))

    pilot_end = 12 if benchmark == SWE else 22
    return [
        Task(task_id, "smoke" if i < 2 else "pilot" if i < pilot_end else "expansion" if i < 102 else None)
        for i, task_id in enumerate(ids)
    ]


def load_prompts(paths: dict[str, str]) -> dict[str, dict[str, str]]:
    """Return only the task ID and prompt fields from the pinned datasets."""
    from datasets import load_dataset

    shards = sorted(str(path) for path in Path(paths["swebench"]).glob("data/test-*.parquet"))
    swe = load_dataset("parquet", data_files=shards, split="train", columns=["instance_id", "problem_statement"])
    return {
        SWE: {row["instance_id"]: row["problem_statement"] for row in swe},
        BCP: {str(row["query_id"]): row["query"] for row in read_jsonl(paths["queries"])},
    }


def serialize(tasks: list[Task]) -> list[dict[str, Any]]:
    """Return the JSON rows of a frozen task list."""
    return [asdict(task) for task in tasks]
