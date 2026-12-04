"""Test benchmark ordering and the capture stage boundaries."""

from __future__ import annotations

import hashlib
from collections import Counter

import pytest

from capture.tasks import BCP, SWE, freeze


@pytest.mark.parametrize(("benchmark", "pilot", "expansion"), [(SWE, 10, 90), (BCP, 20, 80)])
def test_hash_order_and_stage_boundaries(benchmark: str, pilot: int, expansion: int) -> None:
    ids = [str(i) for i in range(200)]
    tasks = freeze(benchmark, iter(reversed(ids)), "cse585-v1")
    assert [task.task_id for task in tasks] == sorted(
        ids,
        key=lambda task_id: hashlib.sha256(f"cse585-v1:{benchmark}:{task_id}".encode()).hexdigest(),
    )
    assert Counter(task.stage for task in tasks) == {"smoke": 2, "pilot": pilot, "expansion": expansion, None: 98}


@pytest.mark.parametrize("ids", [["x", "x"], ["../x"], ["."], [""]])
def test_rejects_invalid_task_ids(ids: list[str]) -> None:
    with pytest.raises(ValueError, match="task IDs"):
        freeze(SWE, ids, "cse585-v1")
