"""Test benchmark split validation, ordering and capture stage boundaries."""

from __future__ import annotations

import hashlib
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from capture import tasks as task_module
from capture.ledger import write_json
from capture.tasks import BCP, SUPPLEMENT, SWE, Task, freeze, load_prompts, serialize, supplemental_tasks
from common.util import sha256_file, write_jsonl

PROMPT_PATHS = {"swebench": "unused", "queries": "unused"}


@pytest.mark.parametrize(("benchmark", "pilot", "expansion"), [(SWE, 10, 90), (BCP, 20, 80)])
def test_hash_order_and_stage_boundaries(benchmark: str, pilot: int, expansion: int) -> None:
    ids = [str(i) for i in range(200)]
    tasks = freeze(benchmark, iter(reversed(ids)), "cse585-v1")

    assert [task.task_id for task in tasks] == sorted(
        ids,
        key=lambda task_id: hashlib.sha256(f"cse585-v1:{benchmark}:{task_id}".encode()).hexdigest(),
    )
    assert Counter(task.stage for task in tasks) == {"smoke": 2, "pilot": pilot, "expansion": expansion, None: 98}


@pytest.mark.parametrize("ids", [["x", "x"], ["../x"], ["x\\y"], ["x\0y"], ["."], [""]])
def test_rejects_invalid_task_ids(ids: list[str]) -> None:
    with pytest.raises(ValueError, match="task IDs"):
        freeze(SWE, ids, "cse585-v1")


@pytest.fixture
def prompt_rows(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[dict[str, Any]]]:
    rows = {
        SWE: [{"instance_id": f"repo__project-{i}", "problem_statement": f"task {i}"} for i in range(102)],
        BCP: [{"query_id": i, "query": f"question {i}"} for i in range(102)],
    }
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda *_, **__: rows[SWE]))
    monkeypatch.setattr(task_module, "read_jsonl", lambda _: iter(rows[BCP]))
    return rows


def test_loads_complete_prompt_splits(prompt_rows: dict[str, list[dict[str, Any]]]) -> None:
    prompt_rows[BCP][101]["query_id"] = "101"
    prompts = load_prompts(PROMPT_PATHS)

    assert len(prompts[SWE]) == len(prompts[BCP]) == 102
    assert prompts[SWE]["repo__project-0"] == "task 0"
    assert prompts[BCP]["0"] == "question 0"
    assert prompts[BCP]["101"] == "question 101"


@pytest.mark.parametrize(("benchmark", "field"), [(SWE, "instance_id"), (BCP, "query_id")])
def test_rejects_duplicate_rows(prompt_rows: dict[str, list[dict[str, Any]]], benchmark: str, field: str) -> None:
    rows = prompt_rows[benchmark]
    rows[-1][field] = str(rows[0][field])

    with pytest.raises(ValueError, match="task IDs must be unique"):
        load_prompts(PROMPT_PATHS)


@pytest.mark.parametrize(
    ("benchmark", "field", "value"),
    [(SWE, "instance_id", 1), (BCP, "query_id", None), (BCP, "query_id", True), (BCP, "query_id", ["1"])],
)
def test_does_not_coerce_invalid_ids(
    prompt_rows: dict[str, list[dict[str, Any]]], benchmark: str, field: str, value: object
) -> None:
    prompt_rows[benchmark][0][field] = value

    with pytest.raises(ValueError, match="task IDs must be safe path components"):
        load_prompts(PROMPT_PATHS)


def test_rejects_non_string_prompt(prompt_rows: dict[str, list[dict[str, Any]]]) -> None:
    prompt_rows[BCP][0]["query"] = None

    with pytest.raises(ValueError, match="must have a string query"):
        load_prompts(PROMPT_PATHS)


@pytest.mark.parametrize("benchmark", [SWE, BCP])
def test_rejects_splits_below_capture_cap(prompt_rows: dict[str, list[dict[str, Any]]], benchmark: str) -> None:
    prompt_rows[benchmark].pop()

    with pytest.raises(ValueError, match=f"{benchmark} test split needs at least 102 tasks; got 101"):
        load_prompts(PROMPT_PATHS)


@pytest.fixture
def source_run(tmp_path: Path) -> tuple[Path, dict[str, Any], list[str]]:
    source = tmp_path / "baseline"
    ids = ["f", "b", "c", "a", "e", "d"]
    tasks = source / "tasks" / f"{SWE}.json"
    write_json(tasks, serialize([Task(task_id, None) for task_id in ids]))
    write_json(source / "status.json", {"status": "complete"})

    inputs = {"pins": {"seed": 17}, "sha256": {"fixture": "digest"}}

    write_json(
        source / "manifest.json",
        {
            "run_id": source.name,
            "host_label": source.parent.name,
            "pins": inputs["pins"],
            "input_sha256": inputs["sha256"],
            "task_list_sha256": {SWE: sha256_file(tasks)},
            "supplement": {"benchmark": SWE, "excluded_task_ids": ["b"]},
        },
    )

    write_jsonl(
        source / "ledger.jsonl",
        [
            {"event": "start", "benchmark": SWE, "task_id": "f"},
            {"event": "end", "benchmark": SWE, "task_id": "f", "termination": "infra_failed"},
            {"event": "start", "benchmark": BCP, "task_id": "e"},
        ],
    )

    return source, inputs, ids


def test_supplement_follows_frozen_order_and_excludes_all_prior_attempts(
    source_run: tuple[Path, dict[str, Any], list[str]],
) -> None:
    source, inputs, ids = source_run
    before = {path: sha256_file(path) for path in source.rglob("*.json*")}

    tasks, receipt = supplemental_tasks(source, SWE, 3, inputs, reversed(ids))

    assert [task.task_id for task in tasks] == ids
    assert [task.task_id for task in tasks if task.stage == SUPPLEMENT] == ["c", "a", "e"]
    assert receipt["excluded_task_ids"] == ["b", "f"]
    assert receipt["source_ledger_sha256"] == before[source / "ledger.jsonl"]
    assert all(sha256_file(path) == digest for path, digest in before.items())


def test_supplement_rejects_count_above_remaining(source_run: tuple[Path, dict[str, Any], list[str]]) -> None:
    source, inputs, ids = source_run
    with pytest.raises(ValueError, match="4 unused tasks"):
        supplemental_tasks(source, SWE, 5, inputs, ids)


def test_supplement_rejects_modified_frozen_order(source_run: tuple[Path, dict[str, Any], list[str]]) -> None:
    source, inputs, ids = source_run
    write_json(source / "tasks" / f"{SWE}.json", serialize([Task(task_id, None) for task_id in reversed(ids)]))
    with pytest.raises(ValueError, match="task list does not match its manifest"):
        supplemental_tasks(source, SWE, 1, inputs, ids)
