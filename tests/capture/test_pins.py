"""Test pinned checkout verification and query generation with synthetic inputs."""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from capture import pins
from common.util import sha256_file


@pytest.fixture
def fetch_pins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    (tmp_path / "BrowseComp-Plus").mkdir()
    names = ("browsecomp_code", "model", "snippet_tokenizer", "swebench", "browsecomp", "index")
    input_pins = {name: {"repo": name, "revision": "pinned"} for name in names}
    monkeypatch.setattr(pins, "_snapshot", lambda pin, *_: tmp_path / pin["repo"])
    monkeypatch.setattr(pins, "_verify_upstream", lambda *_: None)
    monkeypatch.setattr(pins.subprocess, "run", lambda *_, **__: None)
    return input_pins


@pytest.mark.parametrize(
    ("revision", "status"),
    [("wrong", ""), ("pinned", " M searcher/mcp_server.py"), ("pinned", "!! searcher/ignored.py")],
)
def test_fetch_rejects_unverified_checkout_before_running_upstream_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fetch_pins: dict[str, Any], revision: str, status: str
) -> None:
    def fail_load(*_: Any, **__: Any) -> None:
        pytest.fail("query shards loaded before checkout verification")

    def fake_git(command: list[str], *, text: bool) -> str:
        if command[3:] == ["rev-parse", "HEAD"]:
            return revision
        assert command[3:] == ["status", "--porcelain", "--untracked-files=all", "--ignored"]
        return status

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=fail_load))
    monkeypatch.setattr(runpy, "run_path", lambda _: pytest.fail("unverified checkout was executed"))
    monkeypatch.setattr(pins.subprocess, "check_output", fake_git)

    with pytest.raises(ValueError, match="checkout differs from the pin"):
        pins._fetch(tmp_path, fetch_pins)


def test_fetch_decrypts_sorted_shards_and_records_query_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fetch_pins: dict[str, Any]
) -> None:
    data = tmp_path / "browsecomp" / "data"
    data.mkdir(parents=True)
    first, second = data / "test-0.parquet", data / "test-1.parquet"
    for path in (second, first, data / "train-0.parquet"):
        path.touch()

    def load_dataset(format_name: str, *, data_files: list[str], split: str) -> list[dict[str, Any]]:
        assert format_name == "parquet"
        assert data_files == [str(first), str(second)]
        assert split == "train"
        return [{"query_id": 1, "encrypted": "ciphertext"}]

    def decrypt(row: dict[str, Any], canary: str, passthrough: set[str]) -> dict[str, Any]:
        assert row["encrypted"] == "ciphertext"
        assert canary == "canary"
        assert passthrough == {"query_id"}
        return {"query_id": row["query_id"], "query": "café"}

    def load_decrypt_script(path: str) -> dict[str, Any]:
        assert path == str(tmp_path / "BrowseComp-Plus" / "scripts_build_index" / "decrypt_dataset.py")
        return {"DEFAULT_CANARY": "canary", "transform_decrypt": decrypt}

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    monkeypatch.setattr(pins, "_verify_code_checkout", lambda *_: None)
    monkeypatch.setattr(runpy, "run_path", load_decrypt_script)

    inputs = pins._fetch(tmp_path, fetch_pins)

    queries = tmp_path / "queries.jsonl"
    assert queries.read_text(encoding="utf-8") == '{"query_id": 1, "query": "café"}\n'
    assert inputs["paths"]["queries"] == str(queries)
    assert inputs["sha256"]["queries"] == sha256_file(queries)
    assert json.loads((tmp_path / "inputs.json").read_text()) == inputs
