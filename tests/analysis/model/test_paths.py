"""Verify that report paths cannot overwrite inputs or conflict with each other."""

from __future__ import annotations

import os
from pathlib import Path
from stat import S_IMODE

import pytest

from analysis.model.paths import publish_output, stage_outputs, validate_output_paths


def test_rejects_an_existing_hard_link_to_the_trace(tmp_path: Path) -> None:
    source = tmp_path / "trace.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    destination = tmp_path / "report.csv"
    os.link(source, destination)

    with pytest.raises(ValueError, match="same file"):
        validate_output_paths((tmp_path / "model.json", source), (destination,))


@pytest.mark.parametrize("top_level_first", [False, True])
@pytest.mark.parametrize("dirname", ["output", "OUTPUT"])
def test_rejects_an_output_needed_as_a_directory(tmp_path: Path, dirname: str, top_level_first: bool) -> None:
    paths = (tmp_path / "output", tmp_path / dirname / "nested" / "report.csv")

    with pytest.raises(ValueError, match="directory needed"):
        validate_output_paths((), paths if top_level_first else reversed(paths))


@pytest.mark.parametrize(("name", "alias"), [("report.csv", "REPORT.csv"), ("réport.csv", "re\u0301port.csv")])
def test_rejects_missing_output_path_aliases(tmp_path: Path, name: str, alias: str) -> None:
    with pytest.raises(ValueError, match="same file"):
        validate_output_paths((), (tmp_path / "New" / "reports" / name, tmp_path / "new" / "Reports" / alias))

    assert not list(tmp_path.iterdir())


def test_allows_distinct_reports_in_the_same_directory(tmp_path: Path) -> None:
    out = tmp_path / "output"

    validate_output_paths((tmp_path / "trace.jsonl",), (out / "a.csv", out / "b.csv"))

    assert not out.exists()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX named pipes")
def test_rejects_nonregular_output(tmp_path: Path) -> None:
    output = tmp_path / "report.csv"
    os.mkfifo(output)

    with pytest.raises(ValueError, match="not a regular file"):
        validate_output_paths((), (output,))


@pytest.mark.skipif(os.name == "nt", reason="symlink creation may require elevated privileges")
def test_rejects_dangling_output_symlink(tmp_path: Path) -> None:
    output = tmp_path / "report.csv"
    output.symlink_to(tmp_path / "missing.csv")

    with pytest.raises(ValueError, match="not a regular file"):
        validate_output_paths((), (output,))


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_publish_output_replaces_content_and_preserves_mode(tmp_path: Path) -> None:
    destination = tmp_path / "report.csv"
    destination.write_bytes(b"old")
    destination.chmod(0o640)
    staged = tmp_path / "staged.csv"
    staged.write_bytes(b"new")

    publish_output(staged, destination)

    assert not staged.exists()
    assert destination.read_bytes() == b"new"
    assert S_IMODE(destination.stat().st_mode) == 0o640


def test_staging_failure_leaves_no_temporary_or_output_directory(tmp_path: Path) -> None:
    output_dir = tmp_path / "new" / "reports"

    with pytest.raises(OSError, match="render failed"), stage_outputs(output_dir) as staged:
        assert staged.parent == tmp_path.resolve()
        (staged / "report.csv").write_text("unfinished\n", encoding="utf-8")
        raise OSError("render failed")

    assert list(tmp_path.iterdir()) == []
