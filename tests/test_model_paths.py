"""Verify that report paths cannot overwrite inputs or conflict with each other."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from analysis.model.paths import validate_output_paths


def test_rejects_an_existing_hard_link_to_the_trace(tmp_path: Path) -> None:
    source = tmp_path / "trace.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    destination = tmp_path / "report.csv"
    os.link(source, destination)

    with pytest.raises(ValueError, match="same file"):
        validate_output_paths(source, (destination,))


def test_rejects_an_output_needed_as_a_directory(tmp_path: Path) -> None:
    destination = tmp_path / "output"
    report = destination / "report.csv"

    with pytest.raises(ValueError, match="directory needed"):
        validate_output_paths(None, (destination, report))


def test_allows_distinct_reports_in_the_same_directory(tmp_path: Path) -> None:
    out = tmp_path / "output"

    validate_output_paths(tmp_path / "trace.jsonl", (out / "a.csv", out / "b.csv"))

    assert not out.exists()
