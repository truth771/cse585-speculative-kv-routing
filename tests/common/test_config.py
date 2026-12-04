"""Check shared run directory resolution."""

from __future__ import annotations

from pathlib import Path

import pytest

from common.config import REPO_ROOT, resolve_runs_dir


def test_resolve_runs_dir_defaults_to_the_repository() -> None:
    assert resolve_runs_dir({}) == REPO_ROOT / "runs"


def test_resolve_runs_dir_handles_relative_and_absolute_overrides(tmp_path: Path) -> None:
    assert resolve_runs_dir({"paths": {"runs_dir": "runs/smoke"}}) == REPO_ROOT / "runs" / "smoke"
    assert resolve_runs_dir({"paths": {"runs_dir": str(tmp_path)}}) == tmp_path


def test_resolve_runs_dir_rejects_explicit_null() -> None:
    with pytest.raises(ValueError, match=r"paths\.runs_dir must be a path"):
        resolve_runs_dir({"paths": {"runs_dir": None}})
