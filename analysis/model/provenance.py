"""Identify the input, settings, and files of a TraceLab report run."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from common.util import git_commit, sha256_file


def write_manifest(
    destination: Path,
    *,
    trace: Path,
    trace_sha256: str,
    model_revision: str,
    settings: dict[str, str | float],
    reports: Iterable[Path],
) -> None:
    """Write run metadata and hashes of the staged report files.

    Args:
        destination: Manifest path in the temporary report directory.
        trace: TraceLab input file, as supplied to the command.
        trace_sha256: Digest of the input file captured before replay or aggregation.
        model_revision: Model snapshot revision used in the run.
        settings: Command and effective model and replay settings.
        reports: Staged files covered by the manifest, excluding the manifest.
    """
    manifest = {
        "input": {"name": trace.name, "sha256": trace_sha256},
        "model_revision": model_revision,
        "code_revision": git_commit(),
        "settings": settings,
        "reports_sha256": {file.name: sha256_file(file) for file in reports},
    }

    destination.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
