"""Tests for the analysis report writer."""

from __future__ import annotations

from pathlib import Path

from analysis import report
from tests.support.runs import fake_run, resume_ttft


def test_report_regenerates_and_lists_missing_inputs(tmp_path: Path) -> None:
    runs = tmp_path / "runs" / "core"
    for seed in (0, 1):
        base = resume_ttft(1.0, seed)
        fake_run(runs, "upstream_offload", seed, base)
        fake_run(runs, "predictive", seed, {k: v * 0.8 for k, v in base.items()})

    status = report.build_report("core", tmp_path / "runs", tmp_path / "micro", tmp_path / "out", None)

    assert status["paired_ratios"].endswith("paired_ratios.png") and (tmp_path / "out" / "paired_ratios.csv").exists()
    assert status["resume_cdf"].endswith(".png")
    assert status["decode_interference"].startswith("missing") and status["transfer_time"].startswith("missing")
    text = (tmp_path / "out" / "report.md").read_text()
    assert "| paired_ratios | paired_ratios.png |" in text and "Lost pairs: 0" in text
