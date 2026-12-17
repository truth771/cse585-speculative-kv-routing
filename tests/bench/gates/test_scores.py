from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from bench.gates import scores
from bench.gates.__main__ import main
from common.config import REPO_ROOT

THRESHOLDS = REPO_ROOT / "tests" / "fixtures" / "staging_thresholds.yaml"


def _interference(tmp_path: Path, gap: float, control: list[float]) -> Path:
    rows = [
        {"b": 16, "append_tokens": a, "gate_point": True, "victim_gap_mean_s": gap, "control_gap_mean_s": c}
        for a in (8192, 16384)
        for c in control
    ]
    path = tmp_path / "interference.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_interference_gate_passes_with_large_inflation_over_stable_controls(tmp_path: Path) -> None:
    verdict, payload = scores.score_interference(_interference(tmp_path, 0.10, [0.050, 0.051, 0.049, 0.050, 0.050]))

    assert verdict == "pass"
    assert payload["points"]["b16-A8192"]["ratio"] == pytest.approx(2.0)


def test_interference_gate_fails_below_the_inflation_ratio(tmp_path: Path) -> None:
    verdict, _ = scores.score_interference(_interference(tmp_path, 0.055, [0.050, 0.051, 0.049, 0.050, 0.050]))

    assert verdict == "fail"


def test_interference_gate_is_pending_without_measurements(tmp_path: Path) -> None:
    assert scores.score_interference(tmp_path / "missing.csv")[0] == "pending"


def test_link_gate_requires_low_variation_in_both_directions(tmp_path: Path) -> None:
    link = tmp_path / "link.json"
    link.write_text(json.dumps({"valid": True, "peak_gb_per_s": 20.0}))
    env = tmp_path / "env.json"
    env.write_text(json.dumps({"effective_vllm": {"workers": {"P": {"ucx_transports": ["cuda_ipc"]}}}}))

    rows = [
        {"direction": d, "n_tokens": 8192, "xfer_time_s": t, "victims": False}
        for d in ("p_to_d", "d_to_p")
        for t in [0.040, 0.041, 0.039, 0.040, 0.040, 0.041, 0.039, 0.040, 0.040, 0.040]
    ]

    transfer = tmp_path / "transfer.csv"
    pd.DataFrame(rows).to_csv(transfer, index=False)

    assert scores.score_link(link, transfer, env)[0] == "pass"

    pd.DataFrame([{**r, "xfer_time_s": r["xfer_time_s"] * (1 + i % 2)} for i, r in enumerate(rows)]).to_csv(
        transfer, index=False
    )
    assert scores.score_link(link, transfer, env)[0] == "fail"


def _resume(tmp_path: Path, staged_s: float) -> Path:
    rows = []
    for repeat in range(5):
        base = {"append_tokens": 4096, "b": 0, "m_h": 8192, "m_r": 0, "wait_s": 10.0, "repeat": repeat}
        jitter = 0.001 * repeat

        rows.append(
            {
                **base,
                "route": "pull_on_return",
                "stage_mode": None,
                "resume_ttft_s": 0.30 + jitter,
                "ready_before_return": False,
            }
        )

        rows.append(
            {
                **base,
                "route": "staged",
                "stage_mode": "pull",
                "resume_ttft_s": staged_s + jitter,
                "ready_before_return": True,
            }
        )

    path = tmp_path / "resume.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_staging_gain_passes_when_staging_beats_repeat_noise_at_an_offload_point(tmp_path: Path) -> None:
    verdict, payload = scores.score_staging_gain(_resume(tmp_path, 0.10), THRESHOLDS, target_b=0)

    assert verdict == "pass" and payload["blocking"] is False
    assert payload["points"]["pull"]


def test_staging_gain_reports_a_failed_gain_without_blocking(tmp_path: Path) -> None:
    verdict, _ = scores.score_staging_gain(_resume(tmp_path, 0.30), THRESHOLDS, target_b=0)

    assert verdict == "fail"
    assert main(["staging_gain", "--micro-dir", str(tmp_path / "none"), "--results-dir", str(tmp_path)]) == 0


def test_retention_scores_only_loaded_one_and_ten_second_waits(tmp_path: Path) -> None:
    rows = [
        {
            "retention": True,
            "loaded": loaded,
            "wait_s": w,
            "prefix_tokens": 16448,
            "p_local_hit_tokens": 16448 if w < 60 else 0,
            "p_kv_usage_peak": 0.5,
        }
        for loaded in (False, True)
        for w in (1.0, 10.0, 60.0)
    ]

    path = tmp_path / "retention.csv"
    pd.DataFrame(rows).to_csv(path, index=False)

    verdict, payload = scores.score_retention(path, 16)

    assert verdict == "pass"
    assert payload["points"]["loaded-W60"] == {**payload["points"]["loaded-W60"], "covered": False, "scored": False}


def test_nonblocking_gates_exit_zero_even_when_they_fail() -> None:
    from bench.gates.__main__ import NONBLOCKING

    assert NONBLOCKING == {"output_equivalence", "staging_gain"}
