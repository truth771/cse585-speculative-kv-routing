"""Tests for analytic model comparisons."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from analysis import model_compare
from tests.support.runs import fake_run, proxy_event, write_jsonl


def test_model_compare_prices_each_resume_on_its_logged_route(tmp_path: Path) -> None:
    run_dir = fake_run(tmp_path, "reactive", 0, {("s0", 1): 0.3, ("s1", 1): 0.05})

    write_jsonl(
        run_dir / "proxy.jsonl",
        [
            {
                **proxy_event(
                    "request",
                    turn_idx=1,
                    request_kind="resume",
                    route="D>P>D",
                    n=4096,
                    prompt_len=12288,
                    b=4,
                    m_h=8192,
                    m_r=0,
                ),
                "session_id": "s0",
            },
            {
                **proxy_event(
                    "request", turn_idx=1, request_kind="resume", route="D", n=64, prompt_len=8256, b=4, m_h=0, m_r=0
                ),
                "session_id": "s1",
            },
        ],
    )

    params = tmp_path / "params.yaml"
    params.write_text(yaml.safe_dump({"params": "a100-test", "parameters": {"link_bytes_per_s": 16e9}}))

    result = model_compare.model_compare(tmp_path, params, None)

    assert result["parameters"] == "a100-test" and result["n_resumes"] == 2
    per = pd.read_csv(tmp_path / "analysis" / "per_resume.csv").set_index("session_id")
    assert per.loc["s0", "predicted_s"] > per.loc["s1", "predicted_s"] > 0
    assert result["resume_ttft_mape"]["reactive"]["n"] == 2


def test_unknown_calibrated_parameter_is_rejected(tmp_path: Path) -> None:
    params = tmp_path / "params.yaml"
    params.write_text(yaml.safe_dump({"parameters": {"warp_factor": 9}}))

    with pytest.raises(ValueError, match="warp_factor"):
        model_compare.load_parameters(params)
