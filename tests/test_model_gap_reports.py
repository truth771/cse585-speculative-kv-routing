"""Verify the projected staging gains and bounds of the report figures."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from matplotlib.figure import Figure

from analysis.model import spec
from analysis.model.gap_reports import _requirement, _win_region


@pytest.mark.parametrize(("negative_effect_s", "break_even"), [(-2.0, 0.4), (2.0, 0.0)])
def test_requirement_uses_signed_effects_by_label(tmp_path: Path, negative_effect_s: float, break_even: float) -> None:
    reactive = pd.DataFrame(
        {
            "b": [b for b in spec.LOADS for _ in range(3)],
            "predictor_target": [True, True, False] * len(spec.LOADS),
            "counterfactual_effect_s": [8.0, -2.0, negative_effect_s] * len(spec.LOADS),
        }
    )
    predictive = reactive.assign(staged=[True, False, True] * len(spec.LOADS))

    _requirement(tmp_path, reactive, predictive)

    report = pd.read_csv(tmp_path / "predictor_requirement_tracelab.csv")
    assert report["mean_gain_s"].tolist() == [3.0] * len(spec.LOADS)
    assert report["mean_waste_s"].tolist() == [-negative_effect_s] * len(spec.LOADS)
    assert report["break_even_precision"].tolist() == pytest.approx([break_even] * len(spec.LOADS))
    assert report["reference_precision"].tolist() == [0.5] * len(spec.LOADS)
    assert report["reference_recall"].tolist() == [0.5] * len(spec.LOADS)


def test_win_region_labels_the_share_of_all_load_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    labels: list[str] = []

    def collect_labels(fig: Figure, *args: object, **kwargs: object) -> None:
        labels.extend(text.get_text() for ax in fig.axes for text in ax.texts)

    monkeypatch.setattr(Figure, "savefig", collect_labels)
    reactive = pd.DataFrame(
        {
            "b": [b for b in spec.LOADS for _ in range(2)],
            "append_tokens": [1, 1] * len(spec.LOADS),
            "wait_s": [0.1, 60.0] * len(spec.LOADS),
            "long": True,
            "handle_tokens": 0,
            "recompute_tokens": 8192,
        }
    )
    point = replace(spec.spec_parameters(), context_limit_tokens=spec.X_EVAL_TOKENS + 1)

    _win_region(tmp_path, reactive, point, prediction_s=0, force_recompute=False)

    assert labels == ["50% of resumes shown"] * (3 * len(spec.LOADS))
