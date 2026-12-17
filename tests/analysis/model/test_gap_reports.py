"""Verify the replay report statistics and figures."""

from __future__ import annotations

from csv import DictReader
from dataclasses import replace
from pathlib import Path
from sys import float_info

import pandas as pd
import pytest
from matplotlib.figure import Figure

from analysis.model import spec
from analysis.model.gap_reports import _cdf, _requirement, write_reports


@pytest.fixture
def saved_figures(monkeypatch: pytest.MonkeyPatch) -> dict[str, Figure]:
    figures: dict[str, Figure] = {}

    def record_figure(fig: Figure, path: Path, **kwargs: object) -> None:
        figures[path.name] = fig

    monkeypatch.setattr(Figure, "savefig", record_figure)
    return figures


def test_workload_ecdfs_jump_at_observations(tmp_path: Path, saved_figures: dict[str, Figure]) -> None:
    low, high = spec.LOADS

    reactive = pd.DataFrame(
        {
            "b": [low, low, low, low, high],
            "provider": "codex",
            "append_tokens": [4, 1, 1, 2, 99],
            "wait_s": [4.0, 0.0, 0.0, 2.0, 99.0],
            "long": [False, True, True, False, True],
            "missing_s": [0.0, 0.3, 0.5, 0.0, 0.75],
        }
    )

    _cdf(tmp_path, reactive, {high: None, low: 17}, prediction_s=0.25)

    appends_ax, waits_ax = saved_figures["F-M1_workload.png"].axes

    resumes, tokens, threshold = appends_ax.lines

    waits, refresh_low, refresh_high = waits_ax.lines

    _group = (
        (resumes, [1, 1, 2, 4], [0.0, 0.5, 0.75, 1.0]),
        (tokens, [1, 1, 2, 4], [0.0, 0.25, 0.5, 1.0]),
        (waits, [0.0, 0.0, 2.0, 4.0], [0.0, 0.5, 0.75, 1.0]),
    )

    for line, x, y in _group:
        assert line.get_drawstyle() == "steps-post"

        assert line.get_xdata() == pytest.approx(x)

        assert line.get_ydata() == pytest.approx(y)

    assert threshold.get_xdata() == pytest.approx([17, 17])
    assert threshold.get_label() == f"$L^*_0$, b={low}"
    assert refresh_low.get_xdata() == pytest.approx([0.65, 0.65])
    assert refresh_high.get_xdata() == pytest.approx([1.0, 1.0])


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
    assert report["p_long"].tolist() == pytest.approx([2 / 3] * len(spec.LOADS))
    assert report["mean_gain_s"].tolist() == [3.0] * len(spec.LOADS)
    assert report["mean_waste_s"].tolist() == [-negative_effect_s] * len(spec.LOADS)
    assert report["break_even_precision"].tolist() == pytest.approx([break_even] * len(spec.LOADS))

    assert report["reference_precision"].tolist() == [0.5] * len(spec.LOADS)
    assert report["reference_recall"].tolist() == [0.5] * len(spec.LOADS)


def test_requirement_leaves_undefined_metrics_blank(tmp_path: Path, saved_figures: dict[str, Figure]) -> None:
    low, high = spec.LOADS
    reactive = pd.DataFrame(
        {
            "b": [low, low, high, high],
            "predictor_target": [True, False, False, False],
            "counterfactual_effect_s": [2.0, -1.0, 3.0, -1.0],
        }
    )

    predictive = reactive.assign(staged=[False, False, True, False])

    _requirement(tmp_path, reactive, predictive)

    with (tmp_path / "predictor_requirement_tracelab.csv").open(newline="") as file:
        low_row, high_row = DictReader(file)
    assert low_row["reference_precision"] == ""
    assert float(low_row["reference_recall"]) == 0
    assert float(high_row["reference_precision"]) == 0
    assert high_row["reference_recall"] == ""

    fig = saved_figures["F-M6_predictor_requirement.png"]
    low_ax, high_ax = fig.axes[:2]
    assert low_ax.get_legend_handles_labels()[1] == ["Break-even 0.33", "Always-positive classifier"]
    assert high_ax.get_legend_handles_labels()[1] == []
    assert high_ax.texts[0].get_text() == "Both target classes are required"
    assert any("Fixed-state" in text.get_text() for text in fig.texts)


@pytest.mark.parametrize("prediction_s", [0.25, float_info.max])
def test_write_reports_preserves_rows_and_aggregates_totals(tmp_path: Path, prediction_s: float) -> None:
    policies = ("reactive", "predictive")
    losses = ("misroute_s", "exposed_s", "wasted_s", "queue_s")

    samples = (
        ("codex", 1, 1.0, (0.25, 0.50, 0.25, 0.0)),
        ("claude", 2, 3.0, (1.0, 0.0, 0.5, 0.25)),
        ("codex", 3, 2.0, (0.0, 0.0, 0.0, 0.5)),
    )

    _built = []

    for b in spec.LOADS:
        for scale, policy in enumerate(policies, start=1):
            for provider, append_tokens, bound_s, components in samples:
                _fields = {"provider": provider, "b": b, "policy": policy, "append_tokens": append_tokens}

                _fields.update(
                    {
                        "wait_s": 0.5,
                        "long": append_tokens >= 2,
                        "missing_s": 0.25,
                        "handle_tokens": 0,
                        "recompute_tokens": 4096,
                        "predictor_target": append_tokens >= 2,
                        "counterfactual_effect_s": 0.5 if append_tokens >= 2 else -0.5,
                        "staged": policy == "predictive" and append_tokens > 1,
                        "bound_s": bound_s,
                    }
                )

                _fields.update(
                    {
                        "cost_s": bound_s + scale * sum(components),
                        **{loss: scale * value for loss, value in zip(losses, components, strict=True)},
                    }
                )

                _built.append(_fields)

    frame = pd.DataFrame(_built)

    point = replace(spec.spec_parameters(), context_limit_tokens=spec.X_EVAL_TOKENS + 4)

    write_reports(
        tmp_path,
        frame,
        point,
        reference_thresholds=dict.fromkeys(spec.LOADS, 2),
        policies=policies,
        losses=losses,
        prediction_s=prediction_s,
        force_recompute=False,
    )

    assert len(list(tmp_path.iterdir())) == 7
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "resumes_tracelab.csv"), frame)

    summary = pd.read_csv(tmp_path / "gap_tracelab.csv")
    assert summary.columns.tolist() == ["provider", "b", "policy", "cost_s", "bound_s", *losses, "resumes"]
    groups = summary.set_index(["provider", "b", "policy"])
    for b in spec.LOADS:
        assert groups.loc[("codex", b, "reactive")].tolist() == [4.5, 3.0, 0.25, 0.5, 0.25, 0.5, 2]
        assert groups.loc[("codex", b, "predictive")].tolist() == [6.0, 3.0, 0.5, 1.0, 0.5, 1.0, 2]

        assert groups.loc[("claude", b, "reactive")].tolist() == [4.75, 3.0, 1.0, 0.0, 0.5, 0.25, 1]
        assert groups.loc[("claude", b, "predictive")].tolist() == [6.5, 3.0, 2.0, 0.0, 1.0, 0.5, 1]
    assert summary["resumes"].sum() == len(frame)
    assert (summary["cost_s"] - summary["bound_s"]).tolist() == pytest.approx(summary[list(losses)].sum(axis=1))
