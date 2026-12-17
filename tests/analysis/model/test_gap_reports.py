"""Verify the replay report statistics and figures."""

from __future__ import annotations

from csv import DictReader
from dataclasses import replace
from pathlib import Path
from sys import float_info

import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from analysis.model import spec
from analysis.model.gap_reports import _cdf, _requirement, _win_region, report_paths, write_reports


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


@pytest.mark.parametrize(
    ("benefit_s", "negative_effect_s"), [(-4.0, 2.0), (-4.0, -2.0), (0.0, -2.0), (0.0, 2.0), (0.0, 0.0)]
)
def test_requirement_plots_signed_total_seconds_for_nonpositive_benefit(
    tmp_path: Path,
    saved_figures: dict[str, Figure],
    monkeypatch: pytest.MonkeyPatch,
    benefit_s: float,
    negative_effect_s: float,
) -> None:
    reactive = pd.DataFrame(
        {
            "b": [b for b in spec.LOADS for _ in range(4)],
            "predictor_target": [True, True, False, False] * len(spec.LOADS),
            "counterfactual_effect_s": [benefit_s, benefit_s, negative_effect_s, negative_effect_s] * len(spec.LOADS),
        }
    )
    contourf = Axes.contourf

    sampled_gains = []

    def record_contour(ax: Axes, precision: np.ndarray, recall: np.ndarray, gain: np.ma.MaskedArray, *args, **kwargs):
        np.testing.assert_allclose(precision[[24, 49, 99]], [0.25, 0.5, 1.0])
        np.testing.assert_allclose(recall[[25, 100]], [0.25, 1.0])
        sampled_gains.append(gain)
        return contourf(ax, precision, recall, gain, *args, **kwargs)

    monkeypatch.setattr(Axes, "contourf", record_contour)
    _requirement(tmp_path, reactive, reactive.assign(staged=False))

    report = pd.read_csv(tmp_path / "predictor_requirement_tracelab.csv")
    fig = saved_figures["F-M6_predictor_requirement.png"]
    assert len(sampled_gains) == len(spec.LOADS)
    reversed_break_even = benefit_s < 0 and negative_effect_s > 0
    for ax, gain in zip(fig.axes[: len(spec.LOADS)], sampled_gains, strict=True):
        # Two true positives cannot have six false positives in this sample.
        assert gain.mask[100, 24]

        assert gain[25, 24] == pytest.approx((benefit_s + 3 * negative_effect_s) / 2)
        assert gain[100, 49] == pytest.approx(2 * (benefit_s + negative_effect_s))
        assert gain[100, 99] == pytest.approx(2 * benefit_s)
        if reversed_break_even:
            (line,) = ax.lines
            assert line.get_label() == "Break-even 0.33 (gain below)"
            assert line.get_xdata() == pytest.approx([1 / 3, 1 / 3])
            # Higher recall is infeasible at this precision.

            assert line.get_ydata() == pytest.approx([0.0, 0.5])
        else:
            assert not ax.lines
    assert all(ax.get_ylabel() == "Projected net gain (s)" for ax in fig.axes[len(spec.LOADS) :])
    if reversed_break_even:
        assert report["break_even_precision"].tolist() == pytest.approx([1 / 3] * len(spec.LOADS))
    else:
        assert report["break_even_precision"].isna().all()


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


@pytest.mark.parametrize("context_headroom", [1, 2])
def test_win_region_labels_assumptions_and_reserves_output(
    tmp_path: Path, saved_figures: dict[str, Figure], context_headroom: int
) -> None:
    reactive = pd.DataFrame(
        {
            "b": [b for b in spec.LOADS for _ in range(3)],
            "append_tokens": [1, 1, 2] * len(spec.LOADS),
            "wait_s": [0.1, 60.0, 0.1] * len(spec.LOADS),
            "long": [True] * 3 + [False] * 3,
            "handle_tokens": 0,
            "recompute_tokens": 4096,
        }
    )

    point = replace(spec.spec_parameters(), context_limit_tokens=spec.X_EVAL_TOKENS + context_headroom)

    _win_region(tmp_path, reactive, point, prediction_s=0, force_recompute=False)

    panels = [ax for ax in saved_figures["F-M4_win_region.png"].axes if ax.get_title()]
    assert len(panels) == 3 * len(spec.LOADS)
    assert "Long-resume median missing: 0 covered / 4,096 uncovered" in panels[0].get_title()
    assert "Assumed missing: 8,192 covered / 0 uncovered" in panels[1].get_title()
    assert "Roofline extrapolation" in panels[2].get_title()
    assert "Assumed fallback missing: 0 covered / 8,192 uncovered" in panels[3].get_title()

    for ax in panels:
        assert f"Assumed prefix: {spec.X_EVAL_TOKENS:,} tokens" in ax.get_title()
        if context_headroom == 1:
            assert [text.get_text() for text in ax.texts] == ["No feasible append"]
            assert not ax.collections
        else:
            assert [text.get_text() for text in ax.texts] == ["33% of resumes shown"]
            assert ax.get_ylim() == pytest.approx((0.5, 1.5))


def test_win_region_keeps_a_workload_scale_for_a_finite_oversized_delay(
    tmp_path: Path, saved_figures: dict[str, Figure]
) -> None:
    reactive = pd.DataFrame(
        {
            "b": spec.LOADS,
            "append_tokens": 1,
            "wait_s": [2.0, 80.0],
            "long": True,
            "handle_tokens": 0,
            "recompute_tokens": 4096,
        }
    )

    point = replace(spec.spec_parameters(), context_limit_tokens=spec.X_EVAL_TOKENS + 2)

    _win_region(tmp_path, reactive, point, prediction_s=float_info.max, force_recompute=False)

    fig = saved_figures["F-M4_win_region.png"]
    assert "at or beyond plotted waits" in fig.texts[0].get_text()
    panels = [ax for ax in fig.axes if ax.get_title()]
    for ax in panels:
        assert ax.get_xlim() == pytest.approx((0.001, 160.0))
        assert np.all(ax.collections[0].get_array() == 0)
        assert ax.texts[0].get_text() == "100% of resumes shown"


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

    assert set(tmp_path.iterdir()) == set(report_paths(tmp_path))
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
