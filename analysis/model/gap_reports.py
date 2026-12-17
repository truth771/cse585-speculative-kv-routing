"""Own the reference replay CSV summaries and figures.

Reports consume completed replay rows and do not update cache or handle state.
The predictor requirement projects fixed work from the reactive run; it does
not replay an alternative policy.
"""

from __future__ import annotations

from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure

from analysis.model import cost, spec

_RESUMES = "resumes_tracelab.csv"
_SUMMARY = "gap_tracelab.csv"
_WORKLOAD = "F-M1_workload.png"
_WIN_REGION = "F-M4_win_region.png"
_POLICY_GAPS = "F-M5_policy_gaps.png"
_REQUIREMENT = "predictor_requirement_tracelab.csv"
_REQUIREMENT_FIGURE = "F-M6_predictor_requirement.png"


def report_paths(out: Path) -> tuple[Path, ...]:
    """Return all file paths the report writer will replace.

    Args:
        out: Report directory.

    Returns:
        File destinations, without creating them.
    """
    names = (_RESUMES, _SUMMARY, _WORKLOAD, _WIN_REGION, _POLICY_GAPS, _REQUIREMENT, _REQUIREMENT_FIGURE)
    return tuple(out / name for name in names)


def _wait_plot_end_s(reactive: pd.DataFrame, prediction_s: float) -> float:
    # Keep far-future predictions from stretching the figures beyond the workload.
    # TraceLab waits come from datetime differences and bound the display only.
    """Compute the wait plot end s.

    Args:
        reactive: Reactive table.
        prediction_s: Prediction s as a number.

    Returns:
        The wait plot end s.
    """
    observed_horizon_s = max(30.0, reactive["wait_s"].max())
    return max(30.0, 2 * min(prediction_s, observed_horizon_s))


def _cdf(out: Path, reactive: pd.DataFrame, reference_thresholds: dict[int, int | None], prediction_s: float) -> None:
    """Compute the cdf.

    Args:
        out: Filesystem path of the out.
        reactive: Reactive whose loc is read.
        reference_thresholds: Reference thresholds used by this function.
        prediction_s: Prediction s passed to wait plot end s.
    """
    fig = Figure(figsize=(11, 6), layout="constrained")
    FigureCanvasAgg(fig)
    appends_ax, waits_ax = fig.subplots(1, 2)
    prediction_in_range = prediction_s < _wait_plot_end_s(reactive, prediction_s)

    for provider, rows in reactive.loc[reactive["b"] == spec.LOADS[0]].groupby("provider"):
        append_tokens, append_counts = np.unique(rows["append_tokens"], return_counts=True)
        waits_s, wait_counts = np.unique(rows["wait_s"], return_counts=True)
        appends_ax.ecdf(append_tokens, weights=append_counts, label=f"{provider} resumes")

        appends_ax.ecdf(append_tokens, weights=append_tokens * append_counts, ls=":", label=f"{provider} tokens")
        waits_ax.ecdf(waits_s, weights=wait_counts, label=provider)

    for b, linestyle in zip(spec.LOADS, ("--", ":"), strict=True):
        threshold_tokens = reference_thresholds[b]
        if threshold_tokens is not None:
            appends_ax.axvline(threshold_tokens, ls=linestyle, label=f"$L^*_0$, b={b}")
        if prediction_in_range:
            long = reactive.loc[(reactive["b"] == b) & reactive["long"]]
            if not long.empty:
                refresh_s = long["missing_s"].median()

                waits_ax.axvline(prediction_s + refresh_s, ls=linestyle, label=f"Prediction + median refresh, b={b}")

    appends_ax.set(xscale="log", xlabel="Net append (tokens)", ylabel="Cumulative share", title="Appends")
    waits_ax.set(xscale="symlog", xlabel="Tool wall wait (s)", title="Waits")
    waits_ax.set_xlim(left=0)
    if not prediction_in_range:
        waits_ax.text(0.02, 0.95, f"Launch delay off scale: {prediction_s:g} s", va="top", transform=waits_ax.transAxes)
    for ax in (appends_ax, waits_ax):
        ax.legend(fontsize=8)

    fig.suptitle("F-M1: TraceLab reference windows within the context limit")
    fig.savefig(out / _WORKLOAD, dpi=150)


def _win_region(
    out: Path, reactive: pd.DataFrame, p: cost.Parameters, prediction_s: float, force_recompute: bool
) -> None:
    """Compute the win region.

    Args:
        out: Filesystem path of the out.
        reactive: Reactive whose loc is read.
        p: P passed to llama h100 parameters.
        prediction_s: Prediction s passed to wait plot end s.
        force_recompute: Force recompute passed to prefix work.
    """
    fig = Figure(figsize=(14, 8), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(spec.LOADS), 3, squeeze=False)
    llama = spec.llama_h100_parameters(p)
    waits_s = np.geomspace(0.001, _wait_plot_end_s(reactive, prediction_s), 100)
    warmup_time_s = np.maximum(0, waits_s - prediction_s)

    for i, b in enumerate(spec.LOADS):
        load_rows = reactive.loc[reactive["b"] == b]
        long = load_rows.loc[load_rows["long"]]
        median_handle_tokens, median_recompute_tokens = (
            map(int, long[["handle_tokens", "recompute_tokens"]].median()) if not long.empty else (0, 8192)
        )
        reference_source = "Long-resume median" if not long.empty else "Assumed fallback"

        _group = enumerate(
            (
                (f"Qwen3 reference, b={b}", reference_source, p, median_handle_tokens, median_recompute_tokens),
                (f"Qwen3 handle-only, b={b}", "Assumed", p, 8192, 0),
                (f"Llama-3.1-8B / 400G, b={b}\nRoofline extrapolation", "Assumed", llama, 8192, 0),
            )
        )

        for j, (name, source, point, handle_tokens, recompute_tokens) in _group:
            ax = axes[i, j]

            prefix_tokens = max(spec.X_EVAL_TOKENS, handle_tokens + recompute_tokens)
            tail_tokens = prefix_tokens % point.block_tokens
            max_append_tokens = cost.max_append_tokens(point, prefix_tokens)

            title = (
                f"{name}\nAssumed prefix: {prefix_tokens:,} tokens\n"
                f"{source} missing: {handle_tokens:,} covered / {recompute_tokens:,} uncovered"
            )
            ax.set(xscale="log", yscale="log", xlabel="Wait (s)", ylabel="Append (tokens)", title=title)
            if max_append_tokens < 1:
                ax.text(0.5, 0.5, "No feasible append", ha="center", transform=ax.transAxes)
                continue

            min_append_tokens = 10 if max_append_tokens >= 10 else 1
            append_tokens = np.unique(np.geomspace(min_append_tokens, max_append_tokens, 120).round().astype(int))

            miss = cost.prefix_work(point, prefix_tokens, handle_tokens, recompute_tokens)
            # Remove the partial block from the missing suffix, uncovered tokens first.

            warmup = cost.prefix_work(
                point,
                prefix_tokens - tail_tokens,
                max(0, handle_tokens - max(0, tail_tokens - recompute_tokens)),
                max(0, recompute_tokens - tail_tokens),
                force_recompute=force_recompute,
            )

            advantage_s: list[float] = []
            for n_tokens in append_tokens:
                r = cost.Resume(int(n_tokens), prefix_tokens, b, spec.X_EVAL_TOKENS)
                unstaged_s = cost.offload_cost(point, r, miss.total_s, prefix_transfer_s=miss.transfer_s).total_s
                reactive_s = min(cost.inline_cost(point, r).total_s, unstaged_s)
                staged_ready_s = cost.offload_cost(
                    point, r, prefix_transfer_s=warmup.transfer_s, prefill_tail_tokens=tail_tokens
                ).total_s

                advantage_s.append(reactive_s - staged_ready_s)

            exposed_s = np.maximum(0, warmup.total_s - warmup_time_s)
            gain_s = np.maximum(0, np.asarray(advantage_s)[:, None] - exposed_s[None, :])
            gain_s[:, waits_s <= prediction_s] = 0.0
            if not warmup.total_s or prefix_tokens - tail_tokens > point.p_capacity_tokens:
                gain_s.fill(0)

            # Share the plotted range with the density overlay, including a one-token append range.
            wait_edges_s = np.r_[waits_s[0], np.sqrt(waits_s[:-1]) * np.sqrt(waits_s[1:]), waits_s[-1]]
            append_edges_tokens = np.r_[
                append_tokens[0] - 0.5, (append_tokens[:-1] + append_tokens[1:]) / 2, append_tokens[-1] + 0.5
            ]
            image = ax.pcolormesh(wait_edges_s, append_edges_tokens, gain_s * 1000, cmap="Blues")
            fig.colorbar(image, ax=ax, label="Gain (ms)")

            _plot_workload_density(ax, load_rows, wait_edges_s, append_edges_tokens)

    mode = "recompute" if force_recompute else "pull when eligible"
    outside_range = " (at or beyond plotted waits)" if prediction_s >= waits_s[-1] else ""
    fig.suptitle(
        f"F-M4: Best unstaged route versus staged offload ({mode})\n"
        f"Launch delay: {prediction_s:g} s{outside_range}; orange = TraceLab density"
    )
    fig.savefig(out / _WIN_REGION, dpi=150)


def _plot_workload_density(
    ax: Axes, load_rows: pd.DataFrame, wait_edges_s: np.ndarray, append_edges_tokens: np.ndarray
) -> None:
    """Plot the workload density.

    Args:
        ax: Ax whose pcolormesh is read.
        load_rows: Load rows table.
        wait_edges_s: Numeric wait edges s.
        append_edges_tokens: Numeric append edges tokens.
    """
    hist, _, _ = np.histogram2d(
        load_rows["wait_s"], load_rows["append_tokens"], bins=(wait_edges_s, append_edges_tokens)
    )

    if hist.max() > 0:
        _args = (wait_edges_s, append_edges_tokens, np.ma.masked_equal(hist.T, 0))

        _fields = {"alpha": 0.25, "cmap": "Oranges", "norm": LogNorm(vmin=1, vmax=max(2, hist.max()))}

        ax.pcolormesh(*_args, **_fields)

    covered_share = hist.sum() / len(load_rows)
    ax.text(0.02, 0.02, f"{covered_share:.0%} of resumes shown", transform=ax.transAxes, fontsize=8)


def _gap_plot(out: Path, summary: pd.DataFrame, policies: tuple[str, ...], losses: tuple[str, ...]) -> None:
    """Compute the gap plot.

    Args:
        out: Filesystem path of the out.
        summary: Summary whose loc is read.
        policies: Policies passed to reindex.
        losses: Losses walked one loss at a time.
    """
    fig = Figure(figsize=(11, 5), layout="constrained")
    FigureCanvasAgg(fig)
    for b, ax in zip(spec.LOADS, fig.subplots(1, len(spec.LOADS), squeeze=False)[0], strict=True):
        frame = summary.loc[summary["b"] == b].groupby("policy", sort=False)[list(losses)].sum().reindex(policies)
        bottom = np.zeros(len(frame))
        for loss in losses:
            ax.bar(frame.index, frame[loss], bottom=bottom, label=loss.removesuffix("_s"))

            bottom += frame[loss].to_numpy()
        ax.tick_params(axis="x", labelrotation=35)
        ax.set(title=f"b = {b}", ylabel="Total gap (s)")
        ax.legend()

    fig.suptitle("F-M5: Policy gap to free staging on reference windows")
    fig.savefig(out / _POLICY_GAPS, dpi=150)


def _plot_requirement_contours(
    fig: Figure, ax: Axes, base_rate: float, positive_count: int, benefit_s: float, waste_s: float
) -> float | None:
    """Plot feasible fixed-state gains and return any break-even precision.

    A positive mean benefit defines the normalization. Otherwise, show total
    gain in seconds. A break-even point is an upper precision bound when
    staging hurts target positives but helps target negatives.

    Args:
        fig: Fig whose colorbar is read.
        ax: Ax whose text is read.
        base_rate: Base rate as a number.
        positive_count: Positive count as a number.
        benefit_s: Benefit s as a number.
        waste_s: Waste s as a number.

    Returns:
        The break even, or nothing when it is absent.
    """
    if not (isfinite(benefit_s) and isfinite(waste_s)):
        ax.text(0.5, 0.5, "Both target classes are required", ha="center", transform=ax.transAxes)
        return None

    precision = np.linspace(0.01, 1, 100)
    recall = np.linspace(0, 1, 101)
    false_per_true = (1 - precision) / precision
    # The available negatives limit the feasible precision at each recall.
    false_share = base_rate * recall[:, None] * false_per_true[None, :]
    infeasible = false_share > 1 - base_rate + 1e-12

    break_even = None
    if benefit_s > 0:
        gain = recall[:, None] * (1 - false_per_true * waste_s / benefit_s)[None, :]
        feasible_gain = np.ma.masked_where(infeasible, np.maximum(gain, 0))
        levels = np.linspace(0, max(1.0, float(feasible_gain.max())), 11)
        image = ax.contourf(precision, recall, feasible_gain, levels, cmap="Blues")
        label = "Projected net gain / positive-class staging gain"
        break_even = waste_s / (benefit_s + waste_s) if waste_s > 0 else 0.0

        ax.axvline(break_even, label=f"Break-even {break_even:.2f}", ls="--", color="black")
    else:
        gain_s = positive_count * recall[:, None] * (benefit_s - false_per_true * waste_s)[None, :]
        feasible_gain_s = np.ma.masked_where(infeasible, gain_s)
        bound_s = float(np.ma.abs(feasible_gain_s).max()) or 1.0
        levels = np.linspace(-bound_s, bound_s, 11)
        image = ax.contourf(precision, recall, feasible_gain_s, levels, cmap="RdBu")

        label = "Projected net gain (s)"
        if benefit_s < 0 and waste_s < 0:
            # False positives help and true positives hurt: precision is capped for a gain.
            break_even = waste_s / (benefit_s + waste_s)
            max_recall = min(1.0, ((1 - base_rate) / base_rate) * (waste_s / benefit_s))
            ax.axvline(
                break_even, ymax=max_recall, label=f"Break-even {break_even:.2f} (gain below)", ls="--", color="black"
            )

    fig.colorbar(image, ax=ax, label=label)
    return break_even


def _requirement(out: Path, reactive: pd.DataFrame, predictive: pd.DataFrame) -> None:
    """Plot fixed-state gains and overlay the stages executed by replay.

    Args:
        out: Filesystem path of the out.
        reactive: Reactive whose loc is read.
        predictive: Predictive whose loc is read.
    """
    fig = Figure(figsize=(11, 5), layout="constrained")
    FigureCanvasAgg(fig)
    rows = []

    for b, ax in zip(spec.LOADS, fig.subplots(1, len(spec.LOADS), squeeze=False)[0], strict=True):
        frame = reactive.loc[reactive["b"] == b]
        target = frame["predictor_target"]
        base_rate = target.mean()

        # A classifier label does not determine the route or the sign of the gain.
        effect_s = frame["counterfactual_effect_s"]
        benefit_s = effect_s[target].mean()
        waste_s = -effect_s[~target].mean()

        break_even = _plot_requirement_contours(fig, ax, base_rate, int(target.sum()), benefit_s, waste_s)
        if base_rate > 0:
            ax.scatter([base_rate], [1], label="Always-positive classifier", color="orange", clip_on=False)

        pred = predictive.loc[predictive["b"] == b]
        caught = (pred["predictor_target"] & pred["staged"]).sum()
        stages = pred["staged"].sum()
        positives = pred["predictor_target"].sum()
        pi = caught / stages if stages else None
        rho = caught / positives if positives else None

        if pi is not None and rho is not None:
            ax.scatter([pi], [rho], label="Executed stages", color="red", clip_on=False)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="lower right", fontsize=8)
        ax.set(title=f"b = {b}", xlabel="Precision", ylabel="Recall", xlim=(0, 1), ylim=(0, 1))

        rows.append(
            {
                "b": b,
                "p_long": base_rate,
                "mean_gain_s": benefit_s,
                "mean_waste_s": waste_s,
                "break_even_precision": break_even,
                "reference_precision": pi,
                "reference_recall": rho,
            }
        )

    pd.DataFrame(rows).to_csv(out / _REQUIREMENT, index=False)
    fig.suptitle(
        "F-M6: Fixed-state predictor projection (only normalized gains are floored at zero)\n"
        "Uses the mean effect for each label class and assumes the launch snapshot survives."
    )
    fig.savefig(out / _REQUIREMENT_FIGURE, dpi=150)


def write_reports(
    out: Path,
    frame: pd.DataFrame,
    p: cost.Parameters,
    *,
    reference_thresholds: dict[int, int | None],
    policies: tuple[str, ...],
    losses: tuple[str, ...],
    prediction_s: float,
    force_recompute: bool,
) -> None:
    """Write the reference replay CSVs and figures.

    Args:
        out: Existing report directory with validated file destinations.
        frame: Validated replay rows for every reference load and policy.
        p: Serving point used to produce the rows.
        reference_thresholds: Ready-prefix crossings at the reference context,
            keyed by load, with ``None`` for unreachable crossings.
        policies: Policy display order.
        losses: Replay loss columns in the order shown in the figure.
        prediction_s: Nonnegative delay before warm-up can start, in seconds.
        force_recompute: Price report warm-ups without pulling from D.

    """
    frame.to_csv(out / _RESUMES, index=False)
    groups = frame.groupby(["provider", "b", "policy"], sort=False)
    summary = groups[["cost_s", "bound_s", *losses]].sum()
    summary["resumes"] = groups.size()
    summary = summary.reset_index()
    summary.to_csv(out / _SUMMARY, index=False)

    reactive = frame.loc[frame["policy"] == "reactive"]
    _cdf(out, reactive, reference_thresholds, prediction_s)
    _win_region(out, reactive, p, prediction_s, force_recompute)
    _gap_plot(out, summary, policies, losses)
    _requirement(out, reactive, frame.loc[frame["policy"] == "predictive"])
