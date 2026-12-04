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
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure

from analysis.model import cost, spec
from analysis.model.solver import exact_thresholds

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


def _cdf(out: Path, reactive: pd.DataFrame, tables: dict[int, int | None], prediction_s: float) -> None:
    fig = Figure(figsize=(11, 6), layout="constrained")
    FigureCanvasAgg(fig)
    appends_ax, waits_ax = fig.subplots(1, 2)

    for provider, rows in reactive.loc[reactive["b"] == spec.LOADS[0]].groupby("provider"):
        append_tokens = np.sort(rows["append_tokens"])
        waits_s = np.sort(rows["wait_s"])
        appends_ax.step(
            append_tokens, np.arange(1, len(append_tokens) + 1) / len(append_tokens), label=f"{provider} resumes"
        )
        appends_ax.step(
            append_tokens, np.cumsum(append_tokens) / sum(append_tokens), ls=":", label=f"{provider} tokens"
        )
        waits_ax.step(waits_s, np.arange(1, len(waits_s) + 1) / len(waits_s), label=provider)

    for (b, threshold_tokens), linestyle in zip(tables.items(), ("--", ":"), strict=True):
        if threshold_tokens is not None:
            appends_ax.axvline(threshold_tokens, ls=linestyle, label=f"$L^*_0$, b={b}")
        long = reactive.loc[(reactive["b"] == b) & reactive["long"]]
        if not long.empty:
            refresh_s = long["missing_s"].median()
            waits_ax.axvline(prediction_s + refresh_s, ls=linestyle, label=f"Prediction + median refresh, b={b}")

    appends_ax.set(xscale="log", xlabel="Net append (tokens)", ylabel="Cumulative share", title="Appends")
    waits_ax.set(xscale="symlog", xlabel="Tool wall wait (s)", title="Waits")
    waits_ax.set_xlim(left=0)
    for ax in (appends_ax, waits_ax):
        ax.legend(fontsize=8)
    fig.suptitle("F-M1: TraceLab reference windows within the context limit")
    fig.savefig(out / _WORKLOAD, dpi=150)


def _win_region(
    out: Path, reactive: pd.DataFrame, p: cost.Parameters, prediction_s: float, force_recompute: bool
) -> None:
    fig = Figure(figsize=(14, 8), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(spec.LOADS), 3, squeeze=False)
    llama = spec.llama_h100_parameters(p)

    for i, b in enumerate(spec.LOADS):
        load_rows = reactive.loc[reactive["b"] == b]
        long = load_rows.loc[load_rows["long"]]
        median_handle_tokens, median_recompute_tokens = (
            map(int, long[["handle_tokens", "recompute_tokens"]].median()) if not long.empty else (0, 8192)
        )
        for j, (name, point, handle_tokens, recompute_tokens) in enumerate(
            (
                ("Qwen3 reference median", p, median_handle_tokens, median_recompute_tokens),
                ("Qwen3 handle-only", p, 8192, 0),
                ("Llama-3.1-8B / 400G", llama, 8192, 0),
            )
        ):
            ax = axes[i, j]
            prefix_tokens = max(spec.X_EVAL_TOKENS, handle_tokens + recompute_tokens)
            append_tokens = np.geomspace(10, point.context_limit_tokens - prefix_tokens, 120).astype(int)
            waits_s = np.geomspace(0.001, max(30.0, prediction_s * 2), 100)
            miss = cost.prefix_work(point, prefix_tokens, handle_tokens, recompute_tokens)
            warmup = cost.prefix_work(
                point, prefix_tokens, handle_tokens, recompute_tokens, force_recompute=force_recompute
            )

            advantage_s = []
            for n_tokens in append_tokens:
                r = cost.Resume(int(n_tokens), prefix_tokens, b, spec.X_EVAL_TOKENS)
                unstaged_s = cost.offload_cost(point, r, miss.total_s, prefix_transfer_s=miss.transfer_s).total_s
                reactive_s = min(cost.inline_cost(point, r).total_s, unstaged_s)
                staged_ready_s = cost.offload_cost(point, r, prefix_transfer_s=warmup.transfer_s).total_s
                advantage_s.append(reactive_s - staged_ready_s)

            exposed_s = (
                np.maximum(0, prediction_s + warmup.total_s - waits_s) if warmup.total_s else np.zeros_like(waits_s)
            )
            gain_s = np.maximum(0, np.asarray(advantage_s)[:, None] - exposed_s[None, :])
            gain_s[:, waits_s <= prediction_s] = 0.0
            image = ax.pcolormesh(waits_s, append_tokens, gain_s * 1000, cmap="Blues", shading="auto")
            fig.colorbar(image, ax=ax, label="Gain (ms)")

            append_edges_tokens = np.unique(append_tokens)
            hist, _, _ = np.histogram2d(
                load_rows["wait_s"], load_rows["append_tokens"], bins=(waits_s, append_edges_tokens)
            )
            if hist.max() > 0:
                ax.pcolormesh(
                    waits_s,
                    append_edges_tokens,
                    np.ma.masked_equal(hist.T, 0),
                    alpha=0.25,
                    cmap="Oranges",
                    norm=LogNorm(vmin=1, vmax=max(2, hist.max())),
                )
            ax.set(
                xscale="log",
                yscale="log",
                xlabel="Wait (s)",
                ylabel="Append (tokens)",
                title=f"{name}, b={b}\nmissing: {handle_tokens:,} covered / {recompute_tokens:,} uncovered",
            )

    mode = "recompute" if force_recompute else "pull when eligible"
    fig.suptitle(f"F-M4: Best unstaged route versus staged offload ({mode}); orange = TraceLab density")
    fig.savefig(out / _WIN_REGION, dpi=150)


def _gap_plot(out: Path, summary: pd.DataFrame, policies: tuple[str, ...], losses: tuple[str, ...]) -> None:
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


def _requirement(out: Path, reactive: pd.DataFrame, predictive: pd.DataFrame) -> None:
    """Plot fixed-work projections and overlay the separately replayed predictor."""
    fig = Figure(figsize=(11, 5), layout="constrained")
    FigureCanvasAgg(fig)
    rows = []

    for b, ax in zip(spec.LOADS, fig.subplots(1, len(spec.LOADS), squeeze=False)[0], strict=True):
        frame = reactive.loc[reactive["b"] == b]
        target = frame["predictor_target"]
        base_rate = target.mean()

        # Both expectations use the reactive timeline. Neither substitutes predictive policy state.
        benefit_s = frame.loc[target, "counterfactual_gain_s"].mean()
        waste_s = frame.loc[~target, "counterfactual_waste_s"].mean()
        pi_min = None
        if isfinite(benefit_s) and benefit_s > 0 and isfinite(waste_s):
            pi_min = waste_s / (benefit_s + waste_s)
            precision = np.linspace(0.01, 1, 100)
            recall = np.linspace(0, 1, 101)
            closed = recall[:, None] * (1 - (1 - precision) / precision * waste_s / benefit_s)[None, :]
            image = ax.contourf(precision, recall, np.maximum(closed, 0), np.linspace(0, 1, 11), cmap="Blues")
            fig.colorbar(image, ax=ax, label="Projected net gain / long-resume staging gain")
            ax.axvline(pi_min, label=f"Break-even {pi_min:.2f}", ls="--", color="black")
        else:
            reason = (
                "No positive mean staging gain"
                if isfinite(benefit_s) and isfinite(waste_s)
                else "Insufficient long/short reference data"
            )
            ax.text(0.5, 0.5, reason, ha="center", transform=ax.transAxes)
        ax.scatter([base_rate], [1], label="Always-positive classifier", color="orange", clip_on=False)

        pred = predictive.loc[predictive["b"] == b]
        caught = (pred["predictor_target"] & pred["staged"]).sum()
        pi = caught / pred["staged"].sum() if pred["staged"].any() else 0.0
        rho = caught / pred["predictor_target"].sum() if pred["predictor_target"].any() else 0.0
        ax.scatter([pi], [rho], label="Replayed predictor", color="red", clip_on=False)
        ax.legend(loc="lower right", fontsize=8)
        ax.set(title=f"b = {b}", xlabel="Precision", ylabel="Recall", xlim=(0, 1), ylim=(0, 1))

        rows.append(
            {
                "b": b,
                "p_long": base_rate,
                "mean_gain_s": benefit_s,
                "mean_waste_s": waste_s,
                "break_even_precision": pi_min,
                "reference_precision": pi,
                "reference_recall": rho,
            }
        )

    pd.DataFrame(rows).to_csv(out / _REQUIREMENT, index=False)
    fig.suptitle(
        "F-M6: Fixed-work predictor projection (negative gains shown as zero)\n"
        "Assumes the launch snapshot survives; ignores eviction and handle loss caused by staging."
    )
    fig.savefig(out / _REQUIREMENT_FIGURE, dpi=150)


def write_reports(
    out: Path,
    frame: pd.DataFrame,
    p: cost.Parameters,
    *,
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
        policies: Policy display order.
        losses: Replay loss columns in the order shown in the figure.
        prediction_s: Nonnegative delay before warm-up can start, in seconds.
        force_recompute: Price report warm-ups without pulling from D.

    Raises:
        OSError: If a report cannot be written.
    """
    frame.to_csv(out / _RESUMES, index=False)
    groups = frame.groupby(["provider", "b", "policy"], sort=False)
    summary = groups[["cost_s", "bound_s", *losses]].sum()
    summary["resumes"] = groups.size()
    summary = summary.reset_index()
    summary.to_csv(out / _SUMMARY, index=False)

    reactive = frame.loc[frame["policy"] == "reactive"]
    thresholds = {b: exact_thresholds(p, b, spec.X_EVAL_TOKENS, spec.X_EVAL_TOKENS, [0.0])[0] for b in spec.LOADS}
    _cdf(out, reactive, thresholds, prediction_s)
    _win_region(out, reactive, p, prediction_s, force_recompute)
    _gap_plot(out, summary, policies, losses)
    _requirement(out, reactive, frame.loc[frame["policy"] == "predictive"])
