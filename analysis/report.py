"""Regenerate the benchmark report figures from saved runs and microbenchmarks.

The command reads ``runs/EXPERIMENT`` and the microbenchmark directory. It
runs the paired comparison and the model comparison, then writes each figure
as ``NAME.png`` with a CSV of its plotted values. ``report.md`` lists every
figure or the input it still lacks, so a partial report regenerates. Nothing
is measured here. ``analysis.micro_figures`` draws the microbenchmark figures,
and ``analysis.figures`` holds the shared helpers.

- ``win_region``: staging gain by tool wait and append, predicted and measured.

- ``decode_interference``: decode gap against b, and victim inflation against append.

- ``transfer_time``: transfer time against tokens per direction, with the link bound.

- ``resume_routes``: resume TTFT by route against append.

- ``paired_ratios``: paired geometric-mean ratios with bootstrap intervals.

- ``resume_cdf``: resume-TTFT CDF per policy at b = 16, per workload.

- ``live_staging``: live predictor precision and recall, and unused staging work.

- ``model_fit``: predicted against measured resume TTFT.

- ``slo_attainment``: SLO attainment against load point per policy and k.

Example:
    uv run python -m analysis.report core --micro runs/micro/a100 --out results/core
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis import compare, model_compare  # noqa: E402
from analysis.figures import MARKER, Missing, figure_axes, read_csv, save_figure, show_legend  # noqa: E402
from analysis.metrics import RESUME_KINDS, load_requests  # noqa: E402
from analysis.micro_figures import fig_decode_interference, fig_resume_routes, fig_transfer_time  # noqa: E402
from analysis.plots import DPI, INK_2, LINE_W, POLICY_COLORS, SERIES, plot_cdfs, style_axes  # noqa: E402


def fig_win_region(ctx: dict[str, Any], out: Path) -> Path:
    """Plot predicted and measured staging gain per wait and append bucket.

    Args:
        ctx: Context used by this function.
        out: Out passed to save figure.

    Returns:
        The save figure.

    Raises:
        Missing: No offloaded resumes in the model comparison.
    """
    rows = pd.DataFrame(ctx["model"].get("staging_savings") or [])

    if rows.empty:
        raise Missing("no offloaded resumes in the model comparison")
    fig, (ax,) = figure_axes("Staging gain by tool wait and append", "Append bucket (tokens)", "Gain (s)")
    labels = [f"{w} s / {a}" for w, a in zip(rows["wait_bucket"], rows["append_bucket"], strict=True)]
    x = np.arange(len(rows))

    ax.bar(x - 0.2, rows["predicted_saving_s"].fillna(0), 0.38, color=SERIES[0], label="Predicted")
    ax.bar(x + 0.2, rows["measured_saving_s"].fillna(0), 0.38, color=SERIES[1], label="Measured (paired)")
    ax.set_xticks(x, labels, rotation=60, ha="right", fontsize=7)
    show_legend(ax)

    return save_figure(fig, out, rows)


def fig_paired_ratios(ctx: dict[str, Any], out: Path) -> Path:
    """Plot paired geometric-mean resume-TTFT ratios with 95% cluster-bootstrap intervals.

    Args:
        ctx: Context used by this function.
        out: Out passed to save figure.

    Returns:
        The save figure.

    Raises:
        Missing: No paired comparisons.
    """
    rows = []

    for c in ctx["compare"]["comparisons"]:
        stat = c["resume_ttft_s"]
        ci = (stat.get("ci95") or {}).get("geomean_ratio")
        if stat.get("geomean_ratio") is None or ci is None:
            continue

        rows.append(
            {
                "label": f"{c['workload']} {c['load_point']}: {c['policy']} / {c['reference']}",
                "policy": c["policy"],
                "ratio": stat["geomean_ratio"],
                "lo": ci[0],
                "hi": ci[1],
                "n_pairs": stat["n_pairs"],
            }
        )

    if not rows:
        raise Missing("no paired comparisons")
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(df) + 1.5), dpi=DPI)
    style_axes(ax, "Paired resume-TTFT ratio (95% CI)", "Geometric mean ratio", "")
    ax.set_ylim(-0.5, len(df) - 0.5)
    y = np.arange(len(df))

    for i, r in enumerate(df.to_dict("records")):
        color = POLICY_COLORS.get(r["policy"], SERIES[0])
        ax.plot([r["lo"], r["hi"]], [i, i], color=color, lw=LINE_W)
        ax.plot([r["ratio"]], [i], "o", ms=MARKER, color=color)

    ax.axvline(1.0, color=INK_2, lw=0.8)
    ax.set_yticks(y, df["label"], fontsize=7)
    ax.set_xscale("log")

    return save_figure(fig, out, df)


def fig_resume_cdf(ctx: dict[str, Any], out: Path) -> Path:
    """Plot resume-TTFT CDF per policy at the b = 16 load point, one file per workload.

    Args:
        ctx: Context used by this function.
        out: Out whose with name is read.

    Returns:
        The made.

    Raises:
        Missing: No successful runs at load point.
    """
    runs = [r for r in ctx["runs"] if r.ok and r.load_point == ctx["load_point"]]

    if not runs:
        raise Missing(f"no successful runs at load point {ctx['load_point']}")
    made = None
    tables = []

    for workload in sorted({r.workload for r in runs}):
        series = []
        for policy in POLICY_COLORS:
            values = []
            for r in runs:
                if r.workload == workload and r.policy == policy:
                    df = load_requests(r.run_dir)
                    values += df[df["ok"] & df["request_kind"].isin(RESUME_KINDS)]["resume_ttft_s"].dropna().tolist()

            if values:
                series.append((policy, np.asarray(values)))
                tables.append(pd.DataFrame({"workload": workload, "policy": policy, "resume_ttft_s": values}))
        path = out.with_name(f"{out.stem}_{workload}.png")
        made = (
            plot_cdfs(series, f"Resume TTFT, {workload}, {ctx['load_point']}", "Seconds (log scale)", path, logx=True)
            or made
        )

    if made is None:
        raise Missing("no resume measurements")
    pd.concat(tables).to_csv(out.with_suffix(".csv"), index=False)

    return made


def fig_live_staging(ctx: dict[str, Any], out: Path) -> Path:
    """Plot live predictor precision and recall, unused compute and transfer per workload.

    Args:
        ctx: Context used by this function.
        out: Out passed to save figure.

    Returns:
        The save figure.

    Raises:
        Missing: No staging-policy runs.
    """
    rows = []

    for r in ctx["runs"]:
        if not r.ok:
            continue
        live = (r.summary.get("predictor_live") or {}).get("overall") or {}
        staging = r.summary.get("staging") or {}

        rows.append(
            {
                "workload": r.workload,
                "policy": r.policy,
                "seed": r.seed,
                "precision": live.get("precision"),
                "recall": live.get("recall"),
                "wasted_compute_tokens": staging.get("wasted_compute_tokens"),
                "wasted_transfer_tokens": staging.get("wasted_transfer_tokens"),
            }
        )

    df = pd.DataFrame(rows)
    df = df[df["policy"].isin(["predictive", "stage_always", "oracle"])] if not df.empty else df

    if df.empty:
        raise Missing("no staging-policy runs")
    fig, (left, right) = figure_axes("Live staging decisions", "", "", ncols=2)

    for i, (policy, g) in enumerate(df.groupby("policy")):
        color = POLICY_COLORS.get(policy, SERIES[i])
        left.plot(g["recall"], g["precision"], "o", ms=MARKER + 2, color=color, label=policy)
        right.bar(i, g["wasted_compute_tokens"].mean(), color=color, label=policy)

    left.set_xlabel("Recall")
    left.set_ylabel("Precision")
    left.set_ylim(0, 1.02)
    left.set_xlim(0, 1.02)

    right.set_ylabel("Unused compute tokens per run")
    right.set_xticks([])
    show_legend(left)
    show_legend(right)

    return save_figure(fig, out, df)


def fig_model_fit(ctx: dict[str, Any], out: Path) -> Path:
    """Plot predicted against measured resume TTFT, colored by policy.

    Args:
        ctx: Context used by this function.
        out: Out passed to save figure.

    Returns:
        The save figure.

    Raises:
        Missing: No priced resumes.
    """
    df = read_csv(ctx["exp_dir"] / "analysis" / "per_resume.csv").dropna(subset=["predicted_s", "measured_s"])

    if df.empty:
        raise Missing("no priced resumes")
    fig, (ax,) = figure_axes(
        f"Predicted vs measured resume TTFT ({ctx['model']['parameters']})", "Measured (s)", "Predicted (s)"
    )

    for policy, g in df.groupby("policy"):
        _args = (g["measured_s"], g["predicted_s"], "o")

        _fields = {"ms": 3, "alpha": 0.6, "color": POLICY_COLORS.get(policy, SERIES[0]), "label": policy}

        ax.plot(*_args, **_fields)

    lo, hi = df[["measured_s", "predicted_s"]].min().min(), df[["measured_s", "predicted_s"]].max().max()
    ax.plot([lo, hi], [lo, hi], color=INK_2, lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    show_legend(ax)

    return save_figure(fig, out, df)


def fig_slo_attainment(ctx: dict[str, Any], out: Path) -> Path:
    """Plot SLO attainment vs load point per policy, one panel per k.

    Args:
        ctx: Context used by this function.
        out: Out passed to save figure.

    Returns:
        The save figure.

    Raises:
        Missing: No SLO attainment rows.
    """
    df = read_csv(ctx["exp_dir"] / "analysis" / "slo.csv")
    if df.empty:
        raise Missing("no SLO attainment rows")
    ks = sorted(df["k"].unique())
    fig, axes = figure_axes("SLO attainment", "Load point", "Attainment", ncols=len(ks))
    for ax, k in zip(axes, ks, strict=True):
        ax.set_title(f"k = {k:g}", loc="left", fontsize=10)
        sub = df[df["k"] == k].groupby(["policy", "load_point"])["attainment"].mean().reset_index()

        for policy, g in sub.groupby("policy"):
            _args_2 = (g["load_point"], g["attainment"])

            _fields_2 = {"marker": "o", "ms": MARKER, "lw": LINE_W}

            _fields_2.update({"color": POLICY_COLORS.get(policy, SERIES[0]), "label": policy})

            ax.plot(*_args_2, **_fields_2)

        ax.set_ylim(0, 1.02)
        show_legend(ax)
    return save_figure(fig, out, df)


FIGURES: dict[str, Callable[[dict[str, Any], Path], Path]] = {
    "win_region": fig_win_region,
    "decode_interference": fig_decode_interference,
    "transfer_time": fig_transfer_time,
    "resume_routes": fig_resume_routes,
    "paired_ratios": fig_paired_ratios,
    "resume_cdf": fig_resume_cdf,
    "live_staging": fig_live_staging,
    "model_fit": fig_model_fit,
    "slo_attainment": fig_slo_attainment,
}


def build_report(
    experiment: str, runs_root: Path, micro: Path, out: Path, params: Path | None, load_point: str = "b16"
) -> dict[str, str]:
    """Regenerate every available figure and return each figure's path or missing input.

    Args:
        experiment: Experiment text.
        runs_root: Filesystem path of the runs root.
        micro: Micro passed to model compare.
        out: Out whose mkdir is read.
        params: Parameters passed to model compare.
        load_point: Load point text.

    Returns:
        The status.
    """
    exp_dir = runs_root / experiment
    runs = compare.load_runs(exp_dir) if exp_dir.exists() else []
    analysis_dir = exp_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    compared = compare.compare_runs(runs)

    (analysis_dir / "compare.json").write_text(json.dumps(compared, indent=2, default=float) + "\n")
    cutoff = next(
        (r.summary.get("resume_ttft_by_bucket", {}) or {} for r in runs if r.summary.get("resume_ttft_by_bucket")), {}
    ).get("cutoff_tokens")
    pd.DataFrame(compare.slo_attainment(runs, cutoff)).to_csv(analysis_dir / "slo.csv", index=False)
    modeled = model_compare.model_compare(exp_dir, params, micro)

    (analysis_dir / "model_compare.json").write_text(json.dumps(modeled, indent=2, default=float) + "\n")

    ctx = {
        "runs": runs,
        "compare": compared,
        "model": modeled,
        "micro": micro,
        "exp_dir": exp_dir,
        "load_point": load_point,
    }

    status: dict[str, str] = {}
    for name, fn in FIGURES.items():
        try:
            status[name] = str(fn(ctx, out / f"{name}.png"))
        except Missing as exc:
            status[name] = f"missing: {exc}"
        except (KeyError, ValueError) as exc:
            status[name] = f"missing: {type(exc).__name__}: {exc}"

    lines = [
        f"# {experiment} report",
        "",
        f"Runs: {len(runs)} ({sum(r.ok for r in runs)} ok). "
        f"Comparisons: {len(compared['comparisons'])}. Lost pairs: {len(compared['lost_pairs'])}.",
        f"Model parameters: {modeled['parameters']}.",
        "",
        "| Figure | Output |",
        "|---|---|",
    ]

    lines += [f"| {k} | {Path(v).name if not v.startswith('missing') else v} |" for k, v in status.items()]
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text("\n".join(lines) + "\n")
    for name in ("compare.json", "model_compare.json", "slo.csv"):
        (out / name).write_bytes((analysis_dir / name).read_bytes())
    return status


def main(argv: list[str] | None = None) -> int:
    """Regenerate the report for one experiment.

    Args:
        argv: Command-line arguments passed to parse arguments.

    Returns:
        Zero.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment")
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--micro", type=Path, default=Path("runs/micro/a100"))
    parser.add_argument("--params", type=Path, default=Path("runs/model/params_a100.yaml"))

    parser.add_argument("--out", type=Path, default=None, help="default results/EXPERIMENT")
    parser.add_argument("--load-point", default="b16")
    args = parser.parse_args(argv)
    out = args.out or Path("results") / args.experiment
    status = build_report(args.experiment, args.runs_root, args.micro, out, args.params, args.load_point)

    for name, value in status.items():
        print(f"{name}: {value}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
