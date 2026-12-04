"""Own reference session replay, the free-staging bound and policy-gap figures.

Replay interleaves windows on a modeled clock and tracks P cache retention and
D handle validity separately per policy. The spec replay uses zero P queueing;
TraceLab's native token accounting and wall waits are reference proxies only.

``python -m analysis.model.gap --tracelab runs/model/syfi_coding_trace.jsonl.gz``
"""

from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from heapq import heappop, heappush
from itertools import count
from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure

from analysis.model import cost, spec
from analysis.model.thresholds import exact_thresholds
from analysis.model.tracelab import ReplayWindow, ToolResume, read_tracelab

POLICIES = ("upstream_offload", "decode_inline", "reactive", "stage_always", "predictive", "oracle")
LOSSES = ("misroute_s", "exposed_s", "wasted_s", "queue_s")


class _PrefixCache:
    def __init__(self, p: cost.Parameters) -> None:
        self._block_tokens = p.block_tokens
        self._capacity_tokens = p.p_capacity_tokens
        self._used_tokens = 0
        self._entries: OrderedDict[int, int] = OrderedDict()

    def get(self, session: int, *, touch: bool = False) -> int:
        if touch and session in self._entries:
            self._entries.move_to_end(session)
        return self._entries.get(session, 0)

    def put(self, session: int, prefix_tokens: int) -> None:
        aligned = prefix_tokens // self._block_tokens * self._block_tokens
        aligned = max(aligned, self.get(session))
        if not 0 < aligned <= self._capacity_tokens:
            return
        self._used_tokens += aligned - self._entries.pop(session, 0)
        self._entries[session] = aligned
        while self._used_tokens > self._capacity_tokens:
            _, evicted_tokens = self._entries.popitem(last=False)
            self._used_tokens -= evicted_tokens


@dataclass
class _Handle:
    tokens: int = 0
    expiry_s: float = 0.0


@dataclass
class _Stage:
    work: cost.PrefixWork
    finish_s: float
    ready: bool = False


class _History:
    def __init__(self, threshold_tokens: int) -> None:
        self._threshold_tokens = threshold_tokens
        self._global: deque[tuple[int, float]] = deque(maxlen=256)
        self._by_tool: dict[str, deque[tuple[int, float]]] = defaultdict(lambda: deque(maxlen=256))

    def decide(self, tools: tuple[str, ...], stage_s: float, prediction_s: float, waste_s: float) -> bool:
        if len(self._global) <= 20 or stage_s <= 0:
            return False
        candidates = [self._by_tool[tool] if len(self._by_tool[tool]) > 20 else self._global for tool in tools]
        history = max(candidates, key=self._probability)
        probability = self._probability(history)
        benefit = sum(min(stage_s, max(0, wait_s - prediction_s)) for _, wait_s in history) / len(history)
        return probability * benefit > (1 - probability) * waste_s

    def _probability(self, history: deque[tuple[int, float]]) -> float:
        return sum(n >= self._threshold_tokens for n, _ in history) / len(history)

    def observe(self, resume: ToolResume) -> None:
        observation = (resume.append_tokens, resume.wait_s)
        self._global.append(observation)
        if len(resume.tools) == 1:
            self._by_tool[resume.tools[0]].append(observation)


class _Replay:
    def __init__(self, p: cost.Parameters, b: int, policy: str, prediction_s: float, force_recompute: bool) -> None:
        self.p = p
        self.b = b
        self.policy = policy
        self.prediction_s = prediction_s
        self.force_recompute = force_recompute
        self.cache = _PrefixCache(p)
        self.handles: dict[int, _Handle] = {}
        self.pending: list[tuple[float, int, Callable[[float], None]]] = []
        self.order = count()
        self.rows: list[dict[str, int | float | str | bool]] = []
        self.cw = cost.waste_coefficients(
            b, spec.SPEC_WASTE_SLOWDOWN, spec.SPEC_LINK_UTILIZATION, spec.SPEC_UTILIZATION, spec.SPEC_SERVICE_CV
        )
        self.history: dict[str, _History] = {}
        (self.threshold_tokens,) = exact_thresholds(p, b, spec.X_EVAL_TOKENS, spec.X_EVAL_TOKENS, [0.0])

    def schedule(self, time_s: float, event: Callable[[float], None]) -> None:
        heappush(self.pending, (time_s, next(self.order), event))

    def missing(self, session: int, prefix_tokens: int, now_s: float) -> tuple[int, int]:
        h = min(prefix_tokens, self.cache.get(session))
        handle = self.handles.get(session)
        g = handle.tokens if handle and now_s < handle.expiry_s else 0
        return max(0, g - h), prefix_tokens - max(h, g)

    def tool_call(self, window: ReplayWindow, session: int, index: int, now_s: float) -> None:
        turn = window.resumes[index]
        r = cost.Resume(turn.append_tokens, turn.prefix_tokens, self.b, spec.X_EVAL_TOKENS)
        inline = cost.inline_cost(self.p, r)
        ready = cost.offload_cost(self.p, r)
        long = ready.total_s <= inline.total_s
        stage: _Stage | None = None
        returns_s = now_s + turn.wait_s
        if window.provider not in self.history:
            self.history[window.provider] = _History(self.threshold_tokens)
        history = self.history[window.provider]

        def finish_stage(_: float) -> None:
            assert stage is not None
            self.cache.put(session, turn.prefix_tokens)
            stage.ready = True

        def start_stage(at_s: float) -> None:
            nonlocal stage
            if at_s >= returns_s:
                return
            h, m = self.missing(session, turn.prefix_tokens, at_s)
            work = cost.prefix_work(self.p, turn.prefix_tokens, h, m, force_recompute=self.force_recompute)
            if not work.total_s:
                return
            waste = cost.staging_waste_s(work, *self.cw)
            want = (
                self.policy == "stage_always"
                or (self.policy == "predictive" and history.decide(turn.tools, work.total_s, self.prediction_s, waste))
                or (self.policy == "oracle" and long)
            )
            if not want:
                return
            if work.pulled_tokens:
                self.handles.pop(session, None)
            self.cache.get(session, touch=True)
            stage = _Stage(work, at_s + work.total_s)
            self.schedule(stage.finish_s, finish_stage)

        def resume(at_s: float) -> None:
            h, m = self.missing(session, turn.prefix_tokens, at_s)
            miss = cost.prefix_work(self.p, turn.prefix_tokens, h, m)
            unstaged = cost.offload_cost(self.p, r, miss.total_s, prefix_transfer_s=miss.transfer_s)
            aligned = turn.prefix_tokens // self.p.block_tokens * self.p.block_tokens
            reusable = stage is not None and (
                self.cache.get(session) >= aligned if stage.ready else aligned <= self.p.p_capacity_tokens
            )
            used = bool(long and reusable)
            offload = self.policy == "upstream_offload" or (
                self.policy != "decode_inline" and (used or unstaged.total_s <= inline.total_s)
            )
            extra_s = wasted_s = 0.0
            if used and stage is not None:
                extra_s = max(0.0, stage.finish_s - at_s)
                chosen = cost.offload_cost(self.p, r, extra_s, prefix_transfer_s=stage.work.transfer_s)
            elif offload:
                extra_s = miss.total_s
                chosen = unstaged
                if miss.pulled_tokens:
                    self.handles.pop(session, None)
            else:
                chosen = inline
            if stage is not None and not used:
                wasted_s = cost.staging_waste_s(stage.work, *self.cw)
            if offload:
                self.cache.get(session, touch=True)

            # 01_math_model.md sections 5–6: Compare each route with the common zero-queue envelope.
            base_offload = ready.total_s - self.p.queue_s
            base = min(inline.total_s, base_offload)
            misroute_s = (base_offload if offload else inline.total_s) - base
            exposed_s = chosen.total_s - ready.total_s if offload else 0.0
            if self.policy == "reactive":
                warmup = cost.prefix_work(self.p, turn.prefix_tokens, h, m, force_recompute=self.force_recompute)
                gain_s = (
                    min(inline.total_s, unstaged.total_s)
                    - cost.offload_cost(
                        self.p,
                        r,
                        cost.staging_exposure_s(warmup, turn.wait_s, self.prediction_s),
                        prefix_transfer_s=warmup.transfer_s,
                    ).total_s
                )
                waste_s = cost.staging_waste_s(warmup, *self.cw)
            else:
                gain_s = waste_s = 0.0
            self.rows.append(
                {
                    "provider": window.provider,
                    "b": self.b,
                    "policy": self.policy,
                    "window": session,
                    "turn": index,
                    "append_tokens": turn.append_tokens,
                    "prefix_tokens": turn.prefix_tokens,
                    "wait_s": turn.wait_s,
                    "handle_tokens": h,
                    "recompute_tokens": m,
                    "missing_s": miss.total_s,
                    "long": long,
                    "staged": stage is not None,
                    "staged_used": used,
                    "offload": offload,
                    "resume_s": chosen.resume_s,
                    "victim_s": chosen.victim_s,
                    "cost_s": chosen.total_s + wasted_s,
                    "bound_s": base,
                    "misroute_s": misroute_s,
                    "exposed_s": exposed_s,
                    "wasted_s": wasted_s,
                    "queue_s": self.p.queue_s if offload else 0.0,
                    "counterfactual_gain_s": gain_s,
                    "counterfactual_waste_s": waste_s,
                }
            )
            if self.policy == "predictive":
                history.observe(turn)

            prompt_tokens = turn.prefix_tokens + turn.append_tokens
            end_tokens = prompt_tokens + turn.output_tokens
            response_s = at_s + chosen.resume_s
            decode = cost.decode_s(self.p, cost.Resume(0, end_tokens, self.b, spec.X_EVAL_TOKENS))
            done_s = response_s + max(0, turn.output_tokens - 1) * decode

            def finish(_: float) -> None:
                if offload:
                    self.handles[session] = _Handle(end_tokens, done_s + spec.SPEC_HANDLE_TTL_S)
                if index + 1 < len(window.resumes):
                    self.tool_call(window, session, index + 1, done_s)
                else:
                    self.handles.pop(session, None)

            if offload:
                self.schedule(response_s, lambda _: self.cache.put(session, prompt_tokens))
            self.schedule(done_s, finish)

        if self.policy in ("stage_always", "predictive", "oracle"):
            self.schedule(now_s + self.prediction_s, start_stage)
        self.schedule(returns_s, resume)


def replay(
    p: cost.Parameters,
    windows: tuple[ReplayWindow, ...],
    b: int,
    policy: str,
    *,
    prediction_s: float = 0.0,
    force_recompute: bool = False,
) -> pd.DataFrame:
    """Replay append-only windows and return one cost and loss breakdown per resume.

    Windows start at their reference timestamps; subsequent turns use modeled
    TTFT, decode time and recorded waits. Invalid windows, policies, or launch
    delays raise ``ValueError``. The bound never includes a prefix refresh,
    staging waste or queueing.
    """
    if policy not in POLICIES or not isfinite(prediction_s) or prediction_s < 0:
        raise ValueError("invalid policy or prediction delay")
    if not windows:
        raise ValueError("replay needs at least one window")
    for window in windows:
        if not window.resumes or not isfinite(window.start_s):
            raise ValueError("replay windows need a finite start and nonempty resumes")
        previous_end = window.resumes[0].prefix_tokens
        for turn in window.resumes:
            end = turn.prefix_tokens + turn.append_tokens + turn.output_tokens
            if (
                turn.prefix_tokens != previous_end
                or turn.append_tokens <= 0
                or turn.output_tokens < 0
                or end > p.context_limit_tokens
                or not isfinite(turn.wait_s)
                or turn.wait_s < 0
                or not turn.tools
            ):
                raise ValueError("expected contiguous context-fitting tool resumes with finite nonnegative waits")
            previous_end = end

    engine = _Replay(p, b, policy, prediction_s, force_recompute)
    origin_s = min(w.start_s for w in windows)
    for session, window in enumerate(windows):
        engine.schedule(window.start_s - origin_s, partial(engine.tool_call, window, session, 0))
    while engine.pending:
        time_s, _, event = heappop(engine.pending)
        event(time_s)
    return pd.DataFrame(engine.rows)


def _cdf(out: Path, reactive: pd.DataFrame, tables: dict[int, int], prediction_s: float) -> None:
    fig = Figure(figsize=(11, 6), layout="constrained")
    FigureCanvasAgg(fig)
    a, w = fig.subplots(1, 2)
    for provider, rows in reactive.loc[reactive["b"] == spec.LOADS[0]].groupby("provider"):
        n = np.sort(rows["append_tokens"])
        waits = np.sort(rows["wait_s"])
        a.step(n, np.arange(1, len(n) + 1) / len(n), label=f"{provider} resumes")
        a.step(n, np.cumsum(n) / sum(n), ls=":", label=f"{provider} tokens")
        w.step(waits, np.arange(1, len(waits) + 1) / len(waits), label=provider)
    for b, threshold in tables.items():
        a.axvline(threshold, ls="--", label=f"$L^*_0$, b={b}")
        long = reactive.loc[(reactive["b"] == b) & reactive["long"]]
        if not long.empty:
            refresh = long["missing_s"].median()
            w.axvline(prediction_s + refresh, ls="--", label=f"Prediction + median refresh, b={b}")
    a.set(xscale="log", xlabel="Net append (tokens)", ylabel="Cumulative share", title="Appends")
    w.set(xscale="symlog", xlabel="Tool wall wait (s)", title="Waits")
    for ax in (a, w):
        ax.legend(fontsize=8)
    fig.suptitle("F-M1 · TraceLab context-fitting reference windows")
    fig.savefig(out / "F-M1_workload.png", dpi=150)


def _win_region(
    out: Path, reactive: pd.DataFrame, p: cost.Parameters, prediction_s: float, force_recompute: bool
) -> None:
    fig = Figure(figsize=(14, 8), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(spec.LOADS), 3, squeeze=False)
    llama = spec.comparison_points()["Llama-3.1-8B / H100"]
    for i, b in enumerate(spec.LOADS):
        load_rows = reactive.loc[reactive["b"] == b]
        long = load_rows.loc[load_rows["long"]]
        h, m = map(int, long[["handle_tokens", "recompute_tokens"]].median()) if not long.empty else (0, 8192)
        for j, (name, point, h_tokens, m_tokens) in enumerate(
            (
                ("Qwen3 reference median", p, h, m),
                ("Qwen3 pull-only", p, 8192, 0),
                ("Llama-3.1-8B / 400G", llama, 8192, 0),
            )
        ):
            ax = axes[i, j]
            x = max(spec.X_EVAL_TOKENS, h_tokens + m_tokens)
            append = np.geomspace(10, point.context_limit_tokens - x, 120).astype(int)
            wait = np.geomspace(0.001, max(30.0, prediction_s * 2), 100)
            miss = cost.prefix_work(point, x, h_tokens, m_tokens)
            warmup = cost.prefix_work(point, x, h_tokens, m_tokens, force_recompute=force_recompute)
            advantage = []
            for n in append:
                r = cost.Resume(int(n), x, b, spec.X_EVAL_TOKENS)
                ready_s = cost.offload_cost(point, r).total_s
                reactive_s = min(cost.inline_cost(point, r).total_s, ready_s + miss.total_s)
                advantage.append(reactive_s - ready_s)
            exposed_s = np.maximum(0, prediction_s + warmup.total_s - wait) if warmup.total_s else np.zeros_like(wait)
            gain = np.maximum(0, np.asarray(advantage)[:, None] - exposed_s[None, :])
            gain[:, wait <= prediction_s] = 0.0
            image = ax.pcolormesh(wait, append, gain * 1000, cmap="Blues", shading="auto")
            fig.colorbar(image, ax=ax, label="Gain (ms)")
            hist, _, _ = np.histogram2d(load_rows["wait_s"], load_rows["append_tokens"], bins=(wait, np.unique(append)))
            if hist.max() > 0:
                ax.pcolormesh(
                    wait,
                    np.unique(append),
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
                title=f"{name}, b={b}\nmissing: {h_tokens:,} pulled / {m_tokens:,} recomputed",
            )
    fig.suptitle("F-M4 · Best available baseline versus staged oracle; orange = TraceLab reference density")
    fig.savefig(out / "F-M4_win_region.png", dpi=150)


def _gap_plot(out: Path, summary: pd.DataFrame) -> None:
    fig = Figure(figsize=(11, 5), layout="constrained")
    FigureCanvasAgg(fig)
    for b, ax in zip(spec.LOADS, fig.subplots(1, len(spec.LOADS), squeeze=False)[0], strict=True):
        frame = summary.loc[summary["b"] == b].groupby("policy", sort=False)[list(LOSSES)].sum().reindex(POLICIES)
        bottom = np.zeros(len(frame))
        for loss in LOSSES:
            ax.bar(frame.index, frame[loss], bottom=bottom, label=loss.removesuffix("_s"))
            bottom += frame[loss].to_numpy()
        ax.tick_params(axis="x", labelrotation=35)
        ax.set(title=f"b = {b}", ylabel="Total gap (s)")
        ax.legend()
    fig.suptitle("F-M5 · Policy gap to free staging on reference windows")
    fig.savefig(out / "F-M5_policy_gaps.png", dpi=150)


def _requirement(out: Path, reactive: pd.DataFrame, predictive: pd.DataFrame) -> None:
    fig = Figure(figsize=(11, 5), layout="constrained")
    FigureCanvasAgg(fig)
    rows = []
    for b, ax in zip(spec.LOADS, fig.subplots(1, len(spec.LOADS), squeeze=False)[0], strict=True):
        frame = reactive.loc[reactive["b"] == b]
        base_rate = frame["long"].mean()
        # 01_math_model.md section 7.3: Use reactive prefix states for both expectations.
        benefit = frame.loc[frame["long"], "counterfactual_gain_s"].mean()
        waste = frame.loc[~frame["long"], "counterfactual_waste_s"].mean()
        pi_min = None
        if isfinite(benefit) and benefit > 0 and isfinite(waste):
            pi_min = waste / (benefit + waste)
            precision = np.linspace(0.01, 1, 100)
            recall = np.linspace(0, 1, 101)
            closed = recall[:, None] * (1 - (1 - precision) / precision * waste / benefit)[None, :]
            image = ax.contourf(precision, recall, np.maximum(closed, 0), np.linspace(0, 1, 11), cmap="Blues")
            fig.colorbar(image, ax=ax, label="Fraction of gap closed")
            ax.axvline(pi_min, label=f"Break-even {pi_min:.2f}", ls="--", color="black")
        else:
            reason = (
                "No positive mean staging gain"
                if isfinite(benefit) and isfinite(waste)
                else "Insufficient long/short reference data"
            )
            ax.text(0.5, 0.5, reason, ha="center", transform=ax.transAxes)
        ax.scatter([base_rate], [1], label="Always-positive classifier", color="orange", clip_on=False)
        pred = predictive.loc[predictive["b"] == b]
        caught = (pred["long"] & pred["staged"]).sum()
        pi = caught / pred["staged"].sum() if pred["staged"].any() else 0.0
        rho = caught / pred["long"].sum() if pred["long"].any() else 0.0
        ax.scatter([pi], [rho], label="Reference predictor", color="red", clip_on=False)
        ax.legend(loc="lower right", fontsize=8)
        rows.append(
            {
                "b": b,
                "p_long": base_rate,
                "mean_gain_s": benefit,
                "mean_waste_s": waste,
                "break_even_precision": pi_min,
                "reference_precision": pi,
                "reference_recall": rho,
            }
        )
        ax.set(title=f"b = {b}", xlabel="Precision", ylabel="Recall", xlim=(0, 1), ylim=(0, 1))
    pd.DataFrame(rows).to_csv(out / "predictor_requirement_tracelab.csv", index=False)
    fig.suptitle("F-M6 · Predictor requirement (reference only)")
    fig.savefig(out / "F-M6_predictor_requirement.png", dpi=150)


def main() -> None:
    """Run the spec-only reference replay and write CSVs and figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracelab", type=Path, required=True, help="TraceLab v0.0.1 sanitized JSONL or JSONL.gz")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/model"))
    parser.add_argument("--prediction-s", type=float, default=0.0)
    parser.add_argument("--stage-mode", choices=("pull", "recompute"), default="pull")
    args = parser.parse_args()
    if not isfinite(args.prediction_s) or args.prediction_s < 0:
        parser.error("--prediction-s must be finite and nonnegative")
    p = spec.spec_parameters()
    trace = read_tracelab(args.tracelab, p.context_limit_tokens)
    if not trace.windows:
        parser.error("no complete, context-fitting tool-return windows in the TraceLab input")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    force_recompute = args.stage_mode == "recompute"
    parts = [
        replay(p, trace.windows, b, policy, prediction_s=args.prediction_s, force_recompute=force_recompute)
        for b in spec.LOADS
        for policy in POLICIES
    ]
    frame = pd.concat(parts, ignore_index=True)
    if (
        not np.allclose(frame["cost_s"] - frame["bound_s"], frame[list(LOSSES)].sum(axis=1))
        or (frame["cost_s"] < frame["bound_s"] - 1e-12).any()
    ):
        raise RuntimeError("replay violated the cost bound or gap decomposition")
    frame.to_csv(args.output_dir / "resumes_tracelab.csv", index=False)
    columns = ["cost_s", "bound_s", *LOSSES]
    summary = frame.groupby(["provider", "b", "policy"], sort=False)[columns].agg("sum").reset_index()
    summary["resumes"] = frame.groupby(["provider", "b", "policy"], sort=False).size().to_numpy()
    summary.to_csv(args.output_dir / "gap_tracelab.csv", index=False)

    reactive = frame.loc[frame["policy"] == "reactive"]
    thresholds = {b: exact_thresholds(p, b, spec.X_EVAL_TOKENS, spec.X_EVAL_TOKENS, [0.0])[0] for b in spec.LOADS}
    _cdf(args.output_dir, reactive, thresholds, args.prediction_s)
    _win_region(args.output_dir, reactive, p, args.prediction_s, force_recompute)
    _gap_plot(args.output_dir, summary)
    _requirement(args.output_dir, reactive, frame.loc[frame["policy"] == "predictive"])


if __name__ == "__main__":
    main()
