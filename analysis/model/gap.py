"""Own reference session replay, the free-staging bound and policy-gap figures.

Replay interleaves windows on a modeled clock and tracks P cache retention and
D handle validity separately per policy. The spec replay uses zero P queueing;
TraceLab's native token accounting and wall waits are reference proxies only.
Staging decisions see cache and handle state only at launch. The oracle also
knows the append and wait, but cannot foresee cache changes before tool return.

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
from analysis.model.solver import exact_thresholds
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
        aligned_tokens = prefix_tokens // self._block_tokens * self._block_tokens
        aligned_tokens = max(aligned_tokens, self.get(session))
        if not 0 < aligned_tokens <= self._capacity_tokens:
            return
        self._used_tokens += aligned_tokens - self._entries.pop(session, 0)
        self._entries[session] = aligned_tokens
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
    dependency_tokens: int
    ready: bool = False
    invalid: bool = False
    joined: bool = False


def _predictor_target(append_tokens: int, threshold_tokens: int | None) -> bool:
    return threshold_tokens is not None and append_tokens >= threshold_tokens


class _History:
    def __init__(self, threshold_tokens: int | None) -> None:
        self._threshold_tokens = threshold_tokens
        self._global: deque[tuple[int, float]] = deque(maxlen=256)
        self._by_tool: dict[str, deque[tuple[int, float]]] = defaultdict(lambda: deque(maxlen=256))

    def decide(self, tools: tuple[str, ...], stage_s: float, prediction_s: float, waste_s: float) -> bool:
        if len(self._global) <= 20 or stage_s <= 0:
            return False
        candidates = [self._by_tool[tool] if len(self._by_tool[tool]) > 20 else self._global for tool in tools]
        # Use the same tool history for the length class and its paired wait.
        history = max(candidates, key=self._probability)
        return (
            sum(
                min(stage_s, wait_s - prediction_s) if self.is_long(append_tokens) else -waste_s
                for append_tokens, wait_s in history
                if wait_s > prediction_s
            )
            > 0
        )

    def _probability(self, history: deque[tuple[int, float]]) -> float:
        return sum(self.is_long(append_tokens) for append_tokens, _ in history) / len(history)

    def is_long(self, append_tokens: int) -> bool:
        return _predictor_target(append_tokens, self._threshold_tokens)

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
        if not isfinite(time_s):
            raise ValueError("replay event time exceeds the finite clock range")
        heappush(self.pending, (time_s, next(self.order), event))

    def missing(self, session: int, prefix_tokens: int, now_s: float) -> tuple[int, int]:
        cached_tokens = min(prefix_tokens, self.cache.get(session))
        handle = self.handles.get(session)
        covered_tokens = handle.tokens if handle and now_s < handle.expiry_s else 0
        return max(0, covered_tokens - cached_tokens), prefix_tokens - max(cached_tokens, covered_tokens)

    def _staged_cost(self, r: cost.Resume, work: cost.PrefixWork, wait_s: float) -> cost.Cost:
        return cost.offload_cost(
            self.p,
            r,
            cost.staging_exposure_s(work, wait_s, self.prediction_s),
            prefix_transfer_s=work.transfer_s,
        )

    def tool_call(self, window: ReplayWindow, session: int, index: int, now_s: float) -> None:
        """Schedule one turn's launch, return and state updates on the replay clock."""
        turn = window.resumes[index]
        r = cost.Resume(turn.append_tokens, turn.prefix_tokens, self.b, spec.X_EVAL_TOKENS)
        inline = cost.inline_cost(self.p, r)
        ready = cost.offload_cost(self.p, r)
        long = ready.total_s <= inline.total_s

        stage: _Stage | None = None
        launch_work: cost.PrefixWork | None = None
        returns_s = now_s + turn.wait_s
        aligned_tokens = turn.prefix_tokens // self.p.block_tokens * self.p.block_tokens

        history = None
        if self.policy == "predictive":
            if window.provider not in self.history:
                self.history[window.provider] = _History(self.threshold_tokens)
            history = self.history[window.provider]

        def finish_stage(_: float) -> None:
            assert stage is not None
            if not stage.joined and self.cache.get(session) < stage.dependency_tokens:
                stage.invalid = True
                return

            self.cache.put(session, turn.prefix_tokens)
            stage.ready = True

        def start_stage(at_s: float) -> None:
            nonlocal launch_work, stage
            # A warm-up cannot produce reusable blocks if its aligned prefix will not fit.
            if not 0 < aligned_tokens <= self.p.p_capacity_tokens:
                return

            handle_tokens, recompute_tokens = self.missing(session, turn.prefix_tokens, at_s)
            work = cost.prefix_work(
                self.p, turn.prefix_tokens, handle_tokens, recompute_tokens, force_recompute=self.force_recompute
            )
            if not (work.pulled_tokens or work.recompute_s):
                return

            if self.policy == "reactive":
                launch_work = work
                return

            if history is not None:
                waste_s = cost.staging_waste_s(work, *self.cw)
                if not history.decide(turn.tools, work.total_s, self.prediction_s, waste_s):
                    return

            if self.policy == "oracle":
                if not long:
                    return
                # 01_math_model.md section 7.2: Compare routes using the state visible at launch.
                miss = (
                    cost.prefix_work(self.p, turn.prefix_tokens, handle_tokens, recompute_tokens)
                    if self.force_recompute
                    else work
                )
                unstaged = cost.offload_cost(self.p, r, miss.total_s, prefix_transfer_s=miss.transfer_s)
                if self._staged_cost(r, work, turn.wait_s).total_s >= min(inline.total_s, unstaged.total_s):
                    return

            if work.pulled_tokens:
                self.handles.pop(session, None)
            dependency_tokens = self.cache.get(session, touch=True)
            stage = _Stage(work, at_s + work.total_s, dependency_tokens)
            self.schedule(stage.finish_s, finish_stage)

        def resume(at_s: float) -> None:
            handle_tokens, recompute_tokens = self.missing(session, turn.prefix_tokens, at_s)
            miss = cost.prefix_work(self.p, turn.prefix_tokens, handle_tokens, recompute_tokens)
            unstaged = cost.offload_cost(self.p, r, miss.total_s, prefix_transfer_s=miss.transfer_s)

            used = False
            if stage is not None and long and not stage.invalid:
                required_tokens = aligned_tokens if stage.ready else stage.dependency_tokens
                used = self.cache.get(session) >= required_tokens
                # A joined request owns the referenced blocks even if the reusable cache evicts its entry.
                stage.joined = used

            offload = self.policy == "upstream_offload" or (
                self.policy != "decode_inline" and (used or unstaged.total_s <= inline.total_s)
            )
            if used and stage is not None:
                extra_s = max(0.0, stage.finish_s - at_s)
                chosen = cost.offload_cost(self.p, r, extra_s, prefix_transfer_s=stage.work.transfer_s)
            elif offload:
                chosen = unstaged
                if miss.pulled_tokens:
                    self.handles.pop(session, None)
            else:
                chosen = inline

            wasted_s = cost.staging_waste_s(stage.work, *self.cw) if stage is not None and not used else 0.0
            if offload:
                self.cache.get(session, touch=True)

            # 01_math_model.md sections 5–6: Compare each route with the common zero-queue envelope.
            base_offload = ready.total_s - self.p.queue_s
            base = min(inline.total_s, base_offload)
            misroute_s = (base_offload if offload else inline.total_s) - base
            exposed_s = chosen.total_s - ready.total_s if offload else 0.0

            gain_s = waste_s = 0.0
            if launch_work is not None:
                # 01_math_model.md section 7.2: Price staged work at launch and the alternatives at return.
                gain_s = min(inline.total_s, unstaged.total_s) - self._staged_cost(r, launch_work, turn.wait_s).total_s
                waste_s = cost.staging_waste_s(launch_work, *self.cw)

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
                    "handle_tokens": handle_tokens,
                    "recompute_tokens": recompute_tokens,
                    "missing_s": miss.total_s,
                    "long": long,
                    "predictor_target": _predictor_target(turn.append_tokens, self.threshold_tokens),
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

            if history is not None:
                history.observe(turn)

            prompt_tokens = turn.prefix_tokens + turn.append_tokens
            end_tokens = prompt_tokens + turn.output_tokens
            response_s = at_s + chosen.resume_s
            decode_s = cost.decode_s(self.p, cost.Resume(0, end_tokens, self.b, spec.X_EVAL_TOKENS))
            done_s = response_s + max(0, turn.output_tokens - 1) * decode_s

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

        launch_s = now_s + self.prediction_s
        if self.policy in ("reactive", "stage_always", "predictive", "oracle") and launch_s < returns_s:
            self.schedule(launch_s, start_stage)
        self.schedule(returns_s, resume)


def _finite_seconds(value: float) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def _valid_delay(value: float) -> bool:
    return _finite_seconds(value) and value >= 0


def _validate_windows(windows: tuple[ReplayWindow, ...], context_limit_tokens: int) -> None:
    if not isinstance(windows, tuple) or not windows:
        raise ValueError("replay needs a nonempty tuple of windows")
    for window in windows:
        if (
            not isinstance(window, ReplayWindow)
            or not isinstance(window.provider, str)
            or not window.provider
            or not _finite_seconds(window.start_s)
            or not isinstance(window.resumes, tuple)
            or not window.resumes
        ):
            raise ValueError("replay windows need a provider, a finite start and a nonempty tuple of resumes")
        previous_end_tokens: int | None = None
        for turn in window.resumes:
            if not isinstance(turn, ToolResume):
                raise ValueError("replay windows must contain tool resumes")
            counts = (turn.prefix_tokens, turn.append_tokens, turn.output_tokens)
            if any(type(tokens) is not int or tokens < 0 for tokens in counts) or turn.append_tokens == 0:
                raise ValueError("resume token counts must be nonnegative integers with a positive append")
            end_tokens = sum(counts)
            if end_tokens > context_limit_tokens or (
                previous_end_tokens is not None and turn.prefix_tokens != previous_end_tokens
            ):
                raise ValueError("expected contiguous context-fitting tool resumes")
            if not _valid_delay(turn.wait_s):
                raise ValueError("tool waits must be finite and nonnegative")
            if (
                not isinstance(turn.tools, tuple)
                or not turn.tools
                or any(not isinstance(tool, str) or not tool for tool in turn.tools)
            ):
                raise ValueError("tool resumes need a nonempty tuple of tool names")
            previous_end_tokens = end_tokens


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
    TTFT, decode time and recorded waits. The free-staging bound excludes
    prefix refresh, staging waste and queueing.

    Args:
        p: Serving point that can accommodate the reference victim context.
        windows: Nonempty tuple of append-only windows. Each window has a
            provider, a finite Unix start time and at least one tool resume.
            Resumes have contiguous integer token counts within the context
            limit, positive appends, nonempty tool names and finite nonnegative
            waits in seconds.
        b: Number of active decode victims, from zero to one below the iteration
            token budget.
        policy: One of ``POLICIES``.
        prediction_s: Finite nonnegative delay from tool call to staging launch.
        force_recompute: Recompute warm-ups without pulling from D.

    Returns:
        Rows in modeled return order, with window and turn indices, per-resume
        token counts, route decisions and cost, bound and loss columns in
        seconds. The reactive rows also report the signed staging gain and
        waste from a hypothetical launch in the reactive timeline. Both are
        zero if no work could launch. ``predictor_target`` is the fixed-context
        classifier label; ``long`` is the ready-route decision at the actual
        prefix.

    Raises:
        ValueError: If replay inputs violate these constraints or the modeled
            clock leaves the finite range.
    """
    if not isinstance(p, cost.Parameters) or p.context_limit_tokens < spec.X_EVAL_TOKENS:
        raise ValueError("serving parameters must accommodate the reference victim context")
    if type(b) is not int or not 0 <= b < p.budget_tokens:
        raise ValueError("decode victim count must be an integer within the iteration token budget")
    if not isinstance(policy, str) or policy not in POLICIES:
        raise ValueError("unknown replay policy")
    if not _valid_delay(prediction_s):
        raise ValueError("prediction delay must be finite and nonnegative")
    if type(force_recompute) is not bool:
        raise ValueError("force_recompute must be a boolean")
    _validate_windows(windows, p.context_limit_tokens)

    engine = _Replay(p, b, policy, prediction_s, force_recompute)
    origin_s = min(w.start_s for w in windows)
    for session, window in enumerate(windows):
        engine.schedule(window.start_s - origin_s, partial(engine.tool_call, window, session, 0))
    while engine.pending:
        time_s, _, event = heappop(engine.pending)
        event(time_s)
    return pd.DataFrame(engine.rows)


def _cdf(out: Path, reactive: pd.DataFrame, tables: dict[int, int | None], prediction_s: float) -> None:
    fig = Figure(figsize=(11, 6), layout="constrained")
    FigureCanvasAgg(fig)
    a, w = fig.subplots(1, 2)
    for provider, rows in reactive.loc[reactive["b"] == spec.LOADS[0]].groupby("provider"):
        append_tokens = np.sort(rows["append_tokens"])
        waits_s = np.sort(rows["wait_s"])
        a.step(append_tokens, np.arange(1, len(append_tokens) + 1) / len(append_tokens), label=f"{provider} resumes")
        a.step(append_tokens, np.cumsum(append_tokens) / sum(append_tokens), ls=":", label=f"{provider} tokens")
        w.step(waits_s, np.arange(1, len(waits_s) + 1) / len(waits_s), label=provider)
    for (b, threshold_tokens), linestyle in zip(tables.items(), ("--", ":"), strict=True):
        if threshold_tokens is not None:
            a.axvline(threshold_tokens, ls=linestyle, label=f"$L^*_0$, b={b}")
        long = reactive.loc[(reactive["b"] == b) & reactive["long"]]
        if not long.empty:
            refresh_s = long["missing_s"].median()
            w.axvline(prediction_s + refresh_s, ls=linestyle, label=f"Prediction + median refresh, b={b}")
    a.set(xscale="log", xlabel="Net append (tokens)", ylabel="Cumulative share", title="Appends")
    w.set(xscale="symlog", xlabel="Tool wall wait (s)", title="Waits")
    w.set_xlim(left=0)
    for ax in (a, w):
        ax.legend(fontsize=8)
    fig.suptitle("F-M1: TraceLab reference windows within the context limit")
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
            # 01_math_model.md section 7.4: Subtract the staged route's cost from the best unstaged route.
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
    fig.suptitle("F-M5: Policy gap to free staging on reference windows")
    fig.savefig(out / "F-M5_policy_gaps.png", dpi=150)


def _requirement(out: Path, reactive: pd.DataFrame, predictive: pd.DataFrame) -> None:
    fig = Figure(figsize=(11, 5), layout="constrained")
    FigureCanvasAgg(fig)
    rows = []
    for b, ax in zip(spec.LOADS, fig.subplots(1, len(spec.LOADS), squeeze=False)[0], strict=True):
        frame = reactive.loc[reactive["b"] == b]
        target = frame["predictor_target"]
        base_rate = target.mean()
        # 01_math_model.md section 7.3: Use reactive prefix states for both expectations.
        benefit_s = frame.loc[target, "counterfactual_gain_s"].mean()
        waste_s = frame.loc[~target, "counterfactual_waste_s"].mean()
        pi_min = None
        if isfinite(benefit_s) and benefit_s > 0 and isfinite(waste_s):
            pi_min = waste_s / (benefit_s + waste_s)
            precision = np.linspace(0.01, 1, 100)
            recall = np.linspace(0, 1, 101)
            # 01_math_model.md section 7.3: Evaluate the gain fraction over precision and recall.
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
        ax.set(title=f"b = {b}", xlabel="Precision", ylabel="Recall", xlim=(0, 1), ylim=(0, 1))
    pd.DataFrame(rows).to_csv(out / "predictor_requirement_tracelab.csv", index=False)
    fig.suptitle("F-M6: Reference predictor requirement (negative projections shown as zero)")
    fig.savefig(out / "F-M6_predictor_requirement.png", dpi=150)


def main() -> None:
    """Run the spec-only reference replay and write CSVs and figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracelab", type=Path, required=True, help="TraceLab v0.0.1 sanitized JSONL or JSONL.gz")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/model"))
    parser.add_argument("--prediction-s", type=float, default=0.0)
    parser.add_argument("--stage-mode", choices=("pull", "recompute"), default="pull")
    args = parser.parse_args()
    if not _valid_delay(args.prediction_s):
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
