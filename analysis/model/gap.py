"""Own reference session replay and the free-staging bound.

Replay interleaves windows on a modeled clock and tracks P cache retention and
D handle validity separately per policy. The spec replay uses zero P queueing;
TraceLab's native token accounting and wall waits are reference proxies only.
Staging decisions see cache and handle state only at launch. The oracle also
knows the append and wait, but cannot foresee cache changes before tool return.
The CLI validates destinations before passing replay rows to the report writer.

``python -m analysis.model.gap --tracelab runs/model/syfi_coding_trace.jsonl.gz``
"""

from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum
from functools import partial
from heapq import heappop, heappush
from itertools import count
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict

import numpy as np
import pandas as pd

from analysis.model import cost, gap_reports, paths, spec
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
    """Track a warm-up until its blocks can be reused or its request joins.

    An unfinished warm-up depends on the cached prefix present at launch.
    A request that joins holds those blocks even if the cache evicts them.
    After completion, reuse requires the staged prefix to remain in cache.
    """

    work: cost.PrefixWork
    finish_s: float
    dependency_tokens: int
    ready: bool = False
    invalid: bool = False
    joined: bool = False


@dataclass
class _Turn:
    window: ReplayWindow
    session: int
    index: int
    resume: cost.Resume
    inline: cost.Cost
    ready: cost.Cost
    aligned_tokens: int
    stage: _Stage | None = None
    launch_work: cost.PrefixWork | None = None

    @property
    def trace(self) -> ToolResume:
        return self.window.resumes[self.index]

    @property
    def long(self) -> bool:
        return self.ready.total_s <= self.inline.total_s


class _Event(IntEnum):
    CACHE_UPDATE = 0
    TURN_START = 1
    TOOL_RETURN = 2
    STAGE_LAUNCH = 3


class _Row(TypedDict):
    provider: str
    b: int
    policy: str
    window: int
    turn: int
    append_tokens: int
    prefix_tokens: int
    wait_s: float
    handle_tokens: int
    recompute_tokens: int
    missing_s: float
    long: bool
    predictor_target: bool
    staged: bool
    staged_used: bool
    offload: bool
    resume_s: float
    victim_s: float
    cost_s: float
    bound_s: float
    misroute_s: float
    exposed_s: float
    wasted_s: float
    queue_s: float
    counterfactual_gain_s: float
    counterfactual_waste_s: float
    counterfactual_effect_s: float


def _predictor_target(append_tokens: int, threshold_tokens: int | None) -> bool:
    return threshold_tokens is not None and append_tokens >= threshold_tokens


class _History:
    def __init__(self, threshold_tokens: int | None) -> None:
        self._threshold_tokens = threshold_tokens
        self._global: deque[tuple[int, float]] = deque(maxlen=256)
        self._by_tool: dict[str, deque[tuple[int, float]]] = defaultdict(lambda: deque(maxlen=256))

    def decide(self, tools: tuple[str, ...], stage_s: float, prediction_s: float, waste_s: float) -> bool:
        if not tools or len(self._global) <= 20 or stage_s <= 0:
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
    def __init__(
        self,
        p: cost.Parameters,
        b: int,
        policy: str,
        prediction_s: float,
        force_recompute: bool,
        window_order: dict[int, int],
    ) -> None:
        self.p = p
        self.b = b
        self.policy = policy
        self.prediction_s = prediction_s
        self.force_recompute = force_recompute
        self.cache = _PrefixCache(p)
        self.handles: dict[int, _Handle] = {}
        self.window_order = window_order
        self.pending: list[tuple[float, _Event, int, int, Callable[[float], None]]] = []
        self.order = count()
        self.rows: list[_Row] = []
        self.waste_weights = spec.staging_waste_coefficients(b)
        self.history: dict[str, _History] = {}
        (self.threshold_tokens,) = exact_thresholds(p, b, spec.X_EVAL_TOKENS, spec.X_EVAL_TOKENS, [0.0])

    def schedule(self, time_s: float, kind: _Event, session: int, event: Callable[[float], None]) -> None:
        if not isfinite(time_s):
            raise ValueError("replay event time exceeds the finite clock range")
        # A newly scheduled same-time event still runs after the event that caused it.
        heappush(self.pending, (time_s, kind, self.window_order[session], next(self.order), event))

    def missing(self, session: int, prefix_tokens: int, now_s: float) -> tuple[int, int]:
        cached_tokens = min(prefix_tokens, self.cache.get(session))
        handle = self.handles.get(session)
        covered_tokens = min(prefix_tokens, handle.tokens) if handle and now_s < handle.expiry_s else 0
        return max(0, covered_tokens - cached_tokens), prefix_tokens - max(cached_tokens, covered_tokens)

    def _staged_cost(self, turn: _Turn, work: cost.PrefixWork, exposed_s: float) -> cost.Cost:
        return cost.offload_cost(
            self.p,
            turn.resume,
            exposed_s,
            prefill_tail_tokens=turn.resume.prefix_tokens - turn.aligned_tokens,
            prefix_transfer_s=work.transfer_s,
        )

    def tool_call(self, window: ReplayWindow, session: int, index: int, now_s: float) -> None:
        trace = window.resumes[index]
        r = cost.Resume(trace.append_tokens, trace.prefix_tokens, self.b, spec.X_EVAL_TOKENS)
        turn = _Turn(
            window,
            session,
            index,
            r,
            cost.inline_cost(self.p, r),
            cost.offload_cost(self.p, r),
            trace.prefix_tokens // self.p.block_tokens * self.p.block_tokens,
        )
        returns_s = now_s + trace.wait_s
        launch_s = now_s + self.prediction_s
        if self.policy in ("reactive", "stage_always", "predictive", "oracle") and launch_s < returns_s:
            self.schedule(launch_s, _Event.STAGE_LAUNCH, session, partial(self._launch, turn))
        self.schedule(returns_s, _Event.TOOL_RETURN, session, partial(self._return, turn))

    def _launch(self, turn: _Turn, now_s: float) -> None:
        if not 0 < turn.aligned_tokens <= self.p.p_capacity_tokens:
            return

        work = cost.prefix_work(
            self.p,
            turn.aligned_tokens,
            *self.missing(turn.session, turn.aligned_tokens, now_s),
            force_recompute=self.force_recompute,
        )
        if not (work.pulled_tokens or work.recompute_s):
            return
        if self.policy == "reactive":
            turn.launch_work = work
            return
        if self.policy == "predictive":
            history = self.history.get(turn.window.provider)
            waste_s = cost.staging_waste_s(work, *self.waste_weights)
            if history is None or not history.decide(
                turn.trace.tools_at(self.prediction_s),
                work.total_s,
                self.prediction_s,
                waste_s,
            ):
                return
        if self.policy == "oracle":
            if not turn.long:
                return
            # The oracle prices reactive work at launch; it cannot foresee cache evictions.
            miss = cost.prefix_work(
                self.p,
                turn.resume.prefix_tokens,
                *self.missing(turn.session, turn.resume.prefix_tokens, now_s),
            )
            unstaged = cost.offload_cost(self.p, turn.resume, miss.total_s, prefix_transfer_s=miss.transfer_s)
            exposure_s = cost.staging_exposure_s(work, turn.trace.wait_s, self.prediction_s)
            if self._staged_cost(turn, work, exposure_s).total_s >= min(turn.inline.total_s, unstaged.total_s):
                return

        if work.pulled_tokens:
            self.handles.pop(turn.session, None)
        dependency_tokens = self.cache.get(turn.session, touch=True)
        turn.stage = _Stage(work, now_s + work.total_s, dependency_tokens)
        self.schedule(turn.stage.finish_s, _Event.CACHE_UPDATE, turn.session, partial(self._finish_stage, turn))

    def _finish_stage(self, turn: _Turn, _: float) -> None:
        stage = turn.stage
        assert stage is not None
        if not stage.joined and self.cache.get(turn.session) < stage.dependency_tokens:
            stage.invalid = True
            return
        self.cache.put(turn.session, turn.aligned_tokens)
        stage.ready = True

    def _return(self, turn: _Turn, now_s: float) -> None:
        r, stage, session = turn.resume, turn.stage, turn.session
        handle_tokens, recompute_tokens = self.missing(session, r.prefix_tokens, now_s)
        miss = cost.prefix_work(self.p, r.prefix_tokens, handle_tokens, recompute_tokens)
        unstaged = cost.offload_cost(self.p, r, miss.total_s, prefix_transfer_s=miss.transfer_s)

        if stage is not None and turn.long and not stage.invalid:
            required_tokens = turn.aligned_tokens if stage.ready else stage.dependency_tokens
            stage.joined = self.cache.get(session) >= required_tokens
        used = stage is not None and stage.joined
        offload = self.policy == "upstream_offload" or (
            self.policy != "decode_inline" and (used or unstaged.total_s <= turn.inline.total_s)
        )
        if stage is not None and used:
            chosen = self._staged_cost(turn, stage.work, max(0.0, stage.finish_s - now_s))
        elif offload:
            chosen = unstaged
            if miss.pulled_tokens:
                self.handles.pop(session, None)
        else:
            chosen = turn.inline

        wasted_s = cost.staging_waste_s(stage.work, *self.waste_weights) if stage is not None and not used else 0.0
        if offload:
            self.cache.get(session, touch=True)

        trace = turn.trace
        # The bound excludes queueing, refresh and waste, including any unaligned staged tail.
        base_offload = turn.ready.total_s - self.p.queue_s
        base = min(turn.inline.total_s, base_offload)
        gain_s, waste_s, effect_s = self._counterfactual(turn, chosen)
        self.rows.append(
            {
                "provider": turn.window.provider,
                "b": self.b,
                "policy": self.policy,
                "window": session,
                "turn": turn.index,
                "append_tokens": r.append_tokens,
                "prefix_tokens": r.prefix_tokens,
                "wait_s": trace.wait_s,
                "handle_tokens": handle_tokens,
                "recompute_tokens": recompute_tokens,
                "missing_s": miss.total_s,
                "long": turn.long,
                "predictor_target": _predictor_target(r.append_tokens, self.threshold_tokens),
                "staged": stage is not None,
                "staged_used": used,
                "offload": offload,
                "resume_s": chosen.resume_s,
                "victim_s": chosen.victim_s,
                "cost_s": chosen.total_s + wasted_s,
                "bound_s": base,
                "misroute_s": (base_offload if offload else turn.inline.total_s) - base,
                "exposed_s": chosen.total_s - turn.ready.total_s if offload else 0.0,
                "wasted_s": wasted_s,
                "queue_s": self.p.queue_s if offload else 0.0,
                "counterfactual_gain_s": gain_s,
                "counterfactual_waste_s": waste_s,
                "counterfactual_effect_s": effect_s,
            }
        )

        if self.policy == "predictive":
            if turn.window.provider not in self.history:
                self.history[turn.window.provider] = _History(self.threshold_tokens)
            self.history[turn.window.provider].observe(trace)

        prompt_tokens = r.prefix_tokens + r.append_tokens
        end_tokens = prompt_tokens + trace.output_tokens
        response_s = now_s + chosen.resume_s
        decode_s = cost.decode_s(self.p, cost.Resume(0, end_tokens, self.b, spec.X_EVAL_TOKENS))
        done_s = response_s + max(0, trace.output_tokens - 1) * decode_s
        if offload:
            self.schedule(response_s, _Event.CACHE_UPDATE, session, lambda _: self.cache.put(session, prompt_tokens))
        self.schedule(done_s, _Event.TURN_START, session, partial(self._finish_turn, turn, offload, end_tokens))

    def _counterfactual(self, turn: _Turn, reactive: cost.Cost) -> tuple[float, float, float]:
        work = turn.launch_work
        if work is None:
            return 0.0, 0.0, 0.0
        waste_s = cost.staging_waste_s(work, *self.waste_weights)
        if not turn.long:
            return 0.0, waste_s, -waste_s
        exposure_s = cost.staging_exposure_s(work, turn.trace.wait_s, self.prediction_s)
        gain_s = reactive.total_s - self._staged_cost(turn, work, exposure_s).total_s
        return gain_s, waste_s, gain_s

    def _finish_turn(self, turn: _Turn, offload: bool, end_tokens: int, now_s: float) -> None:
        if turn.index + 1 == len(turn.window.resumes):
            self.handles.pop(turn.session, None)
            return
        if offload:
            self.handles[turn.session] = _Handle(end_tokens, now_s + spec.SPEC_HANDLE_TTL_S)
        self.tool_call(turn.window, turn.session, turn.index + 1, now_s)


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
            offsets = turn.tool_emission_offsets_s
            if not isinstance(offsets, tuple) or (
                offsets
                and (
                    len(offsets) != len(turn.tools)
                    or any(not _valid_delay(offset) or offset > turn.wait_s for offset in offsets)
                    or min(offsets) != 0
                )
            ):
                raise ValueError("tool emission offsets must match tool names and span from zero within the wait")
            previous_end_tokens = end_tokens


def _window_key(
    window: ReplayWindow,
) -> tuple[float, str, tuple[tuple[int, int, int, float, tuple[str, ...], tuple[float, ...]], ...]]:
    return (
        window.start_s,
        window.provider,
        tuple(
            (t.prefix_tokens, t.append_tokens, t.output_tokens, t.wait_s, t.tools, t.tool_emission_offsets_s)
            for t in window.resumes
        ),
    )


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
    prefix refresh, staging waste and queueing. At equal times, ready cache
    updates and turn starts precede tool returns, which precede stage launches.
    Windows tied within an event kind are ordered by trace content.

    Args:
        p: Serving point that can accommodate the reference victim context.
        windows: Nonempty tuple of append-only windows. Each window has a
            provider, a finite Unix start time and at least one tool resume.
            Resumes have contiguous integer token counts within the context
            limit, positive appends, nonempty tool names and finite nonnegative
            waits in seconds. Emission offsets, if given, pair with tools,
            start at zero and fall within the wait.
        b: Number of active decode victims, from zero to one below the iteration
            token budget.
        policy: One of ``POLICIES``.
        prediction_s: Finite nonnegative delay from tool call to staging launch.
        force_recompute: Recompute warm-ups without pulling from D.

    Returns:
        Rows in modeled return order, with original window and turn indices,
        token counts, route decisions, and cost, bound and loss in seconds.
        Reactive rows price fixed launch work against the actual reactive
        route, assuming the staged work survives without changing other replay
        state. ``counterfactual_gain_s`` is the signed route savings when the
        actual-prefix route would reuse the work (otherwise zero).
        ``counterfactual_waste_s`` is the potential waste if not reused.
        ``counterfactual_effect_s`` is the gain if reused or negative waste
        otherwise. All three are zero if no work could launch.
        ``predictor_target`` is the fixed-context classifier label; ``long`` is
        the ready-route decision at the actual prefix.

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

    ranked_sessions = sorted(range(len(windows)), key=lambda session: _window_key(windows[session]))
    engine = _Replay(
        p, b, policy, prediction_s, force_recompute, {session: rank for rank, session in enumerate(ranked_sessions)}
    )
    origin_s = min(w.start_s for w in windows)
    for session, window in enumerate(windows):
        engine.schedule(
            window.start_s - origin_s, _Event.TURN_START, session, partial(engine.tool_call, window, session, 0)
        )
    while engine.pending:
        time_s, _, _, _, event = heappop(engine.pending)
        event(time_s)
    return pd.DataFrame(engine.rows)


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
    outputs = gap_reports.report_paths(args.output_dir)
    try:
        paths.validate_output_paths((spec.MODEL_SNAPSHOT, args.tracelab), outputs)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    p = spec.spec_parameters()
    trace = read_tracelab(args.tracelab, p.context_limit_tokens)
    if not trace.windows:
        parser.error("no complete, context-fitting tool-return windows in the TraceLab input")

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

    # Stage on the destination filesystem without creating a report directory on writer failure.
    staging_parent = args.output_dir.resolve()
    while not staging_parent.is_dir():
        staging_parent = staging_parent.parent
    with TemporaryDirectory(dir=staging_parent) as directory:
        staged = Path(directory)
        gap_reports.write_reports(
            staged,
            frame,
            p,
            policies=POLICIES,
            losses=LOSSES,
            prediction_s=args.prediction_s,
            force_recompute=force_recompute,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for source, destination in zip(gap_reports.report_paths(staged), outputs, strict=True):
            paths.publish_output(source, destination)


if __name__ == "__main__":
    main()
