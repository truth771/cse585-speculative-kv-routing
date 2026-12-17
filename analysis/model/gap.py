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
from collections.abc import Callable, Collection
from dataclasses import dataclass
from enum import IntEnum
from fractions import Fraction
from functools import partial
from heapq import heappop, heappush
from itertools import count
from math import isfinite
from numbers import Real
from pathlib import Path
from sys import float_info
from typing import TypedDict
from zlib import error as ZlibError

import numpy as np
import pandas as pd

from analysis.model import cost, gap_reports, paths, provenance, spec
from analysis.model.solver import exact_thresholds
from analysis.model.tracelab import MICROSECONDS_PER_SECOND, ReplayWindow, ToolResume, read_tracelab
from common.util import sha256_file

POLICIES = ("upstream_offload", "decode_inline", "reactive", "stage_always", "predictive", "oracle")
LOSSES = ("misroute_s", "exposed_s", "wasted_s", "queue_s")

_TICKS_PER_SECOND = 10**15
_TICKS_PER_MICROSECOND = _TICKS_PER_SECOND // MICROSECONDS_PER_SECOND


def _event_ticks(seconds: float) -> int:
    """Convert a finite event time in seconds to an integer clock tick.

    Args:
        seconds: Seconds as a number.

    Returns:
        The event ticks.

    Raises:
        ValueError: Replay event time exceeds the finite clock range.
    """
    if not isfinite(seconds):
        raise ValueError("replay event time exceeds the finite clock range")
    # Interpret floats using their shortest decimal representation before subtracting starts.
    value = seconds if isinstance(seconds, (int, Fraction)) else float(seconds)
    return round(Fraction(str(value)) * _TICKS_PER_SECOND)


_MAX_CLOCK_TICKS = _event_ticks(float_info.max)


@dataclass(frozen=True)
class _CacheEntry:
    """Identify a session's current cache residency and its whole-block coverage."""

    tokens: int
    generation: int


class _PrefixCache:
    """Track P's block-aligned prefixes in least-recently-used order.

    Args:
        p: P whose block tokens is read.
    """

    def __init__(self, p: cost.Parameters) -> None:
        self._block_tokens = p.block_tokens
        self._capacity_tokens = p.p_capacity_tokens
        self._used_tokens = 0
        self._entries: OrderedDict[int, _CacheEntry] = OrderedDict()
        self._generations = count()

    def get(self, session: int, *, touch: bool = False) -> _CacheEntry | None:
        """Return a session's cached prefix, and mark it recently used when asked.

        Args:
            session: Session passed to move to end.
            touch: When true, move to end.

        Returns:
            The entry.
        """
        entry = self._entries.get(session)
        if touch and entry is not None:
            self._entries.move_to_end(session)
        return entry

    def put(self, session: int, prefix_tokens: int) -> _CacheEntry | None:
        """Store a block-aligned prefix, evicting least-recent entries until the cache fits.

        Args:
            session: Session passed to move to end.
            prefix_tokens: Prefix tokens as a number.

        Returns:
            The put.
        """
        previous = self.get(session)
        previous_tokens = previous.tokens if previous is not None else 0
        aligned_tokens = max(prefix_tokens // self._block_tokens * self._block_tokens, previous_tokens)
        if not 0 < aligned_tokens <= self._capacity_tokens:
            return previous

        generation = previous.generation if previous is not None else next(self._generations)
        entry = _CacheEntry(aligned_tokens, generation)
        self._entries[session] = entry
        self._entries.move_to_end(session)
        self._used_tokens += entry.tokens - previous_tokens

        while self._used_tokens > self._capacity_tokens:
            _, evicted = self._entries.popitem(last=False)
            self._used_tokens -= evicted.tokens

        return entry


@dataclass
class _Handle:
    """Track D's transferable prefix until the handle is consumed or expires."""

    tokens: int
    expiry_tick: int


@dataclass
class _Stage:
    """Track a warm-up until its blocks can be reused or its request joins.

    Before completion, generation identifies the cached launch dependency, if
    any. After completion it identifies the staged cache entry. A joined request
    owns the necessary blocks independently of cache residency.
    """

    work: cost.PrefixWork
    generation: int | None
    joined: bool = False

    def survives(self, entry: _CacheEntry | None) -> bool:
        """Return whether a warm-up still matches the cached prefix generation.

        Args:
            entry: Entry whose generation is read.

        Returns:
            Whether any condition holds.
        """
        return self.generation is None or (entry is not None and entry.generation == self.generation)


@dataclass
class _Turn:
    """Hold one turn's route costs and staging state across scheduled events."""

    window: ReplayWindow
    session: int
    index: int

    resume: cost.Resume
    inline: cost.Cost
    ready: cost.Cost
    aligned_tokens: int
    launch_elapsed_s: float

    stage: _Stage | None = None
    launch_work: cost.PrefixWork | None = None

    @property
    def trace(self) -> ToolResume:
        """Return the recorded tool resume for this turn."""
        return self.window.resumes[self.index]

    @property
    def long(self) -> bool:
        """Return whether the ready route is as cheap as decoding inline."""
        return self.ready.total_s <= self.inline.total_s

    def exposure_s(self, work: cost.PrefixWork) -> float:
        """Return how long a staged prefix stays exposed before the tool wait ends.

        Args:
            work: Work passed to staging exposure s.

        Returns:
            The staging exposure s.
        """
        return cost.staging_exposure_s(work, self.trace.wait_s - self.launch_elapsed_s)


class _Event(IntEnum):
    """Name the cache-update, turn-start, tool-return, and stage-launch events."""

    CACHE_UPDATE = 0
    TURN_START = 1
    TOOL_RETURN = 2
    STAGE_LAUNCH = 3


class _Row(TypedDict):
    """Describe one completed replay observation before report aggregation."""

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
    """Return whether an append length meets the reference long threshold.

    Args:
        append_tokens: Append tokens as a number.
        threshold_tokens: Threshold tokens as a number.

    Returns:
        Whether every required condition holds.
    """
    return threshold_tokens is not None and append_tokens >= threshold_tokens


class _History:
    """Remember recent append lengths and waits, globally and per tool.

    Args:
        threshold_tokens: Threshold tokens as a number.
    """

    def __init__(self, threshold_tokens: int | None) -> None:
        self._threshold_tokens = threshold_tokens
        self._global: deque[tuple[int, float]] = deque(maxlen=256)
        self._by_tool: dict[str, deque[tuple[int, float]]] = defaultdict(lambda: deque(maxlen=256))

    def samples(self, tools: tuple[str, ...]) -> Collection[tuple[int, float]]:
        """Choose a history long enough to score this turn's tools.

        Args:
            tools: Tools used by this function.

        Returns:
            The global.
        """
        if not tools or len(self._global) <= 20:
            return ()
        if self._threshold_tokens is None:
            # There is no reference label for choosing among tool histories.
            return self._global

        candidates = [self._by_tool[tool] if len(self._by_tool[tool]) > 20 else self._global for tool in tools]
        # Use the same tool history for the length class and its paired wait.
        return max(candidates, key=self._probability)

    def _probability(self, history: deque[tuple[int, float]]) -> float:
        """Return the share of long observations in one history.

        Args:
            history: History used by this function.

        Returns:
            The scaled value.
        """
        return sum(self.is_long(append_tokens) for append_tokens, _ in history) / len(history)

    def is_long(self, append_tokens: int) -> bool:
        """Return whether an append length meets the long threshold.

        Args:
            append_tokens: Append tokens passed to predictor target.

        Returns:
            The predictor target.
        """
        return _predictor_target(append_tokens, self._threshold_tokens)

    def observe(self, resume: ToolResume) -> None:
        """Record one tool resume in the global history and, when unique, the tool history.

        Args:
            resume: Resume whose append tokens is read.
        """
        observation = (resume.append_tokens, resume.wait_s)
        self._global.append(observation)
        if len(resume.tools) == 1:
            self._by_tool[resume.tools[0]].append(observation)


class _Replay:
    """Replay one routing policy over cache residency, staging, and tool-return events.

    Args:
        p: P passed to Prefix Cache.
        b: B passed to staging waste coefficients.
        policy: Policy text.
        prediction_s: Prediction s as a number.
        force_recompute: Whether force recompute is enabled.
        threshold_tokens: Threshold tokens as a number.
        inline_handles: Whether inline handles is enabled.
        waste: Waste passed to staging waste coefficients.
    """

    def __init__(
        self,
        p: cost.Parameters,
        b: int,
        policy: str,
        prediction_s: float,
        force_recompute: bool,
        threshold_tokens: int | None,
        inline_handles: bool = False,
        waste: spec.WasteAssumptions = spec.SPEC_WASTE,
    ) -> None:
        self.p = p
        self.inline_handles = inline_handles
        self.b = b
        self.policy = policy
        self.prediction_s = prediction_s
        self.force_recompute = force_recompute

        self.cache = _PrefixCache(p)
        self.handles: dict[int, _Handle] = {}
        self.pending: list[tuple[int, _Event, int, int, Callable[[int], None]]] = []
        self.order = count()
        self.rows: list[_Row] = []

        self.waste_weights = spec.staging_waste_coefficients(b, waste)
        self.history: dict[str, _History] = {}
        self.threshold_tokens = threshold_tokens

    def schedule(self, tick: int, kind: _Event, session: int, event: Callable[[int], None]) -> None:
        """Reject invalid schedule.

        Args:
            tick: Tick as a number.
            kind: Kind used by this function.
            session: Session as a number.
            event: Event used by this function.

        Raises:
            ValueError: Replay event time exceeds the finite clock range.
        """
        if tick > _MAX_CLOCK_TICKS:
            raise ValueError("replay event time exceeds the finite clock range")
        # A newly scheduled same-time event still runs after the event that caused it.
        heappush(self.pending, (tick, kind, session, next(self.order), event))

    def missing(self, session: int, prefix_tokens: int, now: int) -> tuple[int, int]:
        """Compute the missing.

        Args:
            session: Session as a number.
            prefix_tokens: Prefix tokens as a number.
            now: Now as a number.

        Returns:
            The missing.
        """
        entry = self.cache.get(session)
        cached_tokens = min(prefix_tokens, entry.tokens) if entry is not None else 0
        handle = self.handles.get(session)
        covered_tokens = min(prefix_tokens, handle.tokens) if handle and now < handle.expiry_tick else 0
        return max(0, covered_tokens - cached_tokens), prefix_tokens - max(cached_tokens, covered_tokens)

    def _staged_cost(self, r: cost.Resume, work: cost.PrefixWork, exposed_s: float = 0.0) -> cost.Cost:
        """Compute the staged cost.

        Args:
            r: R whose prefix tokens is read.
            work: Work whose transfer s is read.
            exposed_s: Exposed s passed to offload cost.

        Returns:
            The offload cost.
        """
        return cost.offload_cost(
            self.p,
            r,
            exposed_s,
            prefill_tail_tokens=r.prefix_tokens % self.p.block_tokens,
            prefix_transfer_s=work.transfer_s,
        )

    def tool_call(self, window: ReplayWindow, session: int, index: int, now: int) -> None:
        """Compute the tool call.

        Args:
            window: Window whose resumes is read.
            session: Session passed to Turn.
            index: Index passed to Turn.
            now: Now as a number.
        """
        trace = window.resumes[index]
        r = cost.Resume(trace.append_tokens, trace.prefix_tokens, self.b, spec.X_EVAL_TOKENS)
        ready_s = trace.prefix_ready_offset_s
        launch_elapsed_s = max(self.prediction_s, ready_s)

        turn = _Turn(
            window,
            session,
            index,
            r,
            cost.inline_cost(self.p, r),
            cost.offload_cost(self.p, r),
            trace.prefix_tokens // self.p.block_tokens * self.p.block_tokens,
            launch_elapsed_s,
        )

        # A window starts at first emission; subsequent calls start at modeled
        # response completion, so the observed time to prefix readiness has elapsed.
        elapsed_ticks = _event_ticks(ready_s) if index else 0

        return_tick = now + _event_ticks(max(trace.wait_s, ready_s)) - elapsed_ticks

        on_return = partial(self._return, turn)

        if self.policy in ("reactive", "stage_always", "predictive", "oracle") and launch_elapsed_s < trace.wait_s:
            launch_tick = now + _event_ticks(launch_elapsed_s) - elapsed_ticks

            if launch_tick == return_tick:
                # Preserve the launch dependency in the return's queue slot.
                def launch_then_return(tick: int) -> None:
                    """Launch the warm-up, then schedule the tool return on the same tick.

                    Args:
                        tick: Clock tick when both the launch and the return are due.
                    """
                    self._launch(turn, tick)
                    self.schedule(tick, _Event.TOOL_RETURN, session, on_return)

                self.schedule(launch_tick, _Event.TOOL_RETURN, session, launch_then_return)
                return
            self.schedule(launch_tick, _Event.STAGE_LAUNCH, session, partial(self._launch, turn))
        self.schedule(return_tick, _Event.TOOL_RETURN, session, on_return)

    def _launch(self, turn: _Turn, now: int) -> None:
        """Launch.

        Args:
            turn: Turn whose aligned tokens is read.
            now: Now passed to missing.
        """
        if not 0 < turn.aligned_tokens <= self.p.p_capacity_tokens:
            return

        work = cost.prefix_work(
            self.p,
            turn.aligned_tokens,
            *self.missing(turn.session, turn.aligned_tokens, now),
            force_recompute=self.force_recompute,
        )
        if not (work.pulled_tokens or work.recompute_s):
            return

        if self.policy == "reactive":
            turn.launch_work = work

            return

        if self.policy == "predictive" and not self._should_predict_stage(turn, work, now):
            return

        if self.policy == "oracle":
            if not turn.long:
                return
            # The oracle prices reactive work at launch; it cannot foresee cache evictions.

            miss = cost.prefix_work(
                self.p,
                turn.resume.prefix_tokens,
                *self.missing(turn.session, turn.resume.prefix_tokens, now),
            )

            unstaged = cost.offload_cost(self.p, turn.resume, miss.total_s, prefix_transfer_s=miss.transfer_s)

            staged = self._staged_cost(turn.resume, work, turn.exposure_s(work))

            if staged.total_s >= min(turn.inline.total_s, unstaged.total_s):
                return

        if work.pulled_tokens:
            self.handles.pop(turn.session, None)
        entry = self.cache.get(turn.session, touch=True)
        turn.stage = _Stage(work, entry.generation if entry is not None else None)
        done_tick = now + _event_ticks(work.total_s)
        self.schedule(done_tick, _Event.CACHE_UPDATE, turn.session, partial(self._finish_stage, turn))

    def _should_predict_stage(self, turn: _Turn, work: cost.PrefixWork, now: int) -> bool:
        """Compute the should predict stage.

        Args:
            turn: Turn whose window is read.
            work: Work passed to staging waste s.
            now: Now passed to missing.

        Returns:
            The should predict stage.
        """
        history = self.history.get(turn.window.provider)
        if history is None:
            return False

        samples = history.samples(turn.trace.tools_at(turn.launch_elapsed_s))
        if not samples:
            return False

        prefix_tokens = turn.resume.prefix_tokens

        max_append_tokens = cost.max_append_tokens(self.p, prefix_tokens)

        miss = cost.prefix_work(self.p, prefix_tokens, *self.missing(turn.session, prefix_tokens, now))

        waste_s = cost.staging_waste_s(work, *self.waste_weights)
        # Repeated appends have the same route costs but may expose different waits.

        gain_by_append_s: dict[int, float | None] = {}

        effect_s = 0.0

        for append_tokens, wait_s in samples:
            if wait_s <= turn.launch_elapsed_s or append_tokens > max_append_tokens:
                continue

            if append_tokens not in gain_by_append_s:
                r = cost.Resume(append_tokens, prefix_tokens, self.b, spec.X_EVAL_TOKENS)
                gain_by_append_s[append_tokens] = self._unexposed_gain_s(r, miss, work)

            gain_s = gain_by_append_s[append_tokens]
            if gain_s is None:
                effect_s -= waste_s
            else:
                exposure_s = cost.staging_exposure_s(work, wait_s, turn.launch_elapsed_s)
                effect_s += gain_s - exposure_s

        return effect_s > 0

    def _unexposed_gain_s(self, r: cost.Resume, miss: cost.PrefixWork, work: cost.PrefixWork) -> float | None:
        """Return the gain before wait exposure, or ``None`` if staging would go unused.

        Args:
            r: R passed to inline cost.
            miss: Miss whose total s is read.
            work: Work passed to staged cost.

        Returns:
            The difference, or nothing when it is absent.
        """
        inline_s = cost.inline_cost(self.p, r).total_s
        ready_s = cost.offload_cost(self.p, r).total_s
        if ready_s > inline_s:
            return None

        unstaged_s = cost.offload_cost(self.p, r, miss.total_s, prefix_transfer_s=miss.transfer_s).total_s
        return min(inline_s, unstaged_s) - self._staged_cost(r, work).total_s

    def _finish_stage(self, turn: _Turn, _: int) -> None:
        """Mark a warm-up reusable when its prefix is still cached.

        Args:
            turn: Turn whose stage is read.
        """
        stage = turn.stage
        assert stage is not None
        if stage.joined or stage.survives(self.cache.get(turn.session)):
            entry = self.cache.put(turn.session, turn.aligned_tokens)
            assert entry is not None
            stage.generation = entry.generation

    def _return(self, turn: _Turn, now: int) -> None:
        """Handle a tool return and choose the route for the resumed turn.

        Args:
            turn: Turn whose resume is read.
            now: Now passed to missing.
        """
        r = turn.resume
        handle_tokens, recompute_tokens = self.missing(turn.session, r.prefix_tokens, now)
        miss = cost.prefix_work(self.p, r.prefix_tokens, handle_tokens, recompute_tokens)
        chosen, offload = self._select_route(turn, miss)
        self._record_return(turn, chosen, offload, handle_tokens, recompute_tokens, miss.total_s)
        self._schedule_response(turn, offload, now + _event_ticks(chosen.resume_s))

    def _select_route(self, turn: _Turn, miss: cost.PrefixWork) -> tuple[cost.Cost, bool]:
        """Select the route.

        Args:
            turn: Turn whose resume is read.
            miss: Miss whose total s is read.

        Returns:
            The select route.
        """
        r, stage, session = turn.resume, turn.stage, turn.session
        if stage is not None and turn.long and stage.survives(self.cache.get(session)):
            stage.joined = True
            self.cache.get(session, touch=True)
            return self._staged_cost(turn.resume, stage.work, turn.exposure_s(stage.work)), True

        unstaged = cost.offload_cost(self.p, r, miss.total_s, prefix_transfer_s=miss.transfer_s)
        offload = self.policy == "upstream_offload" or (
            self.policy != "decode_inline" and unstaged.total_s <= turn.inline.total_s
        )
        if offload:
            if miss.pulled_tokens:
                self.handles.pop(session, None)
            self.cache.get(session, touch=True)

            return unstaged, True
        return turn.inline, False

    def _record_return(
        self, turn: _Turn, chosen: cost.Cost, offload: bool, handle_tokens: int, recompute_tokens: int, missing_s: float
    ) -> None:
        """Append one completed turn to the replay rows.

        Args:
            turn: Turn whose stage is read.
            chosen: Chosen whose resume s is read.
            offload: Whether offload is enabled.
            handle_tokens: Handle tokens as a number.
            recompute_tokens: Recompute tokens as a number.
            missing_s: Missing s as a number.
        """
        stage = turn.stage
        used = stage is not None and stage.joined
        wasted_s = cost.staging_waste_s(stage.work, *self.waste_weights) if stage is not None and not used else 0.0

        r = turn.resume
        trace = turn.trace

        # The bound excludes queueing, refresh and waste, including any unaligned staged tail.
        base_offload = turn.ready.total_s - self.p.queue_s
        base = min(turn.inline.total_s, base_offload)
        gain_s, waste_s, effect_s = self._counterfactual(turn, chosen)

        _fields = {
            "provider": turn.window.provider,
            "b": self.b,
            "policy": self.policy,
            "window": turn.session,
            "turn": turn.index,
            "append_tokens": r.append_tokens,
            "prefix_tokens": r.prefix_tokens,
            "wait_s": trace.wait_s,
            "handle_tokens": handle_tokens,
            "recompute_tokens": recompute_tokens,
            "missing_s": missing_s,
            "long": turn.long,
        }

        _fields.update(
            {
                "predictor_target": _predictor_target(r.append_tokens, self.threshold_tokens),
                "staged": stage is not None,
                "staged_used": used,
                "offload": offload,
                "resume_s": chosen.resume_s,
                "victim_s": chosen.victim_s,
                "cost_s": chosen.total_s + wasted_s,
                "bound_s": base,
                "misroute_s": (base_offload if offload else turn.inline.total_s) - base,
            }
        )

        _fields.update(
            {
                "exposed_s": chosen.total_s - turn.ready.total_s if offload else 0.0,
                "wasted_s": wasted_s,
                "queue_s": self.p.queue_s if offload else 0.0,
                "counterfactual_gain_s": gain_s,
                "counterfactual_waste_s": waste_s,
                "counterfactual_effect_s": effect_s,
            }
        )

        self.rows.append(_fields)

        if self.policy == "predictive":
            if turn.window.provider not in self.history:
                self.history[turn.window.provider] = _History(self.threshold_tokens)
            self.history[turn.window.provider].observe(trace)

    def _schedule_response(self, turn: _Turn, offload: bool, response_tick: int) -> None:
        """Schedule decode completion and the cache update for a response.

        Args:
            turn: Turn whose resume is read.
            offload: When true, schedule.
            response_tick: Response tick passed to schedule.
        """
        r, trace, session = turn.resume, turn.trace, turn.session
        prompt_tokens = r.prefix_tokens + r.append_tokens
        end_tokens = prompt_tokens + trace.output_tokens
        decode_s = cost.decode_s(self.p, cost.Resume(0, end_tokens, self.b, spec.X_EVAL_TOKENS))
        done_tick = response_tick + _event_ticks(max(0, trace.output_tokens - 1) * decode_s)

        if offload:

            def cache_prompt(_: int) -> None:
                """Store the prompt prefix when an offloaded response starts."""
                self.cache.put(session, prompt_tokens)

            self.schedule(response_tick, _Event.CACHE_UPDATE, session, cache_prompt)

        self.schedule(done_tick, _Event.TURN_START, session, partial(self._finish_turn, turn, offload, end_tokens))

    def _counterfactual(self, turn: _Turn, reactive: cost.Cost) -> tuple[float, float, float]:
        """Compute the counterfactual.

        Args:
            turn: Turn whose launch work is read.
            reactive: Reactive whose total s is read.

        Returns:
            The counterfactual.
        """
        work = turn.launch_work
        if work is None:
            return 0.0, 0.0, 0.0
        waste_s = cost.staging_waste_s(work, *self.waste_weights)
        if not turn.long:
            return 0.0, waste_s, -waste_s
        staged = self._staged_cost(turn.resume, work, turn.exposure_s(work))
        gain_s = reactive.total_s - staged.total_s

        return gain_s, waste_s, gain_s

    def _finish_turn(self, turn: _Turn, offload: bool, end_tokens: int, now: int) -> None:
        """Finish the turn.

        Args:
            turn: Turn whose index is read.
            offload: When true, override the following value.
            end_tokens: End tokens passed to Handle.
            now: Now passed to tool call.
        """
        if turn.index + 1 == len(turn.window.resumes):
            self.handles.pop(turn.session, None)
            return
        if offload or self.inline_handles:
            self.handles[turn.session] = _Handle(end_tokens, now + _event_ticks(spec.SPEC_HANDLE_TTL_S))
        self.tool_call(turn.window, turn.session, turn.index + 1, now)


def _finite_seconds(value: float) -> bool:
    """Compute the finite seconds.

    Args:
        value: Value as a number.

    Returns:
        False.
    """
    if not isinstance(value, Real) or isinstance(value, bool):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def _validate_windows(p: cost.Parameters, windows: tuple[ReplayWindow, ...]) -> None:
    """Reject invalid validate windows.

    Args:
        p: P passed to validate turn.
        windows: Windows walked one window at a time.

    Raises:
        ValueError: Replay needs a nonempty tuple of windows.
    """
    if not isinstance(windows, tuple) or not windows:
        raise ValueError("replay needs a nonempty tuple of windows")

    source_orders: set[int] = set()

    for window in windows:
        _flag = not isinstance(window, ReplayWindow) or not isinstance(window.provider, str)

        _flag = _flag or not window.provider or not _finite_seconds(window.start_s)

        _flag = _flag or not isinstance(window.resumes, tuple) or not window.resumes

        if _flag:
            raise ValueError("replay windows need a provider, a finite start and a nonempty tuple of resumes")

        if window.start_us is not None and (
            type(window.start_us) is not int
            or not _finite_seconds(window.start_us)
            or window.start_us / MICROSECONDS_PER_SECOND != window.start_s
        ):
            raise ValueError("replay start microseconds must be an integer matching the start in seconds")

        if window.source_order is not None:
            if type(window.source_order) is not int or window.source_order < 0 or window.source_order in source_orders:
                raise ValueError("replay source orders must be unique nonnegative integers")
            source_orders.add(window.source_order)

        previous_end_tokens: int | None = None
        for turn in window.resumes:
            previous_end_tokens = _validate_turn(p, turn, previous_end_tokens)


def _validate_turn(p: cost.Parameters, turn: ToolResume, previous_end_tokens: int | None) -> int:
    """Validate a tool resume and return the prefix length for the next turn.

    Args:
        p: P whose context limit tokens is read.
        turn: Turn whose prefix tokens is read.
        previous_end_tokens: Previous end tokens as a number.

    Returns:
        The end tokens.

    Raises:
        ValueError: Replay windows must contain tool resumes.
    """
    if not isinstance(turn, ToolResume):
        raise ValueError("replay windows must contain tool resumes")

    counts = (turn.prefix_tokens, turn.append_tokens, turn.output_tokens)
    if any(type(tokens) is not int or tokens < 0 for tokens in counts) or turn.append_tokens == 0:
        raise ValueError("resume token counts must be nonnegative integers with a positive append")

    end_tokens = sum(counts)
    if (
        end_tokens > p.context_limit_tokens
        or turn.append_tokens > cost.max_append_tokens(p, turn.prefix_tokens)
        or (previous_end_tokens is not None and turn.prefix_tokens != previous_end_tokens)
    ):
        raise ValueError("expected contiguous context-fitting tool resumes")

    if not cost.is_nonnegative_seconds(turn.wait_s):
        raise ValueError("tool waits must be finite and nonnegative")
    if not cost.is_nonnegative_seconds(turn.prefix_ready_offset_s):
        raise ValueError("prefix readiness offsets must be finite and nonnegative")

    if (
        not isinstance(turn.tools, tuple)
        or not turn.tools
        or any(not isinstance(tool, str) or not tool for tool in turn.tools)
    ):
        raise ValueError("tool resumes need a nonempty tuple of tool names")

    offsets = turn.tool_emission_offsets_s

    _flag_2 = not isinstance(offsets, tuple) or (
        offsets
        and (
            len(offsets) != len(turn.tools)
            or any(not cost.is_nonnegative_seconds(offset) or offset > turn.wait_s for offset in offsets)
            or min(offsets) != 0
        )
    )

    if _flag_2:
        raise ValueError("tool emission offsets must match tool names and span from zero within the wait")

    return end_tokens


def _reference_threshold(p: cost.Parameters, b: int) -> int | None:
    """Compute the reference threshold.

    Args:
        p: P passed to exact thresholds.
        b: B passed to exact thresholds.

    Returns:
        The reference threshold.
    """
    return exact_thresholds(p, b, spec.X_EVAL_TOKENS, spec.X_EVAL_TOKENS, [0.0])[0]


def replay(
    p: cost.Parameters,
    windows: tuple[ReplayWindow, ...],
    b: int,
    policy: str,
    *,
    prediction_s: float = 0.0,
    force_recompute: bool = False,
    inline_handles: bool = False,
    waste: spec.WasteAssumptions = spec.SPEC_WASTE,
) -> pd.DataFrame:
    """Replay append-only windows and return one cost and loss breakdown per resume.

    Windows start at their first tool emission. On continuation, modeled
    response completion represents prefix readiness and only the remaining
    observed wait elapses. The event clock preserves exact source microseconds
    and rounds direct times and modeled durations to the nearest femtosecond.
    Within a tick, ready cache updates and turn starts precede tool returns,
    which precede independent stage launches. Causes still precede their effects.
    Source rank breaks ties within an event kind; unranked windows follow in input order.
    The free-staging bound excludes prefix refresh, staging waste and queueing.

    Args:
        p: Serving point that can accommodate the reference victim context.
        windows: Nonempty tuple of append-only windows. Each window has a
            provider, a finite Unix start time, at least one tool resume and
            optionally a unique nonnegative integer source rank.
            Resumes have contiguous integer token counts within the context
            limit, positive appends with room for one output token, nonempty
            tool names and finite nonnegative waits and readiness offsets in
            seconds. Emission offsets, if given, pair with tools, start at
            zero and fall within the wait.
        b: Number of active decode victims, from zero to one below the iteration
            token budget.
        policy: One of ``POLICIES``.
        prediction_s: Finite nonnegative launch delay from the first emission;
            warm-up also waits for prefix readiness.
        force_recompute: Recompute warm-ups without pulling from D.
        inline_handles: Let every turn kept on D also leave a handle covering
            its whole context, as a direct D request with placeholder transfer
            parameters does. Long resumes can then pull the prefix P lacks
            instead of recomputing it. The model does not charge D for holding
            these blocks.
        waste: Load assumptions that price wasted staging.

    Returns:
        Rows in modeled return order, with source-ranked window and turn indices,
        token counts, route decisions, and cost, bound and loss in seconds.

        ``predictor_target`` is the fixed-context classifier label; ``long`` is
        the ready-route decision at the actual prefix.

        Reactive rows price fixed launch work against the actual reactive
        route, assuming the staged work survives without changing other replay
        state. All three counterfactual fields are zero if no work could launch:

        - ``counterfactual_gain_s``: Signed route savings if the actual-prefix
          route reuses the work, otherwise zero.
        - ``counterfactual_waste_s``: Potential waste if the work goes unused.
        - ``counterfactual_effect_s``: The gain if reused, otherwise negative waste.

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

    if not cost.is_nonnegative_seconds(prediction_s):
        raise ValueError("prediction delay must be finite and nonnegative")
    if type(force_recompute) is not bool:
        raise ValueError("force_recompute must be a boolean")
    if type(inline_handles) is not bool:
        raise ValueError("inline_handles must be a boolean")
    _validate_windows(p, windows)

    return _run_replay(
        p, windows, b, policy, prediction_s, force_recompute, _reference_threshold(p, b), inline_handles, waste
    )


def _run_replay(
    p: cost.Parameters,
    windows: tuple[ReplayWindow, ...],
    b: int,
    policy: str,
    prediction_s: float,
    force_recompute: bool,
    threshold_tokens: int | None,
    inline_handles: bool = False,
    waste: spec.WasteAssumptions = spec.SPEC_WASTE,
) -> pd.DataFrame:
    """Run the replay.

    Args:
        p: P passed to Replay.
        windows: Windows used by this function.
        b: B passed to Replay.
        policy: Policy passed to Replay.
        prediction_s: Prediction s passed to Replay.
        force_recompute: Force recompute passed to Replay.
        threshold_tokens: Threshold tokens passed to Replay.
        inline_handles: Inline handles passed to Replay.
        waste: Waste passed to Replay.

    Returns:
        The run replay.
    """
    engine = _Replay(p, b, policy, prediction_s, force_recompute, threshold_tokens, inline_handles, waste)
    ranked_windows = sorted(windows, key=lambda window: (window.source_order is None, window.source_order))
    starts = [
        _event_ticks(window.start_s) if window.start_us is None else window.start_us * _TICKS_PER_MICROSECOND
        for window in ranked_windows
    ]
    origin = min(starts)

    for session, (window, start) in enumerate(zip(ranked_windows, starts, strict=True)):
        engine.schedule(start - origin, _Event.TURN_START, session, partial(engine.tool_call, window, session, 0))
    while engine.pending:
        tick, _, _, _, event = heappop(engine.pending)
        event(tick)
    return pd.DataFrame(engine.rows)


def main() -> None:
    """Run the spec-only reference replay and write CSVs and figures.

    Raises:
        RuntimeError: Replay violated the cost bound or gap decomposition.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracelab", type=Path, required=True, help="TraceLab v0.0.1 sanitized JSONL or JSONL.gz")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/model"))
    parser.add_argument("--prediction-s", type=float, default=0.0)
    parser.add_argument("--stage-mode", choices=("pull", "recompute"), default="pull")
    args = parser.parse_args()

    if not cost.is_nonnegative_seconds(args.prediction_s):
        parser.error("--prediction-s must be finite and nonnegative")
    outputs = gap_reports.report_paths(args.output_dir)
    manifest = args.output_dir / "gap_run.json"
    try:
        paths.validate_output_paths((spec.MODEL_SNAPSHOT, args.tracelab), (*outputs, manifest))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    p, revision = spec.load_spec()
    try:
        trace_sha256 = sha256_file(args.tracelab)
        trace = read_tracelab(args.tracelab, p.context_limit_tokens)
    except (OSError, EOFError, ValueError, ZlibError) as exc:
        parser.error(f"cannot read TraceLab input {args.tracelab}: {exc}")
    if not trace.windows:
        parser.error(f"no complete, context-fitting tool-return windows in TraceLab input {args.tracelab}")

    force_recompute = args.stage_mode == "recompute"
    reference_thresholds = {b: _reference_threshold(p, b) for b in spec.LOADS}
    parts = [
        _run_replay(p, trace.windows, b, policy, args.prediction_s, force_recompute, reference_thresholds[b])
        for b in spec.LOADS
        for policy in POLICIES
    ]
    frame = pd.concat(parts, ignore_index=True)

    if (
        not np.allclose(frame["cost_s"] - frame["bound_s"], frame[list(LOSSES)].sum(axis=1))
        or (frame["cost_s"] < frame["bound_s"] - 1e-12).any()
    ):
        raise RuntimeError("replay violated the cost bound or gap decomposition")

    with paths.stage_outputs(args.output_dir) as staged:
        _args = (staged, frame, p)

        _fields_2 = {"policies": POLICIES, "losses": LOSSES, "prediction_s": args.prediction_s}

        _fields_2.update({"force_recompute": force_recompute, "reference_thresholds": reference_thresholds})

        gap_reports.write_reports(*_args, **_fields_2)

        staged_reports = gap_reports.report_paths(staged)
        staged_manifest = staged / manifest.name

        provenance.write_manifest(
            staged_manifest,
            trace=args.tracelab,
            trace_sha256=trace_sha256,
            model_revision=revision,
            settings={
                "command": "gap",
                "params": "spec",
                "stage_mode": args.stage_mode,
                "prediction_s": args.prediction_s,
            },
            reports=staged_reports,
        )

        args.output_dir.mkdir(parents=True, exist_ok=True)
        for source, destination in zip(staged_reports, outputs, strict=True):
            paths.publish_output(source, destination)
        paths.publish_output(staged_manifest, manifest)


if __name__ == "__main__":
    main()
