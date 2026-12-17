"""Calibrated A100 cost-model replay for evaluating any ``ProxyPredictor``.

Replays session turns through the exact ``analysis.model.cost`` equations and
``a100_calibration_v2.json`` serving parameters to quantify end-to-end resume
plus victim cost savings relative to ``reactive`` and ``oracle``.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Callable, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

from analysis.model import calibrate, cost, spec
from analysis.model.solver import exact_thresholds
from analysis.predictors.base import SessionRecord
from proxy.predictors.base import LabeledTurn, ProxyPredictor

DEFAULT_CALIBRATION_PATH = Path("results/measure-first-2026-12-05/model/a100_calibration_v2.json")


class _PrefixCache:
    """Block-aligned LRU prefix cache on P matching ``analysis.model.gap``.

    Args:
        p: P whose block tokens is read.
    """

    def __init__(self, p: cost.Parameters) -> None:
        self._block_tokens = p.block_tokens

        self._capacity_tokens = p.p_capacity_tokens

        self._used_tokens = 0

        self._entries: OrderedDict[int, int] = OrderedDict()

    def get(self, session_idx: int, *, touch: bool = False) -> int:
        """Return the value.

        Args:
            session_idx: Session index passed to move to end.
            touch: When true, move to end.

        Returns:
            The tokens.
        """
        tokens = self._entries.get(session_idx, 0)

        if touch and tokens:
            self._entries.move_to_end(session_idx)

        return tokens

    def put(self, session_idx: int, prefix_tokens: int) -> int:
        """Store.

        Args:
            session_idx: Session index passed to move to end.
            prefix_tokens: Prefix tokens as a number.

        Returns:
            The put.
        """
        prev_tokens = self._entries.get(session_idx, 0)

        aligned = max(prefix_tokens // self._block_tokens * self._block_tokens, prev_tokens)

        if not 0 < aligned <= self._capacity_tokens:
            return prev_tokens

        self._entries[session_idx] = aligned

        self._entries.move_to_end(session_idx)

        self._used_tokens += aligned - prev_tokens

        while self._used_tokens > self._capacity_tokens:
            _, evicted = self._entries.popitem(last=False)

            self._used_tokens -= evicted

        return aligned


def load_calibrated_setup(
    path: Path = DEFAULT_CALIBRATION_PATH,
) -> tuple[cost.Parameters, spec.WasteAssumptions]:
    """Load calibrated A100 serving parameters and waste assumptions.

    Args:
        path: Path whose read text is read.

    Returns:
        The parameters from and the waste from.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))

    return calibrate.parameters_from(payload), calibrate.waste_from(payload)


def _reference_threshold(p: cost.Parameters, b: int) -> float:
    """Compute the reference threshold.

    Args:
        p: P passed to exact thresholds.
        b: B passed to exact thresholds.

    Returns:
        The reference threshold.
    """
    l_star = exact_thresholds(p, b, spec.X_EVAL_TOKENS, spec.X_EVAL_TOKENS, [0.0])[0]

    return float("inf") if l_star is None else float(l_star)


def _fit_sessions_to_context(
    sessions: Sequence[SessionRecord], max_context: int
) -> list[tuple[int, int, int, list[tuple[LabeledTurn, int, int]]]]:
    """Build contiguous context-fitting replay prefixes per session.

    Args:
        sessions: Sessions used by this function.
        max_context: Max context as a number.

    Returns:
        The fit sessions to context.
    """
    out: list[tuple[int, int, int, list[tuple[LabeledTurn, int, int]]]] = []

    for s_idx, sess in enumerate(sessions):
        if not sess.turns or not sess.has_real_waits:
            continue

        first_prefix = sess.turns[0].features.prefix_tokens

        prefix = int(first_prefix) if first_prefix is not None and first_prefix > 0 else max(1, sess.initial_tokens)

        items: list[tuple[LabeledTurn, int, int]] = []

        for k, turn in enumerate(sess.turns):
            out_tok = (
                int(sess.turns[k + 1].features.assistant_tokens or 32)
                if k + 1 < len(sess.turns)
                else max(1, sess.final_tokens)
            )

            if prefix + turn.append_tokens + max(1, out_tok) > max_context:
                break

            items.append((turn, prefix, out_tok))

            prefix += turn.append_tokens + out_tok

        if items:
            out.append((s_idx, prefix, len(items), items))

    return out


def _should_stage_from_estimate(
    p: cost.Parameters,
    waste_weights: tuple[float, float],
    predictor: ProxyPredictor,
    turn: LabeledTurn,
    threshold_tokens: float,
    work: cost.PrefixWork,
    miss: cost.PrefixWork,
    prediction_s: float,
) -> bool:
    """Compute the should stage from estimate.

    Args:
        p: P used by this function.
        waste_weights: Waste weights used by this function.
        predictor: Predictor to query.
        turn: Turn whose features is read.
        threshold_tokens: Threshold tokens passed to predict.
        work: Work whose total s is read.
        miss: Miss whose total s is read.
        prediction_s: Prediction s as a number.

    Returns:
        The should stage from estimate.
    """
    estimate = predictor.predict_turn(turn.features, threshold_tokens)

    if not estimate.waits_s or work.total_s <= 0 or miss.total_s <= 0:
        return False

    c_waste_s = cost.staging_waste_s(work, *waste_weights)

    waits = estimate.waits_s[-256:]

    hidden_s = fmean(min(work.total_s, max(0.0, w - prediction_s)) for w in waits)

    gain_s = hidden_s - (work.total_s - miss.total_s)

    if gain_s <= 0:
        return False

    p_req = c_waste_s / (c_waste_s + gain_s)

    return estimate.p_long > p_req


def _planned_stage(
    policy_mode: str,
    prediction_s: float,
    wait_s: float,
    aligned: int,
    p: cost.Parameters,
    session_idx: int,
    cache: _PrefixCache,
    now_s: float,
    handle_tokens: int,
    handle_expiry_s: float,
    prefix: int,
    is_long: bool,
    resume: cost.Resume,
    inline: Any,
    waste_weights: tuple[float, float],
    predictor: ProxyPredictor | None,
    turn: LabeledTurn,
    threshold_tokens: int,
) -> tuple[cost.PrefixWork | None, int, float]:
    """Decide whether this wait should stage a prefix, and update the handle.

    Args:
        policy_mode: Replay policy name.
        prediction_s: Delay before staging can start.
        wait_s: Recorded tool wait.
        aligned: Block-aligned prefix length.
        p: Serving parameters.
        session_idx: Index of the session in the fitted list.
        cache: Prefix cache updated when staging finishes in time.
        now_s: Current replay time.
        handle_tokens: Tokens covered by the live handle.
        handle_expiry_s: Time at which that handle expires.
        prefix: Full prefix length before alignment.
        is_long: Whether offload is cheaper than inline without staging.
        resume: Resume request used by the oracle comparison.
        inline: Inline cost of that resume.
        waste_weights: Coefficients passed to a predictor decision.
        predictor: Fitted predictor, or None for the fixed policies.
        turn: Turn being replayed.
        threshold_tokens: Reference threshold for the predictor.

    Returns:
        Staged prefix work, or None, plus the handle length and expiry.
    """
    staged_work: cost.PrefixWork | None = None

    if not (policy_mode != "reactive" and prediction_s < wait_s and 0 < aligned <= p.p_capacity_tokens):
        return staged_work, handle_tokens, handle_expiry_s

    cached = min(aligned, cache.get(session_idx))

    covered = min(aligned, handle_tokens) if now_s < handle_expiry_s else 0

    work = cost.prefix_work(p, aligned, max(0, covered - cached), aligned - max(cached, covered))

    if not (work.pulled_tokens or work.recompute_s):
        return staged_work, handle_tokens, handle_expiry_s

    cached_full = min(prefix, cache.get(session_idx))

    cov_full = min(prefix, handle_tokens) if now_s < handle_expiry_s else 0

    miss_at_launch = cost.prefix_work(p, prefix, max(0, cov_full - cached_full), prefix - max(cached_full, cov_full))

    do_stage = False

    if policy_mode == "stage_always":
        do_stage = True
    elif policy_mode == "oracle":
        if is_long:
            unstaged = cost.offload_cost(p, resume, miss_at_launch.total_s, prefix_transfer_s=miss_at_launch.transfer_s)

            staged_c = cost.offload_cost(
                p,
                resume,
                cost.staging_exposure_s(work, wait_s - prediction_s),
                prefill_tail_tokens=prefix % p.block_tokens,
                prefix_transfer_s=work.transfer_s,
            )

            do_stage = staged_c.total_s < min(inline.total_s, unstaged.total_s)
    elif predictor is not None:
        estimate = (p, waste_weights, predictor, turn, threshold_tokens)

        estimate += (work, miss_at_launch, prediction_s)

        do_stage = _should_stage_from_estimate(*estimate)

    if do_stage:
        staged_work = work

        if work.pulled_tokens:
            handle_tokens = 0

            handle_expiry_s = -1.0

        if now_s + prediction_s + work.total_s <= now_s + wait_s:
            cache.put(session_idx, aligned)

    return staged_work, handle_tokens, handle_expiry_s


def _route_choice(
    staged_work: cost.PrefixWork | None,
    is_long: bool,
    p: cost.Parameters,
    resume: cost.Resume,
    wait_s: float,
    prediction_s: float,
    prefix: int,
    miss_return: cost.PrefixWork,
    inline: Any,
    cache: _PrefixCache,
    session_idx: int,
    aligned: int,
    handle_tokens: int,
    handle_expiry_s: float,
) -> tuple[Any, bool, bool, int, float]:
    """Choose the inline or offload cost after an optional staged prefix.

    Args:
        staged_work: Prefix work staged during the wait, if any.
        is_long: Whether the turn is cheaper to offload.
        p: Serving parameters.
        resume: Resume request being costed.
        wait_s: Recorded tool wait.
        prediction_s: Delay before staging started.
        prefix: Full prefix length.
        miss_return: Prefix work still missing when the tool returns.
        inline: Inline cost of the resume.
        cache: Prefix cache updated when the staged prefix is used.
        session_idx: Index of the session in the fitted list.
        aligned: Block-aligned prefix length.
        handle_tokens: Tokens covered by the live handle.
        handle_expiry_s: Time at which that handle expires.

    Returns:
        Chosen cost, whether it offloads, whether staging was used, and the handle.
    """
    if staged_work is not None and is_long:
        chosen = cost.offload_cost(
            p,
            resume,
            cost.staging_exposure_s(staged_work, wait_s - prediction_s),
            prefill_tail_tokens=prefix % p.block_tokens,
            prefix_transfer_s=staged_work.transfer_s,
        )

        cache.put(session_idx, aligned)

        return chosen, True, True, handle_tokens, handle_expiry_s

    unstaged = cost.offload_cost(p, resume, miss_return.total_s, prefix_transfer_s=miss_return.transfer_s)

    if unstaged.total_s <= inline.total_s:
        if miss_return.pulled_tokens:
            handle_tokens = 0

            handle_expiry_s = -1.0

        return unstaged, True, False, handle_tokens, handle_expiry_s

    return inline, False, False, handle_tokens, handle_expiry_s


def _account_turn(
    staged_work: cost.PrefixWork | None,
    used_stage: bool,
    waste_weights: tuple[float, float],
    chosen: Any,
    ready: Any,
    offload: bool,
    inline: Any,
    p: cost.Parameters,
    is_long: bool,
    totals: tuple[float, float, float, float],
    counts: tuple[int, int, int, int, int],
    predictor: ProxyPredictor | None,
    turn: LabeledTurn,
    prefix: int,
    cache: _PrefixCache,
    session_idx: int,
    out_tokens: int,
    victims: int,
    wait_s: float,
    now_s: float,
    inline_handles: bool,
    handle_tokens: int,
    handle_expiry_s: float,
) -> tuple[tuple[float, float, float, float], tuple[int, int, int, int, int], float, int, float]:
    """Add this turn's cost and advance the replay clock and handle.

    Args:
        staged_work: Prefix work staged during the wait, if any.
        used_stage: Whether that staged work was the chosen route.
        waste_weights: Coefficients for unused staging.
        chosen: Cost of the selected route.
        ready: Offload cost with no prefix miss.
        offload: Whether the selected route offloads.
        inline: Inline cost of the resume.
        p: Serving parameters.
        is_long: Whether offload is cheaper than inline without staging.
        totals: Cost, bound, wasted, and exposed seconds so far.
        counts: Turn, long, staged, used, and offload counts so far.
        predictor: Predictor updated after the turn, or None.
        turn: Turn being replayed.
        prefix: Full prefix length.
        cache: Prefix cache updated when the route offloads.
        session_idx: Index of the session in the fitted list.
        out_tokens: Output tokens that follow this turn.
        victims: Active decode batch size.
        wait_s: Recorded tool wait.
        now_s: Replay time before this turn.
        inline_handles: Whether inline turns also refresh the handle.
        handle_tokens: Tokens covered by the live handle.
        handle_expiry_s: Time at which that handle expires.

    Returns:
        Updated totals and counts, the new time, and the handle length and expiry.
    """
    cost_s, bound_s, wasted_total_s, exposed_total_s = totals

    n_turns, n_long, n_staged, n_staged_used, n_offload = counts

    wasted_s = cost.staging_waste_s(staged_work, *waste_weights) if staged_work is not None and not used_stage else 0.0

    exposed_s = chosen.total_s - ready.total_s if offload else 0.0

    cost_s += chosen.total_s + wasted_s

    bound_s += min(inline.total_s, ready.total_s - p.queue_s)

    wasted_total_s += wasted_s

    exposed_total_s += exposed_s

    n_turns += 1

    n_long += int(is_long)

    n_staged += int(staged_work is not None)

    n_staged_used += int(used_stage)

    n_offload += int(offload)

    if predictor is not None:
        predictor.update_turn(turn.features, turn.append_tokens, turn.wait_s)

    prompt_tokens = prefix + turn.append_tokens

    if offload:
        cache.put(session_idx, prompt_tokens)

    end_tokens = prompt_tokens + out_tokens

    decode_s = cost.decode_s(p, cost.Resume(0, end_tokens, victims, spec.X_EVAL_TOKENS))

    now_s += wait_s + chosen.resume_s + max(0, out_tokens - 1) * decode_s

    if offload or inline_handles:
        handle_tokens = end_tokens

        handle_expiry_s = now_s + spec.SPEC_HANDLE_TTL_S

    return (
        (cost_s, bound_s, wasted_total_s, exposed_total_s),
        (n_turns, n_long, n_staged, n_staged_used, n_offload),
        now_s,
        handle_tokens,
        handle_expiry_s,
    )


def replay_policy_cost(
    sessions: Sequence[SessionRecord],
    p: cost.Parameters,
    waste: spec.WasteAssumptions,
    b: int,
    policy_mode: str,
    *,
    predictor_factory: Callable[[], ProxyPredictor] | None = None,
    train_turns: Sequence[LabeledTurn] = (),
    prediction_s: float = 0.05,
    inline_handles: bool = False,
) -> dict[str, Any]:
    """Replay sessions under ``reactive``, ``stage_always``, ``oracle``, or ``predictor``.

    Args:
        sessions: Evaluation sessions with real wait durations.
        p: Validated serving parameters.
        waste: Staging waste coefficients.
        b: Number of active decode victims on D.
        policy_mode: One of ``reactive``, ``stage_always``, ``oracle``, or ``predictor``.
        predictor_factory: Factory for ``policy_mode == "predictor"``.
        train_turns: Offline training turns fitted prior to replay when provided.
        prediction_s: Launch delay before staging starts, in seconds.
        inline_handles: Whether inline D turns also emit handles.

    Returns:
        Summary dictionary with total cost, route counts, and staging stats.

    Raises:
        ValueError: Unsupported policy_mode.
    """
    if policy_mode not in {"reactive", "stage_always", "oracle", "predictor"}:
        raise ValueError(f"unsupported policy_mode {policy_mode!r}")

    if policy_mode == "predictor" and predictor_factory is None:
        raise ValueError("predictor_factory is required for policy_mode='predictor'")

    predictor: ProxyPredictor | None = None

    if predictor_factory is not None:
        predictor = predictor_factory()

        if train_turns:
            predictor.fit_offline(train_turns)

    cache = _PrefixCache(p)

    waste_weights = spec.staging_waste_coefficients(b, waste)

    threshold_tokens = _reference_threshold(p, b)

    fitted = _fit_sessions_to_context(sessions, p.context_limit_tokens)

    total_cost_s = 0.0

    total_bound_s = 0.0

    total_wasted_s = 0.0

    total_exposed_s = 0.0

    n_turns = 0

    n_long = 0

    n_staged = 0

    n_staged_used = 0

    n_offload = 0

    for s_idx, _, _, items in fitted:
        now_s = 0.0

        handle_tokens = 0

        handle_expiry_s = -1.0

        for turn, prefix, out_tok in items:
            wait_s = float(turn.wait_s or 0.0)

            r = cost.Resume(turn.append_tokens, prefix, b, spec.X_EVAL_TOKENS)

            inline = cost.inline_cost(p, r)

            ready = cost.offload_cost(p, r)

            is_long = ready.total_s <= inline.total_s

            aligned = prefix // p.block_tokens * p.block_tokens

            staged_work, handle_tokens, handle_expiry_s = _planned_stage(
                policy_mode,
                prediction_s,
                wait_s,
                aligned,
                p,
                s_idx,
                cache,
                now_s,
                handle_tokens,
                handle_expiry_s,
                prefix,
                is_long,
                r,
                inline,
                waste_weights,
                predictor,
                turn,
                threshold_tokens,
            )

            cached_ret = min(prefix, cache.get(s_idx))

            cov_ret = min(prefix, handle_tokens) if now_s < handle_expiry_s else 0

            miss_ret = cost.prefix_work(p, prefix, max(0, cov_ret - cached_ret), prefix - max(cached_ret, cov_ret))

            chosen, offload, used_stage, handle_tokens, handle_expiry_s = _route_choice(
                staged_work,
                is_long,
                p,
                r,
                wait_s,
                prediction_s,
                prefix,
                miss_ret,
                inline,
                cache,
                s_idx,
                aligned,
                handle_tokens,
                handle_expiry_s,
            )

            (totals, counts, now_s, handle_tokens, handle_expiry_s) = _account_turn(
                staged_work,
                used_stage,
                waste_weights,
                chosen,
                ready,
                offload,
                inline,
                p,
                is_long,
                (total_cost_s, total_bound_s, total_wasted_s, total_exposed_s),
                (n_turns, n_long, n_staged, n_staged_used, n_offload),
                predictor,
                turn,
                prefix,
                cache,
                s_idx,
                out_tok,
                b,
                wait_s,
                now_s,
                inline_handles,
                handle_tokens,
                handle_expiry_s,
            )

            total_cost_s, total_bound_s, total_wasted_s, total_exposed_s = totals

            n_turns, n_long, n_staged, n_staged_used, n_offload = counts

    return {
        "policy": predictor.name if predictor is not None else policy_mode,
        "b": b,
        "inline_handles": inline_handles,
        "n_sessions": len(fitted),
        "n_turns": n_turns,
        "n_long": n_long,
        "cost_s": total_cost_s,
        "bound_s": total_bound_s,
        "wasted_s": total_wasted_s,
        "exposed_s": total_exposed_s,
        "n_staged": n_staged,
        "n_staged_used": n_staged_used,
        "offload_frac": n_offload / n_turns if n_turns else 0.0,
    }
