"""Calibrated A100 cost-model replay for evaluating any ``BasePredictor``.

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
from analysis.predictors.base import BasePredictor, LabeledTurn, SessionRecord

DEFAULT_CALIBRATION_PATH = Path("results/measure-first-2026-12-05/model/a100_calibration_v2.json")


class _PrefixCache:
    """Block-aligned LRU prefix cache on P matching ``analysis.model.gap``."""

    def __init__(self, p: cost.Parameters) -> None:
        self._block_tokens = p.block_tokens
        self._capacity_tokens = p.p_capacity_tokens
        self._used_tokens = 0
        self._entries: OrderedDict[int, int] = OrderedDict()

    def get(self, session_idx: int, *, touch: bool = False) -> int:
        tokens = self._entries.get(session_idx, 0)
        if touch and tokens:
            self._entries.move_to_end(session_idx)
        return tokens

    def put(self, session_idx: int, prefix_tokens: int) -> int:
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
    """Load calibrated A100 serving parameters and waste assumptions."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return calibrate.parameters_from(payload), calibrate.waste_from(payload)


def _reference_threshold(p: cost.Parameters, b: int) -> float:
    l_star = exact_thresholds(p, b, spec.X_EVAL_TOKENS, spec.X_EVAL_TOKENS, [0.0])[0]
    return float("inf") if l_star is None else float(l_star)


def _fit_sessions_to_context(
    sessions: Sequence[SessionRecord], max_context: int
) -> list[tuple[int, int, int, list[tuple[LabeledTurn, int, int]]]]:
    """Build contiguous context-fitting replay prefixes per session."""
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
    predictor: BasePredictor,
    turn: LabeledTurn,
    threshold_tokens: float,
    work: cost.PrefixWork,
    miss: cost.PrefixWork,
    prediction_s: float,
) -> bool:
    estimate = predictor.predict(turn.features, threshold_tokens)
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


def replay_policy_cost(
    sessions: Sequence[SessionRecord],
    p: cost.Parameters,
    waste: spec.WasteAssumptions,
    b: int,
    policy_mode: str,
    *,
    predictor_factory: Callable[[], BasePredictor] | None = None,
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
    """
    if policy_mode not in {"reactive", "stage_always", "oracle", "predictor"}:
        raise ValueError(f"unsupported policy_mode {policy_mode!r}")
    if policy_mode == "predictor" and predictor_factory is None:
        raise ValueError("predictor_factory is required for policy_mode='predictor'")

    predictor: BasePredictor | None = None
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

            staged_work: cost.PrefixWork | None = None
            if policy_mode != "reactive" and prediction_s < wait_s and 0 < aligned <= p.p_capacity_tokens:
                cached = min(aligned, cache.get(s_idx))
                covered = min(aligned, handle_tokens) if now_s < handle_expiry_s else 0
                m_h = max(0, covered - cached)
                m_r = aligned - max(cached, covered)
                work = cost.prefix_work(p, aligned, m_h, m_r)
                if work.pulled_tokens or work.recompute_s:
                    cached_full = min(prefix, cache.get(s_idx))
                    cov_full = min(prefix, handle_tokens) if now_s < handle_expiry_s else 0
                    miss_at_launch = cost.prefix_work(
                        p, prefix, max(0, cov_full - cached_full), prefix - max(cached_full, cov_full)
                    )

                    do_stage = False
                    if policy_mode == "stage_always":
                        do_stage = True
                    elif policy_mode == "oracle":
                        if is_long:
                            unstaged = cost.offload_cost(
                                p, r, miss_at_launch.total_s, prefix_transfer_s=miss_at_launch.transfer_s
                            )
                            staged_c = cost.offload_cost(
                                p,
                                r,
                                cost.staging_exposure_s(work, wait_s - prediction_s),
                                prefill_tail_tokens=prefix % p.block_tokens,
                                prefix_transfer_s=work.transfer_s,
                            )
                            do_stage = staged_c.total_s < min(inline.total_s, unstaged.total_s)
                    elif predictor is not None:
                        do_stage = _should_stage_from_estimate(
                            p,
                            waste_weights,
                            predictor,
                            turn,
                            threshold_tokens,
                            work,
                            miss_at_launch,
                            prediction_s,
                        )

                    if do_stage:
                        staged_work = work
                        if work.pulled_tokens:
                            handle_tokens = 0
                            handle_expiry_s = -1.0
                        if now_s + prediction_s + work.total_s <= now_s + wait_s:
                            cache.put(s_idx, aligned)

            cached_ret = min(prefix, cache.get(s_idx))
            cov_ret = min(prefix, handle_tokens) if now_s < handle_expiry_s else 0
            miss_ret = cost.prefix_work(p, prefix, max(0, cov_ret - cached_ret), prefix - max(cached_ret, cov_ret))

            used_stage = False
            if staged_work is not None and is_long:
                used_stage = True
                chosen = cost.offload_cost(
                    p,
                    r,
                    cost.staging_exposure_s(staged_work, wait_s - prediction_s),
                    prefill_tail_tokens=prefix % p.block_tokens,
                    prefix_transfer_s=staged_work.transfer_s,
                )
                offload = True
                cache.put(s_idx, aligned)
            else:
                unstaged = cost.offload_cost(p, r, miss_ret.total_s, prefix_transfer_s=miss_ret.transfer_s)
                if unstaged.total_s <= inline.total_s:
                    chosen = unstaged
                    offload = True
                    if miss_ret.pulled_tokens:
                        handle_tokens = 0
                        handle_expiry_s = -1.0
                else:
                    chosen = inline
                    offload = False

            wasted_s = (
                cost.staging_waste_s(staged_work, *waste_weights) if staged_work is not None and not used_stage else 0.0
            )
            exposed_s = chosen.total_s - ready.total_s if offload else 0.0
            bound_s = min(inline.total_s, ready.total_s - p.queue_s)

            total_cost_s += chosen.total_s + wasted_s
            total_bound_s += bound_s
            total_wasted_s += wasted_s
            total_exposed_s += exposed_s

            n_turns += 1
            n_long += int(is_long)
            n_staged += int(staged_work is not None)
            n_staged_used += int(used_stage)
            n_offload += int(offload)

            if predictor is not None:
                predictor.update(turn.features, turn.append_tokens, turn.wait_s)

            prompt_tokens = prefix + turn.append_tokens
            if offload:
                cache.put(s_idx, prompt_tokens)
            end_tokens = prompt_tokens + out_tok
            decode_s = cost.decode_s(p, cost.Resume(0, end_tokens, b, spec.X_EVAL_TOKENS))
            now_s += wait_s + chosen.resume_s + max(0, out_tok - 1) * decode_s
            if offload or inline_handles:
                handle_tokens = end_tokens
                handle_expiry_s = now_s + spec.SPEC_HANDLE_TTL_S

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
