"""Build deterministic replay plans from session JSONL without a server.

The planner validates trace-wide tokenizer settings, selects eligible
sessions, and delegates per-session token budgeting to ``plan_session``.
Capture validation and live replay use the same plans and report format.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from common.util import sha256_file, stable_hash
from replayer.options import ReplayOptions
from replayer.session import DroppedSession, SessionPlan, plan_session
from replayer.tokens import ChatTokenizer
from traces.schema import load_sessions

log = logging.getLogger("replayer")


def _trace_tokenizer(opts: ReplayOptions, sessions: list[Any]) -> ChatTokenizer:
    """Check tokenizer agreement and return the tokenizer used for planning.

    Args:
        opts: Replay options naming the serving tokenizer and filler corpus.
        sessions: Eligible sessions whose pins and templates must agree.

    Returns:
        A tokenizer configured with the shared template and revision pin.

    Raises:
        ValueError: If a pin, template, or revision disagrees across the file.
    """
    pinned_mismatches = sorted(
        {s.tokenizer for s in sessions if s.meta.get("tokenizer_revision") and s.tokenizer != opts.tokenizer}
    )
    if pinned_mismatches:
        raise ValueError(f"pinned trace tokenizer {pinned_mismatches} does not match replay tokenizer {opts.tokenizer}")

    template_kwargs = sessions[0].chat_template_kwargs or {}
    if any((session.chat_template_kwargs or {}) != template_kwargs for session in sessions):
        raise ValueError(f"{opts.sessions_file} mixes chat_template_kwargs")

    revisions = {s.meta.get("tokenizer_revision") for s in sessions if s.tokenizer == opts.tokenizer}
    if len(revisions) > 1:
        raise ValueError(f"{opts.sessions_file} mixes revisions of {opts.tokenizer}")

    tok = ChatTokenizer(
        opts.tokenizer,
        opts.filler_corpus,
        opts.filler_seed,
        revision=next(iter(revisions), None),
        chat_template_kwargs=template_kwargs,
    )

    mismatched = sorted({s.tokenizer for s in sessions if s.tokenizer != opts.tokenizer})
    if mismatched:
        log.warning(
            "sessions were tokenized with %s, serving tokenizer is %s; lengths are used as given",
            mismatched,
            opts.tokenizer,
        )

    return tok


def _collect_plans(
    opts: ReplayOptions, sessions: list[Any], tok: ChatTokenizer
) -> tuple[list[SessionPlan], dict[str, str]]:
    """Plan sessions in shuffled order, reusing them only when that is allowed.

    Args:
        opts: Replay options naming the seed, session count, and token budget.
        sessions: Eligible sessions in file order.
        tok: Tokenizer used to budget each kept turn.

    Returns:
        Retained plans and the drop reason for each rejected replay id.

    Raises:
        ValueError: If the requested session count exceeds the file without reuse.
    """
    rng = np.random.default_rng([opts.seed, stable_hash("session-order")])
    order = rng.permutation(len(sessions)).tolist()
    want = opts.num_sessions or len(sessions)
    if want > len(sessions) and not opts.allow_repeat:
        raise ValueError(
            f"num_sessions={want} > {len(sessions)} sessions in file; set replay.allow_repeat=true to reuse"
        )

    plans: list[SessionPlan] = []
    dropped: dict[str, str] = {}
    copy_idx = 0
    pos = 0

    # Cycle the shuffled order only when the caller allows session reuse.
    while len(plans) < want:
        if pos == len(order):
            if not opts.allow_repeat or not plans:
                break
            copy_idx += 1
            pos = 0

        s = sessions[order[pos]]
        pos += 1

        replay_id = s.session_id if copy_idx == 0 else f"{s.session_id}#{copy_idx}"
        # Salt repeated prompts so different copies cannot share cached KV.
        salt = None if copy_idx == 0 else f"copy{copy_idx}-{stable_hash(replay_id)}"
        try:
            plans.append(plan_session(s, tok, opts.max_model_len, opts.margin_tokens, replay_id, salt))
        except DroppedSession as e:
            dropped[replay_id] = str(e)

    return plans, dropped


def build_plans(
    opts: ReplayOptions, *, session_ids: set[str] | None = None
) -> tuple[list[SessionPlan], dict[str, Any]]:
    """Return replay plans and a report for a schema-valid trace file.

    With ``session_ids``, only matching rows are eligible for planning and
    tokenizer agreement checks. The report still counts and hashes the full file.

    Eligible rows must agree on template options (null and empty are equivalent).
    Rows with a revision pin must name the configured tokenizer. Rows that name
    the configured tokenizer must agree on the revision, including whether one
    is set. A different tokenizer without a pin is allowed with a warning.

    Args:
        opts: Replay options, including the input file, tokenizer and budget.
        session_ids: IDs that passed capture validation, or None to plan the full file.

    Returns:
        The retained plans and a report that counts drops and truncation.

    Raises:
        ValueError: If the trace is invalid, no sessions are eligible, tokenizer settings
            conflict, a kept turn lacks a valid recorded wait, or the requested session
            count exceeds the eligible count without reuse.
    """
    sessions = load_sessions(opts.sessions_file)
    n_in_file = len(sessions)
    if session_ids is not None:
        sessions = [s for s in sessions if s.session_id in session_ids]
    if not sessions:
        raise ValueError(f"{opts.sessions_file} has no sessions")

    tok = _trace_tokenizer(opts, sessions)
    plans, dropped = _collect_plans(opts, sessions, tok)
    n_trunc = sum(p.truncated for p in plans)

    report = {
        "sessions_file": str(opts.sessions_file),
        "sessions_file_sha256": sha256_file(opts.sessions_file),
        "n_in_file": n_in_file,
        "n_eligible": len(sessions),
        "n_planned": len(plans),
        "n_dropped": len(dropped),
        "dropped": dropped,
        "n_truncated": n_trunc,
        "turns_trace": sum(p.n_turns_trace for p in plans),
        "turns_planned": sum(len(p.turns) for p in plans),
    }

    report.update(
        {
            "max_model_len": opts.max_model_len,
            "margin_tokens": opts.margin_tokens,
            "budget_tokens": opts.max_model_len - opts.margin_tokens,
            "total_tokens_p50": float(np.median([p.total_tokens for p in plans])) if plans else None,
            "total_tokens_max": max((p.total_tokens for p in plans), default=None),
        }
    )

    return plans, report
