"""Adapt converted traces to the same turn inputs the live proxy sees."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from proxy.category import category_key
from replayer.latency import LatencyModel
from replayer.session import DroppedSession, plan_session
from replayer.tokens import ChatTokenizer
from traces.schema import Session


@dataclass(frozen=True)
class ReplaySettings:
    """Specify the replay inputs that affect turn lengths and waits.

    Attributes:
        max_model_len: Context limit in tokens, before reserving the margin.
        margin_tokens: Tokens reserved for generation or replay overhead.
        latency_model: Path to the replayer's model for unrecorded waits.
        seed: Seed for modeled waits.
        filler_corpus: Optional corpus for observations without text.
        filler_seed: Seed for filler token IDs.
    """

    max_model_len: int = 40960
    margin_tokens: int = 512
    latency_model: Path = Path("deploy/latency.yaml")
    seed: int = 0
    filler_corpus: Path | None = None
    filler_seed: int = 0


DEFAULT_REPLAY_SETTINGS = ReplaySettings()


@dataclass(frozen=True)
class ReplayTurn:
    """Carry one planned turn's event features and resume outcome.

    Attributes:
        session_id: Trace session ID.
        turn_idx: Zero-based index in the trace session.
        categories: Categories aligned with observations, including non-tools.
        lengths: Individual raw output lengths, in tokens.
        append_tokens: Full appended segment length, including template tokens.
        wait_s: Unscaled replay wait, in seconds.
    """

    session_id: str
    turn_idx: int
    categories: list[str | None]
    lengths: list[int]
    append_tokens: int
    wait_s: float


def replay_turns(benchmark: str, sessions: list[Session], settings: ReplaySettings) -> Iterator[ReplayTurn]:
    """Yield replayable turns in trace order, with the exact append and wait."""
    if not sessions:
        return
    if not 0 <= settings.margin_tokens < settings.max_model_len:
        raise ValueError("margin_tokens must be nonnegative and below max_model_len")
    first = sessions[0]
    revision = first.meta.get("tokenizer_revision")
    template = getattr(first, "chat_template_kwargs", None)
    if any(
        (session.tokenizer, session.meta.get("tokenizer_revision"), getattr(session, "chat_template_kwargs", None))
        != (first.tokenizer, revision, template)
        for session in sessions
    ):
        raise ValueError("trace mixes tokenizers, tokenizer revisions or chat templates")
    kwargs: dict[str, Any] = {}
    if revision is not None:
        kwargs["revision"] = revision
    if template is not None:
        kwargs["chat_template_kwargs"] = template
    tokenizer = ChatTokenizer(first.tokenizer, settings.filler_corpus, settings.filler_seed, **kwargs)
    latency = LatencyModel.from_file(settings.latency_model, settings.seed)
    for session in sessions:
        try:
            plan = plan_session(session, tokenizer, latency, settings.max_model_len, settings.margin_tokens)
        except DroppedSession:
            continue
        for turn in plan.turns:
            yield ReplayTurn(
                session.session_id,
                turn.turn_idx,
                [category_key(benchmark, call) for call in turn.tool_calls],
                [observation["output_len_tokens"] for observation in turn.observations],
                len(turn.segment_ids),
                turn.wait_s,
            )


def add_replay_options(parser: argparse.ArgumentParser) -> None:
    """Expose the same planner settings on both offline commands."""
    defaults = DEFAULT_REPLAY_SETTINGS
    parser.add_argument("--max-model-len", type=int, default=defaults.max_model_len)
    parser.add_argument("--margin-tokens", type=int, default=defaults.margin_tokens)
    parser.add_argument("--latency-model", type=Path, default=defaults.latency_model)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--filler-corpus", type=Path)
    parser.add_argument("--filler-seed", type=int, default=defaults.filler_seed)


def replay_settings(args: argparse.Namespace) -> ReplaySettings:
    """Extract planner settings from either command's parsed arguments."""
    return ReplaySettings(
        args.max_model_len, args.margin_tokens, args.latency_model, args.seed, args.filler_corpus, args.filler_seed
    )
