"""Adapt converted traces to the same turn inputs the live proxy sees."""

from __future__ import annotations

import argparse
import inspect
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

from common.config import load_config, resolve_path
from common.util import sha256_file
from proxy.category import category_key
from replayer.latency import LatencyModel
from replayer.session import DroppedSession, plan_session
from replayer.tokens import ChatTokenizer
from traces.schema import Session

_CONFIG = load_config()
_REPLAY_CONFIG = _CONFIG["replay"]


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

    max_model_len: int = _CONFIG["model"]["max_model_len"]
    margin_tokens: int = _REPLAY_CONFIG["margin_tokens"]
    latency_model: Path = resolve_path(_REPLAY_CONFIG["latency_model"])
    seed: int = _REPLAY_CONFIG["seed"]
    filler_corpus: Path | None = resolve_path(_REPLAY_CONFIG["filler_corpus"])
    filler_seed: int = _REPLAY_CONFIG["filler_seed"]


DEFAULT_REPLAY_SETTINGS = ReplaySettings()


class TokenizerIdentity(TypedDict):
    """Identify the tokenizer and template options declared by the traces."""

    name: str
    revision: str | None
    chat_template_kwargs: dict[str, Any] | None


class PlannerProvenance(TypedDict):
    """Identify planning inputs, using content hashes for relocatable files."""

    max_model_len: int
    margin_tokens: int
    seed: int
    filler_seed: int
    latency_model_sha256: str
    filler_corpus_sha256: str | None
    tokenizer: TokenizerIdentity | None


def _tokenizer_identity(session: Session) -> TokenizerIdentity:
    return {
        "name": session.tokenizer,
        "revision": session.meta.get("tokenizer_revision"),
        "chat_template_kwargs": getattr(session, "chat_template_kwargs", None),
    }


def _trace_tokenizer(sessions: list[Session]) -> TokenizerIdentity | None:
    if not sessions:
        return None

    identity = _tokenizer_identity(sessions[0])
    if any(_tokenizer_identity(session) != identity for session in sessions):
        raise ValueError("trace mixes tokenizers, tokenizer revisions or chat templates")

    return identity


def _tokenizer_options(identity: TokenizerIdentity) -> dict[str, Any]:
    requested = {
        "revision": identity["revision"],
        "chat_template_kwargs": identity["chat_template_kwargs"],
    }
    options = {key: value for key, value in requested.items() if value is not None}

    if options:
        parameters = inspect.signature(ChatTokenizer).parameters
        unsupported = [
            key
            for key in options
            if key not in parameters
            or parameters[key].kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        ]
        if unsupported:
            raise ValueError(
                f"trace requires ChatTokenizer option(s) {', '.join(unsupported)}; "
                "this replayer is incompatible until WS02 tokenizer support is merged"
            )

    return options


def _validate_settings(settings: ReplaySettings) -> None:
    if not 0 <= settings.margin_tokens < settings.max_model_len:
        raise ValueError("margin_tokens must be nonnegative and below max_model_len")


def planner_provenance(sessions: list[Session], settings: ReplaySettings) -> PlannerProvenance:
    """Validate shared planner inputs and fingerprint the trace's planning resources."""
    _validate_settings(settings)
    identity = _trace_tokenizer(sessions)
    if identity is not None:
        _tokenizer_options(identity)

    return {
        "max_model_len": settings.max_model_len,
        "margin_tokens": settings.margin_tokens,
        "seed": settings.seed,
        "filler_seed": settings.filler_seed,
        "latency_model_sha256": sha256_file(settings.latency_model),
        "filler_corpus_sha256": sha256_file(settings.filler_corpus) if settings.filler_corpus is not None else None,
        "tokenizer": identity,
    }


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
    _validate_settings(settings)
    identity = _trace_tokenizer(sessions)
    if identity is None:
        return

    tokenizer = ChatTokenizer(
        identity["name"], settings.filler_corpus, settings.filler_seed, **_tokenizer_options(identity)
    )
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
    parser.add_argument("--filler-corpus", type=Path, default=defaults.filler_corpus)
    parser.add_argument("--filler-seed", type=int, default=defaults.filler_seed)


def replay_settings(args: argparse.Namespace) -> ReplaySettings:
    """Extract planner settings from either command's parsed arguments."""
    return ReplaySettings(
        args.max_model_len, args.margin_tokens, args.latency_model, args.seed, args.filler_corpus, args.filler_seed
    )
