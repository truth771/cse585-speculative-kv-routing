"""Adapt converted traces to the same turn inputs the live proxy sees.

Split generation and offline evaluation share the replay planner, category
mapping, and fingerprints for the inputs that affect token counts and waits.
"""

from __future__ import annotations

import argparse
import inspect
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict

from common import config, util
from proxy import category
from replayer import latency, session, tokens
from traces import schema

_CONFIG = config.load_config()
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
    latency_model: Path = config.require_path(_REPLAY_CONFIG["latency_model"], key="replay.latency_model")
    seed: int = _REPLAY_CONFIG["seed"]
    filler_corpus: Path | None = config.resolve_path(_REPLAY_CONFIG["filler_corpus"])
    filler_seed: int = _REPLAY_CONFIG["filler_seed"]

    def resource_paths(self) -> tuple[Path, ...]:
        """Return the input files used by the replay planner."""
        if self.filler_corpus is None:
            return (self.latency_model,)
        return self.latency_model, self.filler_corpus


DEFAULT_REPLAY_SETTINGS = ReplaySettings()


def validate_output_paths(outputs: list[Path], inputs: list[Path]) -> None:
    """Reject file outputs that would overwrite inputs or interfere with one another.

    Check resolved paths even if their targets do not exist. Check file identity
    for existing paths as well, since resolution does not detect hard links.
    Recheck pending outputs when a peer is created: some aliases, such as case
    variants on a case-insensitive filesystem, only become detectable then.

    Args:
        outputs: Files the command will write.
        inputs: Files the command must preserve.

    Raises:
        ValueError: If an output is a directory or conflicts with another path.
    """
    protected = [(path, path.resolve(), _file_identity(path)) for path in inputs]
    for output in outputs:
        resolved = output.resolve()
        identity = _file_identity(output)
        if output.is_dir():
            raise ValueError(f"output path {output} is a directory")

        for path, target, file_identity in protected:
            if (
                resolved == target
                or resolved in target.parents
                or target in resolved.parents
                or (identity is not None and identity == file_identity)
            ):
                raise ValueError(f"output path {output} conflicts with {path}")

        protected.append((output, resolved, identity))


def _file_identity(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    return stat.st_dev, stat.st_ino


class TokenizerIdentity(TypedDict):
    """Identify the tokenizer and template options declared by the traces."""

    name: str
    revision: str | None
    chat_template_kwargs: dict[str, Any] | None


class PlannerProvenance(TypedDict):
    """Identify planning inputs, using content hashes for relocatable files."""

    category_source: Literal["session.source"]
    max_model_len: int
    margin_tokens: int
    seed: int
    filler_seed: int
    latency_model_sha256: str
    filler_corpus_sha256: str | None
    tokenizer: TokenizerIdentity | None


def _tokenizer_identity(trace_session: schema.Session) -> TokenizerIdentity:
    return {
        "name": trace_session.tokenizer,
        "revision": trace_session.meta.get("tokenizer_revision"),
        "chat_template_kwargs": getattr(trace_session, "chat_template_kwargs", None),
    }


def _trace_tokenizer(sessions: list[schema.Session]) -> TokenizerIdentity | None:
    if not sessions:
        return None

    identity = _tokenizer_identity(sessions[0])
    if any(_tokenizer_identity(trace_session) != identity for trace_session in sessions):
        raise ValueError("trace mixes tokenizers, tokenizer revisions or chat templates")

    return identity


def _tokenizer_options(identity: TokenizerIdentity) -> dict[str, Any]:
    requested = {
        "revision": identity["revision"],
        "chat_template_kwargs": identity["chat_template_kwargs"],
    }
    options = {key: value for key, value in requested.items() if value is not None}

    if options:
        parameters = inspect.signature(tokens.ChatTokenizer).parameters
        unsupported = [
            key
            for key in options
            if key not in parameters
            or parameters[key].kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        ]
        if unsupported:
            raise ValueError(
                f"trace requires ChatTokenizer option(s) {', '.join(unsupported)}; "
                "the installed replayer does not support these options"
            )

    return options


def _validate_settings(settings: ReplaySettings) -> None:
    if not 0 <= settings.margin_tokens < settings.max_model_len:
        raise ValueError("margin_tokens must be nonnegative and below max_model_len")


def planner_provenance(sessions: list[schema.Session], settings: ReplaySettings) -> PlannerProvenance:
    """Fingerprint the settings and resources needed to reproduce planned turns.

    Args:
        sessions: All sessions from one source trace file.
        settings: Replay inputs to record in the split manifest.

    Returns:
        The planner settings, resource digests, and shared trace tokenizer.

    Raises:
        ValueError: If the context settings or trace tokenizer are incompatible.
    """
    _validate_settings(settings)
    identity = _trace_tokenizer(sessions)
    if identity is not None:
        _tokenizer_options(identity)

    return {
        "category_source": "session.source",
        "max_model_len": settings.max_model_len,
        "margin_tokens": settings.margin_tokens,
        "seed": settings.seed,
        "filler_seed": settings.filler_seed,
        "latency_model_sha256": util.sha256_file(settings.latency_model),
        "filler_corpus_sha256": util.sha256_file(settings.filler_corpus)
        if settings.filler_corpus is not None
        else None,
        "tokenizer": identity,
    }


@dataclass(frozen=True)
class ReplayTurn:
    """Carry one planned turn's predictor inputs and resume outcome.

    Attributes:
        session_id: Trace session ID.
        turn_idx: Zero-based index in the trace session.
        categories: One entry per observation, with ``None`` for non-tools.
        output_lengths_tokens: Raw output lengths aligned with ``categories``.
        append_tokens: Full appended segment length, including template tokens.
        wait_s: Unscaled replay wait, in seconds.
    """

    session_id: str
    turn_idx: int
    categories: list[str | None]
    output_lengths_tokens: list[int]
    append_tokens: int
    wait_s: float


def replay_turns(sessions: list[schema.Session], settings: ReplaySettings) -> Iterator[ReplayTurn]:
    """Yield replayable turns in trace order, keyed by source as in the proxy.

    Args:
        sessions: Converted sessions to plan with their shared trace tokenizer.
        settings: Replay inputs used to determine append lengths and waits.

    Yields:
        Turns that fit the replay context, with unscaled waits.

    Raises:
        ValueError: If a planned wait is negative or not finite.
    """
    _validate_settings(settings)
    identity = _trace_tokenizer(sessions)
    if identity is None:
        return

    tokenizer = tokens.ChatTokenizer(
        identity["name"], settings.filler_corpus, settings.filler_seed, **_tokenizer_options(identity)
    )
    model = latency.LatencyModel.from_file(settings.latency_model, settings.seed)

    for trace_session in sessions:
        try:
            plan = session.plan_session(trace_session, tokenizer, model, settings.max_model_len, settings.margin_tokens)
        except session.DroppedSession:
            continue

        for turn in plan.turns:
            if not math.isfinite(turn.wait_s) or turn.wait_s < 0:
                raise ValueError(
                    f"session {trace_session.session_id!r}, turn {turn.turn_idx}: wait_s must be finite and nonnegative"
                )

            yield ReplayTurn(
                session_id=trace_session.session_id,
                turn_idx=turn.turn_idx,
                categories=[category.category_key(trace_session.source, call) for call in turn.tool_calls],
                output_lengths_tokens=[observation["output_len_tokens"] for observation in turn.observations],
                append_tokens=len(turn.segment_ids),
                wait_s=turn.wait_s,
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
        max_model_len=args.max_model_len,
        margin_tokens=args.margin_tokens,
        latency_model=args.latency_model,
        seed=args.seed,
        filler_corpus=args.filler_corpus,
        filler_seed=args.filler_seed,
    )
