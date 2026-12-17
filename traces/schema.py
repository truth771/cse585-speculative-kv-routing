"""Common session schema: one JSON object per session, one JSONL file per source.

A session is: an initial prompt (system + tools + user), then turns. Each turn
is one assistant generation followed by the observations it triggers (tool
results, user replies, scaffold messages), then a final generation.

Token lengths are in units of ``tokenizer`` (the serving model's tokenizer).
Text fields may be null for sanitized traces such as TraceLab; the replayer
then synthesizes filler tokens of the recorded length.

Run ``python -m traces.schema check FILE`` to validate a file.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from common.util import read_jsonl, write_jsonl

SCHEMA_VERSION = 1

ObservationKind = Literal["tool", "user", "scaffold"]
LatencySource = Literal["recorded", "modeled", "missing"]


class _Strict(BaseModel):
    """Track Strict state."""

    model_config = ConfigDict(extra="forbid")


class Observation(_Strict):
    """One item appended after an assistant turn."""

    kind: ObservationKind = "tool"
    role: Literal["tool", "user"] | None = Field(
        default=None,
        description="Role used by the chat template, independent of kind. Null uses the role inferred from kind.",
    )
    # Tool name for kind="tool"; free-form label (or None) otherwise.
    name: str | None = None
    call_id: str | None = None

    # Parsed arguments used to categorize tool calls, plus the raw string.
    args: dict[str, Any] | None = None
    args_raw: str | None = None
    # Size of the call's input, for traces that strip arguments (TraceLab).
    input_chars: int | None = Field(default=None, ge=0)

    output_text: str | None = None
    output_chars: int | None = Field(default=None, ge=0)
    # Tokens of the output text alone, without the chat-template wrapper.
    output_len_tokens: int = Field(ge=0)

    latency_s: float | None = Field(default=None, ge=0)
    latency_source: LatencySource = "missing"
    is_error: bool | None = None

    @model_validator(mode="after")
    def _check(self) -> Observation:
        """Check.

        Returns:
            The self.

        Raises:
            ValueError: Tool observations need a name.
        """
        if self.kind == "tool" and not self.name:
            raise ValueError("tool observations need a name")
        if self.latency_s is None and self.latency_source == "recorded":
            raise ValueError("latency_source='recorded' needs latency_s")
        if self.latency_s is not None and self.latency_source == "missing":
            raise ValueError("latency_s is set but latency_source='missing'")
        return self


class Turn(_Strict):
    """Pair one assistant generation with the observations before its resume."""

    turn_idx: int = Field(ge=0)
    # Tokens of the assistant message (content + rendered tool calls), without
    # the end-of-turn token. The replayer sends max_tokens = this value.
    assistant_len_tokens: int = Field(ge=1)
    assistant_text: str | None = None  # reference only; never replayed
    observations: list[Observation] = Field(min_length=1)
    # True when the observations' tools ran concurrently (wait = max latency);
    # False when sequential (wait = sum).

    parallel: bool = False
    # Recorded wall-clock gap between the end of the assistant message and the
    # next model call, when the trace has it. Overrides per-call latencies.
    wait_s: float | None = Field(default=None, ge=0)


class Session(_Strict):
    """Represent a replayable conversation with a final generation."""

    schema_version: int = SCHEMA_VERSION
    session_id: str
    source: str
    tokenizer: str

    chat_template_kwargs: dict[str, Any] | None = Field(
        default=None,
        description="Capture-time template variables, such as enable_thinking. Null uses template defaults.",
    )
    system_prompt: str | None = None
    initial_user: str | None = None
    # Tool schemas in OpenAI function format, rendered into the system prompt.

    tools: list[dict[str, Any]] | None = None
    # Tokens of the rendered initial prompt. Required when the text is missing.

    initial_len_tokens: int | None = Field(default=None, ge=1)

    turns: list[Turn]
    final_len_tokens: int = Field(ge=1, description="Final generation tokens excluding the end-of-turn token.")
    meta: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> Session:
        """Check.

        Returns:
            The self.

        Raises:
            ValueError: Schema_version !=.
        """
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"schema_version {self.schema_version} != {SCHEMA_VERSION}")

        if self.chat_template_kwargs is not None:
            reserved = {"conversation", "tools", "documents", "chat_template", "add_generation_prompt"}

            reserved.update({"continue_final_message", "tokenize", "padding", "truncation", "max_length"})

            reserved.update({"return_tensors", "return_dict", "return_assistant_tokens_mask"})

            reserved.update({"tokenizer_kwargs"})

            if invalid := reserved.intersection(self.chat_template_kwargs):
                raise ValueError(f"chat_template_kwargs cannot override replay options: {sorted(invalid)}")

            if "enable_thinking" in self.chat_template_kwargs and not isinstance(
                self.chat_template_kwargs["enable_thinking"], bool
            ):
                raise ValueError("chat_template_kwargs.enable_thinking must be a boolean")

        # Older traces have no revision pin; a pin identifies the revision of self.tokenizer.
        revision = self.meta.get("tokenizer_revision")
        if revision is not None and (not isinstance(revision, str) or not revision.strip()):
            raise ValueError("meta.tokenizer_revision must be a nonempty string")

        if self.system_prompt is None and self.initial_user is None and self.initial_len_tokens is None:
            raise ValueError("text-less sessions need initial_len_tokens")
        for i, turn in enumerate(self.turns):
            if turn.turn_idx != i:
                raise ValueError(f"turn {i} has turn_idx {turn.turn_idx}; turns must be numbered 0..n-1")

        return self

    @property
    def has_text(self) -> bool:
        """Indicate whether the session includes text for its initial prompt."""
        return self.system_prompt is not None or self.initial_user is not None

    def trace_tokens(self) -> int:
        """Estimate context tokens from recorded lengths, excluding template overhead.

        Returns:
            The sum.
        """
        total = self.initial_len_tokens or 0
        for turn in self.turns:
            total += turn.assistant_len_tokens + sum(o.output_len_tokens for o in turn.observations)
        return total + self.final_len_tokens


def load_sessions(path: str | Path) -> list[Session]:
    """Read and validate all sessions in a JSONL trace file.

    Args:
        path: Path passed to iter sessions.

    Returns:
        The loaded sessions.
    """
    return list(iter_sessions(path))


def iter_sessions(path: str | Path) -> Iterator[Session]:
    """Yield validated sessions with row numbers in validation errors.

    Args:
        path: Path passed to read jsonl.

    Yields:
        The model validate.

    Raises:
        ValueError: : session # invalid:.
    """
    for i, row in enumerate(read_jsonl(path)):
        try:
            yield Session.model_validate(row)
        except Exception as e:  # noqa: BLE001 - report the row number
            raise ValueError(f"{path}: session #{i} invalid: {e}") from e


def write_sessions(path: str | Path, sessions: Iterable[Session]) -> int:
    """Write sessions as JSONL and return the number written.

    Args:
        path: Path passed to write jsonl.
        sessions: Sessions used by this function.

    Returns:
        The write jsonl.
    """
    return write_jsonl(path, (s.model_dump(mode="json", exclude_none=False) for s in sessions))


def _cmd_check(args: argparse.Namespace) -> int:
    """Compute the cmd check.

    Args:
        args: Arguments whose path is read.

    Returns:
        One when the guard holds, otherwise zero.
    """
    n_ok = n_bad = 0
    for i, row in enumerate(read_jsonl(args.path)):
        try:
            Session.model_validate(row)
            n_ok += 1
        except Exception as e:  # noqa: BLE001
            n_bad += 1
            print(f"session #{i} ({row.get('session_id')}): {e}", file=sys.stderr)

    print(f"{args.path}: {n_ok} valid, {n_bad} invalid")
    return 1 if n_bad else 0


def main(argv: list[str] | None = None) -> int:
    """Run the trace-schema check command.

    Args:
        argv: Command-line arguments passed to parse arguments.

    Returns:
        The func.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="validate a session JSONL file")
    c.add_argument("path")
    c.set_defaults(func=_cmd_check)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
