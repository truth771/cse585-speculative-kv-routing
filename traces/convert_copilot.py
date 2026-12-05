"""Convert Azure GitHub Copilot coding-agent sessions into replayable session JSONL.

The source is the AzurePublicDataset GitHub Copilot Coding Agent Dataset 2026: gzipped JSONL shards with one
session per line. Records carry token counts and timings but no text, so the replayer fills prompts with synthetic
tokens of the recorded lengths.

Mapping:

- The first LLM call's prompt becomes ``initial_len_tokens``. Each later call is a resume.
- Within a user turn, a call resumes after the tool batch that the previous call issued. The batch's ``request_id``
  equals that call's ``message_id``. The batch becomes one turn of parallel tool observations, and its
  ``duration_ms`` is the turn's wait.
- Across user turns, the first call of the next turn resumes after a user observation, preceded by the results of
  any tool batch that ended the previous turn. Call timestamps are rounded to the minute, so that wait is estimated
  from the timestamps, is at least the batch duration, and is marked ``modeled``.
- A resume appends the tokens the provider did not serve from its prefix cache. When the cache hit covers at least
  half of the previous prompt, the reused prefix is ``tokens.cached``. Otherwise it is the shorter of the previous
  and current prompts.

Token counts come from the source models' tokenizers and are replayed as counts of the serving tokenizer.

Run ``python -m traces.convert_copilot SHARD_OR_DIR... -o FILE``.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

from common.config import read_model_pin
from traces.schema import Observation, Session, Turn, write_sessions

SOURCE = "azure-ghcp-coding-agent-2026"
DEFAULT_CONTEXT_LIMIT = 40960
# A cache hit below this share of the previous prompt is treated as a provider cache miss.
WARM_CACHE_SHARE = 0.5


class SkipSession(Exception):
    """Identify a session that cannot be represented as a replayable trace."""


@dataclass
class ConversionReport:
    """Count conversion outcomes.

    Attributes:
        n_raw: Sessions scanned.
        n_written: Sessions written.
        skip_reasons: Counts of excluded sessions by reason.
        n_capped_waits: Turn waits shortened by the wait cap.
    """

    n_raw: int = 0
    n_written: int = 0
    skip_reasons: dict[str, int] = field(default_factory=dict)
    n_capped_waits: int = 0

    def skip(self, reason: str) -> None:
        """Count an excluded session by reason."""
        self.skip_reasons[reason] = self.skip_reasons.get(reason, 0) + 1


@dataclass(frozen=True)
class ConversionOptions:
    """Hold settings shared by every converted session.

    Attributes:
        tokenizer: Serving tokenizer repository recorded in each session.
        revision: Serving tokenizer revision recorded in session metadata.
        context_limit: A session is skipped when any call's prompt plus completion exceeds this.
        max_wait_s: Upper bound applied to every turn wait, or None to keep recorded waits.
    """

    tokenizer: str
    revision: str
    context_limit: int = DEFAULT_CONTEXT_LIMIT
    max_wait_s: float | None = None


def _timestamp_s(value: str) -> float:
    """Parse a UTC timestamp with nanosecond digits, dropping the sub-second part."""
    whole = value.rstrip("Z").partition(".")[0]
    return datetime.fromisoformat(whole + "+00:00").timestamp()


def _tokens(call: dict[str, Any]) -> tuple[int, int, int]:
    """Return a call's prompt, completion and cached token counts."""
    tokens = call.get("tokens") or {}
    prompt, completion, cached = tokens.get("prompt"), tokens.get("completion"), tokens.get("cached")
    if prompt is None or completion is None or cached is None:
        raise SkipSession("missing_tokens")
    return prompt, completion, cached


def _appended_tokens(previous: dict[str, Any], current: dict[str, Any]) -> int:
    """Return the tokens of ``current`` that follow the prefix reused from ``previous``."""
    prev_prompt, _, _ = _tokens(previous)
    prompt, _, cached = _tokens(current)
    reused = cached if cached >= WARM_CACHE_SHARE * prev_prompt else min(prev_prompt, prompt)
    return max(0, prompt - reused)


def _observations(batch: dict[str, Any] | None, user_reply: bool, appended: int) -> list[Observation]:
    """Build the batch's tool results, then the user's reply when a new user turn starts.

    The dataset has no per-item result size, so the appended tokens are split evenly over the items.
    """
    tool_names = []
    if batch is not None:
        tool_names = [call.get("name") or "unnamed" for call in batch.get("function_calls") or []] or ["unnamed"]
    n_items = len(tool_names) + int(user_reply)
    share, extra = divmod(appended, n_items)
    sizes = [share + (1 if i < extra else 0) for i in range(n_items)]

    observations = [
        Observation(kind="tool", name=name, output_len_tokens=size)
        for name, size in zip(tool_names, sizes[: len(tool_names)], strict=True)
    ]
    if user_reply:
        observations.append(Observation(kind="user", output_len_tokens=sizes[-1]))
    return observations


def _user_wait_s(previous: dict[str, Any], current: dict[str, Any]) -> float:
    """Estimate the user's gap between turns from minute-rounded call starts and the previous call's duration."""
    previous_end = _timestamp_s(previous["timestamp"]) + (previous.get("duration_ms") or 0) / 1e3
    return max(0.0, _timestamp_s(current["timestamp"]) - previous_end)


def convert_session(raw: dict[str, Any], options: ConversionOptions) -> Session:
    """Convert one source session.

    Args:
        raw: One parsed line of a dataset shard.
        options: Tokenizer, context and wait settings.

    Returns:
        The replayable session. ``meta.capped_waits`` lists ``[turn_idx, recorded_wait_s]`` for capped turns.

    Raises:
        SkipSession: If the session has fewer than two calls, lacks token counts, exceeds the context limit,
            or has a resume within a user turn without the tool batch that preceded it.
    """
    user_turns = raw.get("turns") or []
    calls = [(turn_idx, call) for turn_idx, turn in enumerate(user_turns) for call in turn.get("llm_calls") or []]
    if len(calls) < 2:
        raise SkipSession("single_call")
    for _, call in calls:
        prompt, completion, _ = _tokens(call)
        if prompt + completion > options.context_limit:
            raise SkipSession("over_context")

    batches = {batch["request_id"]: batch for turn in user_turns for batch in turn.get("tool_batches") or []}

    turns: list[Turn] = []
    capped: list[list[float]] = []
    for (prev_turn, previous), (cur_turn, current) in pairwise(calls):
        appended = _appended_tokens(previous, current)
        batch = batches.get(previous["message_id"])

        user_reply = cur_turn != prev_turn
        if not user_reply and batch is None:
            raise SkipSession("resume_without_tool_batch")
        observations = _observations(batch, user_reply, appended)
        batch_wait_s = batch["duration_ms"] / 1e3 if batch is not None else 0.0
        # The user's gap spans any tool batch that ended the previous user turn.
        wait_s = max(batch_wait_s, _user_wait_s(previous, current)) if user_reply else batch_wait_s

        if options.max_wait_s is not None and wait_s > options.max_wait_s:
            capped.append([len(turns), wait_s])
            wait_s = options.max_wait_s
        if user_reply:
            user = observations[-1].model_copy(update={"latency_s": wait_s, "latency_source": "modeled"})
            observations = [*observations[:-1], user]

        _, completion, _ = _tokens(previous)
        turns.append(
            Turn(
                turn_idx=len(turns),
                assistant_len_tokens=max(1, completion),
                observations=observations,
                parallel=not user_reply,
                wait_s=wait_s,
            )
        )

    first_prompt, _, _ = _tokens(calls[0][1])
    _, last_completion, _ = _tokens(calls[-1][1])
    return Session(
        session_id=f"{SOURCE}:{raw['session_id']}",
        source=f"{SOURCE}/{raw.get('date', 'unknown')}",
        tokenizer=options.tokenizer,
        initial_len_tokens=max(1, first_prompt),
        turns=turns,
        final_len_tokens=max(1, last_completion),
        meta={
            "tokenizer_revision": options.revision,
            "token_counts": "source-model tokenizers",
            "date": raw.get("date"),
            "models": sorted({call.get("model") or "unknown" for _, call in calls}),
            "n_user_turns": len(user_turns),
            "capped_waits": capped,
        },
    )


def iter_raw_sessions(paths: Iterable[Path]) -> Iterator[dict[str, Any]]:
    """Yield sessions from shard files, and from ``shard-*.jsonl.gz`` files under directories, in sorted order."""
    for path in paths:
        shards = sorted(path.rglob("shard-*.jsonl.gz")) if path.is_dir() else [path]
        for shard in shards:
            with gzip.open(shard, "rt") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)


def convert(
    paths: Iterable[Path], options: ConversionOptions, limit: int | None = None
) -> tuple[list[Session], ConversionReport]:
    """Convert every representable session, stopping after ``limit`` written sessions when set."""
    report = ConversionReport()
    sessions: list[Session] = []
    for raw in iter_raw_sessions(paths):
        if limit is not None and len(sessions) >= limit:
            break
        report.n_raw += 1
        try:
            session = convert_session(raw, options)
        except SkipSession as skip:
            report.skip(str(skip))
            continue
        report.n_capped_waits += len(session.meta["capped_waits"])
        sessions.append(session)

    report.n_written = len(sessions)
    return sessions, report


def main() -> None:
    """Convert Copilot shards and print the conversion report."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", type=Path, help="shard files or directories containing shards")
    parser.add_argument("-o", type=Path, required=True, help="output session JSONL")
    parser.add_argument("--context-limit", type=int, default=DEFAULT_CONTEXT_LIMIT)
    parser.add_argument("--max-wait-s", type=float, default=None, help="cap every turn wait at this many seconds")
    parser.add_argument("--limit", type=int, default=None, help="stop after this many written sessions")
    args = parser.parse_args()

    tokenizer, revision = read_model_pin()
    options = ConversionOptions(tokenizer, revision, args.context_limit, args.max_wait_s)
    sessions, report = convert(args.inputs, options, args.limit)
    write_sessions(args.o, sessions)
    print(json.dumps(asdict(report), indent=2))


if __name__ == "__main__":
    main()
