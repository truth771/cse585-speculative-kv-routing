"""Convert closed mini-SWE-agent attempts into replayable session JSONL.

A successful request contributes a generation. Only observations followed by
another successful request become replay turns. Final tool execution details
stay in metadata, and failed infrastructure attempts stay in the ledger.
Conversion writes candidates; capture validation decides which can be replayed.

Run ``python -m traces.convert_minisweagent RUN_DIR --benchmark BENCHMARK -o FILE``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from common.util import read_jsonl
from replayer.tokens import ChatTokenizer
from traces.schema import Observation, ObservationKind, Session, Turn, write_sessions


@dataclass
class ConversionReport:
    """Count conversion outcomes and keep diagnostics for malformed inputs.

    Attributes:
        source: Source label written into the sessions.
        tokenizer: Tokenizer name used for conversion.
        n_raw: Raw records scanned.
        n_written: Sessions written.
        n_skipped: Records intentionally excluded.
        skip_reasons: Counts by exclusion reason.
        invalid: Malformed-record diagnostics keyed by raw input identity.
    """

    source: str
    tokenizer: str
    n_raw: int = 0
    n_written: int = 0
    n_skipped: int = 0
    skip_reasons: dict[str, int] = field(default_factory=dict)
    invalid: dict[str, str] = field(default_factory=dict)

    def skip(self, reason: str) -> None:
        """Count an excluded attempt by reason.

        Args:
            reason: Reason text.
        """
        self.n_skipped += 1
        self.skip_reasons[reason] = self.skip_reasons.get(reason, 0) + 1


class SkipSession(Exception):
    """Identify a closed attempt with no replayable outcome."""


@dataclass(frozen=True)
class RawAttempt:
    """Hold the closed result, versioned events and stock trajectory.

    Attributes:
        start: Recorded attempt identity.
        requests: Model transport events in journal order.
        tools: Tool events indexed by logical model call.
        observations: Delivered messages indexed by logical model call.
        sandbox: Docker inspection events in journal order.
        messages: Stock trajectory messages in conversation order.
        result: Terminal outcome persisted before the ledger end.
    """

    start: dict[str, Any]
    requests: list[dict[str, Any]]
    tools: dict[int, dict[str, Any]]
    observations: dict[int, dict[str, Any]]
    sandbox: list[dict[str, Any]]
    messages: list[dict[str, Any]]
    result: dict[str, Any]

    @property
    def calls(self) -> list[dict[str, Any]]:
        """Return successful logical model calls, omitting transport retries."""
        return [request for request in self.requests if request["error"] is None]

    @classmethod
    def read(cls, path: Path) -> RawAttempt:
        """Load the terminal result, event journal, and trajectory for an attempt.

        A loaded attempt has matching terminal outcomes, one tool and
        observation record at most per call, and consecutively numbered
        successful model calls. The capture validator checks event contents.

        Args:
            path: Directory holding one attempt's raw artifacts.

        Returns:
            The attempt.

        Raises:
            SkipSession: If the attempt was interrupted, failed in infrastructure,
                or made no successful model call.
            ValueError: If event boundaries, call indices, or initial messages
                violate the raw capture contract.
        """
        result = json.loads((path / "result.json").read_text())
        if result["termination"] in {"interrupted", "infra_failed"}:
            raise SkipSession(result["termination"])
        events = list(read_jsonl(path / "events.jsonl"))

        if (
            len(events) < 2
            or events[0]["event"] != "attempt_start"
            or events[-1]["event"] != "attempt_end"
            or any(row["event"] in {"attempt_start", "attempt_end"} for row in events[1:-1])
            or any(row["event_version"] != 1 for row in events)
        ):
            raise ValueError(f"{path}: invalid event journal boundaries")

        if {key: value for key, value in events[-1].items() if key not in {"event", "event_version"}} != result:
            raise ValueError(f"{path}: terminal event differs from result")

        def indexed(event: str) -> dict[int, dict[str, Any]]:
            """Compute the indexed.

            Args:
                event: Event text.

            Returns:
                The index.

            Raises:
                ValueError: : multiple rows for one call.
            """
            rows = [row for row in events if row["event"] == event]
            index = {row["call_index"]: row for row in rows}
            if len(index) != len(rows):
                raise ValueError(f"{path}: multiple {event} rows for one call")
            return index

        attempt = cls(
            start=events[0],
            requests=[row for row in events if row["event"] == "model_request"],
            tools=indexed("tool_exec"),
            observations=indexed("observation"),
            sandbox=[row for row in events if row["event"] == "sandbox"],
            messages=json.loads((path / "traj.json").read_text())["messages"],
            result=result,
        )

        calls = attempt.calls
        if not calls:
            raise SkipSession("no_successful_model_call")
        if [call["call_index"] for call in calls] != list(range(len(calls))):
            raise ValueError(f"{path}: successful call indices are not consecutive")
        if len(attempt.messages) < 2 or [message["role"] for message in attempt.messages[:2]] != ["system", "user"]:
            raise ValueError(f"{path}: expected an initial system and user message")
        return attempt


class MiniSweAgentConverter:
    """Convert attempts with the tokenizer and sampling configuration of their run.

    Load a run's manifest and initialize its pinned tokenizer.

    Args:
        run_dir: Filesystem path of the run directory.
        benchmark: Benchmark text.
    """

    def __init__(self, run_dir: Path, benchmark: str) -> None:
        self.run_dir = run_dir
        self.manifest = json.loads((run_dir / "manifest.json").read_text())
        self.benchmark = benchmark
        self.source = f"{benchmark}/mini-swe-agent/{self.manifest['host_label']}"

        pin = self.manifest["pins"]["model"]
        self.revision = pin["revision"]
        self.tokenizer_name = pin["repo"]
        self.tok = ChatTokenizer(
            self.tokenizer_name,
            revision=self.revision,
            chat_template_kwargs=self.manifest["chat_template_kwargs"],
        )

        self.eot_ids = {self.tok.hf.eos_token_id, *self.tok.encode("<|im_end|>")}
        self.think_tokens = self.tok.count_text_tokens("<think>\n\n</think>\n\n")
        self.malformed_wrapper_tokens = self.tok.count_text_tokens(
            "<|im_start|>assistant\n<think>\n\n</think>\n\n<|im_end|>\n",
        )

    def run(self, out_path: Path) -> ConversionReport:
        """Stage a complete session JSONL and its adjacent ``.report.json``.

        Excluded and malformed records are reported separately and do not stop
        conversion. If scanning or staging fails, both published files are left
        untouched. Once staging succeeds, each file is replaced separately.

        Args:
            out_path: Out path whose parent is read.

        Returns:
            The report.
        """
        report = ConversionReport(source=self.source, tokenizer=self.tokenizer_name)

        def sessions() -> Iterator[Session]:
            """Compute the sessions.

            Yields:
                The convert one.
            """
            for path in self._closed_attempt_paths():
                report.n_raw += 1
                try:
                    yield self.convert_one(RawAttempt.read(path))
                except SkipSession as e:
                    report.skip(str(e) or "unspecified")
                except (ValueError, OSError, KeyError, TypeError, IndexError) as e:
                    report.invalid[str(path)] = f"{type(e).__name__}: {e}"

        out_path.parent.mkdir(parents=True, exist_ok=True)
        report_path = out_path.with_suffix(".report.json")

        with TemporaryDirectory(dir=out_path.parent, suffix=".tmp") as directory:
            candidate = Path(directory) / out_path.name
            diagnostic = Path(directory) / report_path.name
            report.n_written = write_sessions(candidate, sessions())
            diagnostic.write_text(json.dumps(asdict(report), indent=2) + "\n")

            candidate.replace(out_path)
            diagnostic.replace(report_path)

        return report

    def _closed_attempt_paths(self) -> Iterator[Path]:
        """Compute the closed attempt paths.

        Yields:
            The scaled value.
        """
        rows = sorted(
            (
                row
                for row in read_jsonl(self.run_dir / "ledger.jsonl")
                if row["event"] == "end" and row["benchmark"] == self.benchmark
            ),
            key=lambda row: (row["task_id"], int(row["attempt_id"][1:])),
        )

        for row in rows:
            yield self.run_dir / "attempts" / self.benchmark / row["task_id"] / row["attempt_id"]

    def assistant_tokens(self, call: dict[str, Any]) -> tuple[int, bool]:
        """Return assistant length excluding the end marker and whether it was clamped.

        Args:
            call: Call used by this function.

        Returns:
            The assistant tokens.
        """
        ids = call["token_ids"]
        if ids is None:
            raw_len = call["usage"]["completion_tokens"] - (call["finish_reason"] == "stop")
        else:
            raw_len = len(ids) - bool(ids and ids[-1] in self.eot_ids)
        return max(1, raw_len), raw_len < 1

    def _observation(self, attempt: RawAttempt, idx: int) -> Observation:
        """Compute the observation.

        Args:
            attempt: Attempt whose observations is read.
            idx: Index as a number.

        Returns:
            The Observation.
        """
        delivered = attempt.observations[idx]
        content = delivered["content"]
        kind: ObservationKind
        if delivered["kind"] == "format_error":
            kind = "scaffold"
            name, command, latency, is_error = "format_error", None, 0.0, None
        else:
            tool = attempt.tools[idx]

            command = tool["command"]
            kind = "tool"
            name = next(iter(command.split()), "(empty)")
            latency = (tool["t_end"] - tool["t_start"]) / 1e9
            is_error = bool(tool["returncode"] or tool["exception_info"])

        return Observation(
            kind=kind,
            role="user",
            name=name,
            args={"command": command} if command is not None else None,
            args_raw=command,
            output_text=content,
            output_chars=len(content),
            output_len_tokens=self.tok.count_text_tokens(content),
            latency_s=latency,
            latency_source="recorded",
            is_error=is_error,
        )

    def context_drift(self, session: Session, calls: list[dict[str, Any]]) -> list[dict[str, int]]:
        """Return the replay-minus-live prompt length and known drift terms for each call.

        Replay keeps prior empty think blocks and malformed assistant messages
        that the live template or agent omits. The total can also include
        differences from re-encoding assistant text.

        Args:
            session: Session whose turns is read.
            calls: Calls used by this function.

        Returns:
            The drift.
        """
        replay_tokens = len(self.tok.initial_prompt_ids(session))
        think_blocks = format_errors = 0
        drift = [{"total": replay_tokens - calls[0]["usage"]["prompt_tokens"], "think_blocks": 0, "format_errors": 0}]
        for turn, next_call in zip(session.turns, calls[1:], strict=True):
            segment = self.tok.observation_segment_ids(turn.observations, (session.session_id, turn.turn_idx))
            replay_tokens += turn.assistant_len_tokens + len(segment)

            if turn.observations[0].kind == "scaffold":
                format_errors += turn.assistant_len_tokens + self.malformed_wrapper_tokens
            else:
                think_blocks += self.think_tokens

            drift.append(
                {
                    "total": replay_tokens - next_call["usage"]["prompt_tokens"],
                    "think_blocks": think_blocks,
                    "format_errors": format_errors,
                }
            )

        return drift

    def _capture_metadata(self, attempt: RawAttempt, calls: list[dict[str, Any]], n_clamped: int) -> dict[str, Any]:
        """Compute the capture metadata.

        Args:
            attempt: Attempt whose start is read.
            calls: Calls used by this function.
            n_clamped: Number of clamped.

        Returns:
            The fields.
        """
        start = attempt.start
        pins = self.manifest["pins"]
        submission = attempt.result.get("submission", "")

        _fields = {
            # Attempt identity and outcome.
            **{key: start[key] for key in ("run_id", "benchmark", "task_id", "attempt_id", "stage")},
            "host_profile": start["host_label"],
            "termination": attempt.result["termination"],
            "n_model_calls": len(calls),
            "n_format_error_turns": sum(row["kind"] == "format_error" for row in attempt.observations.values()),
        }

        _fields.update(
            {
                "n_length_finishes": sum(call["finish_reason"] == "length" for call in calls),
                "n_clamped_empty_turns": n_clamped,
                "submission_chars": len(submission),
                "submission_sha256": hashlib.sha256(submission.encode()).hexdigest(),
                # Capture settings and token-accounting provenance.
                "tokenizer_revision": self.revision,
                "chat_template_sha256": pins["chat_template_sha256"],
            }
        )

        _fields.update(
            {
                "vllm_version": pins["vllm_version"],
                "harness": pins["harness"],
                "seed": pins["seed"],
                "sampling": self.manifest["sampling"],
                "token_ids_verified": all(
                    call["token_ids"] is not None and call["prompt_token_ids"] is not None for call in calls
                ),
                "outputs_contain_reasoning": any(
                    "<think>" in call["content"] or "</think>" in call["content"] for call in calls
                ),
            }
        )

        return _fields

    def _trailing_observation(self, attempt: RawAttempt, call_index: int) -> dict[str, str | int | float] | None:
        """Summarize a final tool execution that has no following successful call.

        Args:
            attempt: Attempt whose tools is read.
            call_index: Call index as a number.

        Returns:
            Name, output len tokens, and latency s, or nothing when it is absent.
        """
        tool = attempt.tools.get(call_index)
        if not tool:
            return None

        delivered = attempt.observations.get(call_index)
        content = delivered["content"] if delivered is not None else tool["raw_output"]
        return {
            "name": next(iter(tool["command"].split()), "(empty)"),
            "output_len_tokens": self.tok.count_text_tokens(content),
            "latency_s": (tool["t_end"] - tool["t_start"]) / 1e9,
        }

    def convert_one(self, attempt: RawAttempt) -> Session:
        """Convert an already loaded closed attempt into a candidate session.

        Args:
            attempt: Attempt whose calls is read.

        Returns:
            The session.
        """
        calls = attempt.calls
        turns = []
        n_clamped = 0
        for i, (call, next_call) in enumerate(pairwise(calls)):
            length, clamped = self.assistant_tokens(call)
            n_clamped += clamped

            turns.append(
                Turn(
                    turn_idx=i,
                    assistant_len_tokens=length,
                    assistant_text=call["content"],
                    observations=[self._observation(attempt, i)],
                    wait_s=(next_call["t_send"] - call["t_done"]) / 1e9,
                )
            )

        final_len, final_clamped = self.assistant_tokens(calls[-1])
        session_id = ":".join(attempt.start[key] for key in ("host_label", "benchmark", "task_id", "attempt_id"))

        session = Session(
            session_id=session_id,
            source=self.source,
            tokenizer=self.tokenizer_name,
            chat_template_kwargs=self.tok.chat_template_kwargs,
            system_prompt=attempt.messages[0]["content"],
            initial_user=attempt.messages[1]["content"],
            initial_len_tokens=calls[0]["usage"]["prompt_tokens"],
            turns=turns,
            final_len_tokens=final_len,
            meta=self._capture_metadata(attempt, calls, n_clamped + final_clamped),
        )

        drift = self.context_drift(session, calls)
        session.meta["context_drift"] = drift[-1]
        session.meta["context_drift_by_call"] = drift
        if trailing := self._trailing_observation(attempt, len(calls) - 1):
            session.meta["trailing_observation"] = trailing
        return session


def main() -> None:
    """Convert attempts for one benchmark and print the conversion report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--benchmark", required=True, choices=("swebench-verified", "browsecomp-plus"))
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    converter = MiniSweAgentConverter(args.run_dir, args.benchmark)
    print(json.dumps(asdict(converter.run(args.o)), indent=2))


if __name__ == "__main__":
    main()
