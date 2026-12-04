"""Base class for trace converters.

Each source (SWE-agent trajectories, TraceLab, tau-bench) gets one module
that subclasses ``Converter`` and implements ``iter_raw`` and ``convert_one``.
The base class handles token counting with the serving tokenizer, writing the
JSONL file, and the conversion report.

The mini-SWE-agent converter uses this boundary for both capture benchmarks.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from traces.schema import Session, write_sessions


@dataclass
class ConversionReport:
    source: str
    tokenizer: str
    n_raw: int = 0
    n_written: int = 0
    n_skipped: int = 0
    skip_reasons: dict[str, int] = field(default_factory=dict)
    invalid: dict[str, str] = field(default_factory=dict)

    def skip(self, reason: str) -> None:
        self.n_skipped += 1
        self.skip_reasons[reason] = self.skip_reasons.get(reason, 0) + 1


class SkipSession(Exception):
    """Raise from ``convert_one`` to skip a raw record with a reason."""


class InvalidSession(ValueError):
    """Identify a malformed raw record without aborting the conversion."""


class Converter(ABC):
    #: Value written to Session.source, e.g. "swe-bench/swe-agent".
    source: str

    def __init__(
        self,
        tokenizer_name: str,
        revision: str | None = None,
        *,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> None:
        # Imported lazily so schema-only tools don't pay for transformers.
        from replayer.tokens import ChatTokenizer

        self.tokenizer_name = tokenizer_name
        self.tok = ChatTokenizer(tokenizer_name, revision=revision, chat_template_kwargs=chat_template_kwargs)

    @abstractmethod
    def iter_raw(self, inputs: list[Path]) -> Iterator[Any]:
        """Yield raw records (one per session) from the input files."""

    @abstractmethod
    def convert_one(self, raw: Any) -> Session:
        """Convert one raw record. Raise SkipSession(reason) to drop it."""

    def run(self, inputs: list[Path], out_path: Path) -> ConversionReport:
        """Publish a complete JSONL and report skipped and malformed records."""
        report = ConversionReport(source=self.source, tokenizer=self.tokenizer_name)

        def sessions() -> Iterator[Session]:
            for raw in self.iter_raw(inputs):
                report.n_raw += 1
                try:
                    yield self.convert_one(raw)
                except SkipSession as e:
                    report.skip(str(e) or "unspecified")
                except InvalidSession as e:
                    report.invalid[str(raw)] = str(e)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        report_path = out_path.with_suffix(".report.json")

        with TemporaryDirectory(dir=out_path.parent) as directory:
            candidate = Path(directory) / out_path.name
            diagnostic = Path(directory) / report_path.name
            report.n_written = write_sessions(candidate, sessions())
            diagnostic.write_text(json.dumps(asdict(report), indent=2) + "\n")

            candidate.replace(out_path)
            diagnostic.replace(report_path)

        return report
