"""Represent gate checks and write one machine-readable verdict file per gate.

A verdict file, ``results/gates/NAME.json``, holds every measured value, the
criteria and the verdict, with the git commit and time of the run.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from common.config import REPO_ROOT
from common.util import git_commit

RESULTS_DIR = REPO_ROOT / "results" / "gates"


@dataclass
class Check:
    """One gate check with its measured values.

    Attributes:
        name: Check label, such as ``p_to_d``.
        ok: Whether the criteria passed; None for a probe without a pass rule.
        criteria: The pass rule in words.
        values: Every measured value the rule reads.
        error: Exception text when the check could not complete.
        ok_allowing_ties: The same rule, except that an output divergence at an
            exact tie of the reference's top-2 logprobs does not fail it. Reported
            beside ``ok`` for the project team; it does not change the verdict.
    """

    name: str
    ok: bool | None = None
    criteria: str = ""
    values: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    ok_allowing_ties: bool | None = None


def write_verdict(name: str, verdict: str, payload: dict[str, Any], results_dir: Path = RESULTS_DIR) -> Path:
    """Write ``results_dir/NAME.json`` with provenance and return its path."""
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / f"{name}.json"
    record = {"gate": name, "verdict": verdict, "time": time.time(), "git_commit": git_commit(), **payload}
    out.write_text(json.dumps(record, indent=2, default=_json_default) + "\n")
    print(f"[gates] {name}: {verdict} -> {out}", flush=True)
    return out


def _json_default(value: Any) -> Any:
    if isinstance(value, Check):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def overall(checks: list[Check]) -> str:
    """Return ``pass`` when every check with a pass rule passed, otherwise ``fail``."""
    return "pass" if all(check.ok is not False for check in checks) else "fail"


def overall_allowing_ties(checks: list[Check]) -> str:
    """Return the verdict when output divergences at exact logprob ties are not failures."""
    tie_aware = [check.ok_allowing_ties if check.ok_allowing_ties is not None else check.ok for check in checks]
    return "pass" if all(ok is not False for ok in tie_aware) else "fail"
