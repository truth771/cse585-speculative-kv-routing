"""Tool latency: recorded when the trace has it, else sampled from a model.

The model lives in deploy/latency.yaml: one distribution per tool name, one
per observation kind (user / scaffold), and a default. Unfilled placeholders
(null parameters) raise an error the first time a session needs them, which
happens while planning, before any request is sent.

Sampling is seeded per (run seed, session, turn, observation), so a session
gets the same waits regardless of arrival order or concurrency.

``python -m replayer.latency fit SESSIONS.jsonl -o OUT.yaml`` fits lognormal
distributions per tool from recorded latencies.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

from common.util import stable_hash
from traces.schema import Observation, Turn, iter_sessions

DIST_PARAMS = {
    "constant": ("value_s",),
    "lognormal": ("median_s", "sigma"),
    "exponential": ("mean_s",),
    "uniform": ("low_s", "high_s"),
    "empirical": ("values_s",),
}


class PlaceholderError(ValueError):
    """A latency distribution the run needs still has unfilled parameters."""


@dataclass(frozen=True)
class Dist:
    label: str
    kind: str
    params: dict[str, Any]

    @classmethod
    def from_spec(cls, label: str, spec: dict[str, Any]) -> "Dist":
        kind = spec.get("dist")
        if kind not in DIST_PARAMS:
            raise ValueError(f"latency model {label}: unknown dist {kind!r}; use one of {sorted(DIST_PARAMS)}")
        params = {k: spec.get(k) for k in DIST_PARAMS[kind]}
        return cls(label, kind, params)

    def check_filled(self) -> None:
        missing = [k for k, v in self.params.items() if v is None]
        if missing:
            raise PlaceholderError(
                f"latency model '{self.label}' ({self.kind}) has unfilled placeholder(s) {missing}; "
                "fill them in deploy/latency.yaml or fit them with `python -m replayer.latency fit`"
            )

    def sample(self, rng: np.random.Generator) -> float:
        self.check_filled()
        p = self.params
        if self.kind == "constant":
            return float(p["value_s"])
        if self.kind == "lognormal":
            return float(rng.lognormal(math.log(p["median_s"]), p["sigma"]))
        if self.kind == "exponential":
            return float(rng.exponential(p["mean_s"]))
        if self.kind == "uniform":
            return float(rng.uniform(p["low_s"], p["high_s"]))
        if self.kind == "empirical":
            return float(rng.choice(np.asarray(p["values_s"], dtype=float)))
        raise AssertionError(self.kind)

    def typical(self) -> float | None:
        """Median: what a router could know in advance about this tool."""
        if any(v is None for v in self.params.values()):
            return None
        p = self.params
        if self.kind == "constant":
            return float(p["value_s"])
        if self.kind == "lognormal":
            return float(p["median_s"])
        if self.kind == "exponential":
            return float(p["mean_s"] * math.log(2))
        if self.kind == "uniform":
            return float((p["low_s"] + p["high_s"]) / 2)
        return float(np.median(np.asarray(p["values_s"], dtype=float)))


@dataclass
class TurnWait:
    wait_s: float  # unscaled
    source: str  # recorded | modeled | mixed
    per_obs_s: list[float] = field(default_factory=list)
    per_obs_source: list[str] = field(default_factory=list)


class LatencyModel:
    def __init__(self, spec: dict[str, Any], seed: int = 0):
        self.seed = seed
        self.default = Dist.from_spec("default", spec.get("default") or {"dist": "constant", "value_s": None})
        self.tools = {name: Dist.from_spec(f"tools.{name}", s) for name, s in (spec.get("tools") or {}).items()}
        self.kinds = {kind: Dist.from_spec(f"kinds.{kind}", s) for kind, s in (spec.get("kinds") or {}).items()}

    @classmethod
    def from_file(cls, path: str | Path, seed: int = 0) -> "LatencyModel":
        with open(path) as f:
            return cls(yaml.safe_load(f) or {}, seed)

    def dist_for(self, obs: Observation) -> Dist:
        if obs.kind == "tool":
            return self.tools.get(obs.name or "", self.default)
        return self.kinds.get(obs.kind, self.default)

    def _rng(self, key: Sequence[Any]) -> np.random.Generator:
        return np.random.default_rng([self.seed, stable_hash(*key)])

    def obs_latency(self, obs: Observation, key: Sequence[Any]) -> tuple[float, str]:
        if obs.latency_s is not None:
            return float(obs.latency_s), obs.latency_source
        return self.dist_for(obs).sample(self._rng(key)), "modeled"

    def turn_wait(self, turn: Turn, key: Sequence[Any]) -> TurnWait:
        if turn.wait_s is not None:
            return TurnWait(float(turn.wait_s), "recorded")
        lats, srcs = [], []
        for i, obs in enumerate(turn.observations):
            lat, src = self.obs_latency(obs, (*key, i))
            lats.append(lat)
            srcs.append(src)
        wait = max(lats) if turn.parallel else sum(lats)
        uniq = set(srcs)
        source = srcs[0] if len(uniq) == 1 else "mixed"
        return TurnWait(wait, source, lats, srcs)

    def predicted_wait(self, turn: Turn) -> float | None:
        """Typical wait from the model alone (no knowledge of this call)."""
        vals = [self.dist_for(o).typical() for o in turn.observations]
        if any(v is None for v in vals):
            return None
        return max(vals) if turn.parallel else sum(vals)  # type: ignore[arg-type]


# ---- fitting from recorded latencies ------------------------------------------


def fit_lognormal(values: Sequence[float], floor_s: float = 1e-4) -> dict[str, Any]:
    x = np.log(np.maximum(np.asarray(values, dtype=float), floor_s))
    return {"dist": "lognormal", "median_s": float(np.exp(x.mean())), "sigma": float(x.std(ddof=1) if len(x) > 1 else 0.0)}


def fit_from_sessions(paths: Sequence[str | Path], min_samples: int = 20) -> dict[str, Any]:
    """Per-tool lognormal fits from observations with recorded latency.
    Tools with fewer than ``min_samples`` recordings fall back to the default
    fit (over all recorded tool calls). Kinds are left as placeholders."""
    per_tool: dict[str, list[float]] = {}
    for path in paths:
        for session in iter_sessions(path):
            for turn in session.turns:
                for obs in turn.observations:
                    if obs.kind == "tool" and obs.latency_source == "recorded" and obs.latency_s is not None:
                        per_tool.setdefault(obs.name or "", []).append(obs.latency_s)
    all_vals = [v for vals in per_tool.values() for v in vals]
    if not all_vals:
        raise ValueError("no recorded tool latencies in the given files")
    spec: dict[str, Any] = {
        "default": {**fit_lognormal(all_vals), "n": len(all_vals)},
        "tools": {
            name: {**fit_lognormal(vals), "n": len(vals)}
            for name, vals in sorted(per_tool.items())
            if len(vals) >= min_samples
        },
        "kinds": {
            "user": {"dist": "lognormal", "median_s": None, "sigma": None},
            "scaffold": {"dist": "constant", "value_s": 0.0},
        },
    }
    return spec


def _cmd_fit(args: argparse.Namespace) -> int:
    spec = fit_from_sessions(args.sessions, args.min_samples)
    header = (
        "# Fitted by `python -m replayer.latency fit` from:\n"
        + "".join(f"#   {p}\n" for p in args.sessions)
        + "# Lognormal per tool (n = number of recorded calls). Review before use.\n"
    )
    text = header + yaml.safe_dump(spec, sort_keys=False)
    if args.output:
        Path(args.output).write_text(text)
    else:
        print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="fit per-tool latency distributions from recorded traces")
    f.add_argument("sessions", nargs="+")
    f.add_argument("-o", "--output")
    f.add_argument("--min-samples", type=int, default=20)
    f.set_defaults(func=_cmd_fit)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
