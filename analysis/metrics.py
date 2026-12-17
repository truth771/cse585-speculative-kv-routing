"""Summarize the replayer and proxy logs in a run directory.

Resume TTFT measures tool return to first token for resume and final
requests. TPOT divides first-to-last token time by the number of token gaps.
Session completion time is measured from both start and arrival to account
for admission delay.

Throughput uses the replay window. Prefix hit ratio divides cached tokens by
prefix length on resume requests. The summary also reports SLO attainment
and per-server Prometheus deltas between snapshots.

Benchmark measurements, from ``analysis.run_checks`` and ``analysis.decision_metrics``:

- Resume TTFT is split at ``analysis.append_bucket_tokens``. It is the
  calibrated ``L*_0(b)`` at the target load, fixed per experiment.

- Run checks give the time-averaged decode batch ``b`` from the proxy's
  ``load`` records. The window is the middle half of the planned arrival
  interval; the full-run mean is reported too.

- Run checks also give the share of decisions above the table's maximum
  ``b``, D's KV usage (average and peak), expiries and preemptions. The
  capacity check passes when D's peak usage stays below 1.0 with no preemptions.

- The summary adds NIXL bytes per worker, wasted staging, live predictor
  precision and recall, and victim inter-token gaps during D prefills.

Usage:
    python -m analysis.metrics RUN_DIR                    # writes RUN_DIR/analysis/summary.json
    python -m analysis.metrics RUN_A RUN_B RUN_C --compare  # side by side + coefficient of variation
    python -m analysis.metrics RUN --slo-from-baseline UNLOADED_RUN --slo-multiplier 2
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from analysis.decision_metrics import bytes_transferred, predictor_live, staging_summary, victim_gaps
from analysis.run_checks import run_checks
from analysis.stats import quantiles
from common.util import read_jsonl

RESUME_KINDS = ("resume", "final")


def load_requests(run_dir: Path) -> pd.DataFrame:
    """Load request rows and add derived metrics when there are any rows.

    Args:
        run_dir: Filesystem path of the run directory.

    Returns:
        The loaded requests.
    """
    path = Path(run_dir) / "requests.jsonl"
    rows = list(read_jsonl(path)) if path.exists() else []
    df = pd.DataFrame(rows)
    return add_request_metrics(df) if not df.empty else df


def load_sessions(run_dir: Path) -> pd.DataFrame:
    """Load session rows, or return an empty frame when the log is absent.

    Args:
        run_dir: Filesystem path of the run directory.

    Returns:
        The loaded sessions.
    """
    path = Path(run_dir) / "sessions.jsonl"
    return pd.DataFrame(list(read_jsonl(path))) if path.exists() else pd.DataFrame()


def load_proxy_events(run_dir: Path) -> Iterator[dict[str, Any]]:
    """Yield proxy log entries with a nonempty event label.

    Args:
        run_dir: Directory containing the optional ``proxy.jsonl`` log.

    Yields:
        An event object with a string ``event`` key. A missing log yields nothing.

    Raises:
        ValueError: If a log entry is not an object with an event label.
    """
    path = Path(run_dir) / "proxy.jsonl"
    if path.exists():
        for i, row in enumerate(read_jsonl(path), 1):
            if not isinstance(row, dict) or not isinstance(row.get("event"), str) or not row["event"]:
                raise ValueError(f"{path}: record {i} must have a nonempty event label")
            yield row


def run_config(run_dir: Path) -> dict[str, Any]:
    """Load the saved run configuration, defaulting to an empty mapping.

    Args:
        run_dir: Filesystem path of the run directory.

    Returns:
        Whether any condition holds.
    """
    path = Path(run_dir) / "config.yaml"
    if not path.exists():
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def run_policy(cfg: dict[str, Any]) -> str | None:
    """Return the policy label from a saved replay configuration.

    Args:
        cfg: Configuration used by this function.

    Returns:
        The text 'direct'.
    """
    target = (cfg.get("replay") or {}).get("target")
    if target == "vllm":
        return "direct"
    return (cfg.get("proxy") or {}).get("policy")


def add_request_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of request rows with latency, cache and success metrics.

    Args:
        df: Frame whose copy is read.

    Returns:
        The add request metrics.
    """
    df = df.copy()

    _group = (
        "t_send",
        "t_first_token",
        "t_last_token",
        "t_tool_return",
        "output_len",
        "cached_tokens",
        "prompt_len",
        "new_tokens",
    )

    for col in _group:
        if col not in df:
            df[col] = np.nan

        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["ttft_s"] = df["t_first_token"] - df["t_send"]
    is_resume = df["request_kind"].isin(RESUME_KINDS)
    df["resume_ttft_s"] = np.where(is_resume, df["t_first_token"] - df["t_tool_return"], np.nan)
    n = df["output_len"]
    df["tpot_s"] = np.where(n > 1, (df["t_last_token"] - df["t_first_token"]) / (n - 1), np.nan)
    df["e2e_s"] = df["t_last_token"] - df["t_send"]

    base = df["prompt_len"] - df["new_tokens"]
    df["prefix_hit_ratio"] = np.where(is_resume & (base > 0), df["cached_tokens"] / base, np.nan)
    df["ok"] = df["error"].isna() if "error" in df else True
    return df


def slo_attainment(df: pd.DataFrame, slo: dict[str, float | None]) -> dict[str, Any]:
    """Report the share of successful requests meeting the configured targets.

    Args:
        df: Frame table.
        slo: Slo used by this function.

    Returns:
        The slo attainment.
    """
    out: dict[str, Any] = {"targets": slo}
    resume = df[df["request_kind"].isin(RESUME_KINDS) & df["ok"]]
    if slo.get("resume_ttft_s") is not None and len(resume):
        out["resume_ttft"] = float((resume["resume_ttft_s"] <= slo["resume_ttft_s"]).mean())
    if slo.get("tpot_s") is not None:
        ok = df[df["ok"] & df["tpot_s"].notna()]
        if len(ok):
            out["tpot"] = float((ok["tpot_s"] <= slo["tpot_s"]).mean())

    if slo.get("resume_ttft_s") is not None and slo.get("tpot_s") is not None and len(resume):
        both = (resume["resume_ttft_s"] <= slo["resume_ttft_s"]) & (resume["tpot_s"].fillna(0) <= slo["tpot_s"])
        out["both_on_resume"] = float(both.mean())
    return out


def resume_buckets(resume: pd.DataFrame, cutoff_tokens: float | None) -> dict[str, Any] | None:
    """Split resume TTFT at a fixed append-length cutoff; None without a cutoff.

    Args:
        resume: Resume whose empty is read.
        cutoff_tokens: Cutoff tokens as a number.

    Returns:
        Cutoff tokens, short, and long, or nothing when it is absent.
    """
    if cutoff_tokens is None or resume.empty:
        return None
    short = resume["new_tokens"] < cutoff_tokens
    return {
        "cutoff_tokens": cutoff_tokens,
        "short": quantiles(resume.loc[short, "resume_ttft_s"]),
        "long": quantiles(resume.loc[~short, "resume_ttft_s"]),
    }


def summarize_run(run_dir: Path, slo: dict[str, float | None] | None = None) -> dict[str, Any]:
    """Combine a run's request, session, proxy and server metrics.

    Args:
        run_dir: Run directory passed to load requests.
        slo: Slo passed to slo attainment.

    Returns:
        The summarize run.
    """
    run_dir = Path(run_dir)
    req = load_requests(run_dir)
    sess = load_sessions(run_dir)
    cfg = run_config(run_dir)
    if slo is None:
        slo = (cfg.get("analysis") or {}).get("slo") or {}

    out: dict[str, Any] = {
        "run_dir": str(run_dir),
        "policy": run_policy(cfg),
        "deployment": cfg.get("deployment"),
        "latency_scale": (cfg.get("replay") or {}).get("latency_scale"),
        "rate": (cfg.get("replay") or {}).get("rate"),
        "seed": (cfg.get("replay") or {}).get("seed"),
    }

    events = list(load_proxy_events(run_dir))
    event_counts = Counter(row["event"] for row in events)
    if event_counts:
        out["proxy_events"] = dict(event_counts)
    deltas = prom_deltas(run_dir)
    out["run_checks"] = run_checks(run_dir, cfg, events, deltas)
    if req.empty:
        out["error"] = "no requests logged"

        return out

    ok = req[req["ok"]]
    errors = req.loc[~req["ok"], "error"].astype(str).str.split(":").str[0].value_counts().to_dict()
    resume = ok[ok["request_kind"].isin(RESUME_KINDS)]
    t0, t1 = req["t_send"].min(), req["t_last_token"].max()
    window = float(t1 - t0) if pd.notna(t0) and pd.notna(t1) else math.nan

    _fields = {
        "n_requests": int(len(req)),
        "n_errors": int((~req["ok"]).sum()),
        "errors": errors,
        "routes": req["routed_to"].fillna("none").value_counts().to_dict() if "routed_to" in req else {},
        "ttft_s": quantiles(ok["ttft_s"]),
        "resume_ttft_s": quantiles(resume["resume_ttft_s"]),
        "tpot_s": quantiles(ok["tpot_s"]),
        "new_tokens_resume": quantiles(resume["new_tokens"]),
    }

    _fields.update(
        {
            "prefix_hit_ratio_resume": quantiles(resume["prefix_hit_ratio"]),
            "window_s": window,
            "throughput_output_tok_s": float(ok["output_len"].sum() / window) if window and window > 0 else None,
            "slo": slo_attainment(req, slo),
            "resume_ttft_by_bucket": resume_buckets(resume, (cfg.get("analysis") or {}).get("append_bucket_tokens")),
        }
    )

    _fields.update(
        {
            "bytes_transferred": bytes_transferred(deltas),
            "staging": staging_summary(events),
            "predictor_live": predictor_live(events),
            "victim_gaps": victim_gaps(ok, events),
        }
    )

    out.update(**_fields)

    if not sess.empty:
        done = sess[sess["status"] == "ok"]

        out["sessions"] = {
            "n": int(len(sess)),
            "n_ok": int(len(done)),
            "n_truncated": int(sess["truncated"].sum()) if "truncated" in sess else None,
            "jct_s": quantiles(done["t_end"] - done["t_start"]),
            "jct_from_arrival_s": quantiles(done["t_end"] - done["t_arrival"]),
            "throughput_sessions_s": float(len(done) / window) if window and window > 0 else None,
        }

    out["prometheus_deltas"] = deltas
    return out


_PROM_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eEinfNa]+)")


def prom_parse(text: str) -> dict[str, float]:
    """Sum each metric over its label sets. Histogram buckets are skipped.

    Args:
        text: Text whose splitlines is read.

    Returns:
        The prom parse.
    """
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE.match(line)
        if not m:
            continue
        name, value = m.group(1), m.group(3)

        if name.endswith("_bucket") or name.endswith("_created"):
            continue
        try:
            out[name] = out.get(name, 0.0) + float(value)
        except ValueError:
            continue
    return out


_PROM_SAMPLE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+(\S+)")
_PROM_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')

PromSamples = dict[tuple[str, tuple[tuple[str, str], ...]], float]


def prom_samples(text: str) -> PromSamples:
    """Parse every sample with its labels, keyed by name and sorted label pairs.

    Histogram buckets and ``_created`` series are skipped. Use ``prom_value``
    to sum samples that match a label filter.

    Args:
        text: Text whose splitlines is read.

    Returns:
        The prom samples.
    """
    out: PromSamples = {}

    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue

        m = _PROM_SAMPLE.match(line)

        if not m or m.group(1).endswith(("_bucket", "_created")):
            continue

        try:
            value = float(m.group(3))
        except ValueError:
            continue

        labels = tuple(sorted(_PROM_LABEL.findall(m.group(2) or "")))

        out[(m.group(1), labels)] = value

    return out


def prom_value(samples: PromSamples, name: str, **labels: str) -> float | None:
    """Sum the samples of one metric whose labels include ``labels``; None if absent.

    Args:
        samples: Samples used by this function.
        name: Name text.
        **labels: Extra keyword arguments accepted by this function.

    Returns:
        The prom value.
    """
    found = [
        value
        for (metric, pairs), value in samples.items()
        if metric == name and all((key, want) in pairs for key, want in labels.items())
    ]
    return sum(found) if found else None


def prom_deltas(run_dir: Path) -> dict[str, dict[str, float]]:
    """Return changed vLLM metrics for servers with both snapshots.

    Args:
        run_dir: Filesystem path of the run directory.

    Returns:
        The prom deltas.
    """
    mdir = Path(run_dir) / "metrics"
    out: dict[str, dict[str, float]] = {}
    for before in sorted(mdir.glob("*_before.prom")):
        server = before.name[: -len("_before.prom")]
        after = mdir / f"{server}_after.prom"
        if not after.exists():
            continue
        b, a = prom_parse(before.read_text()), prom_parse(after.read_text())

        out[server] = {k: a[k] - b.get(k, 0.0) for k in sorted(a) if k.startswith("vllm:") and a[k] != b.get(k, 0.0)}
    return out


COMPARE_KEYS = [
    ("resume_ttft_s", "p50"),
    ("resume_ttft_s", "p90"),
    ("resume_ttft_s", "p99"),
    ("tpot_s", "p50"),
    ("tpot_s", "p90"),
    ("tpot_s", "p99"),
    ("throughput_output_tok_s", None),
]


def compare_runs(summaries: list[dict[str, Any]]) -> pd.DataFrame:
    """Compare selected run metrics and add their coefficients of variation.

    Args:
        summaries: Summaries walked one s at a time.

    Returns:
        The compare runs.
    """
    rows = []
    for s in summaries:
        row: dict[str, Any] = {"run": Path(s["run_dir"]).name, "policy": s.get("policy")}
        for key, q in COMPARE_KEYS:
            v = s.get(key)
            row[f"{key}.{q}" if q else key] = v.get(q) if isinstance(v, dict) else v
        rows.append(row)
    df = pd.DataFrame(rows)

    num = df.select_dtypes("number")
    if len(df) > 1 and not num.empty:
        cv = (num.std(ddof=1) / num.mean()).to_dict()
        df = pd.concat([df, pd.DataFrame([{"run": "CV (std/mean)", "policy": "", **cv}])], ignore_index=True)
    return df


def slo_from_baseline(baseline_dir: Path, multiplier: float) -> dict[str, float | None]:
    """SLO targets = multiplier x the unloaded baseline's p50 (the attainment rule).

    Args:
        baseline_dir: Baseline directory passed to summarize run.
        multiplier: Multiplier as a number.

    Returns:
        Resume ttft s and tpot s.
    """
    s = summarize_run(baseline_dir, slo={})
    return {
        "resume_ttft_s": s["resume_ttft_s"]["p50"] * multiplier if s.get("resume_ttft_s", {}).get("p50") else None,
        "tpot_s": s["tpot_s"]["p50"] * multiplier if s.get("tpot_s", {}).get("p50") else None,
    }


def main(argv: list[str] | None = None) -> int:
    """Write run summaries and optionally print their comparison.

    Args:
        argv: Command-line arguments passed to parse arguments.

    Returns:
        Zero.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--compare", action="store_true", help="print a side-by-side table with CV across runs")

    p.add_argument("--slo-resume-ttft", type=float, default=None)
    p.add_argument("--slo-tpot", type=float, default=None)
    p.add_argument("--slo-from-baseline", default=None, help="unloaded run dir to derive SLO targets from")
    p.add_argument("--slo-multiplier", type=float, default=2.0)
    args = p.parse_args(argv)

    slo: dict[str, float | None] | None = None
    if args.slo_from_baseline:
        slo = slo_from_baseline(Path(args.slo_from_baseline), args.slo_multiplier)
    if args.slo_resume_ttft is not None or args.slo_tpot is not None:
        slo = {**(slo or {}), "resume_ttft_s": args.slo_resume_ttft, "tpot_s": args.slo_tpot}

    summaries = []

    for rd in args.run_dirs:
        s = summarize_run(Path(rd), slo)

        out_dir = Path(rd) / "analysis"

        out_dir.mkdir(parents=True, exist_ok=True)

        (out_dir / "summary.json").write_text(json.dumps(s, indent=2, default=float) + "\n")

        summaries.append(s)

        if not args.compare:
            print(json.dumps({k: v for k, v in s.items() if k != "prometheus_deltas"}, indent=2, default=float))

    if args.compare:
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(compare_runs(summaries).to_string(index=False))

    return 0


if __name__ == "__main__":
    sys.exit(main())
