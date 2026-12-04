"""Summarize the replayer and proxy logs in a run directory.

Resume TTFT measures tool return to first token for resume and final
requests. TPOT divides first-to-last token time by the number of token gaps.
Session completion time is measured from both start and arrival to account
for admission delay.

Throughput uses the replay window. Prefix hit ratio divides cached tokens by
prefix length on resume requests. The summary also reports SLO attainment
and per-server Prometheus deltas between snapshots.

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

from common.util import read_jsonl

RESUME_KINDS = ("resume", "final")


def load_requests(run_dir: Path) -> pd.DataFrame:
    """Load request rows and add derived metrics when there are any rows."""
    path = Path(run_dir) / "requests.jsonl"
    rows = list(read_jsonl(path)) if path.exists() else []
    df = pd.DataFrame(rows)
    return add_request_metrics(df) if not df.empty else df


def load_sessions(run_dir: Path) -> pd.DataFrame:
    """Load session rows, or return an empty frame when the log is absent."""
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
    """Load the saved run configuration, defaulting to an empty mapping."""
    path = Path(run_dir) / "config.yaml"
    if not path.exists():
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def run_policy(cfg: dict[str, Any]) -> str | None:
    """Return the policy label from a saved replay configuration."""
    target = (cfg.get("replay") or {}).get("target")
    if target == "vllm":
        return "direct"
    return (cfg.get("proxy") or {}).get("policy")


def add_request_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of request rows with latency, cache and success metrics."""
    df = df.copy()
    for col in (
        "t_send",
        "t_first_token",
        "t_last_token",
        "t_tool_return",
        "output_len",
        "cached_tokens",
        "prompt_len",
        "new_tokens",
    ):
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


def quantiles(values: pd.Series | np.ndarray) -> dict[str, float | int | None]:
    """Summarize numeric values with their count, mean, quantiles and maximum."""
    v = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy()
    if len(v) == 0:
        return {"n": 0, "mean": None, "p50": None, "p90": None, "p99": None, "max": None}
    return {
        "n": int(len(v)),
        "mean": float(v.mean()),
        "p50": float(np.percentile(v, 50)),
        "p90": float(np.percentile(v, 90)),
        "p99": float(np.percentile(v, 99)),
        "max": float(v.max()),
    }


def slo_attainment(df: pd.DataFrame, slo: dict[str, float | None]) -> dict[str, Any]:
    """Report the share of successful requests meeting the configured targets."""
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


def summarize_run(run_dir: Path, slo: dict[str, float | None] | None = None) -> dict[str, Any]:
    """Combine a run's request, session, proxy and server metrics."""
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
    event_counts = Counter(row["event"] for row in load_proxy_events(run_dir))
    if event_counts:
        out["proxy_events"] = dict(event_counts)
    if req.empty:
        out["error"] = "no requests logged"
        return out

    ok = req[req["ok"]]
    errors = req.loc[~req["ok"], "error"].astype(str).str.split(":").str[0].value_counts().to_dict()
    resume = ok[ok["request_kind"].isin(RESUME_KINDS)]
    t0, t1 = req["t_send"].min(), req["t_last_token"].max()
    window = float(t1 - t0) if pd.notna(t0) and pd.notna(t1) else math.nan
    out.update(
        n_requests=int(len(req)),
        n_errors=int((~req["ok"]).sum()),
        errors=errors,
        routes=req["routed_to"].fillna("none").value_counts().to_dict() if "routed_to" in req else {},
        ttft_s=quantiles(ok["ttft_s"]),
        resume_ttft_s=quantiles(resume["resume_ttft_s"]),
        tpot_s=quantiles(ok["tpot_s"]),
        new_tokens_resume=quantiles(resume["new_tokens"]),
        prefix_hit_ratio_resume=quantiles(resume["prefix_hit_ratio"]),
        window_s=window,
        throughput_output_tok_s=float(ok["output_len"].sum() / window) if window and window > 0 else None,
        slo=slo_attainment(req, slo),
    )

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
    out["prometheus_deltas"] = prom_deltas(run_dir)
    return out


_PROM_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eEinfNa]+)")


def prom_parse(text: str) -> dict[str, float]:
    """Sum each metric over its label sets. Histogram buckets are skipped."""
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


def prom_deltas(run_dir: Path) -> dict[str, dict[str, float]]:
    """Return changed vLLM metrics for servers with both snapshots."""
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
    """Compare selected run metrics and add their coefficients of variation."""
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
    """SLO targets = multiplier x the unloaded baseline's p50 (the plan's rule)."""
    s = summarize_run(baseline_dir, slo={})
    return {
        "resume_ttft_s": s["resume_ttft_s"]["p50"] * multiplier if s.get("resume_ttft_s", {}).get("p50") else None,
        "tpot_s": s["tpot_s"]["p50"] * multiplier if s.get("tpot_s", {}).get("p50") else None,
    }


def main(argv: list[str] | None = None) -> int:
    """Write run summaries and optionally print their comparison."""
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
