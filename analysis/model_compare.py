"""Compare the cost model with measured policy-matrix resumes and controlled interference points.

Parameters come from the cost model's calibration output, the YAML parameter file
(``runs/model/params_a100.yaml``) whose ``parameters`` mapping overrides fields
of ``analysis.model.spec.spec_parameters()`` by name. Without that file the
comparison uses the spec parameters and labels every result ``spec``.

Each measured resume is priced with the route the proxy actually took:

- ``D``: ``inline_cost``.

- ``P>D`` and ``D>P>D``: ``offload_cost`` with the missing prefix
  (``prefix_work`` for the logged ``m_h`` and ``m_r``) on the critical path.

- ``Pstaged>D``: ``offload_cost`` with only the warm-up time the tool wait did
  not hide (``staging_exposure_s``).

The report has four parts:

- Predicted and measured resume TTFT, with the median absolute percentage error per policy.

- Predicted and measured victim inflation at the controlled interference points.
  ``analysis.metrics`` reports the policy-matrix overlap metric separately.

- Modeled resume cost and measured session completion by policy, as separate outcomes.

- Predicted staging savings per tool-wait and append bucket, beside the paired measured changes.

``uv run python -m analysis.model_compare runs/core [--params runs/model/params_a100.yaml] [--micro runs/micro/a100]``
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis.compare import Run, load_runs
from analysis.metrics import RESUME_KINDS, load_proxy_events, load_requests
from analysis.model import cost
from analysis.model.spec import spec_parameters
from common.config import load_yaml

WAIT_BUCKETS_S = (0.0, 1.0, 5.0, 30.0, float("inf"))
APPEND_BUCKETS = (0, 512, 2048, 8192, float("inf"))


def load_parameters(path: Path | None) -> tuple[cost.Parameters, str]:
    """Return the calibrated parameters from the calibration file, or the spec parameters.

    Args:
        path: Path whose exists is read.

    Returns:
        The base and the text 'spec'.

    Raises:
        ValueError: If the file names a field ``Parameters`` does not have.
    """
    base = spec_parameters()

    if path is None or not path.exists():
        return base, "spec"
    data = load_yaml(path)
    fields = {f.name for f in dataclasses.fields(cost.Parameters)} - {"model"}
    values = data.get("parameters") or {}
    unknown = sorted(set(values) - fields)

    if unknown:
        raise ValueError(f"{path}: unknown parameters {unknown}")

    return dataclasses.replace(base, **values), str(data.get("params", path.stem))


def predict_resume(p: cost.Parameters, row: dict[str, Any], victim_context: float) -> float | None:
    """Price one resume on its logged route; None when the model cannot price it.

    The row needs ``route``, ``n``, ``b``, ``m_h``, ``m_r``, ``wait_s`` and either
    ``prefix_tokens`` or the proxy's ``prompt_len``.

    Args:
        p: P passed to inline cost.
        row: Row used by this function.
        victim_context: Victim context passed to Resume.

    Returns:
        The predict resume, or nothing when it is absent.
    """
    n = int(row["n"] or 0)

    prefix = int(row["prefix_tokens"]) if row.get("prefix_tokens") is not None else int(row["prompt_len"] or 0) - n

    r = cost.Resume(n, prefix, int(row.get("b") or 0), victim_context)

    try:
        if row["route"] == "D":
            return cost.inline_cost(p, r).resume_s

        work = cost.prefix_work(p, prefix, min(row.get("m_h") or 0, prefix), min(row.get("m_r") or 0, prefix))

        if row["route"] == "Pstaged>D":
            exposed = cost.staging_exposure_s(work, float(row.get("wait_s") or 0.0))
        else:
            exposed = work.total_s

        return cost.offload_cost(p, r, exposed, prefix_transfer_s=work.transfer_s).resume_s
    except ValueError:
        return None


def resume_rows(run: Run, p: cost.Parameters) -> pd.DataFrame:
    """Join a run's proxy decisions with measured resume TTFT and add the prediction.

    Args:
        run: Run whose run directory is read.
        p: P passed to predict resume.

    Returns:
        The resume rows.
    """
    req = load_requests(run.run_dir)

    if req.empty:
        return pd.DataFrame()
    measured = req[req["ok"] & req["request_kind"].isin(RESUME_KINDS)]
    measured = measured.set_index(["session_id", "turn_idx"])
    victim_context = float(req["prompt_len"].mean())
    rows = []

    for event in load_proxy_events(run.run_dir):
        if event["event"] != "request" or event.get("request_kind") not in RESUME_KINDS:
            continue
        key = (event["session_id"], event["turn_idx"])
        if key not in measured.index:
            continue
        m = measured.loc[key]
        wait = m.get("tool_latency_s")

        row = {**event, "wait_s": wait}

        rows.append(
            {
                "workload": run.workload,
                "load_point": run.load_point,
                "seed": run.seed,
                "policy": run.policy,
                "session_id": key[0],
                "turn_idx": key[1],
                "route": event["route"],
                "n": event["n"],
                "prefix_tokens": (event["prompt_len"] or 0) - (event["n"] or 0),
                "b": event.get("b"),
                "m_h": event.get("m_h"),
                "m_r": event.get("m_r"),
                "wait_s": wait,
                "measured_s": m["resume_ttft_s"],
                "predicted_s": predict_resume(p, row, victim_context),
            }
        )

    return pd.DataFrame(rows)


def mape_by_policy(df: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    """Return the median absolute percentage error of resume TTFT per policy.

    Args:
        df: Frame whose dropna is read.

    Returns:
        The mape by policy.
    """
    out = {}
    ok = df.dropna(subset=["predicted_s", "measured_s"])
    ok = ok[ok["measured_s"] > 0]
    for policy, group in ok.groupby("policy"):
        ape = (group["predicted_s"] - group["measured_s"]).abs() / group["measured_s"]
        out[policy] = {"median_ape": float(ape.median()), "n": int(len(group))}
    return out


def interference_points(p: cost.Parameters, csv_path: Path | None) -> list[dict[str, Any]]:
    """Compare predicted decode slowdown with measured victim inflation at controlled points.

    Args:
        p: P passed to decode slowdown.
        csv_path: Csv path whose exists is read.

    Returns:
        The interference points.
    """
    if csv_path is None or not csv_path.exists():
        return []

    df = pd.read_csv(csv_path)

    df = df[df["b"] > 0].dropna(subset=["victim_gap_mean_s", "control_gap_mean_s"])

    out = []

    for (b, a, x, vctx), group in df.groupby(["b", "append_tokens", "prefix_tokens", "victim_context_tokens"]):
        measured = float((group["victim_gap_mean_s"] / group["control_gap_mean_s"]).mean())

        try:
            predicted = cost.decode_slowdown(p, cost.Resume(int(a), int(x), int(b), float(vctx)))
        except ValueError:
            predicted = None

        out.append(
            {
                "b": int(b),
                "append_tokens": int(a),
                "prefix_tokens": int(x),
                "measured_inflation": measured,
                "predicted_inflation": predicted,
            }
        )

    return out


def staging_buckets(df: pd.DataFrame, p: cost.Parameters, compare_json: Path | None) -> list[dict[str, Any]]:
    """Bucket predicted staging savings by tool wait and append length.

    The predicted saving of a long resume is its unstaged offload time minus
    its staged offload time at the logged missing prefix and wait. Measured
    changes are the paired resume-TTFT differences of ``predictive``,
    ``stage_always`` and ``oracle`` against ``reactive`` in the same buckets.

    Args:
        df: Frame whose empty is read.
        p: P used by this function.
        compare_json: Compare json used by this function.

    Returns:
        The staging buckets.
    """
    if df.empty:
        return []
    offload = df[df["route"].isin(["P>D", "D>P>D", "Pstaged>D"])].copy()

    def saving(row: pd.Series) -> float | None:
        """Compute the saving.

        Args:
            row: Row whose to dict is read.

        Returns:
            Nothing when the guard holds, otherwise the difference.
        """
        base = {**row.to_dict(), "route": "D>P>D"}
        staged = {**row.to_dict(), "route": "Pstaged>D"}
        a, b = predict_resume(p, base, row["prefix_tokens"]), predict_resume(p, staged, row["prefix_tokens"])
        return None if a is None or b is None else a - b

    offload["predicted_saving_s"] = offload.apply(saving, axis=1)
    offload["wait_bucket"] = pd.cut(offload["wait_s"].astype(float), WAIT_BUCKETS_S, right=False).astype(str)
    offload["append_bucket"] = pd.cut(offload["n"].astype(float), APPEND_BUCKETS, right=False).astype(str)
    measured: dict[tuple[str, str], list[float]] = {}

    reactive = df[df["policy"] == "reactive"].set_index(["workload", "load_point", "seed", "session_id", "turn_idx"])

    for policy in ("predictive", "stage_always", "oracle"):
        other = df[df["policy"] == policy].set_index(["workload", "load_point", "seed", "session_id", "turn_idx"])
        joined = other.join(reactive["measured_s"], rsuffix="_reactive", how="inner")
        for _, row in joined.iterrows():
            key = (
                str(pd.cut([float(row["wait_s"] or 0)], WAIT_BUCKETS_S, right=False)[0]),
                str(pd.cut([float(row["n"])], APPEND_BUCKETS, right=False)[0]),
            )

            measured.setdefault(key, []).append(row["measured_s_reactive"] - row["measured_s"])

    out = []

    for (wait_bucket, append_bucket), group in offload.groupby(["wait_bucket", "append_bucket"]):
        values = measured.get((wait_bucket, append_bucket), [])

        out.append(
            {
                "wait_bucket": wait_bucket,
                "append_bucket": append_bucket,
                "n_resumes": int(len(group)),
                "predicted_saving_s": float(group["predicted_saving_s"].dropna().mean())
                if group["predicted_saving_s"].notna().any()
                else None,
                "measured_saving_s": float(np.median(values)) if values else None,
                "n_measured_pairs": len(values),
            }
        )

    return out


def model_compare(exp_dir: Path, params_path: Path | None, micro_dir: Path | None) -> dict[str, Any]:
    """Run every comparison and write ``per_resume.csv`` under ``exp_dir/analysis``.

    Args:
        exp_dir: Experiment directory passed to load runs.
        params_path: Parameters path passed to load parameters.
        micro_dir: Micro directory used by this function.

    Returns:
        Parameters, parameters file, n resumes, resume ttft mape, interference, policy outcomes, and staging savings.
    """
    p, label = load_parameters(params_path)
    runs = [r for r in load_runs(exp_dir) if r.ok]
    frames = [resume_rows(run, p) for run in runs]
    df = (
        pd.concat([f for f in frames if not f.empty], ignore_index=True)
        if any(not f.empty for f in frames)
        else (pd.DataFrame())
    )

    out_dir = exp_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not df.empty:
        df.to_csv(out_dir / "per_resume.csv", index=False)

    completion = {}
    for run in runs:
        sess = (run.summary.get("sessions") or {}).get("jct_from_arrival_s") or {}
        group = (
            df[(df["policy"] == run.policy) & (df["seed"] == run.seed) & (df["workload"] == run.workload)]
            if (not df.empty)
            else df
        )

        completion.setdefault(run.policy, []).append(
            {
                "workload": run.workload,
                "seed": run.seed,
                "modeled_resume_s_mean": float(group["predicted_s"].dropna().mean()) if not group.empty else None,
                "measured_completion_s_p50": sess.get("p50"),
            }
        )

    interference_csv = micro_dir / "interference" / "interference.csv" if micro_dir else None

    return {
        "parameters": label,
        "parameters_file": str(params_path) if params_path else None,
        "n_resumes": int(len(df)),
        "resume_ttft_mape": mape_by_policy(df) if not df.empty else {},
        "interference": interference_points(p, interference_csv),
        "policy_outcomes": completion,
        "staging_savings": staging_buckets(df, p, None),
    }


def main(argv: list[str] | None = None) -> int:
    """Write ``model_compare.json`` for an experiment directory.

    Args:
        argv: Command-line arguments passed to parse arguments.

    Returns:
        Zero.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("exp_dir", type=Path)
    parser.add_argument("--params", type=Path, default=Path("runs/model/params_a100.yaml"))
    parser.add_argument("--micro", type=Path, default=Path("runs/micro/a100"))

    args = parser.parse_args(argv)
    result = model_compare(args.exp_dir, args.params, args.micro)
    out = args.exp_dir / "analysis" / "model_compare.json"
    out.write_text(json.dumps(result, indent=2, default=float) + "\n")
    print(f"model comparison ({result['parameters']}): {result['n_resumes']} resumes -> {out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
