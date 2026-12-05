"""Replay held-out project traces through the plan-01 cost model across serving setups.

Usage: uv run python project_gap.py runs/model_project/eval_turns.json OUT.csv
"""
import json
import sys
from dataclasses import replace

import pandas as pd

from analysis.model import cost, gap, spec
from analysis.model.tracelab import ReplayWindow, ToolResume

turns_path, out_path = sys.argv[1:3]
sessions = json.load(open(turns_path))


def windows(benchmark: str, wait_scale: float, spacing_s: float) -> tuple[ReplayWindow, ...]:
    out = []
    picked = [s for s in sessions if s["benchmark"] == benchmark]
    for i, s in enumerate(picked):
        ts = s["turns"]
        if not ts:
            continue
        prefix = s["initial_tokens"] + ts[0]["output_tokens"]
        resumes = []
        for k, t in enumerate(ts):
            output = ts[k + 1]["output_tokens"] if k + 1 < len(ts) else s["final_max_tokens"]
            resumes.append(ToolResume(prefix, t["append_tokens"], output, t["wait_s"] * wait_scale,
                                      tuple(t["tools"]) or ("tool",)))
            prefix += t["append_tokens"] + output
        out.append(ReplayWindow(benchmark, 1_000_000.0 + i * spacing_s, tuple(resumes), source_order=i))
    return tuple(out)


base = spec.spec_parameters()
points = spec.comparison_points(base)
setups = {
    "1.7B A40 TCP 0.3GB/s": replace(base, link_bytes_per_s=0.3e9),
    "1.7B A40 PCIe 25GB/s": replace(base, link_bytes_per_s=25e9),
    "1.7B A100-SXM NVLink 300GB/s": replace(base, peak_flops_per_s=312e12, memory_bytes_per_s=2.039e12,
                                            link_bytes_per_s=300e9, p_capacity_tokens=600_000),
    "8B A40 PCIe 25GB/s": replace(points["Qwen3-8B / A40"], link_bytes_per_s=25e9),
    "8B H100 RDMA 50GB/s": points["Llama-3.1-8B / H100"],
}
policies = ("decode_inline", "upstream_offload", "reactive", "predictive", "stage_always", "oracle")
rows = []
for name, p in setups.items():
    for bench in ("swebench-verified", "browsecomp-plus"):
        for scale in (1.0, 4.0):
            ws = windows(bench, scale, 120.0)
            for b in (4, 16):
                for pol, ih in [(x, False) for x in policies] + [("reactive", True), ("predictive", True), ("oracle", True)]:
                    df = gap.replay(p, ws, b, pol, inline_handles=ih)
                    long_ = df[df["long"]]
                    rows.append({
                        "setup": name, "benchmark": bench, "wait_scale": scale, "b": b, "policy": pol + ("+handles" if ih else ""),
                        "resumes": len(df), "long": int(df["long"].sum()),
                        "cost_s": df["cost_s"].sum(), "bound_s": df["bound_s"].sum(),
                        "resume_s": df["resume_s"].sum(), "victim_s": df["victim_s"].sum(),
                        "exposed_s": df["exposed_s"].sum(), "wasted_s": df["wasted_s"].sum(),
                        "misroute_s": df["misroute_s"].sum(),
                        "offload_frac": df["offload"].mean(), "staged": int(df["staged"].sum()),
                        "staged_used": int(df["staged_used"].sum()),
                        "long_missing_s_mean": long_["missing_s"].mean() if len(long_) else 0.0,
                        "long_missing_tokens_mean": (long_["handle_tokens"] + long_["recompute_tokens"]).mean()
                        if len(long_) else 0.0,
                    })
            print(name, bench, scale, flush=True)
pd.DataFrame(rows).to_csv(out_path, index=False)
