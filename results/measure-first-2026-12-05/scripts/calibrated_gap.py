"""Replay held-out turns with calibrated A100 parameters, with and without handles on D turns."""
import json, sys
from dataclasses import replace
import pandas as pd
from analysis.model import calibrate, gap

exec(open(sys.argv[1]).read().split("base = spec.spec_parameters()")[0].split("turns_path, out_path")[0])
sessions = json.load(open(sys.argv[2]))
exec("def windows" + open(sys.argv[1]).read().split("def windows")[1].split("base = spec")[0])
cal = calibrate.parameters_from(json.load(open(sys.argv[3])))
setups = {"A100 calibrated": cal, "A100 calibrated, link 25 GB/s": replace(cal, link_bytes_per_s=25e9)}
rows = []
for name, p in setups.items():
    for bench in ("swebench-verified", "browsecomp-plus"):
        for scale in (1.0, 4.0):
            ws = windows(bench, scale, 120.0)
            for b in (4, 16):
                for pol, ih in [(x, False) for x in ("decode_inline", "upstream_offload", "reactive", "predictive", "stage_always", "oracle")] + [("reactive", True), ("predictive", True), ("oracle", True)]:
                    df = gap.replay(p, ws, b, pol, prediction_s=0.05, inline_handles=ih)
                    L = df[df["long"]]
                    rows.append({"setup": name, "benchmark": bench, "wait_scale": scale, "b": b,
                                 "policy": pol + ("+handles" if ih else ""), "cost_s": df.cost_s.sum(),
                                 "resume_s": df.resume_s.sum(), "victim_s": df.victim_s.sum(),
                                 "long": int(df["long"].sum()), "offload_frac": df.offload.mean(),
                                 "staged_used": int(df.staged_used.sum()), "n_sessions": df.window.nunique(),
                                 "long_missing_ms": 1000 * L.missing_s.mean() if len(L) else 0.0})
pd.DataFrame(rows).to_csv(sys.argv[4], index=False)
