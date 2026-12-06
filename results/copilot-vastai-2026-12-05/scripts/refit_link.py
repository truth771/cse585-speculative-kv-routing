"""Refit only the transfer terms of the A100 calibration on this machine's transfer sweep.

The GPU model, serving model and vLLM version match the 80 GB pod, so prefill, decode and round-trip terms carry
over. Transfer overhead and link rate are refit with calibrate.fit_link, and P's capacity is set to the measured KV
cache size. Writes runs/vastai/model/calibration.json for analysis.model.thresholds.
"""
import json
import sys
from dataclasses import asdict
from pathlib import Path

from analysis.model import calibrate as cal

capacity = int(sys.argv[1])
base = json.loads(Path("results/measure-first-2026-12-05/model/a100_calibration_v2.json").read_text())
p = cal.parameters_from(base)
overhead, link = cal.fit_link(p, cal._rows(Path("runs/micro/vastai-a100-40gb/transfer/transfer.csv")))

old = base["parameters"]
print(f"80 GB pod fit : {old['transfer_overhead_s'] * 1e3:.1f} ms + {old['link_bytes_per_s'] / 1e9:.1f} GB/s")
print(f"this machine  : {overhead * 1e3:.1f} ms + {link / 1e9:.1f} GB/s")
print(f"ratios        : overhead x{overhead / old['transfer_overhead_s']:.2f}, rate x{link / old['link_bytes_per_s']:.2f}")

result = dict(base)
result["label"] = "vastai-154942-a100-40gb-transfer-refit"
result["parameters"] = {**old, "transfer_overhead_s": overhead, "link_bytes_per_s": link, "p_capacity_tokens": capacity}
result["refit"] = {
    "from": "results/measure-first-2026-12-05/model/a100_calibration_v2.json",
    "refit_terms": ["transfer_overhead_s", "link_bytes_per_s", "p_capacity_tokens"],
    "transfer_csv": "runs/micro/vastai-a100-40gb/transfer/transfer.csv",
}
out = Path("runs/vastai/model/calibration.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=2))
print(f"wrote {out}")
