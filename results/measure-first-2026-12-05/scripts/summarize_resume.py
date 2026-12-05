"""Summarize the A100 resume sweep per prefix state: TTFT by route, victim gaps, and P token sources."""
import csv
import statistics as st
import sys
from collections import defaultdict

rows = list(csv.DictReader(open(sys.argv[1])))
cells = defaultdict(lambda: defaultdict(list))
for r in rows:
    key = (int(r["m_h"]), int(r["m_r"]), int(r["append_tokens"]))
    route = r["route"] + (f"/{r['stage_mode']}" if r["stage_mode"] else "")
    cells[key][route].append(r)


def f(rs, k, scale=1000.0):
    v = [float(r[k]) for r in rs if r.get(k) not in ("", None)]
    return f"{st.median(v) * scale:6.0f} [{min(v) * scale:.0f}-{max(v) * scale:.0f}]" if v else "     -"


routes = ["inline", "pull_on_return", "staged/pull", "staged/recompute"]
print("m_h/m_r/append (k) | TTFT ms median [range] for: " + " | ".join(routes))
for key in sorted(cells):
    c = cells[key]
    print(f"{key[0] // 1024}/{key[1] // 1024}/{key[2] // 1024}k | " + " | ".join(f"{f(c.get(r, []), 'resume_ttft_s'):>18}" for r in routes))
print("\nvictim mean token gap ms, and P token sources (compute/hit/external), staged readiness")
for key in sorted(cells):
    for route, rs in cells[key].items():
        ready = sum(r["ready_before_return"] == "True" for r in rs)
        src = "/".join(f"{st.median(float(r[k]) for r in rs):.0f}" for k in ("p_local_compute_tokens", "p_local_hit_tokens", "p_external_tokens"))
        print(f"  {key[0] // 1024}/{key[1] // 1024}/{key[2] // 1024}k {route:17} gap {f(rs, 'victim_gap_mean_s')}  achieved_b {st.median(float(r['achieved_b']) for r in rs):.1f}  P {src}  ready {ready}/{len(rs)}  warmup {f(rs, 'warmup_s')}")
