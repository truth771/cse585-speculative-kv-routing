"""Paired reactive-vs-oracle comparison on resumes both runs sent to P, scored by tool return in minutes 3-10.

P prefill time is the resume's P phase duration from proxy.jsonl. Resume TTFT is first token minus tool return
from requests.jsonl. Intervals resample sessions (cluster bootstrap) for the mean and median paired difference.
"""
import json
import sys
from pathlib import Path

import numpy as np

SCORE = (180.0, 600.0)
rng = np.random.default_rng(0)


def load(run: Path):
    t0 = json.loads((run / "replay_summary.json").read_text())["t_start"]
    req = {}
    for line in open(run / "requests.jsonl"):
        r = json.loads(line)
        if r["request_kind"] == "resume" and r["error"] is None and r["t_tool_return"] is not None:
            req[(r["session_id"], r["turn_idx"])] = r
    out = {}
    for line in open(run / "proxy.jsonl"):
        e = json.loads(line)
        if e.get("event") != "request" or e.get("request_kind") != "resume" or "P" not in str(e.get("route")):
            continue
        r = req.get((e["session_id"], e["turn_idx"]))
        if r is None or not SCORE[0] <= r["t_tool_return"] - t0 <= SCORE[1]:
            continue
        p = next(ph for ph in e["phases"] if ph["instance"] == "P")
        out[(e["session_id"], e["turn_idx"])] = dict(
            route=e["route"], p_s=p["t_done"] - p["t_send"], ttft=r["t_first_token"] - r["t_tool_return"],
            m=e["m_h"] + e["m_r"], wait=r["tool_latency_s"] or 0.0, decoder=e["phases"][-1]["instance"],
        )
    return out


def ci(keys, diff, stat):
    sessions = sorted({k[0] for k in keys})
    idx = {s: [i for i, k in enumerate(keys) if k[0] == s] for s in sessions}
    boots = []
    for _ in range(2000):
        pick = rng.choice(len(sessions), len(sessions))
        rows = [i for j in pick for i in idx[sessions[j]]]
        boots.append(stat(diff[rows]))
    return np.percentile(boots, [2.5, 97.5])


ref, oth = load(Path(sys.argv[1])), load(Path(sys.argv[2]))
keys = sorted(set(ref) & set(oth))
print(f"P-routed resumes scored: reactive {len(ref)}, oracle {len(oth)}, paired {len(keys)}, "
      f"sessions {len({k[0] for k in keys})}; oracle routes among pairs: "
      f"{ {r: sum(oth[k]['route'] == r for k in keys) for r in sorted({oth[k]['route'] for k in keys})} }")
same_dec = np.mean([ref[k]["decoder"] == oth[k]["decoder"] for k in keys])
print(f"same decoder in both runs: {same_dec:.0%}")
for metric in ("p_s", "ttft"):
    a = np.array([ref[k][metric] for k in keys]); b = np.array([oth[k][metric] for k in keys]); d = b - a
    lo, hi = ci(keys, d, np.mean); mlo, mhi = ci(keys, d, np.median)
    print(f"{metric:5s}: reactive mean {a.mean()*1e3:7.0f} ms p50 {np.median(a)*1e3:6.0f} | oracle mean {b.mean()*1e3:7.0f} ms p50 "
          f"{np.median(b)*1e3:6.0f} | paired diff mean {d.mean()*1e3:+6.0f} ms [{lo*1e3:+.0f}, {hi*1e3:+.0f}], "
          f"median {np.median(d)*1e3:+5.0f} ms [{mlo*1e3:+.0f}, {mhi*1e3:+.0f}]")
staged = [k for k in keys if oth[k]["route"] == "Pstaged>D"]
if staged:
    d = np.array([oth[k]["p_s"] - ref[k]["p_s"] for k in staged]); m = np.array([ref[k]["m"] for k in staged])
    print(f"staged pairs: {len(staged)}, reactive missing prefix p50 {np.median(m):.0f} mean {m.mean():.0f} tokens, "
          f"P prefill diff mean {d.mean()*1e3:+.0f} ms median {np.median(d)*1e3:+.0f} ms")
