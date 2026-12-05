# A40 runs with NIXL over TCP (2026-12-05)

These runs moved KV between the P and D workers over TCP, not GPU peer-to-peer
copies. Every transfer-dependent number here is inflated and is not a valid
measurement of the routing policies. Keep these results only as the TCP-fallback
baseline for comparison with a run after the transport fix.

## Evidence for the TCP fallback

- Four TCP sockets between the P and D engine processes each carried about
  11.5 GB during the resume sweep.
- Effective NIXL transfer rate was 0.2 to 0.4 GB/s.
- The raw GPU-to-GPU link (`a40-link-probe/`) peaked at 7.27 GB/s, with peer
  access in both directions. The GPUs share a PCIe switch (PXB).
- Cause: UCX turns off `cuda_ipc` reads when it detects no NVLink, and NIXL
  pulls KV with reads. `UCX_CUDA_IPC_ENABLE_GET_ZCOPY=y` fixes it.
- To reproduce this condition, run with
  `--set vllm.kv_transfer.read_transport=tcp`.

## Contents

- `a40-feasibility-2/`: six-minute replay of 24 midway-started arrivals,
  bidirectional NIXL, 65-second lease, admission off.
- `a40-resume-smoke/`: `bench.micro resume --smoke`, stopped after 13 of 32
  points (all 8k-prefix points with 1k appends, and the 4k-append points through
  inline with b = 16).
- `a40-link-probe/`: `bench.link_probe` on the same pod after the sweep.
- `smoke_verdict.py` and `resume_smoke_summary.txt`: per-cell medians and
  ranges of resume TTFT by route.

Inline results do no KV transfer, so they are not affected by the fallback.

## Files kept in git

This folder keeps the summaries only: `resume_smoke.csv` and `resume_smoke_summary.txt` from the resume smoke test, and `replay_summary.json` and `replay_transport.json` from the six-minute replay. The full run folders named above stay in the ignored `runs/a40-tcp-fallback-2026-12-05/`.
