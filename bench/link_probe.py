"""Measure GPU-to-GPU copy bandwidth and latency with torch, before vLLM starts.

Sizes run from 64 KB to 1 GB in powers of two. For each size the probe times
device-to-device copies from GPU 0 to GPU 1 with CUDA events, after warm-up
copies. Every size is also copied from GPU 1 to GPU 0. Both copies are
compared byte for byte with random source data, because a driver can report
peer access while peer copies lose data. On a machine with one
GPU it times copies within GPU 0 and reports peer access as unavailable. The
output directory gets ``link_probe.json``, ``link_probe.csv`` and ``env.json``.

The link gate reads ``valid``, which requires a positive, finite time at every
size and exact data in both directions, and the bandwidth curve.
``bench.gates link`` scores it with the NIXL transfer sweep.

    uv run python -m bench.link_probe --out runs/micro/a100/link [--repeats 10]
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import statistics
import sys
from pathlib import Path
from typing import Any

from bench.environments import ENVIRONMENTS, RUNPOD
from deploy.capture_env import capture

KB = 1024
SIZES_BYTES = [64 * KB * 2**i for i in range(15)]  # 64 KB .. 1 GB


def probe(repeats: int, sizes: list[int]) -> dict[str, Any]:
    """Time copies for each size and return peer access, rows and validity.

    Args:
        repeats: Repeats.
        sizes: Sizes.

    Returns:
        The computed result.

    Raises:
        RuntimeError: If CUDA is unavailable.
    """
    # torch comes only with the serving group on GPU hosts.
    torch = importlib.import_module("torch")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    n = torch.cuda.device_count()
    src_dev, dst_dev = 0, 1 if n > 1 else 0

    peer = {
        "0->1": torch.cuda.can_device_access_peer(0, 1) if n > 1 else None,
        "1->0": torch.cuda.can_device_access_peer(1, 0) if n > 1 else None,
    }

    def copy_matches(src: Any, dst: Any) -> bool:
        """Copy matches.

        Args:
            src: Src.
            dst: Dst.

        Returns:
            The computed result.
        """
        dst.copy_(src)
        torch.cuda.synchronize(src.device)
        torch.cuda.synchronize(dst.device)
        return bool(torch.equal(src.cpu(), dst.cpu()))

    rows = []
    data_ok = {"0->1": True, "1->0": True}
    for size in sizes:
        src = torch.randint(0, 256, (size,), dtype=torch.uint8, device=f"cuda:{src_dev}")

        dst = torch.empty(size, dtype=torch.uint8, device=f"cuda:{dst_dev}")
        for _ in range(3):
            dst.copy_(src)
        torch.cuda.synchronize(src_dev)
        torch.cuda.synchronize(dst_dev)
        times = []
        for repeat in range(repeats):
            start = torch.cuda.Event(enable_timing=True)

            end = torch.cuda.Event(enable_timing=True)
            with torch.cuda.device(src_dev):
                start.record()
                dst.copy_(src)
                end.record()
            end.synchronize()
            seconds = start.elapsed_time(end) / 1000
            times.append(seconds)

            rows.append({"size_bytes": size, "repeat": repeat, "time_s": seconds, "gb_per_s": size / seconds / 1e9})

        data_ok["0->1"] &= copy_matches(src, dst)
        reverse_src = torch.randint(0, 256, (size,), dtype=torch.uint8, device=f"cuda:{dst_dev}")
        data_ok["1->0"] &= copy_matches(reverse_src, src)
        del src, dst, reverse_src
        torch.cuda.empty_cache()

    by_size = {}
    for size in sizes:
        t = [r["time_s"] for r in rows if r["size_bytes"] == size]
        by_size[size] = {"median_s": statistics.median(t), "median_gb_per_s": size / statistics.median(t) / 1e9}
    valid = all(r["time_s"] > 0 for r in rows) and all(data_ok.values())

    return {
        "devices": {"source": src_dev, "destination": dst_dev, "count": n, "names": torch.cuda.get_device_name(0)},
        "peer_access": peer,
        "data_ok": data_ok,
        "latency_s": by_size[sizes[0]]["median_s"],
        "peak_gb_per_s": max(v["median_gb_per_s"] for v in by_size.values()),
        "by_size": by_size,
        "rows": rows,
        "valid": valid,
    }


def main(argv: list[str] | None = None) -> int:
    """Run the probe and write JSON, CSV and provenance.

    Args:
        argv: Argv.

    Returns:
        The computed result.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--env", default=None, help="environment name recorded in env.json")
    parser.add_argument("--dry-run", action="store_true", help="print the sizes and exit")
    args = parser.parse_args(argv)

    out = args.out or ENVIRONMENTS.get(args.env, RUNPOD).micro_dir / "link"
    if args.dry_run:
        print(json.dumps({"sizes_bytes": SIZES_BYTES, "repeats": args.repeats, "out": str(out)}))
        return 0
    out.mkdir(parents=True, exist_ok=True)
    capture(out, args.env)
    result = probe(args.repeats, SIZES_BYTES)

    with (out / "link_probe.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result["rows"][0]))
        writer.writeheader()
        writer.writerows(result["rows"])
    summary = {k: v for k, v in result.items() if k != "rows"}
    (out / "link_probe.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(
        json.dumps({k: summary[k] for k in ("peer_access", "data_ok", "latency_s", "peak_gb_per_s", "valid")}, indent=2)
    )
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
