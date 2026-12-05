"""Benchmark defaults for each deployment environment."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BenchmarkEnvironment:
    """Locate one environment's measurements and describe its dry-run defaults."""

    micro_dir: Path
    dry_run_capacity: int
    cross_gpu: bool = False
    runs_dir: Path | None = None


# Dry runs estimate KV capacity until vLLM reports the actual allocation.
RUNPOD = BenchmarkEnvironment(Path("runs/micro/a100"), dry_run_capacity=626_000, cross_gpu=True)
ENVIRONMENTS = {
    "runpod": RUNPOD,
    "vastai": BenchmarkEnvironment(
        Path("runs/micro/vastai-a100-40gb"),
        dry_run_capacity=250_000,
        cross_gpu=True,
        runs_dir=Path("runs/vastai"),
    ),
    "mock": BenchmarkEnvironment(Path("runs/micro/mock"), dry_run_capacity=626_000),
}
