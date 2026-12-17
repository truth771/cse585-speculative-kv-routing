"""Resolve repository pins and configure replay against mock workers."""

from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

from common.config import DEFAULT_CONFIG, REPO_ROOT, load_yaml, read_model_pin, resolve
from tests.support.servers import free_port

FIXTURES = REPO_ROOT / "traces" / "fixtures" / "sample_sessions.jsonl"
TOKENIZER, TOKENIZER_REVISION = read_model_pin()
# The fixture sessions were captured with this tokenizer, independent of the deployment pin.
FIXTURE_TOKENIZER = "Qwen/Qwen3-1.7B"
ConfigFactory = Callable[..., dict[str, Any]]


def make_cfg(
    tmp_path: Path,
    deployment: str,
    ports: dict[str, int],
    policy: str | None = None,
    target: str = "proxy",
    proxy_port: int | None = None,
    **replay: Any,
) -> dict[str, Any]:
    """The real deploy/config.yaml, pointed at mock servers on free ports."""
    cfg = copy.deepcopy(load_yaml(DEFAULT_CONFIG))
    cfg["deployment"] = deployment
    for name, port in ports.items():
        cfg["deployments"][deployment]["instances"][name]["port"] = port
    cfg["model"]["tokenizer"] = FIXTURE_TOKENIZER
    cfg["proxy"]["port"] = proxy_port or free_port()
    if policy:
        cfg["proxy"]["policy"] = policy

    # Scale the recorded waits to keep replay tests fast.
    settings = dict(
        sessions_file=str(FIXTURES),
        target=target,
        mode="closed",
        concurrency=3,
        num_sessions=None,
        metrics_poll_s=0.2,
        latency_scale=0.05,
    )

    settings.update(replay)
    cfg["replay"].update(settings)
    cfg["paths"]["runs_dir"] = str(tmp_path / "runs")
    cfg["run_id"] = "test"
    return resolve(cfg)
