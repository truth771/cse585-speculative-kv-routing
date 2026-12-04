from __future__ import annotations

from pathlib import Path

import pytest

from bench.gates import pd_correctness, sequences, verdict
from tests.support.servers import free_port


def test_correctness_checks_pass_against_mock_workers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sequences, "text_prompt", lambda n, seed: [1000 + (seed * 31 + i) % 5000 for i in range(n)])
    ports = [
        f"deployments.single.instances.S0.port={free_port()}",
        f"deployments.pd.instances.P.port={free_port()}",
        f"deployments.pd.instances.D.port={free_port()}",
    ]
    checks = pd_correctness.run_pd_correctness(
        "mock", {"prefix_cache", "p_to_d", "d_to_p", "staged_reuse"}, tmp_path, ports
    )

    assert [c.name for c in checks] == ["prefix_cache", "p_to_d", "d_to_p", "staged_reuse"]
    assert all(c.ok for c in checks), [(c.name, c.error, c.values) for c in checks]
    assert verdict.overall(checks) == "pass"
