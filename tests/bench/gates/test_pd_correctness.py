from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from bench.gates import __main__ as gates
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


def test_vastai_checks_bidirectional_transfers_on_each_decoder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sequences, "text_prompt", lambda n, seed: [1000 + (seed * 31 + i) % 5000 for i in range(n)])
    overrides = ["vllm.launcher=mock", f"deployments.single.instances.S0.port={free_port()}"]
    overrides.extend(f"deployments.pd.instances.{name}.port={free_port()}" for name in ("P", "D", "D2", "D3"))

    checks = pd_correctness.run_pd_correctness("vastai", {"p_to_d", "d_to_p"}, tmp_path, overrides)

    assert [c.name for c in checks] == ["p_to_d", "d_to_p", "p_to_d_D2", "d_to_p_D2", "p_to_d_D3", "d_to_p_D3"]
    assert all(c.ok for c in checks), [(c.name, c.error, c.values) for c in checks]


def test_vastai_bringup_checks_transfers_and_writes_a_campaign_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gates, "REPO_ROOT", tmp_path)
    bringup = Mock(return_value=("pass", {}))
    monkeypatch.setattr(gates, "run_bringup", bringup)

    assert gates.main(["bringup", "--env", "vastai", "--run-root", str(tmp_path)]) == 0
    bringup.assert_called_once_with("vastai", tmp_path, [], True)
    assert json.loads((tmp_path / "runs/vastai/gates/bringup.json").read_text())["verdict"] == "pass"
