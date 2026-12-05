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


@pytest.mark.parametrize(("env", "extra_decoders"), [("vastai", ("D2", "D3")), ("vastai-2gpu", ())])
def test_vastai_checks_bidirectional_transfers_on_each_decoder(
    env: str, extra_decoders: tuple[str, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sequences, "text_prompt", lambda n, seed: [1000 + (seed * 31 + i) % 5000 for i in range(n)])
    overrides = ["vllm.launcher=mock", f"deployments.single.instances.S0.port={free_port()}"]
    overrides.extend(f"deployments.pd.instances.{name}.port={free_port()}" for name in ("P", "D", *extra_decoders))

    checks = pd_correctness.run_pd_correctness(env, {"p_to_d", "d_to_p"}, tmp_path, overrides)

    expected = ["p_to_d", "d_to_p"]
    for decoder in extra_decoders:
        expected.extend((f"p_to_d_{decoder}", f"d_to_p_{decoder}"))
    assert [c.name for c in checks] == expected
    assert all(c.ok for c in checks), [(c.name, c.error, c.values) for c in checks]


@pytest.mark.parametrize("env", ["vastai", "vastai-2gpu"])
def test_vastai_bringup_checks_transfers_and_writes_a_campaign_verdict(
    env: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gates, "REPO_ROOT", tmp_path)
    bringup = Mock(return_value=("pass", {}))
    monkeypatch.setattr(gates, "run_bringup", bringup)

    assert gates.main(["bringup", "--env", env, "--run-root", str(tmp_path)]) == 0
    bringup.assert_called_once_with(env, tmp_path, [], True)
    assert json.loads((tmp_path / "runs" / env / "gates" / "bringup.json").read_text())["verdict"] == "pass"
