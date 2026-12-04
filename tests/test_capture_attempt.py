"""Test the sandbox options passed to the stock harness."""

from __future__ import annotations

import pytest

from capture.tasks import BCP, SWE


@pytest.mark.parametrize(("benchmark", "network"), [(SWE, "bridge"), (BCP, "cse585-bcp")])
def test_pinned_harness_config_allows_sandbox_start(benchmark: str, network: str) -> None:
    pytest.importorskip("minisweagent")
    from capture.attempt import merged_config, sandbox_config
    from capture.pins import load_pins

    profile = {"networks": {benchmark: network}, "sandbox_cpus": 2, "sandbox_gib": 8}
    config = merged_config(benchmark, load_pins())
    options = sandbox_config(config, profile, benchmark, "pinned-image", "test-run")

    assert not options.get("env")
    assert not options.get("forward_env")
    assert options["image"] == "pinned-image"
    assert options["run_args"][:3] == ["--rm", "--network", network]


@pytest.mark.parametrize("env_options", [{"env": {"TOKEN": "example"}}, {"forward_env": ["TOKEN"]}])
def test_sandbox_rejects_environment_injection(env_options: dict[str, object]) -> None:
    pytest.importorskip("minisweagent")
    from capture.attempt import sandbox_config

    config = {"environment": {"environment_class": "docker", **env_options}}
    profile = {"networks": {SWE: "bridge"}, "sandbox_cpus": 2, "sandbox_gib": 8}

    with pytest.raises(ValueError, match="must not inject or forward"):
        sandbox_config(config, profile, SWE, "pinned-image", "test-run")
