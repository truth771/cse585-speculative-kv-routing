"""Test the sandbox options passed to the stock harness."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Event

import pytest

from capture.tasks import BCP, SWE
from common.util import read_jsonl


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


@pytest.mark.parametrize(("returncode", "healthy"), [(0, True), (1, True), (1, False)])
def test_browsecomp_failed_command_checks_retrieval_without_hiding_its_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returncode: int, healthy: bool
) -> None:
    pytest.importorskip("minisweagent")
    from minisweagent.environments.docker import DockerEnvironment

    from capture import attempt, instrumented
    from capture.pins import load_pins
    from capture.sandbox import RetrievalUnavailable

    def fake_start(env: instrumented.InstrumentedDockerEnvironment) -> None:
        env.container_id = "task-container"
        env.inspect = {}
        env.image_env = []

    def fake_exec(env: DockerEnvironment, *_args: object, **_kwargs: object) -> dict:
        output = {"returncode": returncode, "output": "command output", "exception_info": ""}
        env._check_finished(output)
        return output

    class Agent:
        def __init__(self, _model: object, env: DockerEnvironment, **_kwargs: object) -> None:
            self.env = env

        def run(self, **_kwargs: object) -> dict:
            output = self.env.execute({"command": "search example"})
            assert output["output"] == "command output"
            return {"exit_status": "Submitted", "submission": "answer"}

    checked = []

    def check(container: str) -> None:
        checked.append(container)
        assert list(read_jsonl(tmp_path / "events.jsonl"))[-1]["event"] == "tool_exec"
        if not healthy:
            raise RetrievalUnavailable("known-good search timed out")

    monkeypatch.setattr(attempt, "check_retrieval", check)
    monkeypatch.setattr(attempt, "docker", lambda *_: "running")
    monkeypatch.setattr(attempt, "assert_isolated", lambda *_: None)
    monkeypatch.setattr(attempt, "DefaultAgent", Agent)

    monkeypatch.setattr(instrumented, "docker", lambda *_, **_options: "")
    monkeypatch.setattr(instrumented.InstrumentedDockerEnvironment, "_start_container", fake_start)
    monkeypatch.setattr(DockerEnvironment, "execute", fake_exec)

    stopped = Event()
    config = attempt.merged_config(BCP, load_pins())
    profile = {"networks": {BCP: "cse585-bcp"}, "sandbox_cpus": 2, "sandbox_gib": 8}
    args = (tmp_path, {"benchmark": BCP}, config, profile, "prompt", "image", "api", "owner", "retrieval")

    if healthy:
        assert attempt.run_attempt(*args, stopped=stopped) == "submitted"
    else:
        with pytest.raises(RetrievalUnavailable, match="known-good search timed out"):
            attempt.run_attempt(*args, stopped=stopped)

    result = json.loads((tmp_path / "result.json").read_text())
    assert result["termination"] == ("submitted" if healthy else "infra_failed")
    assert checked == (["retrieval"] if returncode else [])
    assert stopped.is_set() is not healthy
