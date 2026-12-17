"""Test Docker image receipts and sandbox probes with no capture host."""

from __future__ import annotations

import errno
import json
import shutil
import socket
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from capture import sandbox
from capture.tasks import BCP


def test_build_receipts_follow_image_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sandbox_files = tmp_path / "build"
    shutil.copytree(sandbox.SANDBOX_FILES, sandbox_files)
    monkeypatch.setattr(sandbox, "SANDBOX_FILES", sandbox_files)

    code = tmp_path / "upstream"
    (code / "searcher").mkdir(parents=True)
    tokenizer = tmp_path / "tokenizer-revision"
    tokenizer.mkdir()

    inputs = {
        "paths": {"code": str(code), "snippet_tokenizer": str(tokenizer)},
        "pins": {"browsecomp_code": {"revision": "code-revision"}, "snippet_tokenizer": {"revision": tokenizer.name}},
        "sha256": {"snippet_tokenizer": {"tokenizer.json": "tokenizer-hash"}},
    }

    images: dict[str, dict[str, Any]] = {}

    def fake_build(command: list[str], *, check: bool) -> None:
        assert command[:3] == ["docker", "build", "-t"]
        _, _, _, tag, flag, label, _ = command
        assert flag == "--label"
        key, value = label.split("=")
        images[tag] = {"Id": f"sha256:{tag}", "Config": {"Labels": {key: value}}}

    def fake_docker(*args: str) -> str:
        if args[:2] == ("network", "ls"):
            return sandbox.NETWORK
        if args == ("network", "inspect", sandbox.NETWORK):
            return json.dumps([{"Internal": True, "Driver": "bridge"}])
        assert args[:2] == ("image", "inspect")
        return json.dumps([images[args[2]]])

    monkeypatch.setattr(sandbox.subprocess, "run", fake_build)
    monkeypatch.setattr(sandbox, "docker", fake_docker)

    assert sandbox.build(inputs) == {
        BCP: f"sha256:{sandbox.BCP_IMAGE}",
        "retrieval": f"sha256:{sandbox.RETRIEVAL_IMAGE}",
    }

    inputs["sha256"]["snippet_tokenizer"]["tokenizer.json"] = "new-hash"
    with pytest.raises(ValueError, match=f"{sandbox.RETRIEVAL_IMAGE} does not match"):
        sandbox.image_ids(inputs)
    inputs["sha256"]["snippet_tokenizer"]["tokenizer.json"] = "tokenizer-hash"

    inputs["pins"]["browsecomp_code"]["revision"] = "new-revision"
    with pytest.raises(ValueError, match=f"{sandbox.RETRIEVAL_IMAGE} does not match"):
        sandbox.image_ids(inputs)
    inputs["pins"]["browsecomp_code"]["revision"] = "code-revision"

    search = sandbox_files / "bcp" / "search"
    original = search.read_bytes()
    search.write_text("different CLI")
    with pytest.raises(ValueError, match=f"{sandbox.BCP_IMAGE} does not match"):
        sandbox.image_ids(inputs)
    search.write_bytes(original)

    images[sandbox.BCP_IMAGE]["Config"]["Labels"] = None
    with pytest.raises(ValueError, match=f"{sandbox.BCP_IMAGE} does not match"):
        sandbox.image_ids(inputs)


def test_swe_image_helpers_inspect_and_remove_the_exact_pin(monkeypatch: pytest.MonkeyPatch) -> None:
    image = "docker.io/swebench/project@sha256:example"
    docker = MagicMock(side_effect=["sha256:local\n", "", ""])
    monkeypatch.setattr(sandbox, "docker", docker)

    assert sandbox.swe_image_is_local(image)
    assert not sandbox.swe_image_is_local(image)
    sandbox.prune_swe_image(image)

    for call in docker.call_args_list[:2]:
        assert call.args == ("image", "inspect", "--format", "{{.Id}}", image)
        assert call.kwargs == {"check": False}
    docker.assert_called_with("image", "rm", image, check=False)


@pytest.mark.parametrize("error", [None, RuntimeError("request refused"), subprocess.TimeoutExpired("docker", 10)])
def test_retrieval_health_requires_a_bounded_mcp_search(
    monkeypatch: pytest.MonkeyPatch, error: Exception | None
) -> None:
    docker = MagicMock(side_effect=error)
    monkeypatch.setattr(sandbox, "docker", docker)

    if error is None:
        sandbox.check_retrieval("service")
    else:
        with pytest.raises(sandbox.RetrievalUnavailable, match="retrieval is unavailable"):
            sandbox.check_retrieval("service")

    assert docker.call_args.args[:4] == ("exec", "service", "python", "-c")
    assert docker.call_args.args[-3:] == ("search", "query", "world history")
    assert docker.call_args.kwargs == {"timeout": 10}


@pytest.mark.parametrize(
    ("probe_output", "failure", "message"),
    [
        ("denied\n", None, ""),
        ("connected\n", ValueError, "sandbox has internet egress"),
        ("", RuntimeError, "unexpected BrowseComp-Plus egress probe output"),
        (RuntimeError("docker exec failed"), RuntimeError, "could not verify BrowseComp-Plus egress"),
    ],
)
def test_retrieval_uses_task_options_and_requires_a_valid_egress_result(
    monkeypatch: pytest.MonkeyPatch, probe_output: str | RuntimeError, failure: type[Exception] | None, message: str
) -> None:
    calls: list[tuple[str, ...]] = []

    def fake_docker(*args: str, check: bool = True) -> str:
        calls.append(args)

        match args:
            case ("run", "-d", *_):
                return "probe\n"

            case ("exec", "probe", "search", _) | ("exec", "service", "python", "-c", _, "search", "query", _):
                return '[{"docid":"first"}]\n'

            case ("exec", "probe", "get_document", "first") | (
                "exec",
                "service",
                "python",
                "-c",
                _,
                "get_document",
                "docid",
                "first",
            ):
                return "document\n"

            case ("exec", "probe", "python", "-c", _):
                assert check

                if isinstance(probe_output, RuntimeError):
                    raise probe_output

                return probe_output
            case ("rm", "-f", "probe"):
                return ""

        pytest.fail(f"unexpected Docker call: {args}")

    monkeypatch.setattr(sandbox, "docker", fake_docker)
    profile = {"networks": {BCP: "sandbox-net"}, "sandbox_cpus": 3, "sandbox_gib": 6}

    if failure is None:
        sandbox.ensure_retrieval("service", "image-id", ["warmup", "extra"], "owner", profile)
    else:
        with pytest.raises(failure, match=message):
            sandbox.ensure_retrieval("service", "image-id", ["warmup", "extra"], "owner", profile)

    assert calls[0] == ("run", "-d", *sandbox.run_args(profile, BCP, "owner"), "image-id", "sleep", "600")
    assert ("exec", "probe", "search", "extra") in calls
    assert calls[-1] == ("rm", "-f", "probe")


@pytest.mark.parametrize("tool", ["search", "get_document"])
def test_retrieval_removes_probe_when_tool_output_differs(monkeypatch: pytest.MonkeyPatch, tool: str) -> None:
    hit = '[{"docid":"first"}]\n'
    results = ["probe\n", hit, hit if tool == "get_document" else hit.rstrip()]
    if tool == "get_document":
        results.extend(["document\n", "document"])
    docker = MagicMock(side_effect=[*results, ""])
    monkeypatch.setattr(sandbox, "docker", docker)
    profile = {"networks": {BCP: sandbox.NETWORK}, "sandbox_cpus": 3, "sandbox_gib": 6}

    with pytest.raises(ValueError, match=f"sandbox {tool} differs from direct retrieval"):
        sandbox.ensure_retrieval("service", "image-id", ["warmup"], "owner", profile)

    docker.assert_called_with("rm", "-f", "probe", check=False)


@pytest.mark.parametrize(
    ("connect_error", "output"),
    [(None, "connected"), (TimeoutError(), "denied"), (OSError(errno.ENETUNREACH, "no route"), "denied")],
)
def test_socket_probe_reports_expected_connection_outcomes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], connect_error: OSError | None, output: str
) -> None:
    sock = MagicMock()
    sock.__enter__.return_value.connect.side_effect = connect_error
    monkeypatch.setattr(socket, "socket", lambda *_: sock)
    exec(sandbox._EGRESS_PROBE)
    assert capsys.readouterr().out.strip() == output


def test_socket_probe_propagates_unexpected_socket_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    sock = MagicMock()
    sock.__enter__.return_value.connect.side_effect = ConnectionRefusedError(errno.ECONNREFUSED, "connection refused")
    monkeypatch.setattr(socket, "socket", lambda *_: sock)
    with pytest.raises(ConnectionRefusedError):
        exec(sandbox._EGRESS_PROBE)
