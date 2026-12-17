"""Exercise detached capture and recovery without Docker, vLLM or a GPU."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from capture.job import snapshot
from capture.ledger import write_json
from capture.process import reap_owned_processes, signal_process

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="capture runs on Linux and uses pidfds")

_FIXTURE = """\

import os
import subprocess
import sys
import time
from pathlib import Path

from capture.job import cli
from capture.ledger import Ledger, write_json
from capture.process import OWNER_ENV, reap_owned_processes

def run(profile, run_dir, resume, until, progress, supplement):
    if os.environ.get("CAPTURE_TEST_FAIL"):
        raise RuntimeError("test preflight failed")
"""

_FIXTURE += """\
    owner = "test-owner-" + str(run_dir)
    if resume:
        reap_owned_processes(owner)
    with Ledger(run_dir, resume=resume) as ledger:
        if attempt := ledger.start("test", "done", "smoke"):
            write_json(ledger.attempt_path(attempt) / "result.json", {"termination": "submitted"})
            ledger.end(attempt, "submitted")
        attempt = ledger.start("test", "open", "smoke")
"""

_FIXTURE += """\
        result = ledger.attempt_path(attempt) / "result.json"
        progress("working")
        if resume:
            write_json(result, {"termination": "submitted"})
            ledger.end(attempt, "submitted")
            return

        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            env=os.environ | {OWNER_ENV: owner},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
"""

_FIXTURE += '        try:\n            (run_dir / "model.pid").write_text(str(child.pid))\n            events = result.with_name("events.jsonl")\n            events.parent.mkdir(parents=True, exist_ok=True)\n            for _ in range(600):\n                with events.open("a") as out:\n                    out.write("{}\\n")\n                time.sleep(.1)\n            raise RuntimeError("fixture timed out")\n        finally:\n            child.terminate()\n            child.wait(timeout=5)\n\n'

_FIXTURE += """\
cli(run, Path(os.environ["CAPTURE_TEST_LOCK"]))
"""

_SUPERVISOR = """
import os
import subprocess
import sys

cmd = sys.argv[1:]
subprocess.run([*cmd, "--detach", "--run-id", "test", "--until", "smoke"], check=True)
os.execv(cmd[0], [*cmd, "--watch", "test", "--interval", "1"])
"""


def _wait_for(condition: Callable[[], bool], timeout: float = 10) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= deadline:
            pytest.fail("timed out waiting for fixture state")
        time.sleep(0.05)


@pytest.fixture
def capture_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[list[str], Path]]:
    profile = tmp_path / "profile.yaml"
    write_json(profile, {"capture_root": str(tmp_path), "host_label": "test-host"})
    monkeypatch.setenv("CAPTURE_ROOT", str(tmp_path))
    monkeypatch.setenv("CAPTURE_TEST_LOCK", str(tmp_path / "host.lock"))

    command = [sys.executable, "-c", _FIXTURE, "--profile", str(profile)]
    run_dir = tmp_path / "test-host" / "test"
    yield command, run_dir

    if snapshot(run_dir, 30)["active"]:
        subprocess.run([*command, "--stop", "test", "--force"], check=False)
        _wait_for(lambda: not snapshot(run_dir, 30)["active"])
    if (run_dir / "model.pid").exists():
        reap_owned_processes("test-owner-" + str(run_dir))


def test_disconnect_then_hard_stop_and_resume(capture_job: tuple[list[str], Path]) -> None:
    command, run_dir = capture_job

    events = run_dir / "attempts/test/open/a0/events.jsonl"

    _context = subprocess.Popen(
        [sys.executable, "-c", _SUPERVISOR, *command],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
    )

    with _context as supervisor:
        try:
            _wait_for(events.exists)
            # SIGHUP goes to the supervisor session's group, including any
            # foreground child. The capture job must be in a different session.

            os.killpg(supervisor.pid, signal.SIGHUP)

            assert supervisor.wait(timeout=5) == -signal.SIGHUP
        finally:
            if supervisor.poll() is None:
                supervisor.kill()

    before = events.stat().st_size
    _wait_for(lambda: events.stat().st_size > before)

    state = snapshot(run_dir, 30)
    assert state["active"] and state["status"] == "running"
    assert state["closed_attempts"] == {"submitted": 1}
    assert state["open_attempts"] == ["test/open/a0"]

    duplicate = subprocess.run([*command, "--detach", "--resume", "test"], capture_output=True, timeout=5)
    assert duplicate.returncode != 0 and b"lock already held" in duplicate.stderr
    original = (run_dir / "attempts/test/done/a0/result.json").read_bytes()

    subprocess.run([*command, "--stop", "test", "--force"], check=True, timeout=5)
    _wait_for(lambda: not snapshot(run_dir, 30)["active"])
    assert snapshot(run_dir, 30)["status"] == "interrupted"
    model_env = Path("/proc") / (run_dir / "model.pid").read_text() / "environ"
    assert model_env.exists() and b"CSE585_CAPTURE_OWNER" in model_env.read_bytes()

    subprocess.run([*command, "--resume", "test", "--detach"], check=True, timeout=5)
    subprocess.run([*command, "--watch", "test", "--interval", "1"], check=True, timeout=10)

    state = snapshot(run_dir, 30)
    assert state["status"] == "complete" and not state["active"]
    assert state["until"] == "smoke"
    assert state["closed_attempts"] == {"submitted": 2, "interrupted": 1}

    assert (run_dir / "attempts/test/open/a1/result.json").is_file()
    assert (run_dir / "attempts/test/done/a0/result.json").read_bytes() == original
    if model_env.exists():
        assert b"CSE585_CAPTURE_OWNER" not in model_env.read_bytes()


def test_graceful_stop_is_reported(capture_job: tuple[list[str], Path]) -> None:
    command, run_dir = capture_job
    subprocess.run([*command, "--run-id", "test", "--detach"], check=True, timeout=5)
    _wait_for(lambda: (run_dir / "model.pid").is_file())

    subprocess.run([*command, "--stop", "test"], check=True, timeout=5)
    _wait_for(lambda: not snapshot(run_dir, 30)["active"])

    state = snapshot(run_dir, 30)
    assert state["status"] == "interrupted"
    assert state["closed_attempts"] == {"submitted": 1}


def test_watch_flags_stall_without_stopping_runner(capture_job: tuple[list[str], Path]) -> None:
    command, run_dir = capture_job

    subprocess.run([*command, "--run-id", "test", "--detach"], check=True, timeout=5)

    _wait_for(lambda: (run_dir / "model.pid").is_file())

    process = snapshot(run_dir, 30)["process"]

    assert not signal_process(process | {"start_ticks": process["start_ticks"] + 1}, signal.SIGSTOP)

    assert signal_process(process, signal.SIGSTOP)

    try:
        watch = subprocess.run(
            [*command, "--watch", "test", "--interval", "1", "--stall-after", "1"], capture_output=True, timeout=5
        )

        assert watch.returncode == 2 and b'"stalled": true' in watch.stdout
        assert snapshot(run_dir, 1)["active"]
    finally:
        signal_process(process, signal.SIGCONT)


def test_watch_flags_preflight_error(capture_job: tuple[list[str], Path], monkeypatch: pytest.MonkeyPatch) -> None:
    command, run_dir = capture_job
    monkeypatch.setenv("CAPTURE_TEST_FAIL", "1")
    subprocess.run([*command, "--run-id", "test", "--detach"], check=True, timeout=5)
    watch = subprocess.run([*command, "--watch", "test", "--interval", "1"], capture_output=True, timeout=5)
    assert watch.returncode == 1 and b"test preflight failed" in watch.stdout
    assert snapshot(run_dir, 30)["status"] == "failed"


def test_resume_cannot_lower_the_previous_endpoint(capture_job: tuple[list[str], Path]) -> None:
    command, run_dir = capture_job
    job = {"status": "interrupted", "until": "pilot"}
    write_json(run_dir / "job.json", job)

    rejected = subprocess.run([*command, "--resume", "test", "--until", "smoke"], capture_output=True, timeout=5)

    assert rejected.returncode == 1
    assert b"cannot resume to an earlier stage" in rejected.stderr
    assert snapshot(run_dir, 30)["until"] == "pilot"
    assert not (run_dir / "ledger.jsonl").exists()
