"""Launch, inspect and stop a capture job without a supervising session."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

import yaml

from capture.ledger import write_json
from capture.process import process_identity, signal_process
from capture.tasks import BENCHMARKS, SUPPLEMENT, SupplementRequest

HOST_LOCK = Path("/var/lock/agent-box.lock")
STAGES = ("smoke", "pilot", "expansion")
_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_JOB_LOCK = "job.lock"
_JOB_STATE = "job.json"
RunCapture = Callable[[Path, Path, bool, str, Callable[[str], None], SupplementRequest | None], None]


class JobError(RuntimeError):
    """Report a launch or control request that could not be carried out."""


def _read(path: Path) -> dict[str, Any]:
    """Read.

    Args:
        path: Path.

    Returns:
        The computed result.
    """
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


@contextmanager
def _lock(path: Path) -> Generator[TextIO, None, None]:
    """Lock.

    Args:
        path: Path.

    Yields:
        The yielded value.

    Raises:
        JobError: Raised when this operation fails.
    """
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise JobError(f"lock already held: {path}") from None
        yield stream


def _locked(path: Path) -> bool:
    """Locked.

    Args:
        path: Path.

    Returns:
        The computed result.
    """
    try:
        with path.open() as stream:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True
    return False


def _mtime(path: Path) -> float:
    """Mtime.

    Args:
        path: Path.

    Returns:
        The computed result.
    """
    try:
        return path.stat().st_mtime
    except FileNotFoundError:
        return 0


def snapshot(run_dir: Path, stall_after: float) -> dict[str, Any]:
    """Read live ownership, progress and terminal artifacts without changing the run.

    Args:
        run_dir: Run dir.
        stall_after: Stall after.

    Returns:
        The computed result.
    """
    path = run_dir / _JOB_STATE
    while True:
        active = _locked(run_dir / _JOB_LOCK)
        job = _read(path)
        if active == _locked(run_dir / _JOB_LOCK):
            break
    capture = _read(run_dir / "status.json")
    archive = _read(run_dir / "archive_status.json")

    ledger = run_dir / "ledger.jsonl"
    last_progress = max(_mtime(path), _mtime(ledger))
    opened = {}
    outcomes: Counter[str] = Counter()

    with suppress(FileNotFoundError), ledger.open("rb") as stream:
        for line in stream:
            # A writer may finish a partial line. Recovery truncates an incomplete tail.
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            key = (row["benchmark"], row["task_id"], row["attempt_id"])

            if row["event"] == "start":
                opened[key] = row["stage"]
            else:
                opened.pop(key, None)
                outcomes[row["termination"]] += 1

    for benchmark, task, attempt in opened:
        events = run_dir / "attempts" / benchmark / task / attempt / "events.jsonl"
        last_progress = max(last_progress, _mtime(events))
    idle_s = max(0, int(time.time() - last_progress)) if last_progress else None
    state = job.get("status", capture.get("status", "not_started"))

    if not active and state in {"running", "launching"}:
        # Legacy runners did not hold the job lock, so their status may be stale.
        state = "interrupted" if job else "unknown"

    return job | {
        "run_id": run_dir.name,
        "status": state,
        "active": active,
        "stalled": bool(active and idle_s is not None and idle_s >= stall_after),
        "seconds_since_progress": idle_s,
        "open_attempts": ["/".join(key) for key in opened],
        "closed_attempts": dict(outcomes),
        "capture": capture,
        "archive": archive,
        "log": str(run_dir / "runner.log"),
    }


class Job:
    """Publish the current invocation's state while its execution locks are held.

    Bind state updates to a single job invocation.

    Args:
        path: Path.
        state: State.
    """

    def __init__(self, path: Path, state: dict[str, Any]) -> None:
        self.path = path
        self.state = state

    def update(self, **fields: Any) -> None:
        """Atomically publish a lifecycle or progress change.

        Args:
            **fields: Extra keyword arguments.
        """
        self.state = self.state | fields | {"updated_at": datetime.now(UTC).isoformat()}
        write_json(self.path, self.state)

    def progress(self, phase: str) -> None:
        """Record a meaningful change in the runner's work.

        Args:
            phase: Phase.
        """
        self.update(phase=phase)
        print(phase, flush=True)


def _execute(
    job: Job,
    run: RunCapture,
    profile: Path,
    run_dir: Path,
    resume: bool,
) -> None:
    """Execute.

    Args:
        job: Job.
        run: Run.
        profile: Profile.
        run_dir: Run dir.
        resume: Resume.
    """
    previous = signal.getsignal(signal.SIGTERM)
    previous_int = signal.getsignal(signal.SIGINT)
    stopping = False

    def interrupt(_signum: int, _frame: Any) -> None:
        """Interrupt.

        Args:
            _signum: Signum.
            _frame: Frame.

        Raises:
            KeyboardInterrupt: Raised when this operation fails.
        """
        nonlocal stopping
        if not stopping:
            stopping = True
            raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)

    try:
        job.update(status="running", process=process_identity(os.getpid()))

        until = job.state["until"]
        request = _supplement_request(job.state.get("supplement"), run_dir.name) if until == SUPPLEMENT else None
        run(profile, run_dir, resume, until, job.progress, request)

    except KeyboardInterrupt:
        job.update(status="interrupted")

        raise SystemExit(130) from None

    except Exception as error:
        job.update(status="failed", error=str(error))

        raise

    else:
        job.update(status="complete")

    finally:
        signal.signal(signal.SIGTERM, previous)

        signal.signal(signal.SIGINT, previous_int)


def _profile_directory(path: Path) -> Path:
    """Profile directory.

    Args:
        path: Path.

    Returns:
        The computed result.

    Raises:
        JobError: Raised when this operation fails.
    """
    profile = yaml.safe_load(path.read_text())
    if not isinstance(profile, dict):
        raise JobError("capture profile must be a mapping")
    host = profile.get("host_label")
    if not isinstance(host, str) or not _COMPONENT.fullmatch(host):
        raise JobError("host_label must be a safe path component")
    root = profile.get("capture_root")

    if not isinstance(root, str) or not Path(root).is_absolute():
        raise JobError("capture_root must be an absolute path")
    if os.environ.get("CAPTURE_ROOT", root) != root:
        raise JobError("CAPTURE_ROOT must match the capture profile")
    return Path(root) / host


def _observe(run_dir: Path, args: argparse.Namespace) -> None:
    """Observe.

    Args:
        run_dir: Run dir.
        args: Args.

    Raises:
        JobError: Raised when this operation fails.
        SystemExit: Raised when this operation fails.
    """
    if not run_dir.is_dir():
        raise JobError(f"run directory does not exist: {run_dir}")
    if args.stop:
        if not _locked(run_dir / _JOB_LOCK):
            raise JobError("this run has no active runner")
        process = _read(run_dir / _JOB_STATE).get("process")
        sig = signal.SIGKILL if args.force else signal.SIGTERM

        if not process or not signal_process(process, sig):
            raise JobError("runner is starting or has exited; check status and try again if active")
        print(f"Stop requested for {run_dir.name}; wait for active=false before resuming.")
        return

    while True:
        state = snapshot(run_dir, args.stall_after)
        print(json.dumps(state), flush=True)
        if not args.watch:
            return
        if not state["active"]:
            raise SystemExit(0 if state["status"] == "complete" else 1)

        if state["stalled"]:
            raise SystemExit(2)
        time.sleep(args.interval)


def _supplement_request(value: object, run_id: str) -> SupplementRequest:
    """Supplement request.

    Args:
        value: Value.
        run_id: Run id.

    Returns:
        The computed result.

    Raises:
        JobError: Raised when this operation fails.
    """
    if not isinstance(value, dict):
        raise JobError("missing supplemental launch settings")
    source, benchmark, count = (value.get(key) for key in ("source_run_id", "benchmark", "task_count"))
    if not isinstance(source, str) or not _COMPONENT.fullmatch(source) or source == run_id:
        raise JobError("--supplement-from must be a safe run ID distinct from the new run ID")

    if benchmark not in BENCHMARKS or type(count) is not int or count < 1:
        raise JobError("--supplement-from requires --benchmark and a positive --task-count")
    return SupplementRequest(source, benchmark, count)


def _cli_parser() -> argparse.ArgumentParser:
    """Build the capture lifecycle parser.

    Returns:
        The computed result.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    ids = parser.add_mutually_exclusive_group()
    for option in ("run-id", "resume", "status", "watch", "stop"):
        ids.add_argument(f"--{option}", metavar="ID")
    parser.add_argument("--detach", action="store_true", help="run in a new session and log to the run directory")

    parser.add_argument("--force", action="store_true", help="with --stop, abandon graceful shutdown")
    parser.add_argument("--until", choices=STAGES)
    parser.add_argument("--supplement-from", metavar="ID", help="take unused tasks from a completed capture")
    parser.add_argument("--benchmark", choices=BENCHMARKS, help="benchmark for supplemental capture")

    parser.add_argument("--task-count", type=int, help="number of new tasks for supplemental capture")
    parser.add_argument("--interval", type=int, default=60, help="seconds between watch snapshots")
    parser.add_argument("--stall-after", type=int, default=1800, help="seconds without progress to flag a stall")
    parser.add_argument("--_worker-locks", nargs=3, help=argparse.SUPPRESS)
    return parser


def _reject_bad_cli(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Reject inconsistent lifecycle flags before any run directory is touched.

    Args:
        parser: Parser.
        args: Args.
    """
    if min(args.interval, args.stall_after) < 1:
        parser.error("--interval and --stall-after must be positive")
    if args.force and not args.stop:
        parser.error("--force requires --stop")
    if args.supplement_from is not None:
        if args.resume or args.status or args.watch or args.stop or args.until:
            parser.error("--supplement-from is only for a new run and cannot be combined with --until")

    elif args.benchmark is not None or args.task_count is not None:
        parser.error("--benchmark and --task-count require --supplement-from")


def _run_inherited_worker(args: argparse.Namespace, path: Path, run: RunCapture, run_dir: Path) -> None:
    """Resume execution while holding the inherited lock descriptors.

    Args:
        args: Args.
        path: Path.
        run: Run.
        run_dir: Run dir.
    """
    # The child inherits the same open file descriptions, so the locks
    # remain held across handoff even if the launcher disconnects.
    host_fd, job_fd = map(int, args._worker_locks[1:])
    with os.fdopen(host_fd, "a"), os.fdopen(job_fd, "a"):
        os.set_inheritable(host_fd, False)
        os.set_inheritable(job_fd, False)
        _execute(Job(path, _read(path)), run, args.profile, run_dir, bool(args.resume))


def _popen_runner(command: list[str], log: TextIO, fds: tuple[int, ...]) -> None:
    """Start the detached runner with the inherited lock descriptors.

    Args:
        command: Command.
        log: Log.
        fds: Fds.
    """
    subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        pass_fds=fds,
    )


def _detach_worker(job: Job, run_dir: Path, run_id: str, host: TextIO, lock: TextIO) -> None:
    """Start the runner in a new session and record a launch failure.

    Args:
        job: Job.
        run_dir: Run dir.
        run_id: Run id.
        host: Host.
        lock: Lock.

    Raises:
        OSError: Raised when this operation fails.
    """
    fds = (host.fileno(), lock.fileno())
    command = [sys.executable, *sys.orig_argv[1:], "--_worker-locks", run_id, *map(str, fds)]

    try:
        with (run_dir / "runner.log").open("ab") as log:
            _popen_runner(command, log, fds)
    except OSError as error:
        job.update(status="failed", error=str(error))

        raise

    print(f"Started {run_id}; log: {run_dir / 'runner.log'}", flush=True)


def _launch_job(run: RunCapture, host_lock: Path, args: argparse.Namespace, run_id: str, run_dir: Path) -> None:
    """Create or resume a run directory and start or detach the worker.

    Args:
        run: Run.
        host_lock: Host lock.
        args: Args.
        run_id: Run id.
        run_dir: Run dir.

    Raises:
        JobError: Raised when this operation fails.
    """
    path = run_dir / _JOB_STATE
    request = None
    if args.supplement_from is not None:
        request = _supplement_request(
            {"source_run_id": args.supplement_from, "benchmark": args.benchmark, "task_count": args.task_count},
            run_id,
        )

    with _lock(host_lock) as host:
        if args.resume:
            if not run_dir.is_dir():
                raise JobError(f"run directory does not exist: {run_dir}")

        else:
            try:
                run_dir.mkdir(parents=True)

            except FileExistsError:
                raise JobError(f"run directory already exists: {run_dir}; use --resume") from None

        with _lock(run_dir / _JOB_LOCK) as lock:
            previous = _read(path)
            old_until = previous.get("until") or _read(run_dir / "status.json").get("until")
            if old_until == SUPPLEMENT:
                saved_request = previous.get("supplement") or _read(run_dir / "manifest.json").get("supplement")
                request = _supplement_request(saved_request, run_id)
            if request and args.until:
                raise JobError("cannot change the endpoint of a supplemental run; resume without --until")

            if args.until and old_until in STAGES and STAGES.index(args.until) < STAGES.index(old_until):
                raise JobError(f"cannot resume to an earlier stage ({args.until}); use {old_until} or later")
            job = Job(path, {})
            until = SUPPLEMENT if request else args.until or old_until or "expansion"
            settings = {"supplement": asdict(request)} if request else {}
            job.update(status="launching", phase="startup", until=until, **settings)

            if args.detach:
                _detach_worker(job, run_dir, run_id, host, lock)
            else:
                _execute(job, run, args.profile, run_dir, bool(args.resume))


def _dispatch_cli(run: RunCapture, host_lock: Path, args: argparse.Namespace) -> None:
    """Resolve the run directory and observe, resume, or launch it.

    Args:
        run: Run.
        host_lock: Host lock.
        args: Args.

    Raises:
        JobError: Raised when this operation fails.
    """
    parent = _profile_directory(args.profile)
    observer = args.status or args.watch or args.stop
    run_id = (
        args._worker_locks[0]
        if args._worker_locks
        else (observer or args.resume or args.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    )

    if not _COMPONENT.fullmatch(run_id):
        raise JobError("run ID must be a safe path component")
    run_dir = parent / run_id
    if observer:
        if args.detach or args.until:
            raise JobError("--detach and --until are launch options")
        _observe(run_dir, args)
        return

    os.umask(0o077)
    if args._worker_locks:
        _run_inherited_worker(args, run_dir / _JOB_STATE, run, run_dir)
        return
    _launch_job(run, host_lock, args, run_id, run_dir)


def cli(run: RunCapture, host_lock: Path = HOST_LOCK) -> None:
    """Run the lifecycle CLI with a callback that owns workload-specific recovery.

    Args:
        run: Run.
        host_lock: Host lock.
    """
    parser = _cli_parser()
    args = parser.parse_args()
    _reject_bad_cli(parser, args)

    try:
        _dispatch_cli(run, host_lock, args)
    except (JobError, yaml.YAMLError) as error:
        parser.exit(1, f"{error}\n")


def _run(*args: Any) -> None:
    """Run.

    Args:
        *args: Extra positional arguments.
    """
    from capture.run import execute

    execute(*args)


if __name__ == "__main__":
    cli(_run)
