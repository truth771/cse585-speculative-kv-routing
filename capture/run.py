"""Orchestrate pinned agent capture on the exclusive RTX 4090 host.

The host lock covers Docker, vLLM and acceptance. A separate run lock protects
the ledger and resume. Stage decisions are based on the same plans used by
the replay entry point.

Run ``python -m capture.run --profile capture/profiles/linux-4090.yaml``.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import os
import platform
import re
import signal
import subprocess
import time
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from runpy import run_path
from threading import Event, Thread
from typing import Any

import httpx
import yaml
from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel

from capture.attempt import merged_config, request_sampling, run_attempt
from capture.coverage import report as coverage_report
from capture.instrumented import (
    TEMPLATE_KWARGS,
    AttemptEvents,
    InstrumentedDockerEnvironment,
    InstrumentedTextModel,
)
from capture.ledger import Ledger, write_json
from capture.pins import input_root, verify
from capture.sandbox import (
    NETWORK,
    assert_isolated,
    docker,
    ensure_retrieval,
    image_ids,
    retrieval,
    run_args,
    swe_image,
)
from capture.tasks import BCP, BENCHMARKS, SWE, Task, freeze, load_prompts, serialize
from capture.validate import validate
from common.config import REPO_ROOT
from common.util import git_commit, sha256_file
from deploy.capture_env import capture as capture_environment
from traces.convert_minisweagent import MiniSweAgentConverter

HOST_LOCK = Path("/var/lock/agent-box.lock")
STAGES = ("smoke", "pilot", "expansion")
WARMUPS = (
    "world history",
    "french revolution",
    "volcanic activity",
    "oceanography",
    "public libraries",
    "renewable energy",
    "linguistics",
    "astronomy",
    "public health",
    "forest ecosystems",
    "architecture",
    "classical music",
    "geography",
    "computer history",
    "marine biodiversity",
    "economics",
    "national parks",
    "railways",
    "modern art",
    "urban planning",
)
PROBE = [
    {"role": "system", "content": "Respond with exactly one word."},
    {"role": "user", "content": "What color is a clear midday sky?"},
]


def _compute_processes() -> str:
    return subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,name,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip()


def _host_preflight(profile: dict[str, Any]) -> dict[str, Any]:
    engine = docker("info", "--format", "{{json .}}")
    info = json.loads(engine)
    if docker("ps", "-q").strip() or _compute_processes():
        raise RuntimeError("agent-box is busy; active Docker containers or GPU compute processes exist")
    gpus = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).splitlines()
    if platform.machine() != "x86_64" or len(gpus) != 1 or "RTX 4090" not in gpus[0]:
        raise RuntimeError(f"capture requires an x86_64 host with one RTX 4090, found {platform.machine()}, {gpus}")
    n = profile["concurrency"]
    required_cpus = n * profile["sandbox_cpus"] + profile["retrieval_cpus"] + profile["reserve_cpus"]
    required_gib = n * profile["sandbox_gib"] + profile["retrieval_gib"] + profile["reserve_gib"]
    if info["NCPU"] < required_cpus or info["MemTotal"] < required_gib * 1024**3:
        raise RuntimeError(f"capture requires {required_cpus} CPUs and {required_gib} GiB")
    return {"docker_engine": info["ServerVersion"], "cpus": info["NCPU"], "memory_bytes": info["MemTotal"]}


@contextmanager
def _server(run_dir: Path, inputs: dict[str, Any], port: int) -> Iterator[str]:
    pin = inputs["pins"]["model"]
    argv = [
        "vllm",
        "serve",
        pin["repo"],
        "--revision",
        pin["revision"],
        "--tokenizer-revision",
        pin["revision"],
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    path = run_dir / "vllm"
    path.mkdir(exist_ok=True)
    api_base = f"http://127.0.0.1:{port}/v1"
    with (path / "server.log").open("ab") as out:
        process = subprocess.Popen(argv, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 1200
            with httpx.Client(timeout=3, trust_env=False) as client:
                while True:
                    if process.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError(f"vLLM failed to start; see {path / 'server.log'}")
                    try:
                        response = client.get(f"{api_base}/models")
                        response.raise_for_status()
                        models = response.json()
                        break
                    except httpx.HTTPError:
                        time.sleep(2)
            if [model.get("max_model_len") for model in models["data"]] != [40960]:
                raise ValueError(f"vLLM maximum context is not 40960: {models}")
            startup = [
                line
                for line in (path / "server.log").read_text(errors="replace").splitlines()
                if "Initializing a V1 LLM engine" in line or "non-default args" in line
            ]
            write_json(
                path / "effective.json",
                {
                    "argv": argv,
                    "version": inputs["pins"]["vllm_version"],
                    "models": models,
                    "startup_engine_config": startup,
                    "sampling": request_sampling(inputs["pins"]),
                },
            )
            yield api_base
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=30)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def _probe_model(path: Path, api_base: str, config: dict[str, Any], *, parity: bool) -> None:
    model_config = {key: value for key, value in config["model"].items() if key != "model_class"}
    events = AttemptEvents(path)
    events.call_index = 0
    model = InstrumentedTextModel(api_base=api_base, events=events, **model_config)
    try:
        result = model._query(PROBE)
        if parity:
            stock = LitellmTextbasedModel(**model_config)
            reference = stock._query(PROBE, api_base=api_base, api_key="EMPTY")
            if result.choices[0].message.content != reference.choices[0].message.content:
                raise ValueError("stock and instrumented model content differ at the pinned seed")
    finally:
        model.client.close()
        events.close()
    if parity:
        from transformers import AutoTokenizer

        from capture.pins import load_pins

        pin = load_pins()["model"]
        tokenizer = AutoTokenizer.from_pretrained(pin["repo"], revision=pin["revision"], local_files_only=True)
        prompt_tail = tokenizer.encode("<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
        row = json.loads(path.read_text().splitlines()[-1])
        if (
            row["prompt_token_ids"] is None
            or row["prompt_token_ids"][-len(prompt_tail) :] != prompt_tail
            or row["token_ids"] is None
            or row["usage"]["completion_tokens"] != len(row["token_ids"])
        ):
            raise ValueError("vLLM streaming did not preserve token IDs, usage and the thinking-off prompt tail")


def _probe_sandbox(
    run_dir: Path,
    config: dict[str, Any],
    profile: dict[str, Any],
    benchmark: str,
    image: str,
    owner: str,
) -> None:
    options = config["environment"] | {"image": image, "run_args": run_args(profile, benchmark, owner)}
    options.pop("environment_class")
    events = AttemptEvents(run_dir / "preflight" / f"{benchmark}.jsonl")
    env = None
    try:
        env = InstrumentedDockerEnvironment(events=events, **options)
        assert_isolated(env.inspect, benchmark, profile, env.image_env)
    finally:
        if env is not None:
            env.cleanup()
        events.close()


def _freeze_tasks(
    run_dir: Path,
    prompts: dict[str, dict[str, str]],
    inputs: dict[str, Any],
    images: dict[str, str],
    resume: bool,
) -> dict[str, list[Task]]:
    frozen = {}
    for benchmark in BENCHMARKS:
        path = run_dir / "tasks" / f"{benchmark}.json"
        if resume:
            frozen[benchmark] = [Task(**row) for row in json.loads(path.read_text())]
            continue
        tasks = freeze(benchmark, prompts[benchmark], inputs["pins"]["salt"])
        selected = [task for task in tasks if task.stage]
        if benchmark == SWE:
            with ThreadPoolExecutor(max_workers=8) as pool:
                selected = [
                    replace(task, image=image)
                    for task, image in zip(
                        selected,
                        pool.map(swe_image, [task.task_id for task in selected]),
                        strict=True,
                    )
                ]
        else:
            selected = [replace(task, image=images[BCP]) for task in selected]
        frozen[benchmark] = selected + tasks[len(selected) :]
        write_json(path, serialize(frozen[benchmark]))
    return frozen


def _capture_block(
    ledger: Ledger,
    benchmark: str,
    tasks: list[Task],
    prompts: dict[str, str],
    config: dict[str, Any],
    profile: dict[str, Any],
    api_base: str,
    owner: str,
    deadline: float,
    service: str | None,
) -> bool:
    def capture_task(task: Task) -> None:
        image = task.image
        if image is None:
            raise ValueError(f"selected task {task.task_id} has no image pin")
        preexisting = benchmark == SWE and bool(docker("image", "inspect", "--format", "{{.Id}}", image, check=False))
        try:
            while attempt := ledger.start(benchmark, task.task_id, task.stage):
                path = ledger.attempt_path(attempt)
                identity = {key: attempt[key] for key in ("benchmark", "task_id", "attempt_id", "stage")} | {
                    "run_id": ledger.root.name,
                    "host_label": profile["host_label"],
                }
                outcome = run_attempt(
                    path,
                    identity,
                    config,
                    profile,
                    prompts[task.task_id],
                    image,
                    api_base,
                    owner,
                    service,
                )
                ledger.end(attempt, outcome)
                print(f"{benchmark}/{task.task_id}/{attempt['attempt_id']}: {outcome}", flush=True)
                if time.monotonic() >= deadline:
                    break
        finally:
            if benchmark == SWE and not preexisting:
                docker("image", "rm", image, check=False)

    remaining = iter(tasks)
    exhausted = False
    with ThreadPoolExecutor(max_workers=profile["concurrency"]) as pool:
        pending = set()
        while pending or not exhausted:
            while len(pending) < profile["concurrency"] and not exhausted:
                if time.monotonic() >= deadline:
                    exhausted = True
                    break
                task = next(remaining, None)
                if task is None:
                    exhausted = True
                else:
                    pending.add(pool.submit(capture_task, task))
            if pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()
    histories = {history[-1]["task_id"]: history for history in ledger.histories(benchmark)}
    return all(
        task.task_id in histories
        and (
            histories[task.task_id][-1]["termination"] not in {"interrupted", "infra_failed"}
            or sum(row["termination"] == "infra_failed" for row in histories[task.task_id]) >= 3
        )
        for task in tasks
    )


@contextmanager
def _memory_probe(run_dir: Path, owner: str, enabled: bool) -> Iterator[None]:
    stopped = Event()
    peaks: dict[str, float] = {}

    def sample() -> None:
        while not stopped.is_set():
            containers = docker("ps", "-q", "--filter", f"label=cse585.capture={owner}").split()
            for line in (
                docker(
                    "stats",
                    "--no-stream",
                    "--format",
                    "{{.Name}}\t{{.MemUsage}}",
                    *containers,
                    check=False,
                ).splitlines()
                if containers
                else []
            ):
                name, usage = line.split("\t", 1)
                match = re.match(r"([0-9.]+)([KMG]?i?B)", usage)
                if match:
                    unit = match[2]
                    scale = {"B": 1, "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3}.get(unit, 1)
                    peaks[name] = max(peaks.get(name, 0), float(match[1]) * scale)
            stopped.wait(2)

    if enabled:
        worker = Thread(target=sample, daemon=True)
        worker.start()
    try:
        yield
    finally:
        if enabled:
            stopped.set()
            worker.join()
            write_json(run_dir / "smoke_memory.json", {"peak_bytes": peaks})


def _summarize(
    ledger: Ledger,
    benchmark: str,
    profile: dict[str, Any],
    identity: dict[str, Any],
) -> dict[str, Any]:
    run_dir = ledger.root
    converter = MiniSweAgentConverter(run_dir, benchmark)

    conversion = converter.run([run_dir], run_dir / "converted" / f"{benchmark}.jsonl")
    acceptance, plans = validate(run_dir, benchmark, ledger, profile, converter, conversion.invalid)
    coverage = coverage_report(run_dir, benchmark, plans)
    return (
        identity
        | {key: coverage[key] for key in ("replayable_sessions", "long_outputs", "expand")}
        | {
            "invalid": acceptance["n_invalid"],
        }
    )


def _stages(
    ledger: Ledger,
    profile: dict[str, Any],
    inputs: dict[str, Any],
    images: dict[str, str],
    tasks: dict[str, list[Task]],
    prompts: dict[str, dict[str, str]],
    configs: dict[str, Any],
    api_base: str,
    owner: str,
    until: str,
) -> None:
    run_dir = ledger.root
    path = run_dir / "stages.json"
    decisions = json.loads(path.read_text()) if path.exists() else []
    completed = {(row["stage"], row["benchmark"], row["block"]): row for row in decisions if row["complete"]}
    code = Path(inputs["paths"]["code"])
    query_template = run_path(str(code / "search_agent" / "prompts.py"))["QUERY_TEMPLATE"]
    prompts[BCP] = {key: query_template.format(Question=value) for key, value in prompts[BCP].items()}

    for stage in STAGES[: STAGES.index(until) + 1]:
        smoke_failures = []
        _probe_model(run_dir / "vllm" / f"warmup-{stage}.jsonl", api_base, configs[SWE], parity=False)
        deadline = time.monotonic() + profile["stage_budget_s"][stage]
        with _memory_probe(run_dir, owner, stage == "smoke"):
            for benchmark in BENCHMARKS:
                stage_tasks = [task for task in tasks[benchmark] if task.stage == stage]
                blocks = (
                    [stage_tasks[i : i + 10] for i in range(0, len(stage_tasks), 10)]
                    if stage == "expansion"
                    else [stage_tasks]
                )
                previous = completed.get(("pilot", benchmark, 0))
                if stage == "expansion" and previous and not previous["expand"]:
                    continue
                scope = (
                    retrieval(
                        profile,
                        Path(inputs["paths"]["index"]) / "bm25",
                        images["retrieval"],
                        owner,
                    )
                    if benchmark == BCP
                    else nullcontext()
                )
                with scope as service:
                    if service:
                        ensure_retrieval(service, images[BCP], list(WARMUPS), owner)
                    for i, block in enumerate(blocks):
                        key = (stage, benchmark, i)
                        decision = completed.get(key)
                        if decision is None:
                            complete = _capture_block(
                                ledger,
                                benchmark,
                                block,
                                prompts[benchmark],
                                configs[benchmark],
                                profile,
                                api_base,
                                owner,
                                deadline,
                                service,
                            )
                            decision = _summarize(
                                ledger,
                                benchmark,
                                profile,
                                {
                                    "stage": stage,
                                    "benchmark": benchmark,
                                    "block": i,
                                    "complete": complete,
                                },
                            )
                            decisions.append(decision)
                            write_json(path, decisions)
                        if not decision["complete"]:
                            raise RuntimeError(f"{stage} wall budget expired for {benchmark}; resume the run")
                        if stage == "smoke" and decision["invalid"]:
                            smoke_failures.append(benchmark)
                        if stage == "expansion" and not decision["expand"]:
                            break
                    else:
                        if stage == "expansion" and decision and decision["expand"]:
                            print(f"{benchmark}: coverage targets unmet at the task cap", flush=True)
        if smoke_failures:
            raise RuntimeError(f"smoke acceptance failed for {', '.join(smoke_failures)}; see {run_dir / 'validation'}")
    if until == "expansion":
        latest = {row["benchmark"]: row for row in decisions}
        failed = [name for name in BENCHMARKS if latest[name]["expand"]]
        if failed:
            raise RuntimeError(f"coverage gate failed for {', '.join(failed)}; see {path}")


def _manifest(
    run_dir: Path,
    profile: dict[str, Any],
    profile_path: Path,
    inputs: dict[str, Any],
    images: dict[str, str],
) -> dict[str, Any]:
    paths = sorted(
        path
        for directory in ("capture", "traces", "replayer", "common", "deploy")
        for path in (REPO_ROOT / directory).rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
        and "fixtures" not in path.parts
        and path.name != "artifacts.yaml"
        and path.suffix != ".pyc"
    )
    code_hash = hashlib.sha256()
    for path in paths:
        code_hash.update(f"{path.relative_to(REPO_ROOT)} {sha256_file(path)}\n".encode())
    return {
        "run_id": run_dir.name,
        "host_label": profile["host_label"],
        "profile_sha256": sha256_file(profile_path),
        "code_sha256": code_hash.hexdigest(),
        "git_commit": git_commit() or os.environ.get("CAPTURE_GIT_COMMIT"),
        "pins": inputs["pins"],
        "input_sha256": inputs["sha256"],
        "images": images,
        "task_list_sha256": {name: sha256_file(run_dir / "tasks" / f"{name}.json") for name in BENCHMARKS},
        "sampling": request_sampling(inputs["pins"]),
        "chat_template_kwargs": TEMPLATE_KWARGS,
        "uv_lock_sha256": sha256_file(REPO_ROOT / "uv.lock"),
    }


def _verify_resume(run_dir: Path, manifest: dict[str, Any]) -> None:
    if json.loads((run_dir / "manifest.json").read_text()) != manifest:
        raise ValueError("run pins, profile, source or images changed since capture started")


def _write_run_metadata(run_dir: Path, manifest: dict[str, Any], configs: dict[str, Any], host: dict[str, Any]) -> None:
    write_json(run_dir / "manifest.json", manifest)
    write_json(run_dir / "env.json", capture_environment() | host | {"git_commit": manifest["git_commit"]})

    for benchmark, config in configs.items():
        target = run_dir / "configs" / f"{benchmark}.yaml"
        target.parent.mkdir(exist_ok=True)
        target.write_text(yaml.safe_dump(config, sort_keys=False))


def _archive(run_dir: Path, host_label: str) -> Path:
    sums = run_dir / "SHA256SUMS"
    files = sorted(
        path
        for path in run_dir.rglob("*")
        if path.is_file()
        and path != sums
        and path.name not in {"run.lock", "archive_status.json"}
        and not path.name.endswith(".tmp")
    )
    sums.write_text("".join(f"{sha256_file(path)}  {path.relative_to(run_dir)}\n" for path in files))

    archive = run_dir.parent / f"cse585-traces-{host_label}-{run_dir.name}.tar.zst"
    tmp = archive.with_suffix(".tmp")

    try:
        subprocess.run(
            ["tar", "--zstd", "-cf", str(tmp), "-C", str(run_dir), "-T", "-"],
            input="".join(f"{path.relative_to(run_dir)}\n" for path in [*files, sums]),
            text=True,
            check=True,
        )
        tmp.replace(archive)
    finally:
        tmp.unlink(missing_ok=True)

    return archive


def _finish(
    run_dir: Path, host_label: str, outcome: dict[str, Any], capture_error: BaseException | None = None
) -> None:
    write_json(run_dir / "status.json", outcome)
    path = run_dir / "archive_status.json"
    write_json(path, {"status": "packing"})

    try:
        archive = _archive(run_dir, host_label)
    except (OSError, subprocess.SubprocessError) as error:
        write_json(path, {"status": "failed", "error": str(error)})
        if capture_error is None:
            raise
        capture_error.add_note(f"Archive publication failed: {error}")
    else:
        write_json(path, {"status": "published", "archive": archive.name})
        print(archive, flush=True)


def _load_profile(path: Path) -> dict[str, Any]:
    profile = yaml.safe_load(path.read_text())
    if not isinstance(profile, dict):
        raise ValueError("capture profile must be a mapping")

    positive = (
        "vllm_port",
        "concurrency",
        "sandbox_cpus",
        "sandbox_gib",
        "retrieval_cpus",
        "retrieval_gib",
    )
    for key in positive:
        value = profile.get(key)
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("reserve_cpus", "reserve_gib"):
        value = profile.get(key)
        if type(value) is not int or value < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if profile["vllm_port"] > 65535:
        raise ValueError("vllm_port must be at most 65535")

    host = profile.get("host_label")
    if not isinstance(host, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", host):
        raise ValueError("host_label must be a safe path component")
    root = profile.get("capture_root")
    if not isinstance(root, str) or not Path(root).is_absolute():
        raise ValueError("capture_root must be an absolute path")

    budgets = profile.get("stage_budget_s")
    if not isinstance(budgets, dict) or any(
        type(budgets.get(stage)) is not int or budgets[stage] < 1 for stage in STAGES
    ):
        raise ValueError("stage_budget_s must give each stage a positive integer budget")
    if profile.get("networks") != {SWE: "bridge", BCP: NETWORK}:
        raise ValueError("networks must use bridge for SWE-bench and the internal network for BrowseComp-Plus")

    return profile


def _capture_on_host(
    ledger: Ledger,
    profile: dict[str, Any],
    inputs: dict[str, Any],
    images: dict[str, str],
    tasks: dict[str, list[Task]],
    prompts: dict[str, dict[str, str]],
    configs: dict[str, Any],
    until: str,
) -> None:
    """Run service preflight and capture stages, then check host cleanup."""
    run_dir = ledger.root
    owner = f"{profile['host_label']}-{run_dir.name}"

    try:
        with _server(run_dir, inputs, profile["vllm_port"]) as api_base:
            _probe_model(run_dir / "preflight" / "model.jsonl", api_base, configs[SWE], parity=True)

            with retrieval(
                profile,
                Path(inputs["paths"]["index"]) / "bm25",
                images["retrieval"],
                owner,
            ) as service:
                ensure_retrieval(service, images[BCP], list(WARMUPS[:1]), owner)
                _probe_sandbox(run_dir, configs[BCP], profile, BCP, images[BCP], owner)

            image = tasks[SWE][0].image
            already_pulled = bool(docker("image", "inspect", "--format", "{{.Id}}", image, check=False))
            try:
                if not already_pulled:
                    docker("pull", image)
                _probe_sandbox(run_dir, configs[SWE], profile, SWE, image, owner)
                _stages(ledger, profile, inputs, images, tasks, prompts, configs, api_base, owner, until)
            finally:
                if not already_pulled:
                    docker("image", "rm", image, check=False)
    finally:
        for container in docker("ps", "-q", "--filter", f"label=cse585.capture={owner}").split():
            docker("rm", "-f", container)

        deadline = time.monotonic() + 30
        while _compute_processes() and time.monotonic() < deadline:
            time.sleep(1)
        if _compute_processes() or docker("ps", "-q").strip():
            raise RuntimeError("capture cleanup did not leave agent-box idle")


def main() -> None:
    """Run capture and acceptance through the requested stage under the host lock."""
    for name in ("agent", "minisweagent.environment", "httpx"):
        logging.getLogger(name).setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    ids = parser.add_mutually_exclusive_group()
    ids.add_argument("--run-id")
    ids.add_argument("--resume")
    parser.add_argument("--until", choices=STAGES, default="expansion")
    args = parser.parse_args()

    try:
        profile = _load_profile(args.profile)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    run_id = args.resume or args.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        parser.error("run ID must be a safe path component")
    root = Path(profile["capture_root"])
    if os.environ.get("CAPTURE_ROOT", str(root)) != str(root):
        parser.error("CAPTURE_ROOT must match the capture profile")

    os.umask(0o077)
    run_dir = root / profile["host_label"] / run_id
    if args.resume and not run_dir.is_dir():
        parser.error(f"run directory does not exist: {run_dir}")

    with HOST_LOCK.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("agent-box lock is held by another task") from None
        if not args.resume and run_dir.exists():
            parser.error(f"run directory already exists: {run_dir}; use --resume")

        try:
            host = _host_preflight(profile)
            inputs = verify(input_root(root))
            images = image_ids()
            prompts = load_prompts(inputs["paths"])
            tasks = _freeze_tasks(run_dir, prompts, inputs, images, bool(args.resume))
            configs = {name: merged_config(name, inputs["pins"]) for name in BENCHMARKS}
            manifest = _manifest(run_dir, profile, args.profile, inputs, images)
        except Exception as error:
            if not args.resume:
                write_json(run_dir / "status.json", {"status": "failed", "error": str(error)})
            raise

        with Ledger(
            run_dir, resume=bool(args.resume), verify_resume=lambda: _verify_resume(run_dir, manifest)
        ) as ledger:
            write_json(run_dir / "status.json", {"status": "running", "until": args.until})
            write_json(run_dir / "archive_status.json", {"status": "pending"})

            try:
                _write_run_metadata(run_dir, manifest, configs, host)
                _capture_on_host(ledger, profile, inputs, images, tasks, prompts, configs, args.until)
            except KeyboardInterrupt as error:
                _finish(run_dir, profile["host_label"], {"status": "interrupted", "until": args.until}, error)
                raise
            except Exception as error:
                _finish(run_dir, profile["host_label"], {"status": "failed", "error": str(error)}, error)
                raise
            else:
                _finish(run_dir, profile["host_label"], {"status": "complete", "until": args.until})


if __name__ == "__main__":
    main()
