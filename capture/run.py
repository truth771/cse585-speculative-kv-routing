"""Orchestrate pinned agent capture on the exclusive RTX 4090 host.

The host lock covers Docker, vLLM and acceptance. A separate run lock protects
the ledger and resume. Stage decisions are based on the same plans used by
the replay entry point.

Use ``python -m capture.job`` to launch or supervise this workload.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import re
import signal
import subprocess
import time
from collections.abc import Callable, Generator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from runpy import run_path
from threading import Event, Lock, Thread
from typing import Any
from uuid import uuid4

import httpx
import yaml
from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel

from capture.artifact import build_manifest, finish, verify_resume, write_run_metadata
from capture.attempt import merged_config, request_sampling, run_attempt, sandbox_config
from capture.coverage import report as coverage_report
from capture.instrumented import (
    TEMPLATE_KWARGS,
    AttemptEvents,
    InstrumentedDockerEnvironment,
    InstrumentedTextModel,
)
from capture.job import STAGES
from capture.ledger import Ledger, write_json
from capture.pins import input_root, verify
from capture.process import OWNER_ENV, process_identity, reap_owned_processes
from capture.sandbox import (
    NETWORK,
    RetrievalUnavailable,
    assert_isolated,
    check_retrieval,
    docker,
    ensure_retrieval,
    image_ids,
    prune_swe_image,
    retrieval,
    swe_image,
    swe_image_is_local,
)
from capture.tasks import (
    BCP,
    BENCHMARKS,
    SUPPLEMENT,
    SWE,
    SupplementRequest,
    Task,
    freeze,
    load_prompts,
    serialize,
    supplemental_tasks,
)
from capture.validate import validate
from common.util import sha256_file
from traces.convert_minisweagent import MiniSweAgentConverter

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
    """Compute processes.

    Returns:
        The computed result.
    """
    return subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,name,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip()


def _host_preflight(profile: dict[str, Any]) -> dict[str, Any]:
    """Host preflight.

    Args:
        profile: Profile.

    Returns:
        The computed result.

    Raises:
        RuntimeError: Raised when this operation fails.
    """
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
def _server(run_dir: Path, inputs: dict[str, Any], port: int) -> Generator[tuple[str, Callable[[], None]], None, None]:
    """Server.

    Args:
        run_dir: Run dir.
        inputs: Inputs.
        port: Port.

    Yields:
        The yielded value.

    Raises:
        RuntimeError: Raised when this operation fails.
        ValueError: Raised when this operation fails.
    """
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
        stopped = False

        def stop() -> None:
            """Stop."""
            nonlocal stopped
            if stopped:
                return

            try:
                os.killpg(process.pid, signal.SIGTERM)

                process.wait(timeout=30)

            except ProcessLookupError:
                process.wait()

            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)

                process.wait()

            stopped = True

        try:
            write_json(
                path / "process.json",
                process_identity(process.pid) | {"process_group": process.pid, "argv": argv},
            )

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

            yield api_base, stop

        finally:
            stop()


def _probe_model(path: Path, api_base: str, config: dict[str, Any], *, parity: bool) -> None:
    """Probe model.

    Args:
        path: Path.
        api_base: Api base.
        config: Config.
        parity: Parity.

    Raises:
        ValueError: Raised when this operation fails.
    """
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
        if tokenizer is None:
            raise ValueError(f"could not load the pinned tokenizer for {pin['repo']}")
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
    """Probe sandbox.

    Args:
        run_dir: Run dir.
        config: Config.
        profile: Profile.
        benchmark: Benchmark.
        image: Image.
        owner: Owner.
    """
    options = sandbox_config(config, profile, benchmark, image, owner)
    events = AttemptEvents(run_dir / "preflight" / f"{benchmark}.jsonl")
    env = None

    try:
        env = InstrumentedDockerEnvironment(events=events, **options)

        assert_isolated(env.inspect, benchmark, profile, env.image_env)

    finally:
        if env is not None:
            env.cleanup()

        events.close()


def _pin_tasks(
    run_dir: Path,
    selection: dict[str, list[Task]],
    images: dict[str, str],
) -> dict[str, list[Task]]:
    """Pin tasks.

    Args:
        run_dir: Run dir.
        selection: Selection.
        images: Images.

    Returns:
        The computed result.
    """
    frozen = {}
    for benchmark, tasks in selection.items():
        selected = [task for task in tasks if task.stage]
        if benchmark == SWE:
            unpinned = [task for task in selected if task.image is None]
            with ThreadPoolExecutor(max_workers=8) as pool:
                resolved = pool.map(swe_image, [task.task_id for task in unpinned])
                pins = {task.task_id: image for task, image in zip(unpinned, resolved, strict=True)}

        else:
            pins = {task.task_id: images[BCP] for task in selected}

        frozen[benchmark] = [
            replace(task, image=pins[task.task_id]) if task.task_id in pins else task for task in tasks
        ]
        write_json(run_dir / "tasks" / f"{benchmark}.json", serialize(frozen[benchmark]))

    return frozen


def _prepare_tasks(
    run_dir: Path,
    prompts: dict[str, dict[str, str]],
    inputs: dict[str, Any],
    images: dict[str, str],
    has_manifest: bool,
    supplement: SupplementRequest | None,
) -> tuple[dict[str, list[Task]], dict[str, Any] | None]:
    """Prepare tasks.

    Args:
        run_dir: Run dir.
        prompts: Prompts.
        inputs: Inputs.
        images: Images.
        has_manifest: Has manifest.
        supplement: Supplement.

    Returns:
        The computed result.
    """
    provenance = None
    if has_manifest:
        tasks = {
            benchmark: [Task(**row) for row in json.loads((run_dir / "tasks" / f"{benchmark}.json").read_text())]
            for benchmark in prompts
        }
        if supplement:
            previous_manifest = json.loads((run_dir / "manifest.json").read_text())

            provenance = previous_manifest["supplement"] | asdict(supplement)

        return tasks, provenance

    if supplement:
        benchmark = supplement.benchmark
        selected, source = supplemental_tasks(
            run_dir.parent / supplement.source_run_id, benchmark, supplement.task_count, inputs, prompts[benchmark]
        )
        selection = {benchmark: selected}
        provenance = source | asdict(supplement)

    else:
        salt = inputs["pins"]["salt"]

        selection = {benchmark: freeze(benchmark, rows, salt) for benchmark, rows in prompts.items()}

    return _pin_tasks(run_dir, selection, images), provenance


def _capture_one_task(
    task: Task,
    benchmark: str,
    stopped: Event,
    deadline: float,
    ledger: Ledger,
    profile: dict[str, Any],
    prompts: dict[str, str],
    config: dict[str, Any],
    api_base: str,
    owner: str,
    service: str | None,
    prune_lock: Lock,
) -> None:
    """Capture one task until it finishes, the deadline passes, or the run stops.

    Args:
        task: Task.
        benchmark: Benchmark.
        stopped: Stopped.
        deadline: Deadline.
        ledger: Ledger.
        profile: Profile.
        prompts: Prompts.
        config: Config.
        api_base: Api base.
        owner: Owner.
        service: Service.
        prune_lock: Prune lock.

    Raises:
        RuntimeError: Raised when this operation fails.
        ValueError: Raised when this operation fails.
    """
    image = task.image
    if image is None or task.stage is None:
        raise ValueError(f"selected task {task.task_id} has no image or stage")
    preexisting = benchmark == SWE and swe_image_is_local(image)

    try:
        while not stopped.is_set() and time.monotonic() < deadline:
            attempt = ledger.start(benchmark, task.task_id, task.stage)

            if attempt is None:
                return
            path = ledger.attempt_path(attempt)
            identity = {key: attempt[key] for key in ("benchmark", "task_id", "attempt_id", "stage")} | {
                "run_id": ledger.root.name,
                "host_label": profile["host_label"],
            }

            attempt_args = (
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

            try:
                outcome = run_attempt(*attempt_args, stopped=stopped)
            except RetrievalUnavailable as error:
                ledger.end(attempt, "infra_failed")
                raise RuntimeError(f"{error}; resume the run after host recovery") from error
            ledger.end(attempt, outcome)
            print(f"{benchmark}/{task.task_id}/{attempt['attempt_id']}: {outcome}", flush=True)

            if outcome == "infra_failed" and not stopped.is_set():
                if failed := _unavailable_service(api_base, service):
                    stopped.set()
                    raise RuntimeError(f"{failed} is unavailable; resume the run after host recovery")

    finally:
        if benchmark == SWE and not preexisting:
            with prune_lock:
                prune_swe_image(image)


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
    stop_server: Callable[[], None],
) -> bool:
    """Capture block.

    Args:
        ledger: Ledger.
        benchmark: Benchmark.
        tasks: Tasks.
        prompts: Prompts.
        config: Config.
        profile: Profile.
        api_base: Api base.
        owner: Owner.
        deadline: Deadline.
        service: Service.
        stop_server: Stop server.

    Returns:
        The computed result.

    Raises:
        Exception: Raised when this operation fails.
        KeyboardInterrupt: Raised when this operation fails.
    """
    stopped = Event()
    prune_lock = Lock()
    remaining = iter(tasks)
    exhausted = False
    with ThreadPoolExecutor(max_workers=profile["concurrency"]) as pool:
        pending = set()

        try:
            while pending or not exhausted:
                while len(pending) < profile["concurrency"] and not exhausted:
                    if stopped.is_set() or time.monotonic() >= deadline:
                        exhausted = True

                        break

                    task = next(remaining, None)
                    if task is None:
                        exhausted = True

                    else:
                        pending.add(
                            pool.submit(
                                _capture_one_task,
                                task,
                                benchmark,
                                stopped,
                                deadline,
                                ledger,
                                profile,
                                prompts,
                                config,
                                api_base,
                                owner,
                                service,
                                prune_lock,
                            )
                        )

                if pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        future.result()

        except (Exception, KeyboardInterrupt):
            stopped.set()
            # Closing the owned server releases model streams before the pool drains.

            stop_server()
            raise

    histories = {history[-1]["task_id"]: history for history in ledger.histories(benchmark)}

    return all(
        task.task_id in histories
        and (
            histories[task.task_id][-1]["termination"] not in {"interrupted", "infra_failed"}
            or sum(row["termination"] == "infra_failed" for row in histories[task.task_id]) >= 3
        )
        for task in tasks
    )


def _unavailable_service(api_base: str, retrieval_id: str | None) -> str | None:
    """Unavailable service.

    Args:
        api_base: Api base.
        retrieval_id: Retrieval id.

    Returns:
        The computed result.
    """
    if retrieval_id:
        try:
            check_retrieval(retrieval_id)
        except RetrievalUnavailable:
            return "BrowseComp-Plus retrieval"

    try:
        response = httpx.get(f"{api_base.removesuffix('/v1')}/health", timeout=3, trust_env=False)
    except httpx.ConnectError:
        return "vLLM"
    except httpx.RequestError:
        return None
    return "vLLM" if response.status_code >= 500 else None


@contextmanager
def _memory_probe(run_dir: Path, owner: str, enabled: bool) -> Generator[None, None, None]:
    """Memory probe.

    Args:
        run_dir: Run dir.
        owner: Owner.
        enabled: Enabled.

    Yields:
        The yielded value.
    """
    stopped = Event()
    peaks: dict[str, float] = {}

    def sample() -> None:
        """Sample."""
        while not stopped.is_set():
            containers = docker("ps", "-q", "--filter", f"label=cse585.capture={owner}").split()
            usage_lines: list[str] = []
            if containers:
                stats = docker("stats", "--no-stream", "--format", "{{.Name}}\t{{.MemUsage}}", *containers, check=False)
                usage_lines = stats.splitlines()
            for line in usage_lines:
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
    """Summarize.

    Args:
        ledger: Ledger.
        benchmark: Benchmark.
        profile: Profile.
        identity: Identity.

    Returns:
        The computed result.
    """
    run_dir = ledger.root
    converter = MiniSweAgentConverter(run_dir, benchmark)
    conversion = converter.run(run_dir / "converted" / f"{benchmark}.jsonl")
    acceptance, plans = validate(run_dir, benchmark, ledger, profile, converter, conversion.invalid)
    coverage = coverage_report(run_dir, benchmark, plans)

    return identity | {
        "accepted_sessions": len(plans),
        "replayable_sessions": coverage["replayable_sessions"],
        "long_outputs": coverage["long_outputs"],
        "expand": coverage["expand"],
        "invalid": acceptance["n_invalid"],
    }


def _handoff_matches_report(run_dir: Path, benchmark: str) -> bool:
    """Handoff matches report.

    Args:
        run_dir: Run dir.
        benchmark: Benchmark.

    Returns:
        The computed result.
    """
    candidate = run_dir / "converted" / f"{benchmark}.jsonl"
    accepted = run_dir / "accepted" / candidate.name
    validation = run_dir / "validation" / f"{benchmark}.json"
    plots = run_dir / "coverage" / benchmark

    report_paths = (
        candidate.with_suffix(".report.json"),
        plots.with_suffix(".json"),
        plots / "tool_output_tokens.png",
        plots / "latencies_s.png",
    )
    if not all(path.is_file() for path in report_paths):
        return False

    try:
        report = json.loads(validation.read_text())

        return report["candidate_sha256"] == sha256_file(candidate) and report["accepted_sha256"] == sha256_file(
            accepted
        )

    except (OSError, ValueError, KeyError, TypeError):
        return False


def _refresh_handoff(
    ledger: Ledger, profile: dict[str, Any], decisions: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Refresh handoff.

    Args:
        ledger: Ledger.
        profile: Profile.
        decisions: Decisions.

    Returns:
        The computed result.

    Raises:
        RuntimeError: Raised when this operation fails.
    """
    run_dir = ledger.root
    latest = {row["benchmark"]: row for row in decisions if row["complete"]}
    for benchmark, decision in latest.items():
        if not _handoff_matches_report(run_dir, benchmark):
            decision.update(_summarize(ledger, benchmark, profile, decision))
            write_json(run_dir / "stages.json", decisions)

        if decision["stage"] == "smoke" and decision["invalid"]:
            raise RuntimeError(f"smoke acceptance failed for {benchmark}; see {run_dir / 'validation'}")

    return latest


def _capture_stage_benchmarks(
    ledger: Ledger,
    profile: dict[str, Any],
    inputs: dict[str, Any],
    images: dict[str, str],
    tasks: dict[str, list[Task]],
    prompts: dict[str, dict[str, str]],
    configs: dict[str, Any],
    api_base: str,
    stop_server: Callable[[], None],
    owner: str,
    stage: str,
    deadline: float,
    completed: dict,
    decisions: list[dict[str, Any]],
    path: Path,
    progress: Callable[[str], None],
) -> list[str]:
    """Capture and validate one stage and return smoke benchmarks that failed.

    Args:
        ledger: Ledger.
        profile: Profile.
        inputs: Inputs.
        images: Images.
        tasks: Tasks.
        prompts: Prompts.
        configs: Configs.
        api_base: Api base.
        stop_server: Stop server.
        owner: Owner.
        stage: Stage.
        deadline: Deadline.
        completed: Completed.
        decisions: Decisions.
        path: Path.
        progress: Progress.

    Returns:
        The computed result.

    Raises:
        RuntimeError: Raised when this operation fails.
    """
    smoke_failures = []
    for benchmark in tasks:
        previous = completed.get(("pilot", benchmark, 0))
        if stage == "expansion" and previous and not previous["expand"]:
            continue
        stage_tasks = [task for task in tasks[benchmark] if task.stage == stage]

        blocks = (
            [stage_tasks[i : i + 10] for i in range(0, len(stage_tasks), 10)] if stage == "expansion" else [stage_tasks]
        )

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

        progress(f"{stage}/{benchmark}: preparing")
        with scope as service:
            if service:
                ensure_retrieval(service, images[BCP], list(WARMUPS), owner, profile)
            for i, block in enumerate(blocks):
                key = (stage, benchmark, i)
                decision = completed.get(key)

                if decision is None:
                    progress(f"{stage}/{benchmark} block {i + 1}: capturing")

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
                        stop_server,
                    )

                    progress(f"{stage}/{benchmark} block {i + 1}: validating")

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

    return smoke_failures


def _stages(
    ledger: Ledger,
    profile: dict[str, Any],
    inputs: dict[str, Any],
    images: dict[str, str],
    tasks: dict[str, list[Task]],
    prompts: dict[str, dict[str, str]],
    configs: dict[str, Any],
    api_base: str,
    stop_server: Callable[[], None],
    owner: str,
    until: str,
    progress: Callable[[str], None] = lambda _: None,
) -> None:
    """Handle the stages.

    Args:
        ledger: Ledger.
        profile: Profile.
        inputs: Inputs.
        images: Images.
        tasks: Tasks.
        prompts: Prompts.
        configs: Configs.
        api_base: Api base.
        stop_server: Stop server.
        owner: Owner.
        until: Until.
        progress: Progress.

    Raises:
        RuntimeError: Raised when this operation fails.
    """
    run_dir = ledger.root
    path = run_dir / "stages.json"
    decisions = json.loads(path.read_text()) if path.exists() else []
    completed = {(row["stage"], row["benchmark"], row["block"]): row for row in decisions if row["complete"]}
    if BCP in tasks:
        code = Path(inputs["paths"]["code"])
        query_template = run_path(str(code / "search_agent" / "prompts.py"))["QUERY_TEMPLATE"]

        prompts[BCP] = {key: query_template.format(Question=value) for key, value in prompts[BCP].items()}

    stages = (SUPPLEMENT,) if until == SUPPLEMENT else STAGES[: STAGES.index(until) + 1]
    for stage in stages:
        progress(f"{stage}: model warmup")
        _probe_model(run_dir / "vllm" / f"warmup-{stage}.jsonl", api_base, next(iter(configs.values())), parity=False)
        budget_stage = "expansion" if stage == SUPPLEMENT else stage
        deadline = time.monotonic() + profile["stage_budget_s"][budget_stage]

        stage_args = (
            ledger,
            profile,
            inputs,
            images,
            tasks,
            prompts,
            configs,
            api_base,
            stop_server,
            owner,
            stage,
            deadline,
            completed,
            decisions,
            path,
            progress,
        )

        with _memory_probe(run_dir, owner, stage == "smoke"):
            smoke_failures = _capture_stage_benchmarks(*stage_args)
        if smoke_failures:
            raise RuntimeError(f"smoke acceptance failed for {', '.join(smoke_failures)}; see {run_dir / 'validation'}")

    progress("checking replay handoff")
    latest = _refresh_handoff(ledger, profile, decisions)
    if until == "expansion":
        failed = [name for name in tasks if latest[name]["expand"]]
        if failed:
            raise RuntimeError(f"coverage gate failed for {', '.join(failed)}; see {path}")

    elif until == SUPPLEMENT and not any(row["accepted_sessions"] for row in latest.values()):
        raise RuntimeError(f"supplemental batch produced no accepted sessions; see {run_dir / 'validation'}")


def _load_profile(path: Path) -> dict[str, Any]:
    """Load profile.

    Args:
        path: Path.

    Returns:
        The computed result.

    Raises:
        ValueError: Raised when this operation fails.
    """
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
    budgets = profile.get("stage_budget_s")
    if not isinstance(budgets, dict) or any(
        type(budgets.get(stage)) is not int or budgets[stage] < 1 for stage in STAGES
    ):
        raise ValueError("stage_budget_s must give each stage a positive integer budget")

    if profile.get("networks") != {SWE: "bridge", BCP: NETWORK}:
        raise ValueError("networks must use bridge for SWE-bench and the internal network for BrowseComp-Plus")
    return profile


def _remove_owned_containers(owner: str) -> None:
    """Remove owned containers.

    Args:
        owner: Owner.
    """
    for container in docker("ps", "-aq", "--filter", f"label=cse585.capture={owner}").split():
        docker("rm", "-f", container)


def _recover_services(run_dir: Path) -> None:
    """Recover services.

    Args:
        run_dir: Run dir.

    Raises:
        ValueError: Raised when this operation fails.
    """
    try:
        owner = json.loads((run_dir / "services.json").read_text())["owner"]
    except FileNotFoundError:
        return
    if not isinstance(owner, str) or not re.fullmatch(r"[0-9a-f]{32}", owner):
        raise ValueError("invalid run service ownership token")
    reap_owned_processes(owner)
    _remove_owned_containers(owner)


@contextmanager
def _service_owner(run_dir: Path) -> Generator[str, None, None]:
    """Service owner.

    Args:
        run_dir: Run dir.

    Yields:
        The yielded value.
    """
    owner = uuid4().hex
    # Persist ownership before spawning subprocesses or creating containers.
    write_json(run_dir / "services.json", {"owner": owner})
    previous = os.environ.get(OWNER_ENV)
    os.environ[OWNER_ENV] = owner

    try:
        yield owner
    finally:
        if previous is None:
            del os.environ[OWNER_ENV]
        else:
            os.environ[OWNER_ENV] = previous


def _capture_on_host(
    ledger: Ledger,
    profile: dict[str, Any],
    inputs: dict[str, Any],
    images: dict[str, str],
    tasks: dict[str, list[Task]],
    prompts: dict[str, dict[str, str]],
    configs: dict[str, Any],
    owner: str,
    until: str,
    progress: Callable[[str], None] = lambda _: None,
) -> None:
    """Run service preflight and capture stages, then check host cleanup.

    Args:
        ledger: Ledger.
        profile: Profile.
        inputs: Inputs.
        images: Images.
        tasks: Tasks.
        prompts: Prompts.
        configs: Configs.
        owner: Owner.
        until: Until.
        progress: Progress.

    Raises:
        RuntimeError: Raised when this operation fails.
        ValueError: Raised when this operation fails.
    """
    run_dir = ledger.root

    try:
        progress("starting vLLM")

        with _server(run_dir, inputs, profile["vllm_port"]) as (api_base, stop_server):
            progress("checking model and sandbox parity")
            _probe_model(run_dir / "preflight" / "model.jsonl", api_base, next(iter(configs.values())), parity=True)

            if BCP in tasks:
                with retrieval(
                    profile,
                    Path(inputs["paths"]["index"]) / "bm25",
                    images["retrieval"],
                    owner,
                ) as service:
                    ensure_retrieval(service, images[BCP], list(WARMUPS[:1]), owner, profile)

                    _probe_sandbox(run_dir, configs[BCP], profile, BCP, images[BCP], owner)

            image = None
            if SWE in tasks:
                image = next((task.image for task in tasks[SWE] if task.stage), None)
                if image is None:
                    raise ValueError("SWE-bench preflight task has no image pin")
            pull = image is not None and not swe_image_is_local(image)

            try:
                if image is not None:
                    if pull:
                        docker("pull", image)

                    _probe_sandbox(run_dir, configs[SWE], profile, SWE, image, owner)

                _stages(
                    ledger,
                    profile,
                    inputs,
                    images,
                    tasks,
                    prompts,
                    configs,
                    api_base,
                    stop_server,
                    owner,
                    until,
                    progress,
                )

            finally:
                if image is not None and pull:
                    prune_swe_image(image)

    finally:
        progress("cleaning up host services")

        _remove_owned_containers(owner)
        reap_owned_processes(owner)
        deadline = time.monotonic() + 30
        while _compute_processes() and time.monotonic() < deadline:
            time.sleep(1)
        if _compute_processes() or docker("ps", "-q").strip():
            raise RuntimeError("capture cleanup did not leave agent-box idle")


def execute(
    profile_path: Path,
    run_dir: Path,
    resume: bool,
    until: str,
    progress: Callable[[str], None],
    supplement: SupplementRequest | None = None,
) -> None:
    """Run capture and acceptance while the lifecycle owner holds the host lock.

    Args:
        profile_path: Profile path.
        run_dir: Run dir.
        resume: Resume.
        until: Until.
        progress: Progress.
        supplement: Supplement.

    Raises:
        Exception: Raised when this operation fails.
        KeyboardInterrupt: Raised when this operation fails.
        ValueError: Raised when this operation fails.
    """
    for name in ("agent", "minisweagent.environment", "httpx"):
        logging.getLogger(name).setLevel(logging.WARNING)
    profile = _load_profile(profile_path)
    has_manifest = (run_dir / "manifest.json").is_file()
    if resume:
        if not has_manifest and (run_dir / "ledger.jsonl").exists():
            raise ValueError("cannot resume attempts without their original manifest")
        progress("recovering owned host services")

        _recover_services(run_dir)

    progress("checking host and pinned inputs")
    host = _host_preflight(profile)
    inputs = verify(input_root(Path(profile["capture_root"])))
    benchmarks = (supplement.benchmark,) if supplement else BENCHMARKS
    images = image_ids(inputs) if BCP in benchmarks else {}
    prompts = load_prompts(inputs["paths"], benchmarks)
    progress("loading frozen task lists" if has_manifest else "freezing task lists")

    tasks, provenance = _prepare_tasks(run_dir, prompts, inputs, images, has_manifest, supplement)
    configs = {name: merged_config(name, inputs["pins"]) for name in benchmarks}
    manifest = build_manifest(
        run_dir, profile_path, inputs, images, request_sampling(inputs["pins"]), TEMPLATE_KWARGS, benchmarks
    )
    if provenance is not None:
        manifest["supplement"] = provenance

    with (
        Ledger(run_dir, resume=has_manifest, verify_resume=lambda: verify_resume(run_dir, manifest)) as ledger,
        _service_owner(run_dir) as owner,
    ):
        write_json(run_dir / "status.json", {"status": "running", "until": until})
        write_json(run_dir / "archive_status.json", {"status": "pending"})
        outcome = {"until": until}

        try:
            write_run_metadata(run_dir, manifest, configs, host)

            _capture_on_host(ledger, profile, inputs, images, tasks, prompts, configs, owner, until, progress)

        except KeyboardInterrupt as error:
            finish(run_dir, profile["host_label"], outcome | {"status": "interrupted"}, error)

            raise

        except Exception as error:
            finish(run_dir, profile["host_label"], outcome | {"status": "failed", "error": str(error)}, error)

            raise

        else:
            progress("packing archive")

            finish(run_dir, profile["host_label"], outcome | {"status": "complete"})
