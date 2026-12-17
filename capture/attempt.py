"""Run one stock mini-SWE-agent attempt and persist its terminal outcome.

This module translates harness and infrastructure exits into capture
termination reasons. The caller owns ledger allocation and retries.
"""

from __future__ import annotations

import subprocess
import time
from functools import partial
from pathlib import Path
from threading import Event
from typing import Any

import yaml
from litellm import ContextWindowExceededError
from minisweagent.agents.default import DefaultAgent
from minisweagent.config import builtin_config_dir
from minisweagent.utils.serialize import recursive_merge

from capture.instrumented import (
    TEMPLATE_KWARGS,
    AttemptEvents,
    CaptureStopped,
    InstrumentedDockerEnvironment,
    InstrumentedTextModel,
)
from capture.ledger import write_json
from capture.sandbox import RetrievalUnavailable, assert_isolated, check_retrieval, docker, run_args, swe_image_is_local
from capture.tasks import BCP

CONFIGS = Path(__file__).with_name("configs")
_OUTCOMES = {
    "Submitted": "submitted",
    "LimitsExceeded": "step_limit",
    "RepeatedFormatError": "format_errors",
}


def request_sampling(pins: dict[str, Any]) -> dict[str, float | int]:
    """Return the model card's non-thinking sampling with the pinned run seed.

    Args:
        pins: Pins.

    Returns:
        The computed result.
    """
    return {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0, "seed": pins["seed"]}


def merged_config(benchmark: str, pins: dict[str, Any]) -> dict[str, Any]:
    """Return the capture harness config before per-attempt fields.

    The sandbox inherits its pinned image environment. The capture overlay
    does not use the stock harness's per-command pager and progress settings.

    Args:
        benchmark: Benchmark.
        pins: Pins.

    Returns:
        The computed result.
    """
    stock = yaml.safe_load((builtin_config_dir / "benchmarks/swebench_backticks.yaml").read_text())
    stock["environment"].pop("env", None)
    stock["environment"].pop("forward_env", None)
    common = yaml.safe_load((CONFIGS / "common.yaml").read_text())
    overlay = yaml.safe_load((CONFIGS / f"{benchmark.replace('-', '_')}.yaml").read_text())
    config = recursive_merge(stock, common, overlay)
    sampling = request_sampling(pins)

    config["model"]["model_name"] = f"hosted_vllm/{pins['model']['repo']}"

    config["model"]["model_kwargs"] = {
        "temperature": sampling["temperature"],
        "top_p": sampling["top_p"],
        "seed": sampling["seed"],
        "extra_body": {
            "top_k": sampling["top_k"],
            "min_p": sampling["min_p"],
            "chat_template_kwargs": TEMPLATE_KWARGS,
        },
    }

    return config


def sandbox_config(
    config: dict[str, Any], profile: dict[str, Any], benchmark: str, image: str, owner: str
) -> dict[str, Any]:
    """Build the sandbox options shared by preflight and task attempts.

    Args:
        config: Config.
        profile: Profile.
        benchmark: Benchmark.
        image: Image.
        owner: Owner.

    Returns:
        The computed result.

    Raises:
        ValueError: If the overlay injects or forwards command environment variables.
    """
    options = config["environment"] | {"image": image, "run_args": run_args(profile, benchmark, owner)}
    options.pop("environment_class")
    if options.get("env") or options.get("forward_env"):
        raise ValueError("the task execution environment must not inject or forward variables")
    return options


def _attempt_try_body(
    state: dict[str, Any],
    benchmark: str,
    retrieval: str | None,
    image: str,
    config: dict[str, Any],
    profile: dict[str, Any],
    owner: str,
    events: AttemptEvents,
    api_base: str,
    stopped: Event | None,
    path: Path,
    prompt: str,
) -> None:
    """Start the sandbox and run the agent, recording progress before any failure.

    Args:
        state: State.
        benchmark: Benchmark.
        retrieval: Retrieval.
        image: Image.
        config: Config.
        profile: Profile.
        owner: Owner.
        events: Events.
        api_base: Api base.
        stopped: Stopped.
        path: Path.
        prompt: Prompt.

    Raises:
        RetrievalUnavailable: Raised when this operation fails.
        RuntimeError: Raised when this operation fails.
    """
    on_tool_error = None
    if benchmark == BCP:
        if not retrieval or not docker("ps", "-q", "--filter", f"id={retrieval}").strip():
            raise RetrievalUnavailable("BrowseComp-Plus retrieval service is missing")

        on_tool_error = partial(check_retrieval, retrieval)

    elif not swe_image_is_local(image):
        docker("pull", image)

    state["phase"] = "sandbox_start"
    env_config = sandbox_config(config, profile, benchmark, image, owner)
    state["env"] = InstrumentedDockerEnvironment(events=events, on_tool_error=on_tool_error, **env_config)
    assert_isolated(state["env"].inspect, benchmark, profile, state["env"].image_env)
    state["phase"] = "agent"
    model_config = config["model"].copy()
    model_config.pop("model_class")

    state["model"] = InstrumentedTextModel(api_base=api_base, events=events, stopped=stopped, **model_config)
    agent = DefaultAgent(state["model"], state["env"], **(config["agent"] | {"output_path": path / "traj.json"}))
    state["result"] = agent.run(task=prompt)
    state["termination"] = _OUTCOMES[state["result"]["exit_status"]]

    if benchmark == BCP and not docker("ps", "-q", "--filter", f"id={retrieval}").strip():
        raise RetrievalUnavailable("BrowseComp-Plus retrieval service stopped during the attempt")
    if not docker("ps", "-q", "--filter", f"id={state['env'].container_id}").strip():
        raise RuntimeError("task sandbox stopped during the attempt")


def _record_attempt_failure(state: dict[str, Any], error: Exception, stopped: Event | None) -> None:
    """Store an infrastructure failure and flag a retrieval outage.

    Args:
        state: State.
        error: Error.
        stopped: Stopped.
    """
    if isinstance(error, RetrievalUnavailable):
        state["outage"] = error
        if stopped is not None:
            stopped.set()
    state["termination"] = "infra_failed"

    state["result"] = {
        "exit_status": type(error).__name__,
        "error": str(error),
        "failure_phase": state["phase"],
        "submission": "",
    }

    if state["phase"] == "sandbox_start" and isinstance(
        error, subprocess.CalledProcessError | subprocess.TimeoutExpired
    ):
        stderr = error.stderr
        if stderr:
            state["result"]["docker_stderr"] = (
                stderr[-4096:].decode(errors="replace") if isinstance(stderr, bytes) else stderr[-4096:]
            )


def run_attempt(
    path: Path,
    identity: dict[str, Any],
    config: dict[str, Any],
    profile: dict[str, Any],
    prompt: str,
    image: str,
    api_base: str,
    owner: str,
    retrieval: str | None = None,
    *,
    stopped: Event | None = None,
) -> str:
    """Run a numbered attempt and persist its result before the ledger closes it.

    Args:
        path: Private directory for the attempt's result, trajectory, and events.
        identity: Attempt identifiers already allocated and persisted by the ledger.
        config: Merged agent configuration before per-attempt overrides.
        profile: Validated host and sandbox settings.
        prompt: Benchmark task text.
        image: Pinned sandbox image reference.
        api_base: Host-local vLLM API base URL.
        owner: Label used by the runner to find resources it owns.
        retrieval: Running retrieval container ID for BrowseComp-Plus.
        stopped: Set by the runner to abort model retries during host teardown.

    Returns:
        The termination reason written to ``result.json``.

    Raises:
        outage: Raised when this operation fails.
    """
    benchmark = identity["benchmark"]
    events = AttemptEvents(path / "events.jsonl")
    events.record("attempt_start", **identity, wall_clock_ns=time.time_ns(), image_digest=image)

    state: dict[str, Any] = {
        "env": None,
        "model": None,
        "termination": "infra_failed",
        "result": {},
        "outage": None,
        "phase": "retrieval_check" if benchmark == BCP else "image_pull",
    }

    try:
        _attempt_try_body(
            state, benchmark, retrieval, image, config, profile, owner, events, api_base, stopped, path, prompt
        )
    except ContextWindowExceededError as error:
        state["termination"] = "context_exhausted"
        state["result"] = {"exit_status": type(error).__name__, "submission": ""}

    except CaptureStopped as error:
        state["termination"] = "interrupted"

        state["result"] = {"exit_status": type(error).__name__, "submission": ""}

    except Exception as error:
        _record_attempt_failure(state, error, stopped)

    finally:
        if state["env"] is not None:
            state["env"].cleanup()

        if state["model"] is not None:
            state["model"].client.close()

        events.record("attempt_end", termination=state["termination"], **state["result"])

        events.close()

    write_json(path / "result.json", state["result"] | {"termination": state["termination"]})

    outage = state["outage"]

    if outage is not None:
        raise outage

    return state["termination"]
