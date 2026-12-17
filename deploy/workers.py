"""Prepare running workers for a fresh run and confirm they are idle afterwards.

The launcher owns worker processes; this module owns their HTTP-visible state
around one replay. ``prepare_fresh`` sends fixed warm-up requests straight to
each worker, with a separate cache salt and no transfer params. It then waits
for idle, resets prefix caches and verifies empty KV usage. ``confirm_idle``
waits for the workers to drain after replay. Both return a check record that
``deploy.run`` saves in ``isolation.json``.

Counters are read from each worker's Prometheus ``/metrics`` endpoint.
``POST /reset_prefix_cache`` needs ``VLLM_SERVER_DEV_MODE=1`` from ``vllm.env``.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx

from analysis.metrics import PromSamples, prom_samples, prom_value
from common.config import deployment_instances, instance_url

WARMUP_SALT = "bench-warmup"

WARMUP_PROMPT_TOKENS = 512
WARMUP_MAX_TOKENS = 16
WARMUP_REQUESTS = 2


@dataclass
class IsolationCheck:
    """Record one isolation step for every worker.

    Attributes:
        step: ``prepare`` or ``finish``.
        ok: Whether every check in the step passed.
        idle_wait_s: Time spent waiting for zero running and waiting requests.
        kv_usage: Per-worker ``vllm:kv_cache_usage_perc`` after the step.
        warmup_requests: Number of warm-up requests sent per worker.
        problems: Human-readable failures; empty when ``ok``.
    """

    step: str

    ok: bool = True

    idle_wait_s: float = 0.0

    kv_usage: dict[str, float | None] = field(default_factory=dict)

    warmup_requests: int = 0
    problems: list[str] = field(default_factory=list)

    def fail(self, message: str) -> None:
        """Record a failed check.

        Args:
            message: Message.
        """
        self.ok = False
        self.problems.append(message)

    def to_dict(self) -> dict[str, Any]:
        """Return the record as JSON-ready data.

        Returns:
            The computed result.
        """
        return asdict(self)


def worker_urls(cfg: dict[str, Any]) -> dict[str, str]:
    """Return the base URL of each instance in the active deployment.

    Args:
        cfg: Cfg.

    Returns:
        The computed result.
    """
    return {name: instance_url(cfg, inst) for name, inst in deployment_instances(cfg).items()}


def read_counters(http: httpx.Client, url: str) -> PromSamples:
    """Fetch and parse one worker's Prometheus metrics.

    Args:
        http: Http.
        url: Url.

    Returns:
        The computed result.
    """
    response = http.get(f"{url}/metrics")
    response.raise_for_status()
    return prom_samples(response.text)


def active_requests(samples: PromSamples) -> float:
    """Return running plus waiting requests, treating absent gauges as zero.

    Args:
        samples: Samples.

    Returns:
        The computed result.
    """
    running = prom_value(samples, "vllm:num_requests_running") or 0.0
    waiting = prom_value(samples, "vllm:num_requests_waiting") or 0.0
    return running + waiting


def warmup_prompt(index: int) -> list[int]:
    """Return a fixed prompt of ordinary token IDs for warm-up request ``index``.

    Args:
        index: Index.

    Returns:
        The computed result.
    """
    return [1000 + (index * 7919 + i) % 5000 for i in range(WARMUP_PROMPT_TOKENS)]


def send_warmups(http: httpx.Client, urls: dict[str, str], model: str) -> int:
    """Send the fixed warm-up requests to every worker and return the count per worker.

    Args:
        http: Http.
        urls: Urls.
        model: Model.

    Returns:
        The computed result.

    Raises:
        RuntimeError: If a worker rejects a warm-up request.
    """
    for name, url in urls.items():
        for index in range(WARMUP_REQUESTS):
            body = {"model": model, "prompt": warmup_prompt(index), "max_tokens": WARMUP_MAX_TOKENS}
            body["temperature"] = 0.0
            body["ignore_eos"] = True
            body["cache_salt"] = WARMUP_SALT
            response = http.post(f"{url}/v1/completions", json=body)

            if response.status_code != 200:
                raise RuntimeError(f"warm-up on {name} failed: HTTP {response.status_code} {response.text[:200]}")

    return WARMUP_REQUESTS


def wait_idle(http: httpx.Client, urls: dict[str, str], timeout_s: float, poll_s: float = 0.5) -> float:
    """Wait until every worker reports no running or waiting requests.

    Args:
        http: Http.
        urls: Urls.
        timeout_s: Timeout s.
        poll_s: Poll s.

    Returns:
        The elapsed wait in seconds.

    Raises:
        TimeoutError: If a worker is still busy after ``timeout_s``.
    """
    start = time.monotonic()

    while True:
        busy = {name: active_requests(read_counters(http, url)) for name, url in urls.items()}
        busy = {name: n for name, n in busy.items() if n > 0}
        if not busy:
            return time.monotonic() - start
        if time.monotonic() - start > timeout_s:
            raise TimeoutError(f"workers not idle after {timeout_s:.0f}s: {busy}")
        time.sleep(poll_s)


def reset_succeeded(response: httpx.Response) -> bool:
    """Return whether a 200 reset body reports success.

    An empty body counts as success. A JSON object counts as success unless
    ``success`` is false. Invalid JSON and any other body do not, so the caller
    keeps retrying until the reset succeeds or its deadline expires.

    Args:
        response: Response.

    Returns:
        The computed result.
    """
    if not response.content:
        return True

    try:
        body = response.json()
    except ValueError:
        return False

    if not isinstance(body, dict):
        return False

    return bool(body.get("success", True))


def reset_prefix_caches(http: httpx.Client, urls: dict[str, str], timeout_s: float = 90.0) -> None:
    """Clear every worker's prefix cache, retrying while blocks are still held.

    vLLM declines the reset while blocks are in use and reports it in the
    reply rather than the status. A P lease holds blocks for up to
    ``kv_lease_duration``; D holds an unread handle's blocks until
    ``decoder_kv_blocks_ttl`` expires, so a reused D may need that long.

    Args:
        http: Http.
        urls: Urls.
        timeout_s: Timeout s.

    Raises:
        RuntimeError: If a worker rejects the reset or it never succeeds.
    """
    for name, url in urls.items():
        deadline = time.monotonic() + timeout_s
        while True:
            response = http.post(f"{url}/reset_prefix_cache")
            if response.status_code != 200:
                raise RuntimeError(f"reset_prefix_cache on {name} failed: HTTP {response.status_code}")

            if reset_succeeded(response):
                break

            if time.monotonic() > deadline:
                raise RuntimeError(f"reset_prefix_cache on {name} did not succeed in {timeout_s:.0f}s")
            time.sleep(1.0)


def kv_usage(http: httpx.Client, urls: dict[str, str]) -> dict[str, float | None]:
    """Return each worker's KV cache usage fraction, or None when not reported.

    Args:
        http: Http.
        urls: Urls.

    Returns:
        The computed result.
    """
    return {name: prom_value(read_counters(http, url), "vllm:kv_cache_usage_perc") for name, url in urls.items()}


def prepare_fresh(
    cfg: dict[str, Any],
    *,
    warmup: bool = True,
    require_empty: bool = True,
    idle_timeout_s: float = 300.0,
    reset_timeout_s: float = 90.0,
) -> IsolationCheck:
    """Warm up the running workers, then leave them idle with empty prefix caches.

    Args:
        cfg: Resolved configuration naming the active deployment.
        warmup: Send the fixed warm-up requests first. Fresh workers need it; reused functional workers may
            skip it.
        require_empty: Fail when a worker reports nonzero KV usage after the reset. Reused workers can
            still hold D blocks from an earlier run.
        idle_timeout_s: Maximum wait for idle workers, in seconds.
        reset_timeout_s: Maximum wait for the prefix-cache reset, in seconds.

    Returns:
        The check record. ``ok`` is False when any check failed; the caller decides
        whether to abort.
    """
    check = IsolationCheck("prepare")
    urls = worker_urls(cfg)

    with httpx.Client(timeout=120.0) as http:
        try:
            if warmup:
                check.warmup_requests = send_warmups(http, urls, cfg["model"]["served_name"])

            check.idle_wait_s = wait_idle(http, urls, idle_timeout_s)
            reset_prefix_caches(http, urls, reset_timeout_s)
            check.kv_usage = kv_usage(http, urls)

        except (httpx.HTTPError, RuntimeError, TimeoutError) as exc:
            check.fail(f"{type(exc).__name__}: {exc}")

            return check

    for name, usage in check.kv_usage.items():
        if usage is None:
            check.fail(f"{name} does not report vllm:kv_cache_usage_perc")
        elif require_empty and usage > 0:
            check.fail(f"{name} KV usage is {usage:.4f} after the prefix-cache reset")
    return check


def confirm_idle(cfg: dict[str, Any], idle_timeout_s: float = 300.0) -> IsolationCheck:
    """Wait for every worker to finish after replay and record its KV usage.

    Args:
        cfg: Cfg.
        idle_timeout_s: Idle timeout s.

    Returns:
        The computed result.
    """
    check = IsolationCheck("finish")

    urls = worker_urls(cfg)

    with httpx.Client(timeout=60.0) as http:
        try:
            check.idle_wait_s = wait_idle(http, urls, idle_timeout_s)

            check.kv_usage = kv_usage(http, urls)

        except (httpx.HTTPError, TimeoutError) as exc:
            check.fail(f"{type(exc).__name__}: {exc}")

    return check
