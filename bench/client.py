"""Send requests directly to vLLM workers and read their counters for gates and microbenchmarks.

Gates and microbenchmarks bypass the proxy. This client builds the same
transfer parameters as the proxy executor. A P prefill uses fresh
remote-decode params, a D decode uses P's export, and a P pull uses D's
handle. ``remote_host`` comes from the worker URL, as in the proxy.

Counter values come from the worker's Prometheus endpoint. ``CounterDelta``
reads labeled differences such as ``vllm:prompt_tokens_by_source_total`` by
``source``.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from typing import Any

import httpx
import numpy as np

from analysis.metrics import PromSamples, prom_samples, prom_value
from common.config import REPO_ROOT, read_model_pin
from deploy.workers import reset_succeeded
from proxy.executor import fresh_remote_decode_params, pull_from_d_params

# Ordinary Qwen3 token IDs; special and added tokens start at 151643.

TOKEN_ID_RANGE = (1000, 150000)
SOURCE_LABELS = ("local_compute", "local_cache_hit", "external_kv_transfer")


def random_prompt(n_tokens: int, seed: int) -> list[int]:
    """Return ``n_tokens`` deterministic ordinary token IDs for one seed.

    Args:
        n_tokens: N tokens.
        seed: Seed.

    Returns:
        The computed result.
    """
    rng = np.random.default_rng(seed)
    return rng.integers(*TOKEN_ID_RANGE, size=n_tokens).tolist()


@cache
def _text_corpus() -> tuple[int, ...]:
    """Text corpus.

    Returns:
        The computed result.

    Raises:
        RuntimeError: Raised when this operation fails.
    """
    from transformers import AutoTokenizer

    model, revision = read_model_pin()
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    if tokenizer is None:
        raise RuntimeError(f"tokenizer {model}@{revision} did not load")
    text = "\n\n".join(p.read_text() for p in sorted((REPO_ROOT / "plan").rglob("*.md")))
    return tuple(tokenizer.encode(text, add_special_tokens=False))


def text_prompt(n_tokens: int, seed: int) -> list[int]:
    """Return ``n_tokens`` of the repository's plan text, starting at a seed-chosen offset.

    Natural text gives the model confident next-token choices, so greedy
    outputs compared across deployments are not decided by near-tied logits,
    as they often are for uniformly random token IDs.

    Args:
        n_tokens: N tokens.
        seed: Seed.

    Returns:
        The computed result.
    """
    corpus = _text_corpus()
    start = int(np.random.default_rng(seed).integers(0, max(1, len(corpus) - n_tokens)))
    window = list(corpus[start : start + n_tokens])
    while len(window) < n_tokens:
        window += list(corpus[: n_tokens - len(window)])
    return window


@dataclass
class Completion:
    """Hold one worker response and its client-side timing.

    Attributes:
        token_ids: Generated token IDs.
        kv_transfer_params: Transfer params returned by the worker, if any.
        prompt_tokens: Worker-reported prompt length.
        cached_tokens: Worker-reported prefix hits, local plus external.
        t_send: Client clock at send, in seconds.
        t_first_token: Client clock at the first generated token, if streamed.
        t_done: Client clock when the response finished.
        token_times: Client clock per streamed chunk carrying tokens.
        server_metrics: Per-request server timings, if reported.
        top2_margins: Per generated token, the logprob gap between the two most
            likely tokens, when ``logprobs`` was requested. Zero marks an exact tie.
    """

    token_ids: list[int]

    kv_transfer_params: dict[str, Any] | None
    prompt_tokens: int | None
    cached_tokens: int | None
    t_send: float
    t_first_token: float | None
    t_done: float
    token_times: list[float] = field(default_factory=list)
    server_metrics: dict[str, Any] | None = None

    top2_margins: list[float] = field(default_factory=list)

    @property
    def ttft_s(self) -> float | None:
        """Return the client-side time to first token, if known."""
        return None if self.t_first_token is None else self.t_first_token - self.t_send


class WorkerError(RuntimeError):
    """Report a worker HTTP failure with its status and body."""


@dataclass
class CounterDelta:
    """Difference between two Prometheus snapshots of one worker."""

    before: PromSamples

    after: PromSamples

    def value(self, name: str, **labels: str) -> float:
        """Return the change of a metric summed over matching labels, zero if absent.

        Args:
            name: Name.
            **labels: Extra keyword arguments.

        Returns:
            The computed result.
        """
        return (prom_value(self.after, name, **labels) or 0.0) - (prom_value(self.before, name, **labels) or 0.0)

    def sources(self) -> dict[str, float]:
        """Return prompt-token deltas by source label.

        Returns:
            The computed result.
        """
        return {source: self.value("vllm:prompt_tokens_by_source_total", source=source) for source in SOURCE_LABELS}


class WorkerClient:
    """Own an async HTTP client for one worker.

    Open the connection pool for the worker.

    Args:
        url: Worker base URL.
        model: Served model name.
        timeout_s: Request timeout in seconds.
    """

    def __init__(self, url: str, model: str, timeout_s: float = 900.0) -> None:
        self.url = url.rstrip("/")
        self.host = httpx.URL(url).host
        self.model = model
        self.http = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_s, connect=30.0),
            limits=httpx.Limits(max_connections=512, max_keepalive_connections=128),
        )

    async def aclose(self) -> None:
        """Close the connection pool."""
        await self.http.aclose()

    async def counters(self) -> PromSamples:
        """Read and parse the worker's Prometheus metrics.

        Returns:
            The computed result.
        """
        response = await self.http.get(f"{self.url}/metrics")
        response.raise_for_status()
        return prom_samples(response.text)

    async def reset_prefix_cache(self, timeout_s: float = 90.0) -> float:
        """Clear the worker's prefix cache, retrying while blocks are still held.

        The retry contract matches ``deploy.workers.reset_prefix_caches``.

        Args:
            timeout_s: Timeout s.

        Returns:
            Seconds spent waiting for the reset to succeed.

        Raises:
            WorkerError: If the worker rejects the reset or it never succeeds.
        """
        start = time.monotonic()
        while True:
            response = await self.http.post(f"{self.url}/reset_prefix_cache")
            if response.status_code != 200:
                raise WorkerError(f"reset_prefix_cache on {self.url}: HTTP {response.status_code}")
            if reset_succeeded(response):
                return time.monotonic() - start

            if time.monotonic() - start > timeout_s:
                raise WorkerError(f"reset_prefix_cache on {self.url} did not succeed in {timeout_s:.0f}s")

            await asyncio.sleep(1.0)

    async def complete(
        self,
        prompt: list[int],
        max_tokens: int,
        *,
        kv_params: dict[str, Any] | None = None,
        stream: bool = True,
        cache_salt: str | None = None,
        ignore_eos: bool = True,
        request_id: str | None = None,
        on_chunk: Callable[[float, int], None] | None = None,
        logprobs: int | None = None,
    ) -> Completion:
        """Send one greedy token-ID completion and record its timing.

        Args:
            prompt: Prompt token IDs.
            max_tokens: Tokens to generate.
            kv_params: ``kv_transfer_params`` to attach, or None.
            stream: Stream the response to time individual chunks.
            cache_salt: Prefix-cache namespace for this request.
            ignore_eos: Generate exactly ``max_tokens`` tokens.
            request_id: ``X-Request-Id`` header, if set.
            on_chunk: Called with the client time and token count of each streamed chunk that carries tokens,
                as it arrives.
            logprobs: Number of top logprobs to request, to record ``top2_margins``.

        Returns:
            The generated tokens, returned transfer params, usage and timings.

        Raises:
            WorkerError: If the worker returns an error status or a stream error.
        """
        body: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "ignore_eos": ignore_eos,
            "stream": stream,
            "return_token_ids": True,
        }

        if stream:
            body["stream_options"] = {"include_usage": True}
        if kv_params is not None:
            body["kv_transfer_params"] = kv_params
        if cache_salt is not None:
            body["cache_salt"] = cache_salt
        if logprobs is not None:
            body["logprobs"] = logprobs

        headers = {"X-Request-Id": request_id} if request_id else {}
        t_send = time.time()
        if not stream:
            response = await self.http.post(f"{self.url}/v1/completions", json=body, headers=headers)
            if response.status_code != 200:
                raise WorkerError(f"{self.url}: HTTP {response.status_code} {response.text[:500]}")
            data = response.json()
            choice = (data.get("choices") or [{}])[0]

            return Completion(
                token_ids=list(choice.get("token_ids") or []),
                kv_transfer_params=data.get("kv_transfer_params"),
                prompt_tokens=(data.get("usage") or {}).get("prompt_tokens"),
                cached_tokens=((data.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
                t_send=t_send,
                t_first_token=None,
                t_done=time.time(),
                server_metrics=data.get("metrics"),
                top2_margins=_margins(choice.get("logprobs")),
            )

        return await self._stream(body, headers, t_send, on_chunk)

    async def _stream(
        self,
        body: dict[str, Any],
        headers: dict[str, str],
        t_send: float,
        on_chunk: Callable[[float, int], None] | None,
    ) -> Completion:
        """Stream.

        Args:
            body: Body.
            headers: Headers.
            t_send: T send.
            on_chunk: On chunk.

        Returns:
            The computed result.

        Raises:
            WorkerError: Raised when this operation fails.
        """
        token_ids: list[int] = []

        token_times: list[float] = []

        margins: list[float] = []

        params = usage = metrics = None

        async with self.http.stream("POST", f"{self.url}/v1/completions", json=body, headers=headers) as response:
            if response.status_code != 200:
                raise WorkerError(f"{self.url}: HTTP {response.status_code} {(await response.aread())[:500]!r}")
            async for line in response.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                t = time.time()
                chunk = json.loads(line[6:])

                if "error" in chunk and "choices" not in chunk:
                    raise WorkerError(f"{self.url}: stream error {chunk['error']}")
                for choice in chunk.get("choices") or []:
                    margins += _margins(choice.get("logprobs"))
                    if ids := choice.get("token_ids"):
                        token_ids.extend(ids)
                        token_times.append(t)

                        if on_chunk is not None:
                            on_chunk(t, len(ids))

                params = chunk.get("kv_transfer_params") or params
                usage = chunk.get("usage") or usage
                metrics = chunk.get("metrics") or metrics

        details = (usage or {}).get("prompt_tokens_details") or {}

        return Completion(
            token_ids=token_ids,
            kv_transfer_params=params,
            prompt_tokens=(usage or {}).get("prompt_tokens"),
            cached_tokens=details.get("cached_tokens"),
            t_send=t_send,
            t_first_token=token_times[0] if token_times else None,
            t_done=time.time(),
            token_times=token_times,
            server_metrics=metrics,
            top2_margins=margins,
        )


def _margins(logprobs: dict[str, Any] | None) -> list[float]:
    """Return the top-2 logprob gap per token from a completion's ``logprobs`` object.

    Args:
        logprobs: Logprobs.

    Returns:
        The computed result.
    """
    out = []
    for top in (logprobs or {}).get("top_logprobs") or []:
        values = sorted((v for v in (top or {}).values() if v is not None), reverse=True)
        out.append(values[0] - values[1] if len(values) > 1 else float("inf"))
    return out


@dataclass
class PDResult:
    """Hold both halves of a P-then-D request.

    Attributes:
        prefill: P's one-token response with its export.
        decode: D's streamed generation.
        d_handle: D's exported handle with ``remote_host`` set, if any.
    """

    prefill: Completion
    decode: Completion
    d_handle: dict[str, Any] | None


class PDPair:
    """Drive one producer and one consumer the way the proxy does.

    Bind the producer and consumer clients.

    Args:
        p: P.
        d: D.
    """

    def __init__(self, p: WorkerClient, d: WorkerClient) -> None:
        self.p = p
        self.d = d

    async def prefill(
        self, prompt: list[int], *, pull_handle: dict[str, Any] | None = None, cache_salt: str | None = None
    ) -> Completion:
        """Run a one-token P prefill that exports KV for D, optionally pulling D's handle first.

        Args:
            prompt: Prompt.
            pull_handle: Pull handle.
            cache_salt: Cache salt.

        Returns:
            The computed result.
        """
        params = pull_from_d_params(pull_handle) if pull_handle else fresh_remote_decode_params()
        return await self.p.complete(prompt, 1, kv_params=params, stream=False, cache_salt=cache_salt)

    async def p_to_d(
        self,
        prompt: list[int],
        max_tokens: int,
        *,
        pull_handle: dict[str, Any] | None = None,
        cache_salt: str | None = None,
    ) -> PDResult:
        """Prefill on P, then decode on D using P's export; return D's handle.

        Args:
            prompt: Prompt.
            max_tokens: Max tokens.
            pull_handle: Pull handle.
            cache_salt: Cache salt.

        Returns:
            The computed result.

        Raises:
            WorkerError: If P returns no export or either worker fails.
        """
        prefill = await self.prefill(prompt, pull_handle=pull_handle, cache_salt=cache_salt)
        if not prefill.kv_transfer_params:
            raise WorkerError("P returned no kv_transfer_params for D")
        p_params = {**prefill.kv_transfer_params, "remote_host": self.p.host}
        decode = await self.d.complete(prompt, max_tokens, kv_params=p_params, cache_salt=cache_salt)

        handle = {**decode.kv_transfer_params, "remote_host": self.d.host} if decode.kv_transfer_params else None
        return PDResult(prefill, decode, handle)
