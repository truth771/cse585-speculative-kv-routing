# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Execute worker HTTP phases and validate responses before forwarding them.

The worker calls and response shaping derive from vLLM's
``disagg_proxy_multiturn.py`` at commit ``62d4bc3c7e33b1b6c906e233e6af2d3506c482ca``.
The server selects phases and owns session state; this module owns the worker
client, timings and in-flight counters.
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import re
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field
from time import monotonic
from typing import Any

import httpx
from anyio import CancelScope

from common.util import now
from proxy.records import WorkerPhase

_SSE_LINE_END = re.compile(r"\r\n|\r|\n")


async def _sse_lines(chunks: AsyncIterator[str]) -> AsyncIterator[str]:
    """Yield only lines terminated by an SSE newline, not other Unicode breaks."""
    pending = ""
    after_cr = False

    async for chunk in chunks:
        if not chunk:
            continue
        if after_cr:
            chunk = chunk.removeprefix("\n")
        # A CRLF can straddle transport chunks. The CR has already ended its line.
        after_cr = chunk.endswith("\r")

        parts = _SSE_LINE_END.split(chunk)
        if len(parts) == 1:
            pending += chunk
            continue

        yield pending + parts[0]
        for line in parts[1:-1]:
            yield line
        pending = parts[-1]


def fresh_remote_decode_params() -> dict[str, Any]:
    """Request a P export for a subsequent decode on D."""
    return {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None,
    }


def inline_decode_export_params() -> dict[str, bool]:
    """Enable a D lease without requesting a transfer for the current turn."""
    # NIXL skips export for empty params and treats do_remote_decode=True as P.
    return {"do_remote_decode": False, "do_remote_prefill": False}


def handle_tokens(handle: dict[str, Any], block_size: int) -> int:
    """Return reported handle coverage or estimate it from exported blocks."""
    if (covered := handle.get("remote_num_tokens")) is not None:
        return covered
    blocks = handle.get("remote_block_ids") or []
    return (min(map(len, blocks)) if blocks and isinstance(blocks[0], list) else len(blocks)) * block_size


def pull_from_d_params(params: dict[str, Any]) -> dict[str, Any]:
    """Copy D's handle and set the flags for a P pull."""
    return {**copy.deepcopy(params), "do_remote_decode": True, "do_remote_prefill": False}


def summarize_kv(params: dict[str, Any] | None) -> dict[str, Any] | None:
    """Describe a KV transfer without logging every block ID."""
    if not params:
        return None
    blocks = params.get("remote_block_ids")
    n_blocks = None
    if isinstance(blocks, list) and blocks:
        n_blocks = [len(group) for group in blocks] if all(isinstance(group, list) for group in blocks) else len(blocks)

    return {
        "do_remote_prefill": params.get("do_remote_prefill"),
        "do_remote_decode": params.get("do_remote_decode"),
        "remote_engine_id": params.get("remote_engine_id"),
        "remote_request_id": params.get("remote_request_id"),
        "remote_num_tokens": params.get("remote_num_tokens"),
        "n_blocks": n_blocks,
        "expiry": params.get("remote_blocks_expiry_time"),
    }


@dataclass
class DecodeCapture:
    """Hold values observed while relaying a single D response.

    Attributes:
        token_ids: Generated IDs, excluding any echoed prompt IDs.
        params: D's transfer params with D's configured host, if issued.
        t_issued: Local monotonic clock when D's handle arrived.
        text_parts: Generated text for non-streaming response assembly.
        finish_reason: Last reported finish reason.
        response_id: First reported completion ID.
        model: Model from the chunk that reported the response ID.
        created: Timestamp from the chunk that reported the response ID.
    """

    token_ids: list[int] = field(default_factory=list)
    params: dict[str, Any] | None = None
    t_issued: float | None = None

    text_parts: list[str] = field(default_factory=list)
    finish_reason: str | None = None
    response_id: str | None = None
    model: str | None = None
    created: int | None = None


class WorkerError(Exception):
    """Report a failed worker request with its phase available as ``phase``."""

    def __init__(self, phase: WorkerPhase) -> None:
        """Attach the failed phase without dropping its HTTP status or timings."""
        self.phase = phase
        super().__init__(phase.error)


def _headers(request_id: str) -> dict[str, str]:
    headers = {"X-Request-Id": request_id}
    if api_key := os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _object(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _optional_object(value: object, name: str) -> dict[str, Any] | None:
    return None if value is None else _object(value, name)


def _count(value: Any, name: str) -> int | None:
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _text(value: Any, name: str) -> str | None:
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value


def _record_usage(phase: WorkerPhase, usage: Any) -> None:
    if usage is None:
        return
    usage = _object(usage, "usage")
    details = _optional_object(usage.get("prompt_tokens_details"), "usage.prompt_tokens_details") or {}
    phase.prompt_tokens = _count(usage.get("prompt_tokens"), "usage.prompt_tokens")
    phase.cached_tokens = _count(details.get("cached_tokens"), "usage.prompt_tokens_details.cached_tokens")


def _export(value: Any, *, from_prefill: bool) -> dict[str, Any] | None:
    params = _optional_object(value, "kv_transfer_params")
    if not params:
        return None

    prefill_flag = params.get("do_remote_prefill")
    decode_flag = params.get("do_remote_decode")
    if prefill_flag is not from_prefill or decode_flag is not (not from_prefill):
        direction = "prefill" if from_prefill else "decode"
        raise ValueError(f"kv_transfer_params flags do not describe a {direction} export")

    for key in ("remote_request_id", "remote_engine_id"):
        if not (_text(params.get(key), f"kv_transfer_params.{key}") or "").strip():
            raise ValueError(f"kv_transfer_params.{key} is required")

    blocks = params.get("remote_block_ids")
    if not isinstance(blocks, list):
        raise ValueError("kv_transfer_params.remote_block_ids must be a list")
    groups = blocks if all(isinstance(group, list) for group in blocks) else [blocks]
    if any(type(block) is not int or block < 0 for group in groups for block in group):
        raise ValueError("kv_transfer_params.remote_block_ids must contain nonnegative integers or lists of them")

    # The proxy supplies the host; the worker must supply its side-channel port.
    port = params.get("remote_port")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("kv_transfer_params.remote_port must be an integer port from 1 to 65535")

    _count(params.get("remote_num_tokens"), "kv_transfer_params.remote_num_tokens")
    return params


def nonstream_body(
    body: dict[str, Any], request_id: str, capture: DecodeCapture, *, include_token_ids: bool = False
) -> dict[str, Any]:
    """Build the JSON response, adding generated IDs only when requested by the caller."""
    text = "".join(capture.text_parts)
    is_chat = "messages" in body
    content: dict[str, dict[str, str] | str | list[int] | None] = (
        {"message": {"role": "assistant", "content": text}} if is_chat else {"text": text, "logprobs": None}
    )
    if include_token_ids:
        content["token_ids"] = capture.token_ids
    return {
        "id": capture.response_id or request_id,
        "object": "chat.completion" if is_chat else "text_completion",
        "created": capture.created or int(now()),
        "model": capture.model or body.get("model", ""),
        "choices": [{"index": 0, **content, "finish_reason": capture.finish_reason}],
        "usage": None,
    }


@dataclass
class _Decoder:
    url: str
    host: str
    active: int = 0


class Executor:
    """Own worker calls and counters without taking ownership of session handles."""

    def __init__(
        self,
        p_url: str,
        d_url: str | Mapping[str, str],
        timeout_s: float,
        transport: httpx.AsyncBaseTransport | None = None,
        *,
        p_name: str = "P",
        d_name: str = "D",
    ) -> None:
        """Configure one prefill endpoint and one or more named decode endpoints."""
        self._p_url = p_url.rstrip("/")
        self.p_host = httpx.URL(p_url).host
        self.p_name = p_name
        urls = {d_name: d_url} if isinstance(d_url, str) else d_url
        self._decoders = {name: _Decoder(url.rstrip("/"), httpx.URL(url).host) for name, url in urls.items()}

        self.p_inflight = 0
        self._client = httpx.AsyncClient(timeout=timeout_s, transport=transport)

    @property
    def decode_names(self) -> tuple[str, ...]:
        """Return decode worker names in routing order."""
        return tuple(self._decoders)

    @property
    def b(self) -> int:
        """Return the total number of active decode streams."""
        return sum(worker.active for worker in self._decoders.values())

    def decode_active(self, worker: str) -> int:
        """Return streams past their first token on the selected decode worker."""
        return self._decoders[worker].active

    async def aclose(self) -> None:
        """Close the worker HTTP client after callers finish their requests."""
        await self._client.aclose()

    async def decode_kv_usage(self, worker: str) -> float | None:
        """Return the decode worker's KV cache usage fraction, or None if it is unavailable."""
        usage = await self._decode_metric(worker, "vllm:kv_cache_usage_perc")
        return usage if usage is not None and 0 <= usage <= 1 else None

    async def decode_running(self, worker: str) -> int | None:
        """Return the worker's running request count, including direct traffic."""
        count = await self._decode_metric(worker, "vllm:num_requests_running")
        return int(count) if count is not None and count >= 0 and float(count).is_integer() else None

    async def _decode_metric(self, worker: str, metric: str) -> float | None:
        try:
            url = self._decoders[worker].url + "/metrics"
            response = await self._client.get(url, headers=_headers("admission"), timeout=1.0)
            response.raise_for_status()
        except httpx.HTTPError:
            return None
        values = re.findall(rf"^{re.escape(metric)}(?:\{{[^}}]*\}})?\s+(\S+)", response.text, re.MULTILINE)
        try:
            return max(map(float, values), default=None)
        except ValueError:
            return None

    async def prefill(
        self,
        body: dict[str, Any],
        params: dict[str, Any] | None,
        request_id: str,
        endpoint: str = "/v1/completions",
        *,
        require_export: bool = False,
    ) -> tuple[dict[str, Any], WorkerPhase]:
        """Send a one-token prefill and validate the response fields the proxy uses.

        Args:
            body: Original worker request fields, excluding proxy metadata.
            params: Transfer parameters, or none for a recompute warm-up.
            request_id: Request correlation ID.
            endpoint: Completion endpoint on the worker.
            require_export: Require an export that D can import after this prefill.

        Returns:
            P's unmodified response object and its measured phase.

        Raises:
            WorkerError: If the HTTP call or response contract fails.
        """
        payload = {**body, "stream": False, "max_tokens": 1}
        for key in ("max_completion_tokens", "min_tokens", "stream_options", "kv_transfer_params"):
            payload.pop(key, None)
        if params is not None:
            payload["kv_transfer_params"] = params

        phase = WorkerPhase(self.p_name, "prefill", kv_in=summarize_kv(params))
        self.p_inflight += 1
        phase.t_send = now()

        try:
            resp = await self._client.post(self._p_url + endpoint, json=payload, headers=_headers(request_id))
            phase.status = resp.status_code
            resp.raise_for_status()

            data = _object(resp.json(), "prefill response")
            export = _export(data.get("kv_transfer_params"), from_prefill=True)
            if require_export and export is None:
                raise ValueError("prefill did not export KV for decode")

            phase.kv_out = summarize_kv(export)
            _record_usage(phase, data.get("usage"))
            return data, phase
        except asyncio.CancelledError:
            phase.error = "cancelled"
            raise
        except (httpx.HTTPError, ValueError) as exc:
            phase.error = str(exc)
            raise WorkerError(phase) from exc
        finally:
            phase.t_done = now()
            self.p_inflight -= 1

    async def open_decode(
        self, body: dict[str, Any], request_id: str, phase: WorkerPhase, endpoint: str = "/v1/completions"
    ) -> httpx.Response:
        """Open D's SSE response and record send time and status in ``phase``.

        The caller must pass the response to ``relay`` or close it. HTTP errors
        close any opened response before returning control.

        Args:
            body: Worker request fields, excluding proxy metadata.
            request_id: Request correlation ID.
            phase: Decode timings and outcome to update.
            endpoint: Completion endpoint on the worker.

        Returns:
            An open response with a successful HTTP status.

        Raises:
            ValueError: If supplied KV transfer parameters are not an object or none.
            WorkerError: If the request fails or the worker returns an error status.
        """
        params = _optional_object(body.get("kv_transfer_params"), "kv_transfer_params")
        payload = {**body, "stream": True}
        phase.kv_in = summarize_kv(params)
        request = self._client.build_request(
            "POST", self._decoders[phase.instance].url + endpoint, json=payload, headers=_headers(request_id)
        )

        phase.t_send = now()
        response = None
        try:
            response = await self._client.send(request, stream=True)
            phase.status = response.status_code
            response.raise_for_status()
            return response
        except (httpx.HTTPError, asyncio.CancelledError) as exc:
            phase.error = "cancelled" if isinstance(exc, asyncio.CancelledError) else str(exc)
            phase.t_done = now()

            if response is not None:
                await response.aclose()
            if isinstance(exc, asyncio.CancelledError):
                raise
            raise WorkerError(phase) from exc

    async def relay(
        self,
        response: httpx.Response,
        phase: WorkerPhase,
        capture: DecodeCapture,
        *,
        require_token_ids: bool = False,
        on_complete: Callable[[], None] | None = None,
    ) -> AsyncGenerator[bytes, None]:
        """Relay vLLM's single-data-line SSE events and close the response.

        Args:
            response: Open worker response from ``open_decode``.
            phase: Timings and outcomes for that response.
            capture: Accumulator for generated output and KV parameters.
            require_token_ids: Require one finished choice with IDs for any output.
            on_complete: Synchronous callback after finalizing the capture and
                timings, before yielding the validated terminal event.

        Yields:
            Validated lines with normalized SSE line endings.

        Raises:
            WorkerError: If an event is malformed or the stream ends without
                a complete terminal event.
        """
        active = False
        data_in_event = False
        worker = self._decoders[phase.instance]

        try:
            lines = _sse_lines(response.aiter_text())
            async for line in lines:
                if not line:
                    data_in_event = False
                elif line.startswith("data:"):
                    if data_in_event:
                        raise ValueError("expected one data line per SSE event")
                    data_in_event = True

                if line == "data: [DONE]":
                    if await anext(lines, None) != "":
                        raise ValueError("decode [DONE] must end with an SSE delimiter")
                    if require_token_ids and capture.finish_reason is None:
                        raise ValueError("agentic decode requires one completed choice before [DONE]")

                    phase.t_done = now()
                    if active:
                        worker.active -= 1
                        active = False
                    if on_complete is not None:
                        on_complete()
                    yield b"data: [DONE]\n"
                    yield b"\n"
                    return

                if line.startswith("data: "):
                    has_token = self._capture_chunk(line[6:], phase, capture, require_token_ids=require_token_ids)
                    if has_token and not active:
                        phase.t_first_chunk = now()
                        worker.active += 1
                        active = True
                elif line.startswith("data:"):
                    raise ValueError("expected an SSE data line with a space after the colon")

                yield (line + "\n").encode()

            phase.error = "decode stream ended without [DONE]"
            raise WorkerError(phase)
        except (asyncio.CancelledError, GeneratorExit):
            if phase.t_done is None:
                phase.error = "cancelled"
            raise
        except ValueError as exc:
            phase.error = f"invalid decode event: {exc}"
            raise WorkerError(phase) from exc
        except httpx.HTTPError as exc:
            phase.error = str(exc)
            raise WorkerError(phase) from exc
        finally:
            if phase.t_done is None:
                phase.t_done = now()
            if active:
                worker.active -= 1

            # HTTPX marks the response closed before awaiting the transport.
            # A later close cannot retry a close interrupted by a disconnect.
            with CancelScope(shield=True):
                await response.aclose()

    def _capture_chunk(self, data: str, phase: WorkerPhase, capture: DecodeCapture, *, require_token_ids: bool) -> bool:
        """Validate one data payload and report whether it contains generated output."""
        chunk = _object(json.loads(data), "decode event")
        if "error" in chunk:
            phase.error = str(chunk["error"])
            raise WorkerError(phase)

        if capture.response_id is None:
            capture.response_id = _text(chunk.get("id"), "id")
            capture.model = _text(chunk.get("model"), "model")
            capture.created = _count(chunk.get("created"), "created")

        has_token = False
        choices = chunk.get("choices", [])
        if not isinstance(choices, list):
            raise ValueError("choices must be a list")
        if require_token_ids and len(choices) > 1:
            raise ValueError("agentic decode allows only one choice per chunk")

        for item in choices:
            choice = _object(item, "choice")
            if require_token_ids:
                # An omitted index denotes the only choice.
                index = choice.get("index", 0)
                if type(index) is not int or index != 0:
                    raise ValueError("agentic decode requires choice index 0")
                if capture.finish_reason is not None:
                    raise ValueError("agentic decode received a choice after its finish reason")

            delta = _optional_object(choice.get("delta"), "choice.delta") or {}
            text = (_text(choice.get("text"), "choice.text") or "") + (
                _text(delta.get("content"), "delta.content") or ""
            )

            token_ids = choice.get("token_ids", delta.get("token_ids"))
            if token_ids is not None:
                if not isinstance(token_ids, list) or any(type(token) is not int or token < 0 for token in token_ids):
                    raise ValueError("choice token IDs must be a list of nonnegative integers")
            if require_token_ids and (text or token_ids) and not choice.get("token_ids"):
                raise ValueError("decode response omitted token IDs for generated output")

            if token_ids:
                capture.token_ids.extend(token_ids)
            if text:
                capture.text_parts.append(text)
            has_token |= bool(text or token_ids)
            if finish_reason := _text(choice.get("finish_reason"), "choice.finish_reason"):
                capture.finish_reason = finish_reason

        if params := _export(chunk.get("kv_transfer_params"), from_prefill=False):
            capture.params = {**params, "remote_host": self._decoders[phase.instance].host}
            capture.t_issued = monotonic()
            phase.kv_out = summarize_kv(capture.params)

        _record_usage(phase, chunk.get("usage"))
        return has_token
