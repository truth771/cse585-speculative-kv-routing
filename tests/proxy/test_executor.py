"""Verify that malformed worker responses cannot produce reusable state."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

import httpx
import pytest

from proxy.executor import DecodeCapture, Executor, WorkerError
from proxy.records import WorkerPhase

P_EXPORT = {
    "do_remote_prefill": True,
    "do_remote_decode": False,
    "remote_engine_id": "P",
    "remote_request_id": "worker-request",
    "remote_block_ids": [[0, 1], []],
    "remote_port": 5600,
}

D_EXPORT = {**P_EXPORT, "do_remote_prefill": False, "do_remote_decode": True, "remote_engine_id": "D"}


@pytest.mark.parametrize(
    "body",
    [
        [],
        {"kv_transfer_params": [1]},
        {"kv_transfer_params": {"unused": True}},
        {"usage": {"prompt_tokens_details": {"cached_tokens": "16"}}},
    ],
)
def test_prefill_reports_malformed_reply_as_worker_failure(body: object) -> None:
    async def run() -> None:
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json=body))
        executor = Executor("http://p", "http://d", 1, transport)
        try:
            with pytest.raises(WorkerError) as failure:
                await executor.prefill({"prompt": [1]}, None, "test")
            assert failure.value.phase.error
            assert failure.value.phase.status == 200

            assert executor.p_inflight == 0
        finally:
            await executor.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("do_remote_prefill", 1),
        ("do_remote_decode", True),
        ("remote_request_id", ""),
        ("remote_port", None),
        ("remote_port", True),
        ("remote_port", "5600"),
        ("remote_port", 0),
        ("remote_port", 65536),
        ("remote_block_ids", [1, [2]]),
        ("remote_block_ids", [[-1]]),
        ("remote_block_ids", [[True]]),
        ("remote_block_ids", ["1"]),
        ("remote_num_tokens", -1),
    ],
)
def test_prefill_rejects_malformed_exports_even_when_absence_is_allowed(field: str, value: object) -> None:
    async def run() -> None:
        body = {"kv_transfer_params": {**P_EXPORT, field: value}}
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json=body))
        executor = Executor("http://p", "http://d", 1, transport)
        try:
            with pytest.raises(WorkerError) as failure:
                await executor.prefill({"prompt": [1]}, None, "completion")
            assert failure.value.phase.kv_out is None
            assert failure.value.phase.t_done is not None

            assert executor.p_inflight == 0
        finally:
            await executor.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("blocks", [[0, 1], [[0, 1], []], [[], []], []])
def test_prefill_preserves_block_layout_without_coverage(blocks: list[int] | list[list[int]]) -> None:
    async def run() -> None:
        body = {"kv_transfer_params": {**P_EXPORT, "remote_block_ids": blocks}}
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json=body))
        executor = Executor("http://p", "http://d", 1, transport)
        try:
            response, phase = await executor.prefill({"prompt": [1]}, None, "completion", require_export=True)
            assert response == body
            assert phase.kv_out is not None

            assert phase.kv_out["remote_num_tokens"] is None
        finally:
            await executor.aclose()

    asyncio.run(run())


def test_prefill_requires_export_only_for_a_decode_handoff() -> None:
    async def run() -> None:
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json={}))
        executor = Executor("http://p", "http://d", 1, transport)
        try:
            await executor.prefill({"prompt": [1]}, None, "warmup")
            with pytest.raises(WorkerError, match="did not export KV"):
                await executor.prefill({"prompt": [1]}, None, "completion", require_export=True)
        finally:
            await executor.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("params", [False, [1]])
def test_decode_rejects_non_object_transfer_params_before_dispatch(params: object) -> None:
    async def run() -> None:
        transport = httpx.MockTransport(lambda _: pytest.fail("invalid transfer parameters must not reach D"))
        executor = Executor("http://p", "http://d", 1, transport)
        try:
            phase = WorkerPhase("D", "decode")
            with pytest.raises(ValueError, match="kv_transfer_params must be a JSON object"):
                await executor.open_decode({"kv_transfer_params": params}, "test", phase)
        finally:
            await executor.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    "data",
    [
        {"choices": [{"token_ids": ["2"]}]},
        {"choices": {}},
        {"usage": {"prompt_tokens_details": []}},
        {"kv_transfer_params": P_EXPORT},
        {"kv_transfer_params": {**D_EXPORT, "remote_num_tokens": -1}},
        {"kv_transfer_params": {**D_EXPORT, "remote_port": "5600"}},
        {"kv_transfer_params": {**D_EXPORT, "remote_block_ids": [1, [2]]}},
    ],
)
def test_bad_sse_data_is_not_relayed_or_committed(data: dict[str, object]) -> None:
    async def run() -> None:
        stream = f"data: {json.dumps(data)}\n\ndata: [DONE]\n\n".encode()
        transport = httpx.MockTransport(lambda _: httpx.Response(200, content=stream))
        executor = Executor("http://p", "http://d", 1, transport)
        phase = WorkerPhase("D", "decode")
        capture = DecodeCapture()

        def unexpected_commit() -> None:
            pytest.fail("invalid worker data must not trigger the completion callback")

        try:
            response = await executor.open_decode({"prompt": [1]}, "test", phase)
            relay = executor.relay(response, phase, capture, on_complete=unexpected_commit)
            with pytest.raises(WorkerError, match="invalid decode event:") as failure:
                await anext(relay)

            assert failure.value.phase is phase
            assert capture.params is None
            assert response.is_closed and executor.b == 0
        finally:
            await executor.aclose()

    asyncio.run(run())


def test_decode_accepts_missing_coverage_and_overrides_worker_host() -> None:
    async def run() -> None:
        export = {**D_EXPORT, "remote_host": "localhost"}
        stream = f"data: {json.dumps({'kv_transfer_params': export})}\n\ndata: [DONE]\n\n".encode()
        transport = httpx.MockTransport(lambda _: httpx.Response(200, content=stream))
        executor = Executor("http://p", "http://d.host", 1, transport)
        phase = WorkerPhase("D", "decode")
        capture = DecodeCapture()

        try:
            response = await executor.open_decode({}, "test", phase)
            assert b"".join([chunk async for chunk in executor.relay(response, phase, capture)]) == stream
            assert capture.params == {**export, "remote_host": "d.host"}
        finally:
            await executor.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("line_end", [b"\n", b"\r\n", b"\r"], ids=["LF", "CRLF", "CR"])
def test_terminal_marker_does_not_wait_for_worker_eof(line_end: bytes) -> None:
    event = b'data: {"choices":[{"token_ids":[2]}]}\n\ndata: [DONE]\n\n'

    class OpenStream(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self) -> AsyncIterator[bytes]:
            for byte in event.replace(b"\n", line_end):
                yield bytes([byte])
            await asyncio.Event().wait()

        async def aclose(self) -> None:
            self.closed = True

    async def run() -> None:
        stream = OpenStream()
        executor = Executor(
            "http://p", "http://d", 1, httpx.MockTransport(lambda _: httpx.Response(200, stream=stream))
        )
        phase = WorkerPhase("D", "decode")
        capture = DecodeCapture()

        try:
            response = await executor.open_decode({"prompt": [1]}, "test", phase)
            async with asyncio.timeout(1):
                assert b"".join([line async for line in executor.relay(response, phase, capture)]) == event

            assert stream.closed and executor.b == 0
        finally:
            await executor.aclose()

    asyncio.run(run())
