"""Verify that malformed worker responses cannot produce reusable state."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from proxy.executor import DecodeCapture, Executor, WorkerError
from proxy.records import WorkerPhase


@pytest.mark.parametrize(
    "body",
    [
        [],
        {"kv_transfer_params": [1]},
        {"kv_transfer_params": {"unused": True}},
        {"usage": {"prompt_tokens_details": {"cached_tokens": "16"}}},
    ],
)
def test_prefill_reports_malformed_reply_as_worker_failure(body):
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


@pytest.mark.parametrize(
    "data",
    [
        '{"choices":[{"token_ids":["2"]}]}',
        '{"choices":{}}',
        '{"kv_transfer_params":{"remote_num_tokens":-1}}',
        '{"kv_transfer_params":{"remote_num_tokens":999}}',
        '{"usage":{"prompt_tokens_details":[]}}',
    ],
)
def test_bad_sse_data_is_relayed_without_committing_the_capture(data):
    async def run() -> None:
        stream = f"data: {data}\n\ndata: [DONE]\n\n".encode()
        transport = httpx.MockTransport(lambda _: httpx.Response(200, content=stream))
        executor = Executor("http://p", "http://d", 1, transport)
        phase = WorkerPhase("D", "decode")
        capture = DecodeCapture()
        try:
            response = await executor.open_decode({"prompt": [1]}, "test", phase)
            relayed = b"".join([chunk async for chunk in executor.relay(response, phase, capture)])
            assert relayed == stream
            assert not capture.success
            assert phase.error.startswith("invalid decode event:")
            assert response.is_closed and executor.b == 0
        finally:
            await executor.aclose()

    asyncio.run(run())


def test_terminal_marker_does_not_wait_for_worker_eof() -> None:
    class OpenStream(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            yield b'data: {"choices":[{"token_ids":[2]}]}\n\ndata: [DONE]\n\n'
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
                async for line in executor.relay(response, phase, capture):
                    if line == b"data: [DONE]\n":
                        assert capture.success
            assert stream.closed and executor.b == 0
        finally:
            await executor.aclose()

    asyncio.run(run())
