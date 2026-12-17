"""Verify executor lifecycle and the mock workers' handle enforcement."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Any

import httpx
import pytest

from proxy.executor import DecodeCapture, Executor, WorkerError, WorkerPhase, pull_from_d_params
from tests.support.mock_vllm import MockFabric, MockState, create_app, gen_tokens

pytestmark = pytest.mark.anyio

P_URL = "http://prefill.test:8100"
D_URL = "http://decode.test:8200"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _mock_workers(fabric: MockFabric) -> httpx.MockTransport:
    workers = {
        "prefill.test": httpx.ASGITransport(app=create_app(MockState("P", "producer", fabric=fabric))),
        "decode.test": httpx.ASGITransport(app=create_app(MockState("D", "consumer", fabric=fabric))),
    }

    async def route(request: httpx.Request) -> httpx.Response:
        return await workers[request.url.host].handle_async_request(request)

    return httpx.MockTransport(route)


async def test_prefill_faults_match_once_and_preserve_phase() -> None:
    fabric = MockFabric()
    executor = Executor(P_URL, D_URL, 1, _mock_workers(fabric))
    prompt = [1, 2, 3]
    body = {"model": "qwen", "prompt": prompt}

    def matches(request: dict[str, Any]) -> bool:
        return request["prompt"] == prompt

    try:
        async with asyncio.TaskGroup() as tasks:
            with fabric.gate_next_prefill(matches) as gate:
                fabric.fail_next_prefill(matches, 503)
                await executor.prefill({**body, "prompt": [5]}, None, "nonmatch")
                warmup = tasks.create_task(executor.prefill(body, None, "warmup"))
                await gate.wait_for_arrival()
                assert executor.p_inflight == 1

                with pytest.raises(WorkerError) as failure:
                    await executor.prefill(body, None, "failure")
                assert executor.p_inflight == 1
                phase = failure.value.phase
                assert phase.status == 503
                assert phase.t_send is not None and phase.t_done is not None
                assert phase.error and phase.t_done >= phase.t_send

        _, phase = warmup.result()
        assert phase.status == 200 and executor.p_inflight == 0
        _, phase = await executor.prefill(body, None, "normal")
        assert phase.status == 200
    finally:
        await executor.aclose()


@pytest.mark.parametrize("finish", ["done", "truncated", "cancelled"])
async def test_decode_counter_and_stream_cleanup(finish: str) -> None:
    class _Stream(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
            yield b'data: {"choices":[{"token_ids":[2],"text":"'
            yield b'x"}]}\n\n'
            if finish == "done":
                yield b"data: [DONE]\n\n"

        async def aclose(self) -> None:
            self.closed = True

    stream = _Stream()
    transport = httpx.MockTransport(lambda _: httpx.Response(200, stream=stream))
    executor = Executor(P_URL, D_URL, 1, transport)
    phase = WorkerPhase("D", "generate")
    capture = DecodeCapture()

    try:
        response = await executor.open_decode({}, "request-id", phase)
        async with aclosing(executor.relay(response, phase, capture)) as chunks:
            # The chat role preamble does not count as a generated token.
            assert b'"role"' in await anext(chunks)
            assert executor.b == 0

            assert await anext(chunks) == b"\n"
            assert b'"token_ids":[2]' in await anext(chunks)
            assert executor.b == 1

            if finish == "done":
                assert await anext(chunks) == b"\n"

                assert await anext(chunks) == b"data: [DONE]\n"

                assert executor.b == 0

                assert [chunk async for chunk in chunks] == [b"\n"]

            elif finish == "truncated":
                assert await anext(chunks) == b"\n"

                with pytest.raises(WorkerError, match=r"without \[DONE\]"):
                    await anext(chunks)

        assert executor.b == 0
        assert stream.closed
        assert capture.token_ids == [2]
        assert (phase.error is None) == (finish == "done")
        assert phase.t_send <= phase.t_first_chunk <= phase.t_done
    finally:
        await executor.aclose()


async def test_mock_fabric_rejects_reused_or_expired_decode_handles() -> None:
    now = 0.0
    fabric = MockFabric(handle_ttl_s=1, direct_returns_handle=True, cache_align_tokens=8, clock=lambda: now)
    executor = Executor(P_URL, D_URL, 1, _mock_workers(fabric))
    prompt = list(range(17))
    body = {"model": "qwen", "prompt": prompt, "max_tokens": 2, "return_token_ids": True}

    async def decode_handle(request_id: str) -> dict[str, Any]:
        phase = WorkerPhase("D", "generate")
        capture = DecodeCapture()
        response = await executor.open_decode(body, request_id, phase)
        async for _ in executor.relay(response, phase, capture):
            pass

        assert capture.token_ids == gen_tokens(prompt, 2)
        assert capture.params is not None
        assert capture.params["remote_host"] == "decode.test"
        return capture.params

    try:
        params = pull_from_d_params(await decode_handle("first"))
        modified = {**body, "kv_transfer_params": params}
        _, phase = await executor.prefill(modified, None, "recompute")
        assert phase.cached_tokens == 0
        assert "kv_transfer_params" not in fabric.requests[-1]["body"]
        _, phase = await executor.prefill(body, params, "consume")
        assert phase.cached_tokens == 16

        with pytest.raises(WorkerError) as reused:
            await executor.prefill(body, params, "reused")
        assert reused.value.phase.status == 500

        params = pull_from_d_params(await decode_handle("second"))
        now += 1
        with pytest.raises(WorkerError) as expired:
            await executor.prefill(body, params, "expired")
        assert expired.value.phase.status == 500

        unknown = {**params, "remote_request_id": "absent"}
        with pytest.raises(WorkerError) as missing:
            await executor.prefill(body, unknown, "unknown")
        assert missing.value.phase.status == 500
    finally:
        await executor.aclose()
