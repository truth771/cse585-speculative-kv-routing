"""Verify the worker client."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

import httpx
import pytest

from bench.client import CounterDelta, PDPair, WorkerClient, WorkerError


def test_counter_delta_reads_prompt_sources_by_label() -> None:
    from analysis.metrics import prom_samples

    before = prom_samples('vllm:prompt_tokens_by_source_total{source="local_compute"} 10\n')
    after = prom_samples(
        'vllm:prompt_tokens_by_source_total{engine="0",source="local_compute"} 30\n'
        'vllm:prompt_tokens_by_source_total{engine="0",source="external_kv_transfer"} 4096\n'
    )

    assert CounterDelta(before, after).sources() == {
        "local_compute": 20.0,
        "local_cache_hit": 0.0,
        "external_kv_transfer": 4096.0,
    }


async def _client(handler: Callable[[httpx.Request], httpx.Response]) -> WorkerClient:
    client = WorkerClient("http://worker.test", "qwen", timeout_s=5)
    await client.aclose()
    client.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


def test_reset_http_error_and_non_success_body_raise() -> None:
    async def check() -> None:
        rejected = await _client(lambda request: httpx.Response(503, text="busy"))
        try:
            with pytest.raises(WorkerError, match="HTTP 503"):
                await rejected.reset_prefix_cache()
        finally:
            await rejected.aclose()

        garbage = await _client(lambda request: httpx.Response(200, text="not-json"))
        try:
            with pytest.raises(WorkerError, match="did not succeed"):
                await garbage.reset_prefix_cache(timeout_s=-1)
        finally:
            await garbage.aclose()

    asyncio.run(check())


def test_completion_http_and_stream_errors_raise() -> None:
    async def check() -> None:
        failed = await _client(lambda request: httpx.Response(500, text="overloaded"))
        try:
            with pytest.raises(WorkerError, match="HTTP 500"):
                await failed.complete([1], 1, stream=False)
        finally:
            await failed.aclose()

        streamed = await _client(lambda request: httpx.Response(200, text='data: {"error":"boom"}\n\n'))
        try:
            with pytest.raises(WorkerError, match="stream error"):
                await streamed.complete([1], 1)
        finally:
            await streamed.aclose()

    asyncio.run(check())


def test_prefill_without_an_export_raises() -> None:
    async def check() -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"choices": [{"token_ids": [1]}], "usage": {}})

        producer = await _client(handler)
        consumer = await _client(handler)
        try:
            with pytest.raises(WorkerError, match="no kv_transfer_params"):
                await PDPair(producer, consumer).p_to_d([1, 2], 1)
        finally:
            await producer.aclose()
            await consumer.aclose()

    asyncio.run(check())
