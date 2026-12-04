"""Verify the worker protocol and client responses against the pristine proxy."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import itertools
from collections.abc import AsyncIterator
from contextlib import aclosing
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from common.config import load_config
from proxy.executor import DecodeCapture, Executor, WorkerError, WorkerPhase, pull_from_d_params
from proxy.upstream import disagg_proxy_multiturn as upstream
from tests.mock_vllm import MockFabric, MockState, gen_tokens
from tests.mock_vllm import create_app as mock_worker

P_HOST = "prefill.test"
D_HOST = "decode.test"
P_URL = f"http://{P_HOST}:8100"
D_URL = f"http://{D_HOST}:8200"


class _WorkerTransport(httpx.AsyncBaseTransport):
    def __init__(self, fabric: MockFabric, identity: str, report_decode_coverage: bool = True) -> None:
        self.transports = {}
        for i, (host, name, role) in enumerate(((P_HOST, "P", "producer"), (D_HOST, "D", "consumer"))):
            state = MockState(
                name,
                role,
                fabric=fabric,
                engine_id=f"{identity}-{name}",
                side_port=5600 + i,
                report_decode_coverage=report_decode_coverage,
            )
            self.transports[host] = httpx.ASGITransport(app=mock_worker(state))

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await self.transports[request.url.host].handle_async_request(request)


def _reference(monkeypatch: pytest.MonkeyPatch, p_client: httpx.AsyncClient, d_client: httpx.AsyncClient) -> FastAPI:
    # Wire the reference app's state directly to inject the ASGI transport.
    # Its endpoint, cache and worker-call logic remain untouched.
    monkeypatch.setattr(upstream, "kv_cache", upstream.ConversationKVCache(ttl_seconds=450))
    for role, host, port, client in (("prefill", P_HOST, 8100, p_client), ("decode", D_HOST, 8200, d_client)):
        worker = upstream.ServiceClient(client, host, port, 0)
        monkeypatch.setattr(upstream.app.state, f"{role}_clients", [worker], raising=False)
        monkeypatch.setattr(upstream.app.state, f"{role}_iter", itertools.cycle([0]), raising=False)
    return upstream.app


async def _reference_case(
    monkeypatch: pytest.MonkeyPatch, report_decode_coverage: bool = True
) -> tuple[MockFabric, list[str | dict[str, Any]]]:
    fabric = MockFabric(clock=lambda: 0.0)
    transport = _WorkerTransport(fabric, "reference", report_decode_coverage)
    # The reference's internal endpoints are "/completions" and its client base URL ends in "/v1".
    async with (
        httpx.AsyncClient(base_url=f"{P_URL}/v1", transport=transport) as p_client,
        httpx.AsyncClient(base_url=f"{D_URL}/v1", transport=transport) as d_client,
    ):
        responses = await _drive(_reference(monkeypatch, p_client, d_client), reference=True)
    return fabric, responses


async def _drive(app: FastAPI, *, reference: bool) -> list[str | dict[str, Any]]:
    responses = []
    prompt = list(range(128))
    new_tokens = len(prompt)
    async with httpx.AsyncClient(base_url="http://proxy.test", transport=httpx.ASGITransport(app=app)) as client:
        for turn, (stream, max_tokens) in enumerate(((True, 80), (False, 80), (True, 3))):
            meta = {
                "session_id": "parity-session",
                "turn_idx": turn,
                "request_kind": ("initial", "resume", "final")[turn],
                "prompt_len": len(prompt),
                "new_tokens": new_tokens,
                "observations": [],
            }
            metadata = {"conversation_id": meta["session_id"]} if reference else {"agentic": meta}
            response = await client.post(
                "/v1/completions",
                json={
                    "model": "qwen",
                    "prompt": prompt,
                    "max_tokens": max_tokens,
                    "max_completion_tokens": max_tokens,
                    "min_tokens": 2,
                    "temperature": 0,
                    "return_token_ids": True,
                    "stream": stream,
                    "stream_options": {"include_usage": True},
                    **metadata,
                },
            )
            response.raise_for_status()
            responses.append(response.text if stream else response.json())
            append = list(range(200 + turn * 20, 220 + turn * 20))
            prompt = prompt + gen_tokens(prompt, max_tokens) + append
            new_tokens = len(append)
    return responses


def _normalize(
    fabric: MockFabric, responses: list[str | dict[str, Any]]
) -> tuple[list[tuple[str, str, dict[str, Any]]], list[Any]]:
    request_ids = {}
    for rec in fabric.requests:
        rid = rec["request_id"]
        request_ids.setdefault(rid, f"request-{len(request_ids)}")
    ids = {f"cmpl-{rid}": f"cmpl-{label}" for rid, label in request_ids.items()}
    bodies = []
    for rec in fabric.requests:
        body = copy.deepcopy(rec["body"])
        if params := body.get("kv_transfer_params"):
            if params.get("remote_engine_id") is not None:
                # The host, unlike IDs and ports, must match exactly.
                params["remote_engine_id"] = params["remote_engine_id"].rsplit("-", 1)[-1]
                params["remote_request_id"] = request_ids[params["remote_request_id"]]
                params["remote_port"] = "<side-channel>"
        bodies.append((rec["instance"], rec["endpoint"], body))
    normalized_responses = []
    for response in responses:
        if isinstance(response, str):
            for rid, label in ids.items():
                # Preserve raw SSE framing, order and all JSON fields other than IDs.
                response = response.replace(f'"id":"{rid}"', f'"id":"{label}"')
                response = response.replace(
                    f'"remote_request_id":"{rid.removeprefix("cmpl-")}"',
                    f'"remote_request_id":"{label.removeprefix("cmpl-")}"',
                )
            # The final SSE chunk carries the same transport-generated engine ID.
            for rec in fabric.requests:
                params = rec["kv_in"]
                if params and params.get("remote_engine_id") and params["do_remote_decode"]:
                    engine = params["remote_engine_id"]
                    response = response.replace(f'"remote_engine_id":"{engine}"', '"remote_engine_id":"D"')
            normalized_responses.append(response)
        else:
            normalized_responses.append({**response, "id": ids[response["id"]]})
    return bodies, normalized_responses


def test_vendored_proxy_hash() -> None:
    source = Path(upstream.__file__).resolve()
    expected = "d6c1459bd706e9d68c7bd36e53e3b5b11345413db31c8b4d2d5c27532d469c34"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == expected
    assert f"SHA-256: {expected}" in source.with_name("PROVENANCE").read_text()


def test_reference_pulls_decode_handle_on_resume(monkeypatch: pytest.MonkeyPatch) -> None:
    fabric, _ = asyncio.run(_reference_case(monkeypatch))
    assert [r["instance"] for r in fabric.requests] == ["P", "D"] * 3
    for decode, prefill in zip(fabric.requests[1::2], fabric.requests[2::2], strict=False):
        assert prefill["kv_in"]["remote_request_id"] == decode["request_id"]
        assert prefill["pulled_tokens"] >= 64


@pytest.mark.parametrize("report_decode_coverage", [True, False])
def test_upstream_offload_parity(monkeypatch: pytest.MonkeyPatch, report_decode_coverage: bool) -> None:
    from proxy.server import create_app

    async def run() -> None:
        reference_fabric, reference_responses = await _reference_case(monkeypatch, report_decode_coverage)
        cfg = load_config(
            overrides=[
                "deployment=pd",
                f"deployments.pd.instances.P.host={P_HOST}",
                f"deployments.pd.instances.D.host={D_HOST}",
                "proxy.policy=upstream_offload",
            ]
        )
        proxy_fabric = MockFabric(clock=lambda: 0.0)
        proxy = create_app(cfg, transport=_WorkerTransport(proxy_fabric, "extended", report_decode_coverage))
        async with proxy.router.lifespan_context(proxy):
            proxy_responses = await _drive(proxy, reference=False)
        assert _normalize(proxy_fabric, proxy_responses) == _normalize(reference_fabric, reference_responses)

    asyncio.run(run())


def test_prefill_faults_match_once_and_preserve_phase() -> None:
    async def run() -> None:
        fabric = MockFabric()
        executor = Executor(P_URL, D_URL, 1, _WorkerTransport(fabric, "faults"))
        prompt = [1, 2, 3]
        body = {"model": "qwen", "prompt": prompt}
        fabric.delay_next_prefill(lambda req: req["prompt"] == prompt, 0.02)
        fabric.fail_next_prefill(lambda req: req["prompt"] == prompt, 503)
        try:
            await executor.prefill({**body, "prompt": [5]}, None, "nonmatch")
            warmup = asyncio.create_task(executor.prefill(body, None, "warmup"))
            await asyncio.sleep(0)
            assert executor.p_inflight == 1
            with pytest.raises(WorkerError) as failure:
                await executor.prefill(body, None, "failure")
            assert executor.p_inflight == 1
            phase = failure.value.phase
            assert phase.status == 503
            assert phase.error and phase.t_done >= phase.t_send
            _, phase = await warmup
            assert phase.status == 200 and executor.p_inflight == 0
            _, phase = await executor.prefill(body, None, "normal")
            assert phase.status == 200
        finally:
            await executor.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("finish", ["done", "truncated", "cancelled"])
def test_decode_counter_and_stream_cleanup(finish: str) -> None:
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

    async def run() -> None:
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
                if finish != "cancelled":
                    async for chunk in chunks:
                        if chunk == b"data: [DONE]\n":
                            assert executor.b == 0
            assert executor.b == 0
            assert stream.closed
            assert capture.token_ids == [2]
            assert capture.success == (finish == "done")
            assert (phase.error is None) == capture.success
            assert phase.t_send <= phase.t_first_chunk <= phase.t_done
        finally:
            await executor.aclose()

    asyncio.run(run())


def test_mock_fabric_rejects_reused_or_expired_decode_handles() -> None:
    async def run() -> None:
        now = 0.0
        fabric = MockFabric(handle_ttl_s=1, direct_returns_handle=True, cache_align_tokens=8, clock=lambda: now)
        executor = Executor(P_URL, D_URL, 1, _WorkerTransport(fabric, "handles"))
        body = {"model": "qwen", "prompt": list(range(17)), "max_tokens": 2, "return_token_ids": True}

        async def decode_handle(request_id: str) -> dict[str, Any]:
            phase = WorkerPhase("D", "generate")
            capture = DecodeCapture()
            response = await executor.open_decode(body, request_id, phase)
            async for _ in executor.relay(response, phase, capture):
                pass
            assert capture.success
            assert capture.token_ids == gen_tokens(body["prompt"], 2)
            assert capture.params is not None
            assert capture.params["remote_host"] == D_HOST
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

    asyncio.run(run())
