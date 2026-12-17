"""Verify the worker protocol and client responses against the pristine proxy."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import itertools
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from common.config import load_config
from proxy.server import create_app
from proxy.upstream import disagg_proxy_multiturn as upstream
from tests.support.mock_vllm import MockFabric, MockState, gen_tokens
from tests.support.mock_vllm import create_app as mock_worker

P_HOST = "prefill.test"
D_HOST = "decode.test"
P_URL = f"http://{P_HOST}:8100"
D_URL = f"http://{D_HOST}:8200"
INITIAL_PROMPT = list(range(128))
TURN_SETTINGS = ((True, 80), (False, 80), (True, 3))


class _WorkerTransport(httpx.AsyncBaseTransport):
    def __init__(
        self, fabric: MockFabric, identity: str, report_decode_coverage: bool, missing_export_turn: int | None
    ) -> None:
        def omit_kv_export(body: dict[str, Any]) -> bool:
            # Match the fallback turn at both workers by its prompt length.
            return missing_export_turn is not None and len(body["prompt"]) == 128 + 100 * missing_export_turn

        self.transports: dict[str, httpx.ASGITransport] = {}

        for i, (host, name, role) in enumerate(((P_HOST, "P", "producer"), (D_HOST, "D", "consumer"))):
            state = MockState(
                name,
                role,
                fabric=fabric,
                engine_id=f"{identity}-{name}",
                side_port=5600 + i,
                report_decode_coverage=report_decode_coverage,
                omit_kv_export=omit_kv_export,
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
    monkeypatch: pytest.MonkeyPatch, report_decode_coverage: bool = True, missing_export_turn: int | None = None
) -> tuple[MockFabric, list[str | dict[str, Any]]]:
    fabric = MockFabric(clock=lambda: 0.0)

    transport = _WorkerTransport(fabric, "reference", report_decode_coverage, missing_export_turn)
    # The reference's internal endpoints are "/completions" and its client base URL ends in "/v1".

    _context = httpx.AsyncClient(base_url=f"{P_URL}/v1", transport=transport)

    _context_2 = httpx.AsyncClient(base_url=f"{D_URL}/v1", transport=transport)

    async with _context as p_client, _context_2 as d_client:
        responses = await _drive(_reference(monkeypatch, p_client, d_client), reference=True)

    return fabric, responses


async def _drive(app: FastAPI, *, reference: bool) -> list[str | dict[str, Any]]:
    responses = []
    prompt = INITIAL_PROMPT
    new_tokens = len(prompt)

    async with httpx.AsyncClient(base_url="http://proxy.test", transport=httpx.ASGITransport(app=app)) as client:
        for turn, (stream, max_tokens) in enumerate(TURN_SETTINGS):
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
    for decode, prefill in zip(fabric.requests[1:-1:2], fabric.requests[2::2], strict=True):
        assert prefill["kv_in"] == {**decode["kv_out"], "remote_host": D_HOST}
        assert prefill["pulled_tokens"] >= 64


@pytest.mark.parametrize("report_decode_coverage", [True, False])
@pytest.mark.parametrize("missing_export_turn", [None, 0, 1], ids=["normal", "no-initial-export", "no-resume-export"])
def test_upstream_offload_parity(
    monkeypatch: pytest.MonkeyPatch, report_decode_coverage: bool, missing_export_turn: int | None
) -> None:
    async def run() -> None:
        reference_fabric, reference_responses = await _reference_case(
            monkeypatch, report_decode_coverage, missing_export_turn
        )

        cfg = load_config(
            overrides=[
                "deployment=pd",
                f"deployments.pd.instances.P.host={P_HOST}",
                f"deployments.pd.instances.D.host={D_HOST}",
                "proxy.policy=upstream_offload",
                "vllm.kv_transfer.kv_connector_extra_config.bidirectional_kv_xfer=true",
            ]
        )

        proxy_fabric = MockFabric(clock=lambda: 0.0)
        proxy = create_app(
            cfg, transport=_WorkerTransport(proxy_fabric, "extended", report_decode_coverage, missing_export_turn)
        )
        async with proxy.router.lifespan_context(proxy):
            proxy_responses = await _drive(proxy, reference=False)

        if missing_export_turn is not None:
            for fabric in (reference_fabric, proxy_fabric):
                p_index = 2 * missing_export_turn
                prefill, decode = fabric.requests[p_index : p_index + 2]

                assert prefill["kv_out"] is None
                assert prefill["kv_in"]["do_remote_decode"] is True
                assert prefill["kv_in"]["do_remote_prefill"] is False
                assert decode["kv_in"] == prefill["kv_in"]
                assert decode["kv_out"] is None
                assert fabric.requests[p_index + 2]["kv_in"]["remote_block_ids"] is None

        assert _normalize(proxy_fabric, proxy_responses) == _normalize(reference_fabric, reference_responses)

    asyncio.run(run())
