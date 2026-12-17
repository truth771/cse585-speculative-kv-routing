"""Verify proxy failure reporting and resource cleanup at the ASGI boundary."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from starlette.types import Message, Scope

from common.config import REPO_ROOT, ROUTE_HEADER
from common.util import read_jsonl
from proxy import executor, server
from proxy.predictor import TurnContext
from proxy.predictors import make_predictor
from proxy.predictors.base import LabeledTurn
from proxy.records import Load
from replayer.replay import CompletionClient, ReplayOptions, RequestFailed
from tests.support.config import ConfigFactory

pytestmark = pytest.mark.anyio

TOKEN = b'data: {"choices":[{"text":"x","token_ids":[2]}]}\n\n'
FINISH = b'data: {"choices":[{"index":0,"text":"","finish_reason":"stop"}]}\n\n'
USAGE = b'data: {"choices":[],"usage":{"prompt_tokens":1}}\n\n'
DONE = b"data: [DONE]\n\n"

P_EXPORT = {
    "do_remote_prefill": True,
    "do_remote_decode": False,
    "remote_engine_id": "P",
    "remote_request_id": "prefill",
    "remote_block_ids": [[0]],
    "remote_port": 5600,
}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _meta(session_id: str = "test") -> dict[str, Any]:
    return {
        "session_id": session_id,
        "turn_idx": 0,
        "request_kind": "initial",
        "prompt_len": 1,
        "new_tokens": 1,
    }


def _initial(session_id: str = "test") -> dict[str, Any]:
    return {"model": "qwen", "prompt": [1], "return_token_ids": True, "stream": True, "agentic": _meta(session_id)}


async def test_one_prefill_and_three_decoders_keep_session_affinity(cfg_factory: ConfigFactory) -> None:
    cfg = cfg_factory("pd", {"P": 8100, "D": 8200}, policy="upstream_offload")
    cfg["vllm"]["kv_transfer"]["kv_connector_extra_config"]["bidirectional_kv_xfer"] = True
    instances = cfg["deployments"]["pd"]["instances"]
    instances["D"]["host"] = "decoder-one"
    instances["D2"] = {**instances["D"], "port": 8201, "host": "decoder-two"}
    instances["D3"] = {**instances["D"], "port": 8202, "host": "decoder-three"}

    ports = []
    pulls = []

    def workers(request: httpx.Request) -> httpx.Response:
        ports.append(request.url.port)
        if request.url.port == 8100:
            params = json.loads(request.content)["kv_transfer_params"]
            if params["remote_engine_id"]:
                pulls.append((params["remote_engine_id"], params["remote_host"]))
            return httpx.Response(200, json={"kv_transfer_params": P_EXPORT})

        handle = {
            **P_EXPORT,
            "do_remote_prefill": False,
            "do_remote_decode": True,
            "remote_engine_id": str(request.url.port),
            "remote_num_tokens": 2,
        }
        tail = {"choices": [{"finish_reason": "stop"}], "kv_transfer_params": handle}

        return httpx.Response(200, content=TOKEN + f"data: {json.dumps(tail)}\n\n".encode() + DONE)

    app = server.create_app(cfg, transport=httpx.MockTransport(workers))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client:
            for sid in ("a", "b", "c"):
                assert (await client.post("/v1/completions", json=_initial(sid))).status_code == 200
            for sid in ("c", "a", "b"):
                body = _initial(sid)
                body["prompt"] = [1, 2, 3]

                body["agentic"].update(turn_idx=1, prompt_len=3, request_kind="resume")
                response = await client.post("/v1/completions", json=body)
                assert response.status_code == 200, response.text
                assert "[DONE]" in response.text

    assert ports == [8100, 8200, 8100, 8201, 8100, 8202, 8100, 8202, 8100, 8200, 8100, 8201]
    assert pulls == [("8202", "decoder-three"), ("8200", "decoder-one"), ("8201", "decoder-two")]


async def test_new_sessions_go_to_the_decoder_holding_the_least_context(cfg_factory: ConfigFactory) -> None:
    cfg = cfg_factory("pd", {"P": 8100, "D": 8200}, policy="upstream_offload")
    instances = cfg["deployments"]["pd"]["instances"]
    instances["D2"] = {**instances["D"], "port": 8201}
    instances["D3"] = {**instances["D"], "port": 8202}

    decode_ports = []

    def workers(request: httpx.Request) -> httpx.Response:
        if request.url.port == 8100:
            return httpx.Response(200, json={"kv_transfer_params": P_EXPORT})
        decode_ports.append(request.url.port)
        return httpx.Response(200, content=TOKEN + FINISH + DONE)

    def initial(sid: str, tokens: int) -> dict[str, Any]:
        body = _initial(sid)
        body["prompt"] = [1] * tokens
        body["agentic"].update(prompt_len=tokens, new_tokens=tokens)
        return body

    app = server.create_app(cfg, transport=httpx.MockTransport(workers))

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client:
            # A long session fills D; short sessions spread over D2 and D3 until they outweigh it.

            for sid, tokens in (("long", 100), ("s1", 40), ("s2", 40), ("s3", 40), ("s4", 40)):
                assert (await client.post("/v1/completions", json=initial(sid, tokens))).status_code == 200
            # An ended session stops counting toward its decoder.

            assert (
                await client.post("/agentic/session_end", json={"session_id": "long", "status": "ok"})
            ).status_code == 200

            assert (await client.post("/v1/completions", json=initial("after", 10))).status_code == 200

    assert decode_ports == [8200, 8201, 8202, 8201, 8202, 8200]


class _TrackingTransport(httpx.MockTransport):
    closed = False

    async def aclose(self) -> None:
        self.closed = True
        await super().aclose()


@pytest.mark.parametrize(
    ("stream", "error"),
    [
        (TOKEN, "ended without"),
        (DONE, "requires one completed choice"),
        (TOKEN + FINISH + DONE.rstrip(b"\n"), "ended without"),
        (TOKEN + FINISH + DONE[:-1], "must end with an SSE delimiter"),
        (TOKEN + FINISH + "data: [DONE]\u2028\u2028".encode(), "ended without"),
        (TOKEN + FINISH[:-1] + DONE, "one data line per SSE event"),
        (USAGE + DONE, "requires one completed choice"),
        (TOKEN + DONE, "requires one completed choice"),
        (TOKEN + b'data: {"choices":[{"index":0},{"index":1}]}\n\n' + FINISH + DONE, "one choice per chunk"),
        (TOKEN + b'data: {"choices":[{"index":1,"finish_reason":"stop"}]}\n\n' + DONE, "choice index 0"),
        (TOKEN + FINISH + TOKEN + DONE, "after its finish reason"),
        (TOKEN + FINISH + FINISH + DONE, "after its finish reason"),
        (TOKEN + b"data: [BROKEN]\n\n" + DONE, "invalid decode event"),
        (TOKEN + b"data:[DONE]\n\n", "invalid decode event"),
        (TOKEN + b"data: {incomplete\n\n" + DONE, "invalid decode event"),
        (TOKEN + b'data: {"choices":[{"token_ids":[-1]}]}\n\n' + DONE, "nonnegative integers"),
        (TOKEN + b'data: {"choices":[{"text":"y"}]}\n\n' + DONE, "omitted token IDs"),
        (TOKEN + b'data: {"choices":[{"text":"y","token_ids":[]}]}\n\n' + DONE, "omitted token IDs"),
        (TOKEN + b'data: {"choices":[{"delta":{"token_ids":[3]}}]}\n\n' + DONE, "omitted token IDs"),
        (TOKEN + b'data: {"error":"worker failed","choices":[]}\n\n' + DONE, "worker failed"),
    ],
)
async def test_existing_replayer_raises_request_failed_for_unsuccessful_stream(
    cfg_factory: ConfigFactory, tmp_path: Path, stream: bytes, error: str
) -> None:
    cfg = cfg_factory("pd", {"P": 8100, "D": 8200}, policy="upstream_offload")

    def workers(request: httpx.Request) -> httpx.Response:
        if request.url.port == 8100:
            return httpx.Response(200, json={"kv_transfer_params": P_EXPORT})
        return httpx.Response(200, content=stream)

    path = tmp_path / "decisions.jsonl"

    app = server.create_app(cfg, path, transport=httpx.MockTransport(workers))

    replay = CompletionClient(ReplayOptions.from_config(cfg, "test"))

    await replay.http.aclose()

    replay.http = httpx.AsyncClient(base_url="http://proxy", transport=httpx.ASGITransport(app=app))

    try:
        async with app.router.lifespan_context(app):
            with pytest.raises(RequestFailed, match=f"stream error: .*{error}"):
                await replay.generate([1], 2, _meta(), 0, None)

            response = await replay.http.post("/v1/completions", json=_initial("raw"))
            if stream.startswith(TOKEN):
                assert response.content.startswith(TOKEN)
            assert DONE not in response.content
            assert error in json.loads(response.content.splitlines()[-2][6:])["error"]

            nonstream = await replay.http.post("/v1/completions", json={**_initial("json"), "stream": False})
            assert nonstream.status_code == 502 and error in nonstream.json()["error"]
    finally:
        await replay.close()

    requests = [row for row in read_jsonl(path) if row["event"] == "request"]
    assert len(requests) == 3
    for row in requests:
        assert error in row["error"] and error in row["phases"][-1]["error"]
        assert row["t_done"] is not None


@pytest.mark.parametrize(
    ("policy", "agentic", "output", "expected_ids"),
    [
        ("decode_inline", True, TOKEN, [2]),
        ("decode_inline", True, b"", []),
        ("decode_inline", False, TOKEN, None),
        ("upstream_offload", True, TOKEN, None),
    ],
)
async def test_completed_choice_accepts_usage_chunk_and_returns_ids_only_for_agentic_nonlegacy_json(
    cfg_factory: ConfigFactory, policy: str, agentic: bool, output: bytes, expected_ids: list[int] | None
) -> None:
    cfg = cfg_factory("pd", {"P": 8100, "D": 8200}, policy=policy)
    stream = output + FINISH + USAGE + DONE

    def workers(request: httpx.Request) -> httpx.Response:
        if request.url.port == 8100:
            return httpx.Response(200, json={"kv_transfer_params": P_EXPORT})
        return httpx.Response(200, content=stream)

    app = server.create_app(cfg, transport=httpx.MockTransport(workers))
    body = _initial()
    if not agentic:
        body.pop("agentic")

    _context = app.router.lifespan_context(app)

    _context_2 = httpx.AsyncClient(base_url="http://proxy", transport=httpx.ASGITransport(app=app))

    async with _context, _context_2 as client:
        response = await client.post("/v1/completions", json=body)
        assert response.content == stream
        if agentic:
            body["agentic"] = _meta("json")

        response = await client.post("/v1/completions", json={**body, "stream": False})
        assert response.status_code == 200

        [choice] = response.json()["choices"]
        expected_choice = {"index": 0, "text": "x" if output else "", "logprobs": None, "finish_reason": "stop"}
        if expected_ids is not None:
            expected_choice["token_ids"] = expected_ids
        assert choice == expected_choice

        if expected_ids is not None:
            prompt = [*body["prompt"], *choice["token_ids"], 42]
            meta = {**body["agentic"], "turn_idx": 1, "request_kind": "final", "prompt_len": len(prompt)}
            resumed = await client.post("/v1/completions", json={**body, "prompt": prompt, "agentic": meta})

            assert resumed.status_code == 200
            assert resumed.headers[ROUTE_HEADER] == "D"


@pytest.mark.parametrize("stream", [DONE, b'data: {"choices":[{},{}]}\n\n' + DONE, FINISH + DONE[:-1]])
async def test_invalid_decode_does_not_commit_a_reusable_prefix(cfg_factory: ConfigFactory, stream: bytes) -> None:
    cfg = cfg_factory("pd", {"P": 8100, "D": 8200}, policy="decode_inline")

    def workers(request: httpx.Request) -> httpx.Response:
        if request.url.port == 8100:
            return httpx.Response(200, json={"kv_transfer_params": P_EXPORT})
        output = stream if json.loads(request.content)["prompt"] == [1] else FINISH + DONE
        return httpx.Response(200, content=output)

    app = server.create_app(cfg, transport=httpx.MockTransport(workers))

    _context_3 = app.router.lifespan_context(app)

    _context_4 = httpx.AsyncClient(base_url="http://proxy", transport=httpx.ASGITransport(app=app))

    async with _context_3, _context_4 as client:
        response = await client.post("/v1/completions", json=_initial())
        assert b'"error"' in response.content

        body = _initial()
        meta = {**body["agentic"], "turn_idx": 1, "request_kind": "final", "prompt_len": 2}
        resumed = await client.post("/v1/completions", json={**body, "prompt": [1, 42], "agentic": meta})

        assert resumed.content == FINISH + DONE
        assert resumed.headers[ROUTE_HEADER] == "P>D"


@pytest.mark.parametrize(
    ("predictor_name", "pretrained"),
    [("session_markov", False), ("session_markov", True), ("baseline_empirical", True)],
)
async def test_predictive_balances_sessions_and_uses_the_assigned_decoder_load(
    cfg_factory: ConfigFactory, tmp_path: Path, predictor_name: str, pretrained: bool
) -> None:
    cfg = cfg_factory("pd", {"P": 8100, "D": 8200}, policy="predictive")
    instances = cfg["deployments"]["pd"]["instances"]
    instances["D2"] = {**instances["D"], "port": 8201}
    instances["D3"] = {**instances["D"], "port": 8202}
    thresholds = tmp_path / "thresholds.yaml"
    base = (REPO_ROOT / "tests/fixtures/staging_thresholds.yaml").read_text(encoding="utf-8")

    thresholds.write_text(base + "  - {b: 1, l_star_tokens: [16, 26], c_w_x: 0.2, c_w_rc: 0.3}\n", encoding="utf-8")
    cfg["cost"]["thresholds_file"] = str(thresholds)
    cfg["predictor"]["name"] = predictor_name
    if pretrained:
        predictor = make_predictor(predictor_name, min_history=0)
        predictor.fit_offline([LabeledTurn(TurnContext("training", 0, "test", ("search",)), 32, 2.0)])
        checkpoint = tmp_path / "predictor.npz"

        predictor.save_checkpoint(checkpoint)
        cfg["predictor"]["checkpoint_file"] = str(checkpoint)
        cfg["predictor"]["min_history"] = 0

    decoding = asyncio.Event()
    release = asyncio.Event()

    class HeldDecode(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield TOKEN
            decoding.set()
            await release.wait()
            yield FINISH + DONE

    def workers(request: httpx.Request) -> httpx.Response:
        if request.url.port == 8100:
            return httpx.Response(200, json={"kv_transfer_params": P_EXPORT})
        if json.loads(request.content)["prompt"] == "holds decode load":
            assert request.url.port == 8201
            return httpx.Response(200, stream=HeldDecode())
        return httpx.Response(200, content=TOKEN + FINISH + DONE)

    path = tmp_path / "proxy.jsonl"
    app = server.create_app(cfg, path, transport=httpx.MockTransport(workers))

    _context_5 = app.router.lifespan_context(app)

    _context_6 = httpx.AsyncClient(base_url="http://proxy", transport=httpx.ASGITransport(app=app))

    _context_7 = asyncio.timeout(2)

    _context_8 = asyncio.TaskGroup()

    async with _context_5, _context_6 as client, _context_7, _context_8 as tasks:
        assert (await client.post("/v1/completions", json=_initial("first"))).content == TOKEN + FINISH + DONE
        other = tasks.create_task(client.post("/v1/completions", json={"prompt": "holds decode load", "stream": True}))

        await decoding.wait()

        initial = _initial()
        assert (await client.post("/v1/completions", json=initial)).content == TOKEN + FINISH + DONE
        assert (await client.post("/v1/completions", json=_initial("third"))).content == TOKEN + FINISH + DONE

        tool = {"kind": "tool", "name": "search"}
        response = await client.post(
            "/agentic/tool_call",
            json={"session_id": "test", "turn_idx": 0, "prefix_len": 2, "tool_calls": [tool]},
        )
        assert response.status_code == 200

        release.set()
        assert (await other).content == TOKEN + FINISH + DONE

        # The replay append includes a template token beyond the tool output.
        append = [42] * (32 if pretrained else 1)
        prompt = [1, 2] + append

        meta = {
            **initial["agentic"],
            "turn_idx": 1,
            "request_kind": "resume",
            "prompt_len": len(prompt),
            "new_tokens": len(append),
            "observations": [{**tool, "output_len_tokens": len(append) - 1}],
        }

        response = await client.post("/v1/completions", json={**initial, "prompt": prompt, "agentic": meta})
        assert response.content == TOKEN + FINISH + DONE
        assert response.headers[ROUTE_HEADER] == ("Pstaged>D" if pretrained else "D")

    rows = list(read_jsonl(path))
    initial_decoders = {
        row["session_id"]: row["decode_worker"] for row in rows if row["event"] == "request" and row["turn_idx"] == 0
    }
    assert initial_decoders == {"first": "D", "test": "D2", "third": "D3"}
    [decision] = [row for row in rows if row["event"] == "tool_call"]
    [resume] = [row for row in rows if row["event"] == "request" and row["turn_idx"] == 1]
    [update] = [row for row in rows if row["event"] == "predictor_update"]

    assert update["append_tokens"] == resume["n"] == len(append)

    assert (decision["decode_worker"], decision["b"], decision["l_star_0"]) == ("D2", 1, 16)
    assert decision["reason"] == ("staged" if pretrained else "cold_start")
    assert (resume["decode_worker"], resume["b"], resume["l_star_0"]) == ("D2", 0, 8)
    assert resume["phases"][-1]["instance"] == "D2"
    [staging] = [row for row in rows if row["event"] == "staging"]
    assert staging["final_state"] == ("USED" if pretrained else "SKIPPED")


@pytest.mark.parametrize("truncate_tokens", [1, -1])
async def test_prompt_truncation_is_rejected_only_for_agentic_requests(
    cfg_factory: ConfigFactory, truncate_tokens: int
) -> None:
    cfg = cfg_factory("pd", {"P": 8100, "D": 8200})
    payloads = []

    def workers(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        if request.url.port == 8100:
            return httpx.Response(200, json={"kv_transfer_params": P_EXPORT})
        return httpx.Response(200, content=TOKEN + FINISH + DONE)

    app = server.create_app(cfg, transport=httpx.MockTransport(workers))
    body = {**_initial(), "truncate_prompt_tokens": truncate_tokens}

    _context_9 = app.router.lifespan_context(app)

    _context_10 = httpx.AsyncClient(base_url="http://proxy", transport=httpx.ASGITransport(app=app))

    async with _context_9, _context_10 as client:
        response = await client.post("/v1/completions", json=body)
        assert response.status_code == 400

        assert "truncate_prompt_tokens" in response.json()["error"]
        assert not payloads

        body.pop("agentic")
        response = await client.post("/v1/completions", json=body)
        assert response.content == TOKEN + FINISH + DONE
        assert [payload["truncate_prompt_tokens"] for payload in payloads] == [truncate_tokens] * 2


async def test_client_disconnect_during_worker_read_shields_transport_close(
    cfg_factory: ConfigFactory, tmp_path: Path
) -> None:
    class OpenStream(httpx.AsyncByteStream):
        read_pending = asyncio.Event()
        close_calls = 0
        closed = False

        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield TOKEN
            self.read_pending.set()
            await asyncio.Event().wait()

        async def aclose(self) -> None:
            self.close_calls += 1
            await asyncio.sleep(0)
            self.closed = True

    stream = OpenStream()
    cfg = cfg_factory("pd", {"P": 8100, "D": 8200}, policy="upstream_offload")

    def workers(request: httpx.Request) -> httpx.Response:
        if request.url.port == 8100:
            return httpx.Response(200, json={"kv_transfer_params": P_EXPORT})
        return httpx.Response(200, stream=stream)

    path = tmp_path / "decisions.jsonl"
    app = server.create_app(cfg, path, transport=httpx.MockTransport(workers))
    request_sent = False
    sent: list[Message] = []

    async def receive() -> Message:
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": json.dumps(_initial()).encode()}
        await stream.read_pending.wait()
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        sent.append(message)

    scope: Scope = {
        "type": "http",
        "asgi": {"spec_version": "2.3"},
        "method": "POST",
        "path": "/v1/completions",
        "headers": [(b"content-type", b"application/json")],
        "query_string": b"",
    }

    async with app.router.lifespan_context(app), asyncio.timeout(2):
        await app(scope, receive, send)
        assert stream.closed and stream.close_calls == 1

    assert b"".join(msg.get("body", b"") for msg in sent) == TOKEN
    [request] = [row for row in read_jsonl(path) if row["event"] == "request"]
    decode = request["phases"][-1]
    assert request["error"] and request["t_done"] is not None
    assert decode["error"] == "cancelled" and decode["t_done"] is not None


async def test_worker_disconnect_after_valid_text_emits_framed_error_and_closes_response(
    cfg_factory: ConfigFactory,
) -> None:
    class BrokenStream(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'data: {"choices":[{"text":"non-agentic text"}]}\n'
            raise httpx.ReadError("worker disconnected")

        async def aclose(self) -> None:
            self.closed = True

    stream = BrokenStream()
    cfg = cfg_factory("pd", {"P": 8100, "D": 8200}, policy="upstream_offload")

    def workers(request: httpx.Request) -> httpx.Response:
        if request.url.port == 8100:
            return httpx.Response(200, json={"kv_transfer_params": P_EXPORT})
        return httpx.Response(200, stream=stream)

    app = server.create_app(cfg, transport=httpx.MockTransport(workers))

    _context_11 = app.router.lifespan_context(app)

    _context_12 = httpx.AsyncClient(base_url="http://proxy", transport=httpx.ASGITransport(app=app))

    async with _context_11, _context_12 as client:
        response = await client.post("/v1/completions", json={"model": "qwen", "prompt": "hello", "stream": True})

    assert response.content == (
        b'data: {"choices":[{"text":"non-agentic text"}]}\n\ndata: {"error": "worker disconnected"}\n\n'
    )
    assert stream.closed


@pytest.mark.parametrize(
    ("policy", "export", "expected_status"),
    [
        ("upstream_offload", None, 200),
        ("upstream_offload", {}, 200),
        ("upstream_offload", {**P_EXPORT, "remote_port": None}, 502),
        ("decode_inline", None, 502),
    ],
)
async def test_prefill_handoff_distinguishes_absence_from_malformed_export(
    cfg_factory: ConfigFactory, policy: str, export: dict[str, Any] | None, expected_status: int
) -> None:
    cfg = cfg_factory("pd", {"P": 8100, "D": 8200}, policy=policy)
    calls = []

    def workers(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        if request.url.port == 8100:
            return httpx.Response(200, json={"kv_transfer_params": export})
        return httpx.Response(200, content=TOKEN + FINISH + DONE)

    app = server.create_app(cfg, transport=httpx.MockTransport(workers))

    _context_13 = app.router.lifespan_context(app)

    _context_14 = httpx.AsyncClient(base_url="http://proxy", transport=httpx.ASGITransport(app=app))

    async with _context_13, _context_14 as client:
        response = await client.post("/v1/completions", json=_initial())

    assert response.status_code == expected_status
    if expected_status == 200:
        assert calls[1]["kv_transfer_params"] == calls[0]["kv_transfer_params"]
        assert response.content == TOKEN + FINISH + DONE
    else:
        assert len(calls) == 1


async def test_log_open_failure_closes_worker_transport(cfg_factory: ConfigFactory, tmp_path: Path) -> None:
    cfg = cfg_factory("pd", {"P": 8100, "D": 8200}, policy="upstream_offload")
    transport = _TrackingTransport(lambda _: pytest.fail("worker contacted during startup"))
    app = server.create_app(cfg, tmp_path, transport=transport)

    with pytest.raises(IsADirectoryError):
        async with app.router.lifespan_context(app):
            pytest.fail("lifespan started with a directory as its log file")
    assert transport.closed


async def test_sampler_failure_drains_unicode_warmup_before_closing(
    cfg_factory: ConfigFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = cfg_factory("pd", {"P": 8100, "D": 8200}, policy="stage_always")
    cfg["cost"]["thresholds_file"] = str(REPO_ROOT / "tests/fixtures/staging_thresholds.yaml")
    cfg["staging"]["mode"] = "recompute"
    cfg["proxy"]["load_log_s"] = 0.001

    sampled = asyncio.Event()
    warmup_sent = asyncio.Event()
    draining = asyncio.Event()
    release = asyncio.Event()
    warmup_ids: list[str] = []

    write = server.DecisionLog.write
    close_log = server.DecisionLog.close
    drain = server.StagingManager.aclose
    log_closed = False

    def fail_sampler(log: server.DecisionLog, record: Any, session_id: str | None = None) -> None:
        if isinstance(record, Load):
            sampled.set()
            raise OSError("load sampler failed")
        write(log, record, session_id)

    def mark_log_closed(log: server.DecisionLog) -> None:
        nonlocal log_closed
        log_closed = True
        close_log(log)

    async def mark_draining(manager: server.StagingManager) -> None:
        draining.set()
        await drain(manager)

    monkeypatch.setattr(server.DecisionLog, "write", fail_sampler)
    monkeypatch.setattr(server.DecisionLog, "close", mark_log_closed)
    monkeypatch.setattr(server.StagingManager, "aclose", mark_draining)

    async def workers(request: httpx.Request) -> httpx.Response:
        if request.url.port == 8200:
            return httpx.Response(200, content=TOKEN + FINISH + DONE)
        if json.loads(request.content)["prompt"] == [1, 2]:
            warmup_ids.append(request.headers["X-Request-Id"])
            warmup_sent.set()
            await release.wait()
            assert not transport.closed and not log_closed
            return httpx.Response(200, json={})

        return httpx.Response(200, json={"kv_transfer_params": P_EXPORT})

    path = tmp_path / "decisions.jsonl"
    transport = _TrackingTransport(workers)
    app = server.create_app(cfg, path, transport=transport)
    sid = "会話-🧪"

    async def run_lifespan() -> None:

        _context_21 = app.router.lifespan_context(app)

        _context_22 = httpx.AsyncClient(base_url="http://proxy", transport=httpx.ASGITransport(app=app))

        async with _context_21, _context_22 as client:
            assert (await client.post("/v1/completions", json=_initial(sid))).content == TOKEN + FINISH + DONE

            response = await client.post(
                "/agentic/tool_call",
                json={
                    "session_id": sid,
                    "turn_idx": 0,
                    "prefix_len": 2,
                    "tool_calls": [{"kind": "tool", "name": "search"}],
                },
            )

            assert response.status_code == 200
            await warmup_sent.wait()
            await sampled.wait()

    async def release_during_drain() -> None:
        await draining.wait()
        assert not transport.closed and not log_closed
        release.set()

    async with asyncio.timeout(2):
        releaser = asyncio.create_task(release_during_drain())
        try:
            with pytest.raises(OSError, match="load sampler failed"):
                await run_lifespan()
        finally:
            releaser.cancel()
            await asyncio.gather(releaser, return_exceptions=True)

    assert transport.closed and log_closed
    [worker_id] = warmup_ids
    assert worker_id.isascii() and worker_id.startswith("stage-") and sid not in worker_id
    [stage] = [row for row in read_jsonl(path) if row["event"] == "staging"]
    assert stage["staging_id"] == worker_id and stage["session_id"] == sid
    assert stage["status"] == "ready" and stage["final_state"] == "ABANDONED"
    assert not any(row["event"] == "proxy_drained" for row in read_jsonl(path))


@pytest.mark.parametrize("expired", [True, False])
async def test_failed_pull_only_retries_after_worker_lease_expires(
    cfg_factory: ConfigFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, expired: bool
) -> None:
    cfg = cfg_factory("pd", {"P": 8100, "D": 8200}, policy="upstream_offload")
    cfg["vllm"]["kv_transfer"]["kv_connector_extra_config"]["bidirectional_kv_xfer"] = True
    clock = 100.0
    monkeypatch.setattr(server, "monotonic", lambda: clock)
    monkeypatch.setattr(executor, "monotonic", lambda: clock)
    p_payloads: list[dict[str, Any]] = []

    d_export = {
        **P_EXPORT,
        "do_remote_prefill": False,
        "do_remote_decode": True,
        "remote_engine_id": "D",
        "remote_request_id": "decode",
        "remote_port": 5601,
        "remote_num_tokens": 2,
        "remote_blocks_expiry_time": 160.0,
    }

    def workers(request: httpx.Request) -> httpx.Response:
        nonlocal clock
        body = json.loads(request.content)
        if request.url.port == 8100:
            p_payloads.append(body)
            if body["kv_transfer_params"]["remote_engine_id"] == "D":
                clock = 161.0 if expired else 159.0
                return httpx.Response(500, json={"error": {"message": "Internal server error"}})
            return httpx.Response(200, json={"kv_transfer_params": P_EXPORT})

        finish = (
            b"data: " + json.dumps({"choices": [{"finish_reason": "stop"}], "kv_transfer_params": d_export}).encode()
        )
        return httpx.Response(200, content=TOKEN + finish + b"\n\n" + DONE)

    path = tmp_path / "decisions.jsonl"
    app = server.create_app(cfg, path, transport=httpx.MockTransport(workers))
    first = _initial()

    _context_15 = app.router.lifespan_context(app)

    _context_16 = httpx.AsyncClient(base_url="http://proxy", transport=httpx.ASGITransport(app=app))

    async with _context_15, _context_16 as client:
        initial = await client.post("/v1/completions", json=first)

        assert initial.status_code == 200
        resume = {
            **first,
            "prompt": [1, 2, 7],
            "agentic": {**_meta(), "turn_idx": 1, "request_kind": "final", "prompt_len": 3},
        }
        response = await client.post("/v1/completions", json=resume)

    row = [r for r in read_jsonl(path) if r["event"] == "request"][-1]
    assert len(p_payloads) == (3 if expired else 2)
    assert row["phases"][0]["status"] == 500
    assert response.status_code == (200 if expired else 502)
    if expired:
        assert p_payloads[-1]["kv_transfer_params"]["remote_engine_id"] is None
        assert p_payloads[-1]["prompt"] == [1, 2, 7]
        assert response.headers[ROUTE_HEADER] == "P>D"

        assert row["route_reason"] == "handle_expired" and row["error"] is None
    else:
        assert row["route_reason"] == "handle_valid" and row["error"]


async def test_admission_holds_reservation_until_decode_stream_finishes(
    cfg_factory: ConfigFactory, tmp_path: Path
) -> None:
    cfg = cfg_factory("pd", {"P": 8100, "D": 8200}, policy="upstream_offload")
    cfg["proxy"]["admission"] = {"decode_capacity_tokens": 32, "resume_reserve_tokens": 16}
    decoding = asyncio.Event()
    finish = asyncio.Event()
    queue_checks = asyncio.Event()
    prefill_count = 0

    class HeldDecode(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield TOKEN
            decoding.set()
            await finish.wait()
            yield FINISH + DONE

    def workers(request: httpx.Request) -> httpx.Response:
        nonlocal prefill_count
        if request.url.path == "/metrics":
            return httpx.Response(200, text='vllm:kv_cache_usage_perc{engine="0"} 0.0\n')
        if request.url.port == 8100:
            prefill_count += 1
            return httpx.Response(200, json={"kv_transfer_params": P_EXPORT})
        if prefill_count == 1:
            return httpx.Response(200, stream=HeldDecode())

        return httpx.Response(200, content=TOKEN + FINISH + DONE)

    real_acquire = server.Admission.acquire

    async def check_acquire(
        self: server.Admission, tokens: int, *, resume: bool, disconnected: Callable[[], Awaitable[bool]]
    ) -> Callable[[], None]:
        if decoding.is_set():
            queue_checks.set()
        return await real_acquire(self, tokens, resume=resume, disconnected=disconnected)

    path = tmp_path / "proxy.jsonl"
    app = server.create_app(cfg, path, transport=httpx.MockTransport(workers))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(server.Admission, "acquire", check_acquire)

        _context_23 = app.router.lifespan_context(app)

        _context_24 = httpx.AsyncClient(base_url="http://proxy", transport=httpx.ASGITransport(app=app))

        _context_25 = asyncio.timeout(3)

        _context_26 = asyncio.TaskGroup()

        async with _context_23, _context_24 as client, _context_25, _context_26 as tasks:
            first = tasks.create_task(client.post("/v1/completions", json={**_initial("one"), "max_tokens": 1}))

            await decoding.wait()

            second = tasks.create_task(client.post("/v1/completions", json={**_initial("two"), "max_tokens": 1}))

            await queue_checks.wait()

            assert prefill_count == 1

            finish.set()

        assert first.result().content == second.result().content == TOKEN + FINISH + DONE

    rows = [row for row in read_jsonl(path) if row["event"] == "decode_admission"]
    assert [row["reserved_tokens"] for row in rows] == [16, 16]


@pytest.mark.parametrize(
    ("max_tokens", "message"),
    [(None, "positive integer max_tokens"), (0, "positive integer max_tokens"), (32, "admission budget")],
)
async def test_admission_rejects_a_request_that_does_not_fit(
    cfg_factory: ConfigFactory, max_tokens: int | None, message: str
) -> None:
    cfg = cfg_factory("pd", {"P": 8100, "D": 8200}, policy="upstream_offload")
    cfg["proxy"]["admission"] = {"decode_capacity_tokens": 32, "resume_reserve_tokens": 16}

    def workers(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"rejected requests must not reach a worker: {request.url}")

    app = server.create_app(cfg, transport=httpx.MockTransport(workers))

    body = _initial()

    if max_tokens is not None:
        body["max_tokens"] = max_tokens

    _context_17 = app.router.lifespan_context(app)

    _context_18 = httpx.AsyncClient(base_url="http://proxy", transport=httpx.ASGITransport(app=app))

    async with _context_17, _context_18 as client:
        response = await client.post("/v1/completions", json=body)

    assert response.status_code == 400
    assert message in response.json()["error"]


async def test_inline_decode_without_kv_coverage_is_rejected(cfg_factory: ConfigFactory, tmp_path: Path) -> None:
    cfg = cfg_factory("pd", {"P": 8100, "D": 8200}, policy="decode_inline")
    cfg["proxy"]["inline_d_handles"] = True
    cfg["vllm"]["kv_transfer"]["kv_connector_extra_config"]["bidirectional_kv_xfer"] = True
    stream = TOKEN + FINISH + USAGE + DONE

    def workers(request: httpx.Request) -> httpx.Response:
        if request.url.port == 8100:
            return httpx.Response(200, json={"kv_transfer_params": P_EXPORT})
        return httpx.Response(200, content=stream)

    path = tmp_path / "proxy.jsonl"
    app = server.create_app(cfg, path, transport=httpx.MockTransport(workers))

    _context_19 = app.router.lifespan_context(app)

    _context_20 = httpx.AsyncClient(base_url="http://proxy", transport=httpx.ASGITransport(app=app))

    async with _context_19, _context_20 as client:
        initial = await client.post("/v1/completions", json=_initial())
        assert initial.status_code == 200

        body = _initial()
        meta = {**body["agentic"], "turn_idx": 1, "request_kind": "final", "prompt_len": 3, "new_tokens": 1}
        resumed = await client.post("/v1/completions", json={**body, "prompt": [1, 2, 42], "agentic": meta})

    assert b"inline decode did not export usable KV coverage" in resumed.content
    [row] = [row for row in read_jsonl(path) if row["event"] == "request" and row["route"] == "D"]
    assert "usable KV coverage" in row["error"]
