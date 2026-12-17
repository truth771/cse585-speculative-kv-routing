"""Verify staging states, request boundaries, and handle ownership on mock P/D."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
from starlette.types import Message, Receive, Scope, Send

from common.config import REPO_ROOT
from common.util import read_jsonl
from proxy import server
from proxy.executor import Executor
from proxy.policies.base import StageDecision, ToolEvent
from proxy.policies.stage_always import StageAlways
from proxy.predictor import TurnContext
from proxy.predictors import make_predictor
from proxy.predictors.base import LabeledTurn
from proxy.records import DecisionLog, Reason, StageState
from proxy.session import SessionState, Turn
from proxy.staging import StagingConfig, StagingManager, Warmup
from tests.support.config import ConfigFactory
from tests.support.mock_vllm import MockFabric, MockState, gen_tokens
from tests.support.mock_vllm import create_app as mock_app

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def test_proxy_ttl_must_be_shorter_than_worker_ttl(cfg_factory: ConfigFactory) -> None:
    cfg = cfg_factory("pd", {}, policy="upstream_offload")
    cfg["proxy"]["d_handle_ttl_s"] = cfg["vllm"]["kv_transfer"]["kv_connector_extra_config"]["decoder_kv_blocks_ttl"]

    with pytest.raises(ValueError, match="shorter than"):
        server.create_app(cfg)


async def test_staging_requires_explicit_worker_block_size(cfg_factory: ConfigFactory) -> None:
    cfg = cfg_factory("pd", {}, policy="oracle")
    cfg["cost"]["thresholds_file"] = str(REPO_ROOT / "tests/fixtures/staging_thresholds.yaml")
    del cfg["vllm"]["serve_args"]["block-size"]

    with pytest.raises(ValueError, match="requires a positive integer vllm.serve_args.block-size"):
        server.create_app(cfg)


@pytest.mark.parametrize("ttl", [0, float("inf")])
async def test_worker_ttl_must_be_finite_and_positive(cfg_factory: ConfigFactory, ttl: float) -> None:
    cfg = cfg_factory("pd", {}, policy="upstream_offload")
    cfg["vllm"]["kv_transfer"]["kv_connector_extra_config"]["decoder_kv_blocks_ttl"] = ttl

    with pytest.raises(ValueError, match="finite and positive"):
        server.create_app(cfg)


async def test_inline_handles_require_bidirectional_transfer(cfg_factory: ConfigFactory) -> None:
    cfg = cfg_factory("pd", {}, policy="upstream_offload")
    cfg["proxy"]["inline_d_handles"] = True

    with pytest.raises(ValueError, match="bidirectional_kv_xfer"):
        server.create_app(cfg)


async def test_admission_requires_a_positive_block_size(cfg_factory: ConfigFactory) -> None:
    cfg = cfg_factory("pd", {}, policy="upstream_offload")
    cfg["proxy"]["admission"] = {"decode_capacity_tokens": 32, "resume_reserve_tokens": 16}
    cfg["vllm"]["serve_args"]["block-size"] = 0

    with pytest.raises(ValueError, match="positive worker block-size"):
        server.create_app(cfg)


@pytest.mark.parametrize(("threshold", "message"), [(-1, "nonnegative integer"), (32, "theta_r_tokens must match")])
async def test_recompute_threshold_must_match_the_cost_table(
    cfg_factory: ConfigFactory, threshold: int, message: str
) -> None:
    cfg = cfg_factory("pd", {}, policy="reactive")
    cfg["cost"]["thresholds_file"] = str(REPO_ROOT / "tests/fixtures/staging_thresholds.yaml")
    cfg["vllm"]["kv_transfer"]["kv_connector_extra_config"]["kv_recompute_threshold"] = threshold

    with pytest.raises(ValueError, match=message):
        server.create_app(cfg)


@pytest.mark.parametrize("extra_args", [["--block-size", "32"], ["--block_size=32"]])
async def test_staging_rejects_worker_block_size_overrides(cfg_factory: ConfigFactory, extra_args: list[str]) -> None:
    cfg = cfg_factory("pd", {}, policy="stage_always")
    cfg["cost"]["thresholds_file"] = str(REPO_ROOT / "tests/fixtures/staging_thresholds.yaml")
    cfg["vllm"]["extra_args"] = extra_args

    with pytest.raises(ValueError, match="only in vllm.serve_args.block-size"):
        server.create_app(cfg)


@asynccontextmanager
async def _pair(
    cfg_factory: ConfigFactory,
    tmp_path: Path,
    *,
    policy: str = "oracle",
    mode: str = "pull",
    ttl: float = 450,
    direct_handle: bool = False,
    request_inline_handle: bool = False,
    d_handles: bool = True,
    observe_terminal: Callable[[Path], None] | None = None,
    **settings: Any,
) -> AsyncGenerator[tuple[httpx.AsyncClient, MockFabric, MockState, MockState, Path], None]:
    p_port, d_port = 8100, 8200
    cfg = cfg_factory("pd", {"P": p_port, "D": d_port}, policy=policy)
    cfg["cost"]["thresholds_file"] = str(REPO_ROOT / "tests/fixtures/staging_thresholds.yaml")
    cfg["proxy"]["d_handle_ttl_s"] = ttl
    cfg["proxy"]["inline_d_handles"] = request_inline_handle
    cfg["vllm"]["kv_transfer"]["kv_connector_extra_config"]["bidirectional_kv_xfer"] = d_handles
    cfg["staging"].update({"mode": mode, **settings})

    if cfg["staging"]["warmup_priority"]:
        cfg["deployments"]["pd"]["instances"]["P"]["serve_args"] = {"scheduling-policy": "priority"}
    if policy == "predictive":
        predictor = make_predictor("session_markov", min_history=0)
        predictor.fit_offline([LabeledTurn(TurnContext("training", 0, "browsecomp-plus", ("search",)), 32, 2.0)])
        checkpoint = tmp_path / "session_markov.npz"
        predictor.save_checkpoint(checkpoint)

        cfg["predictor"].update(name="session_markov", min_history=0, checkpoint_file=str(checkpoint))

    fabric = MockFabric(direct_returns_handle=direct_handle)
    p = MockState("P", "producer", fabric=fabric)
    d = MockState("D", "consumer", fabric=fabric, export_decode_handles=d_handles)

    p_transport = httpx.ASGITransport(app=mock_app(p))
    d_transport = httpx.ASGITransport(app=mock_app(d))

    async def workers(request: httpx.Request) -> httpx.Response:
        transport = p_transport if request.url.port == p_port else d_transport
        return await transport.handle_async_request(request)

    path = tmp_path / "proxy.jsonl"
    app = server.create_app(cfg, path, transport=httpx.MockTransport(workers))

    async def observe(scope: Scope, receive: Receive, send: Send) -> None:
        async def send_and_observe(message: Message) -> None:
            if observe_terminal is not None and message.get("body") == b"data: [DONE]\n":
                observe_terminal(path)
            await send(message)

        await app(scope, receive, send_and_observe)

    _context = app.router.lifespan_context(app)

    _context_2 = httpx.AsyncClient(base_url="http://proxy", transport=httpx.ASGITransport(app=observe))

    async with _context, _context_2 as client:
        yield client, fabric, p, d, path


def _body(prompt: list[int], turn: int, n: int, *, sid: str = "s", maximum: int = 96) -> dict[str, Any]:
    return {
        "model": "qwen",
        "prompt": prompt,
        "max_tokens": maximum,
        "return_token_ids": True,
        "stream": True,
        "agentic": {
            "session_id": sid,
            "source": "browsecomp-plus",
            "turn_idx": turn,
            "prompt_len": len(prompt),
            "new_tokens": n,
            "request_kind": "resume" if turn else "initial",
            "observations": [{"kind": "tool", "name": "search", "output_len_tokens": n}] if turn else [],
        },
    }


async def _initial(client: httpx.AsyncClient, *, sid: str = "s", maximum: int = 96) -> list[int]:
    prompt = list(range(32))
    response = await client.post("/v1/completions", json=_body(prompt, 0, len(prompt), sid=sid, maximum=maximum))
    assert response.status_code == 200 and response.headers["x-agentic-route"] == "P>D"
    return prompt + gen_tokens(prompt, maximum)


async def _event(
    client: httpx.AsyncClient,
    prefix: list[int],
    *,
    sid: str = "s",
    n: int = 24,
    kind: str = "tool",
    name: str | None = "search",
    prefix_delta: int = 0,
) -> None:
    response = await client.post(
        "/agentic/tool_call",
        json={
            "session_id": sid,
            "turn_idx": 0,
            "prefix_len": len(prefix) + prefix_delta,
            "tool_calls": [{"kind": kind, "name": name, "args": None}],
            "oracle": {"new_tokens": n, "wait_s": 1},
        },
    )

    assert response.status_code == 200


async def _resume(client: httpx.AsyncClient, prefix: list[int], n: int) -> str:
    response = await client.post("/v1/completions", json=_body(prefix + [6000] * n, 1, n))
    assert response.status_code == 200
    return response.headers["x-agentic-route"]


def _records(path: Path, event: str) -> list[dict[str, Any]]:
    return [row for row in read_jsonl(path) if row["event"] == event]


@pytest.mark.parametrize("mode", ["pull", "recompute"])
@pytest.mark.parametrize("evict_warmup", [False, True], ids=["cache-hit", "intentional-miss"])
async def test_long_resume_waits_and_checks_unaligned_warmup_reuse(
    cfg_factory: ConfigFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, evict_warmup: bool
) -> None:
    waiting = asyncio.Event()
    original_wait = StagingManager.wait

    async def observe_wait(manager: StagingManager, warmup: Warmup, limit_s: float | None = None) -> tuple[float, bool]:
        assert limit_s is not None and limit_s > 0
        waiting.set()
        return await original_wait(manager, warmup, None)

    monkeypatch.setattr(StagingManager, "wait", observe_wait)
    async with _pair(cfg_factory, tmp_path, mode=mode) as (client, fabric, p, d, path):
        prefix = await _initial(client, maximum=97)
        assert len(prefix) == 129
        prompt = prefix + [6000] * 24

        async with asyncio.timeout(2), asyncio.TaskGroup() as tasks:
            _context_8 = fabric.gate_next_prefill(lambda body: body["prompt"] == prefix)

            _context_9 = fabric.gate_next_prefill(lambda body: body["prompt"] == prompt)

            with _context_8 as warmup_gate, _context_9 as resume_gate:
                await _event(client, prefix)
                await warmup_gate.wait_for_arrival()

                resume = tasks.create_task(_resume(client, prefix, 24))
                await waiting.wait()
                assert not resume.done()
                assert [rec["prompt"] for rec in p.requests] == [prefix[:32], prefix]
                assert len(d.requests) == 1

                warmup_gate.release.set()
                await resume_gate.wait_for_arrival()
                assert p.block_hashes
                if evict_warmup:
                    p.block_hashes.clear()

        assert resume.result() == "Pstaged>D"
        request = _records(path, "request")[-1]
        assert request["late_wait_s"] > 0
        assert request["reuse_expected"] == 128
        assert request["reuse_cached"] == (0 if evict_warmup else 128)
        assert request["reuse_miss"] is evict_warmup
        assert p.requests[-1]["prompt"] == d.requests[-1]["prompt"] == prompt

    [stage] = _records(path, "staging")
    assert stage["final_state"] == "USED"
    assert stage["mode"] == mode
    assert stage["handle_consumed"] == stage["p_lease_unused"] == (mode == "pull")


@pytest.mark.parametrize("mode", ["pull", "recompute"])
@pytest.mark.parametrize(("actual", "route", "final"), [(8, "P>D", "FALLBACK"), (1, "D", "UNUSED")])
async def test_warmup_failure_routes_using_actual_length(
    cfg_factory: ConfigFactory, tmp_path: Path, mode: str, actual: int, route: str, final: str
) -> None:
    async with _pair(cfg_factory, tmp_path, mode=mode) as (client, fabric, _, _, path):
        prefix = await _initial(client)
        fabric.fail_next_prefill(lambda body: body["prompt"] == prefix)
        await _event(client, prefix)
        assert await _resume(client, prefix, actual) == route
    [stage] = _records(path, "staging")
    assert stage["final_state"] == final
    assert stage["status"] == "failed" and stage["http_status"] == 500

    assert stage["handle_consumed"] == (mode == "pull")


@pytest.mark.parametrize("mode", ["pull", "recompute"])
async def test_short_resume_never_waits_for_sent_warmup(cfg_factory: ConfigFactory, tmp_path: Path, mode: str) -> None:
    async with _pair(cfg_factory, tmp_path, mode=mode) as (client, fabric, _, _, path):
        prefix = await _initial(client)
        with fabric.gate_next_prefill(lambda body: body["prompt"] == prefix) as gate:
            await _event(client, prefix)
            await gate.wait_for_arrival()
            assert await asyncio.wait_for(_resume(client, prefix, 1), timeout=2) == "D"
            assert _records(path, "request")[-1]["late_wait_s"] == 0
            assert not _records(path, "staging")

    [stage] = _records(path, "staging")
    assert stage["final_state"] == "UNUSED"
    if mode == "pull":
        assert stage["cached_tokens"] == 127
        assert stage["wasted_compute_tokens"] == 1
        assert stage["wasted_transfer_tokens"] is None
    else:
        assert stage["wasted_compute_tokens"] == 96

        assert stage["wasted_transfer_tokens"] == 0
    assert stage["t_done"] > stage["t_send"]


@pytest.mark.parametrize("mode", ["pull", "recompute"])
async def test_session_end_and_shutdown_drain_sent_warmup(
    cfg_factory: ConfigFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    draining = asyncio.Event()
    original_close = StagingManager.aclose

    async def observe_close(manager: StagingManager) -> None:
        draining.set()
        await original_close(manager)

    monkeypatch.setattr(StagingManager, "aclose", observe_close)
    async with asyncio.timeout(2), asyncio.TaskGroup() as tasks, AsyncExitStack() as stack:
        client, fabric, _, _, path = await stack.enter_async_context(_pair(cfg_factory, tmp_path, mode=mode))
        prefix = await _initial(client)
        with fabric.gate_next_prefill(lambda body: body["prompt"] == prefix) as gate:
            await _event(client, prefix)
            await gate.wait_for_arrival()

            response = await client.post("/agentic/session_end", json={"session_id": "s", "status": "ok"})
            assert response.status_code == 200
            assert _records(path, "session_end")[-1]["open_staging"] == 1

            shutdown = tasks.create_task(stack.aclose())
            await draining.wait()
            assert not shutdown.done()
            assert not _records(path, "staging")
            assert not _records(path, "proxy_drained")
            gate.release.set()

    [stage] = _records(path, "staging")
    assert stage["final_state"] == "ABANDONED" and stage["status"] == "ready"
    [drained] = _records(path, "proxy_drained")
    assert drained["t"] >= stage["t_done"]
    assert list(read_jsonl(path))[-1] == drained


@pytest.mark.parametrize("mode", ["pull", "recompute"])
async def test_session_end_releases_waiting_resume_without_cancelling_p(
    cfg_factory: ConfigFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    waiting = asyncio.Event()
    original_wait = StagingManager.wait

    async def observe_wait(manager: StagingManager, warmup: Warmup, limit_s: float | None = None) -> tuple[float, bool]:
        assert limit_s is not None and limit_s > 0
        waiting.set()
        return await original_wait(manager, warmup, None)

    monkeypatch.setattr(StagingManager, "wait", observe_wait)
    async with _pair(cfg_factory, tmp_path, mode=mode) as (client, fabric, p, d, path):
        prefix = await _initial(client)
        async with asyncio.timeout(2), asyncio.TaskGroup() as tasks:
            with fabric.gate_next_prefill(lambda body: body["prompt"] == prefix) as gate:
                await _event(client, prefix)
                await gate.wait_for_arrival()

                resume = tasks.create_task(client.post("/v1/completions", json=_body(prefix + [6000] * 24, 1, 24)))
                await waiting.wait()

                ended = await client.post("/agentic/session_end", json={"session_id": "s", "status": "ok"})
                assert ended.status_code == 200
                response = await resume
                assert response.status_code == 502
                assert "session ended" in response.json()["error"]
                assert len(p.requests) == 2 and len(d.requests) == 1
                assert not _records(path, "staging")

    [stage] = _records(path, "staging")
    assert stage["final_state"] == "ABANDONED" and stage["status"] == "ready"


@pytest.mark.parametrize("policy", ["reactive", "stage_always"])
async def test_stale_and_unknown_events_do_not_start_warmups(
    cfg_factory: ConfigFactory, tmp_path: Path, policy: str
) -> None:
    async with _pair(cfg_factory, tmp_path, policy=policy) as (client, _, p, _, path):
        prefix = await _initial(client)
        assert await _resume(client, prefix, 1) == "D"
        await _event(client, prefix)
        await _event(client, prefix, sid="never-seen")
        assert len(p.requests) == 1
        assert [row["reason"] for row in _records(path, "tool_call")] == ["stale_event", "unknown_session"]


async def test_wrong_event_prefix_does_not_train_predictor(cfg_factory: ConfigFactory, tmp_path: Path) -> None:
    async with _pair(cfg_factory, tmp_path, policy="predictive") as (client, _, _, _, path):
        prefix = await _initial(client)
        await _event(client, prefix, prefix_delta=1, name="get_document")
        assert await _resume(client, prefix, 1) == "D"
        assert _records(path, "tool_call")[-1]["reason"] == "prefix_mismatch"
        assert not _records(path, "predictor_update")


@pytest.mark.parametrize(("policy", "reason"), [("reactive", "policy"), ("stage_always", "staged")])
async def test_tool_event_accepts_a_corrected_prefix_but_rejects_a_duplicate(
    cfg_factory: ConfigFactory, tmp_path: Path, policy: str, reason: str
) -> None:
    async with _pair(cfg_factory, tmp_path, policy=policy) as (client, _, p, _, path):
        prefix = await _initial(client)
        await _event(client, prefix, prefix_delta=1)
        await _event(client, prefix)
        await _event(client, prefix)
        assert [row["reason"] for row in _records(path, "tool_call")] == ["prefix_mismatch", reason, "stale_event"]
        assert len(p.requests) == (2 if policy == "stage_always" else 1)


async def test_turn_is_committed_before_sending_done(cfg_factory: ConfigFactory, tmp_path: Path) -> None:
    observed_turns: list[int] = []

    def observe(path: Path) -> None:
        request = _records(path, "request")[-1]
        assert request["error"] is None
        observed_turns.append(request["turn_idx"])

    _context_3 = _pair(cfg_factory, tmp_path, policy="upstream_offload", observe_terminal=observe)

    async with (
        _context_3 as (
            client,
            _,
            _,
            _,
            _,
        )
    ):
        prefix = await _initial(client)

        assert await _resume(client, prefix, 1) == "D>P>D"
    assert observed_turns == [0, 1]


@pytest.mark.parametrize(
    ("prefix_delta", "kind", "reason"),
    [(1, "tool", "prefix_mismatch"), (0, "user", "non_tool")],
)
async def test_ineligible_event_does_not_dispatch_warmup(
    cfg_factory: ConfigFactory, tmp_path: Path, prefix_delta: int, kind: str, reason: str
) -> None:
    async with _pair(cfg_factory, tmp_path) as (client, _, p, _, path):
        prefix = await _initial(client)
        await _event(client, prefix, kind=kind, name=None if kind == "user" else "search", prefix_delta=prefix_delta)

        [decision] = _records(path, "tool_call")
        assert decision["reason"] == reason
        assert not decision["decision"]
        assert len(p.requests) == 1


async def test_warmup_recomputes_when_handle_coverage_is_below_cutoff(
    cfg_factory: ConfigFactory, tmp_path: Path
) -> None:
    async with _pair(cfg_factory, tmp_path) as (client, _, p, _, path):
        prefix = await _initial(client, maximum=1)
        await _event(client, prefix)

        [decision] = _records(path, "tool_call")
        assert decision["decision"] and decision["mode"] == "recompute"
        assert len(p.requests) == 2
        assert p.requests[-1]["kv_in"] is None


async def test_p_cap_counts_existing_prefills(cfg_factory: ConfigFactory, tmp_path: Path) -> None:
    async with _pair(cfg_factory, tmp_path, p_inflight_cap=1) as (client, fabric, p, _, path):
        prefix = await _initial(client)
        async with asyncio.timeout(2), asyncio.TaskGroup() as tasks:
            with fabric.gate_next_prefill(lambda _: True) as gate:
                tasks.create_task(_initial(client, sid="occupies-P"))
                await gate.wait_for_arrival()
                await _event(client, prefix)
                assert _records(path, "tool_call")[-1]["reason"] == "p_inflight_cap"

        assert len(p.requests) == 2


async def test_oracle_stages_without_exporting_d_handles(cfg_factory: ConfigFactory, tmp_path: Path) -> None:
    async with _pair(cfg_factory, tmp_path, d_handles=False) as (client, _, p, d, path):
        prefix = await _initial(client)
        assert d.requests[0]["pulled_from"] == p.engine_id
        assert d.requests[0]["kv_out"] is None

        await _event(client, prefix)
        [decision] = _records(path, "tool_call")
        assert decision["decision"] and decision["mode"] == "recompute"
        assert p.requests[-1]["kv_in"] is None

        assert await _resume(client, prefix, 24) == "Pstaged>D"
        assert all(row["kv_out"] is None for row in d.requests)
        assert not d.held


async def test_competing_tool_calls_cannot_overbook_one_p_slot(cfg_factory: ConfigFactory, tmp_path: Path) -> None:
    async with _pair(cfg_factory, tmp_path, p_inflight_cap=1) as (client, fabric, p, _, path):
        first, second = await asyncio.gather(_initial(client, sid="first"), _initial(client, sid="second"))
        with fabric.gate_next_prefill(lambda _: True) as gate:
            await asyncio.wait_for(
                asyncio.gather(_event(client, first, sid="first"), _event(client, second, sid="second")), timeout=2
            )
            await gate.wait_for_arrival()

            assert sorted(row["reason"] for row in _records(path, "tool_call")) == ["p_inflight_cap", "staged"]
            assert len(p.requests) == 3


@pytest.mark.parametrize("request_handle", [False, True])
async def test_direct_d_handle_supersedes_older_coverage(
    cfg_factory: ConfigFactory, tmp_path: Path, request_handle: bool
) -> None:
    async with _pair(
        cfg_factory, tmp_path, policy="reactive", direct_handle=not request_handle, request_inline_handle=request_handle
    ) as (client, _, p, d, path):
        prefix = await _initial(client)
        assert await _resume(client, prefix, 1) == "D"
        if request_handle:
            assert d.requests[-1]["kv_in"] == {"do_remote_decode": False, "do_remote_prefill": False}

        short_prompt = prefix + [6000]
        extended = short_prompt + gen_tokens(short_prompt, 96) + [6001] * 24
        response = await client.post("/v1/completions", json=_body(extended, 2, 24))

        assert response.headers["x-agentic-route"] == "D>P>D"
        assert p.requests[-1]["kv_in"]["remote_request_id"] == d.requests[-2]["request_id"]
        assert _records(path, "request")[-1]["m_r"] == 1


async def test_no_staging_work_when_p_has_every_prefix_token() -> None:
    executor = Executor("http://p", "http://d", 1)
    manager = StagingManager(executor, DecisionLog(None, "test", "stage_always"), StagingConfig("pull", 1), 1, 64)
    try:
        assert manager.admission_reason(0, 0) == Reason.M_ZERO
    finally:
        await executor.aclose()


async def test_cancellation_drops_an_unsent_warmup(tmp_path: Path) -> None:
    transport = httpx.MockTransport(lambda _: pytest.fail("an unsent warm-up must not reach P"))
    executor = Executor("http://p", "http://d", 1, transport)
    path = tmp_path / "staging.jsonl"
    log = DecisionLog(path, "test", "stage_always")
    manager = StagingManager(executor, log, StagingConfig("pull", 1), 1, 64)

    turn = Turn(0)

    session = SessionState("s", "qwen", None, turn, decode_worker="D", prefix=list(range(128)))

    try:
        warmup = manager.start(session, turn, "pull", (0, 0))

        manager.close(warmup, StageState.ABANDONED)

        await manager.aclose()

        assert warmup.dispatched.is_set() and warmup.progress == StageState.SKIPPED
    finally:
        log.close()

        await executor.aclose()

    [stage] = _records(path, "staging")
    assert stage["final_state"] == "ABANDONED" and stage["status"] == "not_dispatched"
    assert stage["t_send"] is None and not stage["handle_consumed"]
    assert stage["wasted_compute_tokens"] == stage["wasted_transfer_tokens"] == 0


async def test_tool_event_times_out_waiting_for_commit(cfg_factory: ConfigFactory, tmp_path: Path) -> None:
    async with _pair(cfg_factory, tmp_path, policy="reactive", response_wait_s=0.005) as (client, fabric, p, _, path):
        async with asyncio.timeout(2), asyncio.TaskGroup() as tasks:
            with fabric.gate_next_prefill(lambda _: True) as gate:
                initial = tasks.create_task(_initial(client))
                await gate.wait_for_arrival()
                await _event(client, list(range(128)))
                assert _records(path, "tool_call")[-1]["reason"] == "response_not_ready"

                assert not initial.done()
                assert len(p.requests) == 1


@pytest.mark.parametrize("policy", ["reactive", "stage_always"])
async def test_tool_events_racing_prefix_commit_match_only_once(
    cfg_factory: ConfigFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    both_waiting = asyncio.Event()
    waiting = 0
    original_check = server._Service._tool_event_rejection

    async def observe_check(
        service: server._Service, session: SessionState, turn: Turn, prefix_len: int
    ) -> Reason | None:
        nonlocal waiting
        waiting += 1
        if waiting == 2:
            both_waiting.set()
        return await original_check(service, session, turn, prefix_len)

    monkeypatch.setattr(server._Service, "_tool_event_rejection", observe_check)
    async with _pair(cfg_factory, tmp_path, policy=policy) as (client, fabric, p, _, path):
        prompt = list(range(32))
        prefix = prompt + gen_tokens(prompt, 96)
        async with asyncio.timeout(2), asyncio.TaskGroup() as tasks:
            with fabric.gate_next_prefill(lambda body: body["prompt"] == prompt) as gate:
                initial = tasks.create_task(_initial(client))

                await gate.wait_for_arrival()
                first = tasks.create_task(_event(client, prefix))
                second = tasks.create_task(_event(client, prefix))
                await both_waiting.wait()
                assert not first.done() and not second.done()
                assert not _records(path, "tool_call")

        assert initial.result() == prefix
        reasons = {row["reason"] for row in _records(path, "tool_call")}
        assert reasons == {"stale_event", "staged" if policy == "stage_always" else "policy"}
        assert len(p.requests) == (2 if policy == "stage_always" else 1)


async def test_proxy_never_sends_expired_handle(cfg_factory: ConfigFactory, tmp_path: Path) -> None:
    async with _pair(cfg_factory, tmp_path, policy="reactive", ttl=0) as (client, _, p, _, path):
        prefix = await _initial(client)
        assert await _resume(client, prefix, 24) == "P>D"
        assert p.requests[-1]["kv_in"]["remote_block_ids"] is None
        assert _records(path, "request")[-1]["handle_state"] == "expired"


async def test_bad_metadata_leaves_original_handle_for_valid_resume(cfg_factory: ConfigFactory, tmp_path: Path) -> None:
    async with _pair(cfg_factory, tmp_path, policy="upstream_offload") as (client, _, p, d, path):
        prefix = await _initial(client)
        original_handle = d.requests[0]["kv_out"]
        assert original_handle["remote_request_id"] in d.held

        malformed = _body(prefix + [6], 1, 2)
        response = await client.post("/v1/completions", json=malformed)
        assert response.status_code == 400
        assert len(p.requests) == len(d.requests) == 1

        assert await _resume(client, prefix, 24) == "D>P>D"
        assert p.requests[-1]["kv_in"] == {**original_handle, "remote_host": "127.0.0.1"}
        assert original_handle["remote_request_id"] not in d.held
        assert _records(path, "request")[-1]["handle_state"] == "taken"


async def test_prefix_mismatch_routes_fresh_without_pulling_handle(cfg_factory: ConfigFactory, tmp_path: Path) -> None:
    async with _pair(cfg_factory, tmp_path, policy="upstream_offload") as (client, _, p, d, path):
        prefix = await _initial(client)
        assert await _resume(client, [9] + prefix[1:], 24) == "P>D"
        assert p.requests[-1]["kv_in"]["remote_block_ids"] is None
        assert d.requests[0]["request_id"] in d.held
        assert _records(path, "request")[-1]["route_reason"] == "prefix_mismatch"


async def test_truth_is_logged_but_not_visible_to_other_policies(
    cfg_factory: ConfigFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = StageAlways.decide_staging

    def check(self: StageAlways, event: ToolEvent) -> StageDecision:
        assert event.oracle is None
        return original(self, event)

    monkeypatch.setattr(StageAlways, "decide_staging", check)
    async with _pair(cfg_factory, tmp_path, policy="stage_always") as (client, _, _, _, path):
        await _event(client, await _initial(client))
        [event] = _records(path, "tool_call")
        assert event["decision"] and event["truth_new_tokens"] == 24 and event["truth_wait_s"] == 1


@pytest.mark.parametrize(("actual", "route", "final"), [(24, "P>D", "FALLBACK"), (8, "D", "UNUSED")])
@pytest.mark.parametrize("policy", ["oracle", "predictive"])
async def test_late_warmup_wait_times_out_and_routes_unstaged(
    cfg_factory: ConfigFactory, tmp_path: Path, actual: int, route: str, final: str, policy: str
) -> None:

    _context_4 = _pair(
        cfg_factory,
        tmp_path,
        policy=policy,
        mode="recompute",
        d_handles=False,
        warmup_priority=1,
        warmup_overhead_s=0.05,
    )

    async with _context_4 as (client, fabric, p, _, path):
        prefix = await _initial(client)

        with fabric.gate_next_prefill(lambda body: body["prompt"] == prefix) as gate:
            await _event(client, prefix, n=actual)

            await gate.wait_for_arrival()

            assert await asyncio.wait_for(_resume(client, prefix, actual), timeout=2) == route

            request = _records(path, "request")[-1]

            assert request["route_reason"] == Reason.WARMUP_LATE

            assert request["late_wait_s"] > 0

            assert request["staging_state"] == final
            gate.release.set()

    [stage] = _records(path, "staging")
    assert stage["final_state"] == final and stage["status"] == "cancelled"
    assert p.requests[1]["body"]["priority"] == 1
    assert len(p.requests) == (3 if route == "P>D" else 2)
    if policy == "predictive":
        [update] = _records(path, "predictor_update")
        assert update["append_tokens"] == actual


@pytest.mark.parametrize("policy", ["oracle", "predictive"])
async def test_warmup_overhead_skips_short_tool_waits(cfg_factory: ConfigFactory, tmp_path: Path, policy: str) -> None:
    async with _pair(
        cfg_factory, tmp_path, policy=policy, mode="recompute", d_handles=False, warmup_overhead_s=2.0
    ) as (client, _, p, _, path):
        prefix = await _initial(client)
        await _event(client, prefix, n=24)
        [event] = _records(path, "tool_call")
        assert not event["decision"] and event["reason"] == Reason.WAIT_TOO_SHORT
        assert len(p.requests) == 1


async def test_warmup_priority_requires_priority_scheduling_on_p(cfg_factory: ConfigFactory) -> None:
    cfg = cfg_factory("pd", {}, policy="oracle")
    cfg["cost"]["thresholds_file"] = str(REPO_ROOT / "tests/fixtures/staging_thresholds.yaml")
    cfg["staging"]["warmup_priority"] = 1

    with pytest.raises(ValueError, match="scheduling-policy to be priority"):
        server.create_app(cfg)


@pytest.mark.parametrize("policy", ["oracle", "predictive"])
async def test_warmup_priority_sent_only_on_warmups(cfg_factory: ConfigFactory, tmp_path: Path, policy: str) -> None:

    _context_5 = _pair(
        cfg_factory,
        tmp_path,
        policy=policy,
        mode="recompute",
        d_handles=False,
        warmup_priority=1,
        warmup_overhead_s=0.05,
    )

    async with _context_5 as (client, _, p, _, path):
        prefix = await _initial(client)

        await _event(client, prefix)

        assert await _resume(client, prefix, 24) == "Pstaged>D"

    [stage] = _records(path, "staging")
    assert stage["final_state"] == "USED"
    assert len(p.requests) == 3
    assert "priority" not in p.requests[0]["body"]
    assert p.requests[1]["body"]["priority"] == 1
    assert "priority" not in p.requests[2]["body"]


async def test_preempt_on_p_arrival_cancels_other_sessions_active_warmup(
    cfg_factory: ConfigFactory, tmp_path: Path
) -> None:

    _context_6 = _pair(cfg_factory, tmp_path, mode="recompute", d_handles=False, preempt_on_p_arrival=True)

    async with (
        _context_6 as (
            client,
            fabric,
            _,
            _,
            path,
        )
    ):
        prefix = await _initial(client, sid="s1")

        with fabric.gate_next_prefill(lambda body: body["prompt"] == prefix) as gate:
            await _event(client, prefix, sid="s1", n=24)
            await gate.wait_for_arrival()
            await _initial(client, sid="s2")
            gate.release.set()

        response = await client.post("/v1/completions", json=_body(prefix + [6000] * 24, 1, 24, sid="s1"))
        assert response.status_code == 200 and response.headers["x-agentic-route"] == "P>D"

    [stage] = _records(path, "staging")
    assert stage["status"] == "cancelled" and stage["final_state"] == "FALLBACK"


async def test_preserve_reactive_routing_uses_unstaged_cutoff(cfg_factory: ConfigFactory, tmp_path: Path) -> None:

    _context_7 = _pair(cfg_factory, tmp_path, mode="recompute", d_handles=False, preserve_reactive_routing=True)

    async with (
        _context_7 as (
            client,
            _,
            p,
            _,
            path,
        )
    ):
        prefix = await _initial(client)
        # l_star_0=8, l_star_m=9: n=8 would stage/offload under l_star_0, but stays inline on D under l_star_m.

        await _event(client, prefix, n=8)
        assert await _resume(client, prefix, 8) == "D"
        assert _records(path, "tool_call")[-1]["reason"] == Reason.BELOW_THRESHOLD
        assert len(p.requests) == 1
