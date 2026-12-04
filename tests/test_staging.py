"""Verify staging states, request boundaries, and handle ownership on mock P/D."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import httpx
import pytest

from common.config import REPO_ROOT
from common.util import read_jsonl
from proxy.executor import Executor
from proxy.policies.stage_always import StageAlways
from proxy.records import DecisionLog, Reason, StageState
from proxy.server import create_app
from proxy.session import SessionState, Turn
from proxy.staging import StagingConfig, StagingManager
from tests.mock_vllm import MockFabric, MockState, gen_tokens
from tests.mock_vllm import create_app as mock_app

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.parametrize(
    ("policy", "key", "value", "error"),
    [
        ("upstream_offload", "d_handle_ttl_s", 480, "shorter than"),
        ("oracle", "reuse_align_tokens", 64, "match the worker block-size"),
    ],
)
async def test_proxy_rejects_incompatible_worker_settings(cfg_factory, policy, key, value, error):
    cfg = cfg_factory("pd", {}, policy=policy)
    cfg["cost"]["thresholds_file"] = str(REPO_ROOT / "tests/fixtures/staging_thresholds.yaml")
    cfg["proxy" if key == "d_handle_ttl_s" else "staging"][key] = value
    with pytest.raises(ValueError, match=error):
        create_app(cfg)


@asynccontextmanager
async def _pair(
    cfg_factory, tmp_path, policy="oracle", mode="pull", ttl=450, direct_handle=False, observe_terminal=None, **settings
):
    p_port, d_port = 8100, 8200
    cfg = cfg_factory("pd", {"P": p_port, "D": d_port}, policy=policy)
    cfg["cost"]["thresholds_file"] = str(REPO_ROOT / "tests/fixtures/staging_thresholds.yaml")
    cfg["proxy"]["d_handle_ttl_s"] = ttl
    cfg["staging"].update({"mode": mode, "reuse_align_tokens": 16, **settings})
    fabric = MockFabric(direct_returns_handle=direct_handle)
    p = MockState("P", "producer", fabric=fabric)
    d = MockState("D", "consumer", fabric=fabric)
    p_transport = httpx.ASGITransport(app=mock_app(p))
    d_transport = httpx.ASGITransport(app=mock_app(d))

    async def workers(request):
        transport = p_transport if request.url.port == p_port else d_transport
        return await transport.handle_async_request(request)

    path = tmp_path / "proxy.jsonl"
    app = create_app(cfg, path, transport=httpx.MockTransport(workers))

    async def observe(scope, receive, send):
        async def send_and_observe(message):
            if observe_terminal is not None and message.get("body") == b"data: [DONE]\n":
                observe_terminal(path)
            await send(message)

        await app(scope, receive, send_and_observe)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(base_url="http://proxy", transport=httpx.ASGITransport(app=observe)) as client,
    ):
        yield client, fabric, p, d, path


def _body(prompt, turn, n, *, sid="s", maximum=96, obs_kind="tool", obs_name="search"):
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
            "observations": [{"kind": obs_kind, "name": obs_name, "output_len_tokens": n}] if turn else [],
        },
    }


async def _initial(client, *, sid="s", maximum=96):
    prompt = list(range(32))
    response = await client.post("/v1/completions", json=_body(prompt, 0, len(prompt), sid=sid, maximum=maximum))
    assert response.status_code == 200 and response.headers["x-agentic-route"] == "P>D"
    return prompt + gen_tokens(prompt, maximum)


async def _event(client, prefix, *, sid="s", turn=0, n=24, kind="tool", name="search", prefix_delta=0):
    response = await client.post(
        "/agentic/tool_call",
        json={
            "session_id": sid,
            "turn_idx": turn,
            "prefix_len": len(prefix) + prefix_delta,
            "tool_calls": [{"kind": kind, "name": name, "args": None}],
            "oracle": {"new_tokens": n, "wait_s": 1},
        },
    )
    assert response.status_code == 200


async def _resume(client, prefix, n, *, sid="s"):
    response = await client.post("/v1/completions", json=_body(prefix + [6000] * n, 1, n, sid=sid))
    assert response.status_code == 200
    return response.headers["x-agentic-route"]


def _records(path, event):
    return [row for row in read_jsonl(path) if row["event"] == event]


async def _until(predicate):
    async with asyncio.timeout(1):
        while not predicate():
            await asyncio.sleep(0.001)


@pytest.mark.parametrize("mode", ["pull", "recompute"])
async def test_long_resume_waits_for_warmup_and_reuses_aligned_prefix(cfg_factory, tmp_path, mode):
    async with _pair(cfg_factory, tmp_path, mode=mode) as (client, fabric, p, _, path):
        prefix = await _initial(client)
        fabric.delay_next_prefill(lambda body: body["prompt"] == prefix, 0.04)
        await _event(client, prefix)
        await _until(lambda: len(p.requests) == 2)
        assert await _resume(client, prefix, 24) == "Pstaged>D"
        request = _records(path, "request")[-1]
        assert request["late_wait_s"] > 0
        assert request["reuse_cached"] == request["reuse_expected"] == len(prefix)
    [stage] = _records(path, "staging")
    assert stage["final_state"] == "USED"
    assert stage["mode"] == mode
    assert stage["handle_consumed"] == stage["p_lease_unused"] == (mode == "pull")


@pytest.mark.parametrize("mode", ["pull", "recompute"])
@pytest.mark.parametrize(("actual", "route", "final"), [(8, "P>D", "FALLBACK"), (1, "D", "UNUSED")])
async def test_warmup_failure_routes_using_actual_length(cfg_factory, tmp_path, mode, actual, route, final):
    async with _pair(cfg_factory, tmp_path, mode=mode) as (client, fabric, p, _, path):
        prefix = await _initial(client)
        fabric.fail_next_prefill(lambda body: body["prompt"] == prefix)
        await _event(client, prefix)
        await _until(lambda: len(p.requests) == 2)
        assert await _resume(client, prefix, actual) == route
    [stage] = _records(path, "staging")
    assert stage["final_state"] == final
    assert stage["status"] == "failed" and stage["http_status"] == 500
    assert stage["handle_consumed"] == (mode == "pull")


@pytest.mark.parametrize("mode", ["pull", "recompute"])
async def test_short_resume_never_waits_for_sent_warmup(cfg_factory, tmp_path, mode):
    async with _pair(cfg_factory, tmp_path, mode=mode) as (client, fabric, p, _, path):
        prefix = await _initial(client)
        fabric.delay_next_prefill(lambda body: body["prompt"] == prefix, 0.05)
        await _event(client, prefix)
        await _until(lambda: len(p.requests) == 2)
        assert await _resume(client, prefix, 1) == "D"
        assert _records(path, "request")[-1]["late_wait_s"] == 0
    [stage] = _records(path, "staging")
    assert stage["final_state"] == "UNUSED" and stage["wasted_tokens"] > 0
    assert stage["t_done"] > stage["t_send"]


@pytest.mark.parametrize("mode", ["pull", "recompute"])
async def test_session_end_and_shutdown_drain_sent_warmup(cfg_factory, tmp_path, mode):
    async with _pair(cfg_factory, tmp_path, mode=mode) as (client, fabric, p, _, path):
        prefix = await _initial(client)
        fabric.delay_next_prefill(lambda body: body["prompt"] == prefix, 0.05)
        await _event(client, prefix)
        await _until(lambda: len(p.requests) == 2)
        await client.post("/agentic/session_end", json={"session_id": "s", "status": "ok"})
        assert _records(path, "session_end")[-1]["open_staging"] == 1
    [stage] = _records(path, "staging")
    assert stage["final_state"] == "ABANDONED" and stage["status"] == "ready"


async def test_stale_and_unknown_events_do_not_start_warmups(cfg_factory, tmp_path):
    async with _pair(cfg_factory, tmp_path) as (client, _, p, _, path):
        prefix = await _initial(client)
        assert await _resume(client, prefix, 1) == "D"
        await _event(client, prefix)
        await _event(client, prefix, sid="never-seen")
        assert len(p.requests) == 1
        assert [row["reason"] for row in _records(path, "tool_call")] == ["stale_event", "unknown_session"]


async def test_wrong_event_prefix_does_not_train_predictor(cfg_factory, tmp_path):
    async with _pair(cfg_factory, tmp_path, policy="predictive") as (client, _, _, _, path):
        prefix = await _initial(client)
        await _event(client, prefix, prefix_delta=1, name="get_document")
        assert await _resume(client, prefix, 1) == "D"
        assert _records(path, "tool_call")[-1]["reason"] == "prefix_mismatch"
        assert not _records(path, "predictor_update")


async def test_corrected_tool_event_can_stage_after_wrong_prefix(cfg_factory, tmp_path):
    async with _pair(cfg_factory, tmp_path) as (client, _, p, _, path):
        prefix = await _initial(client)
        await _event(client, prefix, prefix_delta=1)
        await _event(client, prefix)
        assert [row["reason"] for row in _records(path, "tool_call")] == ["prefix_mismatch", "staged"]
        assert len(p.requests) == 2


async def test_old_warmup_cannot_restore_invalidated_cache_coverage():
    turn = Turn(0)
    session = SessionState("s", "qwen", "before", turn, prefix=list(range(128)))
    old_epoch = session.cache_epoch
    session.invalidate_cache()
    session.cache_salt = "after"
    session.record_warmed_prefix(session.prefix.copy(), old_epoch)
    assert session.p_len == 0


async def test_turn_is_committed_before_sending_done(cfg_factory, tmp_path):
    observed_turns = []

    def observe(path):
        request = _records(path, "request")[-1]
        assert request["error"] is None
        observed_turns.append(request["turn_idx"])

    async with _pair(cfg_factory, tmp_path, policy="upstream_offload", observe_terminal=observe) as (
        client,
        _,
        _,
        _,
        _,
    ):
        prefix = await _initial(client)
        assert await _resume(client, prefix, 1) == "D>P>D"
    assert observed_turns == [0, 1]


@pytest.mark.parametrize(
    ("maximum", "prefix_delta", "kind", "reason"),
    [(1, 0, "tool", "staged"), (96, 1, "tool", "prefix_mismatch"), (96, 0, "user", "non_tool")],
)
async def test_stage_admission_and_pull_fallback(cfg_factory, tmp_path, maximum, prefix_delta, kind, reason):
    async with _pair(cfg_factory, tmp_path) as (client, _, p, _, path):
        prefix = await _initial(client, maximum=maximum)
        await _event(client, prefix, kind=kind, name=None if kind == "user" else "search", prefix_delta=prefix_delta)
        [decision] = _records(path, "tool_call")
        assert decision["reason"] == reason
        if decision["decision"]:
            assert decision["mode"] == "recompute"
            await _until(lambda: len(p.requests) == 2)
            assert p.requests[-1]["kv_in"] is None


async def test_p_cap_counts_existing_prefills(cfg_factory, tmp_path):
    async with _pair(cfg_factory, tmp_path, p_inflight_cap=1) as (client, fabric, p, _, path):
        prefix = await _initial(client)
        fabric.delay_next_prefill(lambda body: True, 0.05)
        other = asyncio.create_task(_initial(client, sid="occupies-P"))
        await _until(lambda: len(p.requests) == 2)
        await _event(client, prefix)
        assert _records(path, "tool_call")[-1]["reason"] == "p_inflight_cap"
        await other
        assert len(p.requests) == 2


async def test_competing_tool_calls_cannot_overbook_one_p_slot(cfg_factory, tmp_path):
    async with _pair(cfg_factory, tmp_path, p_inflight_cap=1) as (client, fabric, p, _, path):
        first, second = await asyncio.gather(_initial(client, sid="first"), _initial(client, sid="second"))
        fabric.delay_next_prefill(lambda body: True, 0.05)
        await asyncio.gather(_event(client, first, sid="first"), _event(client, second, sid="second"))
        assert sorted(row["reason"] for row in _records(path, "tool_call")) == ["p_inflight_cap", "staged"]
        assert len(p.requests) == 3


async def test_direct_d_handle_supersedes_older_coverage(cfg_factory, tmp_path):
    async with _pair(cfg_factory, tmp_path, policy="reactive", direct_handle=True) as (client, _, p, d, path):
        prefix = await _initial(client)
        assert await _resume(client, prefix, 1) == "D"
        short_prompt = prefix + [6000]
        extended = short_prompt + gen_tokens(short_prompt, 96) + [6001] * 24
        response = await client.post("/v1/completions", json=_body(extended, 2, 24))
        assert response.headers["x-agentic-route"] == "D>P>D"
        assert p.requests[-1]["kv_in"]["remote_request_id"] == d.requests[-2]["request_id"]
        assert _records(path, "request")[-1]["m_r"] == 1


async def test_no_staging_work_when_p_has_every_prefix_token():
    executor = Executor("http://p", "http://d", 1)
    manager = StagingManager(
        executor, DecisionLog(None, "test", "stage_always"), StagingConfig("pull", 1, 1, 16), 1, 64
    )
    try:
        assert manager.admission_reason(0, 0) == Reason.M_ZERO
    finally:
        await executor.aclose()


async def test_cancellation_drops_an_unsent_warmup(tmp_path):
    transport = httpx.MockTransport(lambda _: pytest.fail("an unsent warm-up must not reach P"))
    executor = Executor("http://p", "http://d", 1, transport)
    path = tmp_path / "staging.jsonl"
    log = DecisionLog(path, "test", "stage_always")
    manager = StagingManager(executor, log, StagingConfig("pull", 1, 1, 16), 1, 64)
    turn = Turn(0)
    session = SessionState("s", "qwen", None, turn, prefix=list(range(128)))
    try:
        warmup = manager.start(session, turn, "pull")
        manager.close(warmup, StageState.ABANDONED)
        await manager.aclose()
    finally:
        log.close()
        await executor.aclose()
    [stage] = _records(path, "staging")
    assert stage["final_state"] == "ABANDONED"
    assert stage["t_send"] is None and not stage["handle_consumed"]


async def test_warmup_wait_for_response_times_out(cfg_factory, tmp_path):
    async with _pair(cfg_factory, tmp_path, response_wait_s=0.005) as (client, fabric, p, _, path):
        fabric.delay_next_prefill(lambda body: True, 0.05)
        initial = asyncio.create_task(_initial(client))
        await _until(lambda: len(p.requests) == 1)
        await _event(client, list(range(128)))
        assert _records(path, "tool_call")[-1]["reason"] == "response_not_ready"
        await initial


async def test_tool_event_waits_for_prefix_to_be_finalized(cfg_factory, tmp_path):
    async with _pair(cfg_factory, tmp_path) as (client, fabric, p, _, path):
        fabric.delay_next_prefill(lambda body: True, 0.02)
        initial = asyncio.create_task(_initial(client))
        await _until(lambda: len(p.requests) == 1)
        prompt = list(range(32))
        prefix = prompt + gen_tokens(prompt, 96)
        await _event(client, prefix)
        assert await initial == prefix
        assert _records(path, "tool_call")[-1]["decision"]
        await _until(lambda: len(p.requests) == 2)
        assert p.requests[-1]["prompt"] == prefix


async def test_proxy_never_sends_expired_handle(cfg_factory, tmp_path):
    async with _pair(cfg_factory, tmp_path, policy="reactive", ttl=0) as (client, _, p, _, path):
        prefix = await _initial(client)
        assert await _resume(client, prefix, 24) == "P>D"
        assert p.requests[-1]["kv_in"]["remote_block_ids"] is None
        assert _records(path, "request")[-1]["handle_state"] == "expired"


async def test_bad_metadata_does_not_spend_handle_and_mismatch_routes_fresh(cfg_factory, tmp_path):
    async with _pair(cfg_factory, tmp_path, policy="upstream_offload") as (client, _, p, _, path):
        prefix = await _initial(client)
        malformed = _body(prefix + [6], 1, 2)
        response = await client.post("/v1/completions", json=malformed)
        assert response.status_code == 400
        assert len(p.requests) == 1
        assert await _resume(client, [9] + prefix[1:], 24) == "P>D"
        assert p.requests[-1]["kv_in"]["remote_block_ids"] is None
        assert _records(path, "request")[-1]["route_reason"] == "prefix_mismatch"


async def test_truth_is_logged_but_not_visible_to_other_policies(cfg_factory, tmp_path, monkeypatch):
    original = StageAlways.decide_staging

    def check(self, session, event):
        assert event.oracle is None
        return original(self, session, event)

    monkeypatch.setattr(StageAlways, "decide_staging", check)
    async with _pair(cfg_factory, tmp_path, policy="stage_always") as (client, _, _, _, path):
        await _event(client, await _initial(client))
        [event] = _records(path, "tool_call")
        assert event["decision"] and event["truth_new_tokens"] == 24 and event["truth_wait_s"] == 1
