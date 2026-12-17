"""Verify completion length checks during replay."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

import httpx
import pytest

from common.config import load_config
from common.util import JsonlWriter, read_jsonl
from replayer import replay as replay_module
from replayer.replay import Replayer, ReplayOptions, poll_metrics
from replayer.session import SessionPlan, TurnPlan
from tests.support.config import ConfigFactory


def test_capped_replay_counts_censored_and_unstarted_sessions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    duration = 0.02

    cfg = load_config(
        overrides=[
            "replay.sessions_file=traces/fixtures/sample_sessions.jsonl",
            "replay.rate=0.001",
            f"replay.duration_s={duration}",
        ]
    )

    opts = ReplayOptions.from_config(cfg, "capped")
    plans = [SessionPlan(str(i), str(i), "fixture", [1], [], 1, 1, False, 2) for i in range(2)]
    cancelled = asyncio.Event()

    async def wait_for_cutoff(*args: object) -> dict:
        try:
            await asyncio.sleep(10)
        finally:
            cancelled.set()
        return {}

    async def drive() -> dict:
        player = Replayer(opts, tmp_path)
        monkeypatch.setattr(player, "run_session", wait_for_cutoff)
        try:
            return await player.run(plans)
        finally:
            await player.close()

    result = asyncio.run(drive())

    assert cancelled.is_set()
    assert result["n_scheduled"] == 1
    assert result["n_started"] == result["n_censored"] == result["n_not_started"] == 1
    assert result["n_sessions"] == result["n_failed"] == 0
    interval = result["arrival_interval"]
    assert interval["t_last"] - interval["t_first"] == pytest.approx(duration, abs=0.00001)


def test_fixed_scoring_window_retains_tail_after_sessions_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_config(
        overrides=[
            "replay.sessions_file=traces/fixtures/sample_sessions.jsonl",
            "replay.rate=0.1",
            "replay.duration_s=0.05",
            "replay.measurement_window_s=[0.02,0.05]",
        ]
    )

    opts = ReplayOptions.from_config(cfg, "fixed-window")
    plan = SessionPlan("s", "s", "fixture", [1], [], 1, 1, False, 2)

    async def finish(_plan: SessionPlan, arrival: float, _offset: float) -> dict:
        return {"t_arrival": arrival, "status": "ok"}

    async def drive() -> dict:
        player = Replayer(opts, tmp_path)
        monkeypatch.setattr(player, "run_session", finish)
        try:
            return await player.run([plan])
        finally:
            await player.close()

    result = asyncio.run(drive())
    start = result["arrival_interval"]["t_first"]
    assert result["measurement_window"] == [start + 0.02, start + 0.05]
    assert result["n_ok"] == 1


@pytest.mark.parametrize("ignore_eos", [True, False])
def test_short_output_fails_only_fixed_length_replay(
    cfg_factory: ConfigFactory, tmp_path: Path, ignore_eos: bool
) -> None:
    cfg = cfg_factory("pd", {}, ignore_eos=ignore_eos)
    opts = ReplayOptions.from_config(cfg, "test")
    turn = TurnPlan(0, 2, [3], [], [], 0.0)
    plan = SessionPlan("s", "s", "fixture", [1], [turn], 1, 1, False, 5)
    prompts = []
    events = {}

    def worker(request):
        body = json.loads(request.content)
        if request.url.path != "/v1/completions":
            events[request.url.path] = body
            return httpx.Response(200, json={"ok": True})

        prompts.append(body["prompt"])
        return httpx.Response(
            200, text='data: {"choices":[{"token_ids":[2],"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
        )

    async def drive():
        player = Replayer(opts, tmp_path)
        await player.client.http.aclose()
        player.client.http = httpx.AsyncClient(base_url=opts.target_url, transport=httpx.MockTransport(worker))
        try:
            return await player.run([plan])
        finally:
            await player.close()

    result = asyncio.run(drive())
    requests = list(read_jsonl(tmp_path / "requests.jsonl"))
    [session] = read_jsonl(tmp_path / "sessions.jsonl")
    if ignore_eos:
        assert result["n_failed"] == 1
        assert prompts == [[1]]
        assert len(requests) == 1 and requests[0]["output_len"] == 1
        assert requests[0]["error"] == session["error"] == "length_mismatch: expected 2, got 1"

        assert "/agentic/tool_call" not in events
        assert events["/agentic/session_end"]["status"] == "failed"
    else:
        assert result["n_failed"] == 0
        assert prompts == [[1], [1, 2, 3]]
        assert all(row["error"] is None for row in requests)
        assert events["/agentic/session_end"]["status"] == "ok"


def test_metrics_poll_logs_a_failed_scrape_and_closes_the_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    closed: list[Path | None] = []
    real_close = JsonlWriter.close

    def spy(self: JsonlWriter) -> None:
        closed.append(self.path)
        real_close(self)

    monkeypatch.setattr(JsonlWriter, "close", spy)

    async def drive() -> None:
        stop = asyncio.Event()
        scraped = asyncio.Event()

        class Down:
            def __init__(self, *_args: object, **_kwargs: object) -> None:
                return None

            async def __aenter__(self) -> Down:
                return self

            async def __aexit__(self, *_args: object) -> None:
                return None

            async def get(self, url: str) -> httpx.Response:
                scraped.set()
                return httpx.Response(500, text="down", request=httpx.Request("GET", url))

        monkeypatch.setattr(replay_module.httpx, "AsyncClient", Down)
        task = asyncio.create_task(poll_metrics({"D": "http://worker"}, tmp_path / "poll.jsonl", 30, stop))
        await asyncio.wait_for(scraped.wait(), timeout=1)

        stop.set()
        await asyncio.wait_for(task, timeout=1)

    with caplog.at_level(logging.WARNING, logger="replayer"):
        asyncio.run(drive())

    assert any("metrics poll D" in record.message and "500" in record.message for record in caplog.records)
    assert closed == [tmp_path / "poll.jsonl"]
    assert (tmp_path / "poll.jsonl").read_text() == ""
