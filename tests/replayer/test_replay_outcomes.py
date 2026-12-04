"""Verify completion length checks during replay."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from common.util import read_jsonl
from replayer.replay import Replayer, ReplayOptions
from replayer.session import SessionPlan, TurnPlan
from tests.support.config import ConfigFactory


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
