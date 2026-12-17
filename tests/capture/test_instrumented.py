"""Test how streamed responses are recorded in the request journal."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from common.util import read_jsonl


@pytest.mark.parametrize(("content", "done"), [("", True), ("partial", False)])
def test_stream_records_partial_evidence_and_first_content(tmp_path: Path, content: str, done: bool) -> None:
    pytest.importorskip("minisweagent")
    from capture.instrumented import AttemptEvents, InstrumentedTextModel

    path = tmp_path / "events.jsonl"
    events = AttemptEvents(path)
    model = InstrumentedTextModel(api_base="http://capture.example", events=events, model_name="hosted_vllm/test")
    assert model.client.timeout is not None
    assert model.client.timeout.connect == 30
    assert model.client.timeout.read == 900
    model.client.close()

    sse = (
        'data: {"prompt_token_ids":[1],"choices":'
        f'[{{"delta":{{"content":"{content}"}},"token_ids":[99],"finish_reason":"stop"}}]}}\n\n'
        'data: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1}}\n\n'
    )
    if done:
        sse += "data: [DONE]\n\n"

    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, text=sse))) as client:
        model.client = client

        try:
            messages = [{"role": "user", "content": "test"}]

            if done:
                model._query(messages)
            else:
                with pytest.raises(RuntimeError, match="stream ended before its usage and finish records"):
                    model._query(messages)
        finally:
            events.close()

    [request] = read_jsonl(path)
    assert request["token_ids"] == [99]
    assert request["content"] == content
    assert (request["error"] is None) is done
    assert (request["t_first_token"] is not None) is bool(content)
