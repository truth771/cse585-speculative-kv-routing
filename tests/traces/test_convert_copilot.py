"""Test conversion of synthetic Copilot coding-agent sessions."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from traces.convert_copilot import ConversionOptions, SkipSession, convert, convert_session

OPTIONS = ConversionOptions(tokenizer="Qwen/Qwen3-1.7B", revision="revision")


def _call(
    message_id: str,
    prompt: int,
    completion: int,
    cached: int,
    timestamp: str = "2026-06-06T11:02:00.000000000Z",
    duration_ms: float = 2000.0,
    initiator: str = "agent",
) -> dict[str, Any]:
    return {
        "message_id": message_id,
        "timestamp": timestamp,
        "duration_ms": duration_ms,
        "initiator_type": initiator,
        "model": "Model A",
        "tokens": {"prompt": prompt, "completion": completion, "cached": cached},
    }


def _batch(request_id: str, duration_ms: float, names: list[str]) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "duration_ms": duration_ms,
        "function_calls": [{"name": name, "status": 1, "duration_ms": duration_ms} for name in names],
    }


def _session(**overrides: Any) -> dict[str, Any]:
    session = {
        "session_id": "abc",
        "date": "2026-06-06",
        "turns": [
            {
                "turn_id": "t0",
                "llm_calls": [
                    _call("m0", prompt=10_000, completion=100, cached=0, initiator="user"),
                    _call("m1", prompt=12_100, completion=50, cached=10_000),
                    _call("m2", prompt=12_400, completion=80, cached=500),
                ],
                "tool_batches": [_batch("m0", 3_500, ["read_file", "grep"]), _batch("m1", 90_000, ["run_in_terminal"])],
            },
            {
                "turn_id": "t1",
                "llm_calls": [
                    _call(
                        "m3",
                        prompt=12_900,
                        completion=40,
                        cached=12_400,
                        timestamp="2026-06-06T11:05:00.000000000Z",
                        initiator="user",
                    ),
                ],
                "tool_batches": [],
            },
        ],
    }
    session.update(overrides)
    return session


def test_tool_resume_uses_cached_prefix_and_batch_wait() -> None:
    session = convert_session(_session(), OPTIONS)

    assert session.initial_len_tokens == 10_000
    assert session.final_len_tokens == 40

    first = session.turns[0]
    assert first.assistant_len_tokens == 100
    assert first.wait_s == pytest.approx(3.5)
    assert first.parallel
    assert [o.name for o in first.observations] == ["read_file", "grep"]
    assert sum(o.output_len_tokens for o in first.observations) == 2_100


def test_cold_provider_cache_falls_back_to_previous_prompt() -> None:
    session = convert_session(_session(), OPTIONS)

    # m2 hit only 500 of m1's 12,100 prompt tokens, so the reused prefix is the previous prompt.
    assert session.turns[1].observations[0].output_len_tokens == 12_400 - 12_100


def test_user_turn_wait_is_modeled_from_timestamps() -> None:
    session = convert_session(_session(), OPTIONS)

    user = session.turns[2]
    assert not user.parallel
    assert user.observations[0].kind == "user"
    assert user.observations[0].latency_source == "modeled"
    # m2 starts at 11:02:00 and lasts 2 s; m3 starts at 11:05:00.
    assert user.wait_s == pytest.approx(178.0)
    assert user.observations[0].output_len_tokens == 12_900 - 12_400


def test_tool_batch_ending_a_user_turn_precedes_the_user_reply() -> None:
    raw = _session()
    raw["turns"][0]["tool_batches"].append(_batch("m2", 200_000, ["grep"]))

    turn = convert_session(raw, OPTIONS).turns[2]

    assert [o.kind for o in turn.observations] == ["tool", "user"]
    assert sum(o.output_len_tokens for o in turn.observations) == 12_900 - 12_400
    # The batch outlasts the timestamp gap, so the wait is the batch duration.
    assert turn.wait_s == pytest.approx(200.0)
    assert turn.observations[1].latency_s == pytest.approx(200.0)


def test_wait_cap_records_the_recorded_wait() -> None:
    session = convert_session(_session(), ConversionOptions("Qwen/Qwen3-1.7B", "revision", max_wait_s=60))

    assert [t.wait_s for t in session.turns] == [pytest.approx(3.5), 60, 60]
    assert session.meta["capped_waits"] == [[1, 90.0], [2, 178.0]]
    assert session.turns[2].observations[0].latency_s == 60


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda s: s["turns"][0]["llm_calls"][1]["tokens"].update(cached=None), "missing_tokens"),
        (lambda s: s["turns"][0]["llm_calls"][2]["tokens"].update(prompt=41_000), "over_context"),
        (lambda s: s["turns"][0]["tool_batches"].pop(), "resume_without_tool_batch"),
        (lambda s: s.update(turns=[{"llm_calls": [s["turns"][0]["llm_calls"][0]]}]), "single_call"),
    ],
)
def test_unrepresentable_sessions_are_skipped(change: Any, reason: str) -> None:
    raw = _session()
    change(raw)

    with pytest.raises(SkipSession, match=reason):
        convert_session(raw, OPTIONS)


def test_convert_reads_shards_and_counts_outcomes(tmp_path: Path) -> None:
    shard_dir = tmp_path / "date=2026-06-06"
    shard_dir.mkdir()
    bad = _session(session_id="bad")
    bad["turns"][0]["llm_calls"][0]["tokens"]["prompt"] = None
    with gzip.open(shard_dir / "shard-0000.jsonl.gz", "wt") as f:
        for raw in (_session(), bad):
            f.write(json.dumps(raw) + "\n")

    sessions, report = convert([tmp_path], ConversionOptions("Qwen/Qwen3-1.7B", "revision", max_wait_s=60))

    assert [s.session_id for s in sessions] == ["azure-ghcp-coding-agent-2026:abc"]
    assert report.n_raw == 2
    assert report.n_written == 1
    assert report.skip_reasons == {"missing_tokens": 1}
    assert report.n_capped_waits == 2
