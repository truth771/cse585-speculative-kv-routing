from __future__ import annotations

from pathlib import Path

from bench.gate_sessions import append_lengths, gate_sessions, main
from traces.schema import load_sessions


def test_gate_sessions_cover_every_prefix_and_append() -> None:
    sessions = gate_sessions(block_size=16)

    shapes = {(s.initial_len_tokens, s.turns[0].observations[0].output_len_tokens) for s in sessions}
    assert shapes == {(x, a) for x in (4096, 16384) for a in (64, 48, 8192)}
    assert append_lengths(32) == (64, 64, 8192)


def test_gate_sessions_are_text_less_with_recorded_ten_second_waits() -> None:
    for session in gate_sessions():
        assert not session.has_text
        assert session.chat_template_kwargs == {"enable_thinking": False}
        assert session.meta["tokenizer_revision"]
        for turn in session.turns:
            assert turn.wait_s == 10.0
            assert all(o.latency_source == "recorded" and o.latency_s == 10.0 for o in turn.observations)


def test_gate_sessions_round_trip_through_the_schema(tmp_path: Path) -> None:
    out = tmp_path / "gate.jsonl"

    assert main([str(out), "--wait-s", "2"]) == 0

    loaded = load_sessions(out)
    assert len(loaded) == 6
    assert {t.wait_s for s in loaded for t in s.turns} == {2.0}
