"""Verify validation of session and observation data."""

from __future__ import annotations

from typing import Any

import pytest

from tests.support.config import FIXTURES
from traces.schema import Observation, Session, Turn, load_sessions


def test_fixtures_validate() -> None:
    sessions = load_sessions(FIXTURES)
    assert [s.session_id for s in sessions] == ["fixture:swe-like", "fixture:parallel", "fixture:textless"]
    assert sessions[2].has_text is False


@pytest.mark.parametrize(
    "bad",
    [
        dict(kind="tool", output_len_tokens=3),  # tool without a name
        dict(kind="tool", name="bash", output_len_tokens=3, latency_source="recorded"),  # recorded without value
        dict(kind="tool", name="bash", output_len_tokens=3, latency_s=1.0),  # value but source "missing"
        dict(kind="tool", name="bash", output_len_tokens=-1),
        dict(kind="tool", name="bash", output_len_tokens=3, surprise=1),  # unknown field
    ],
)
def test_observation_rejects(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        Observation(**bad)


def test_session_rejects_textless_without_length() -> None:
    turn = Turn(turn_idx=0, assistant_len_tokens=5, observations=[Observation(kind="user", output_len_tokens=2)])
    with pytest.raises(ValueError):
        Session(session_id="x", source="s", tokenizer="t", turns=[turn], final_len_tokens=3)


def test_session_rejects_misnumbered_turns() -> None:
    turn = Turn(turn_idx=1, assistant_len_tokens=5, observations=[Observation(kind="user", output_len_tokens=2)])
    with pytest.raises(ValueError):
        Session(session_id="x", source="s", tokenizer="t", initial_len_tokens=10, turns=[turn], final_len_tokens=3)
