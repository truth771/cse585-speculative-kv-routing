"""Synthetic replay inputs shared by the offline predictor tests."""

from __future__ import annotations

import pytest

from analysis import predictor_split
from proxy.predictor import TurnContext
from proxy.predictors import turns
from replayer import tokens
from traces import schema


class SyntheticTokenizer:
    """Keep recorded output lengths while adding fixed prompt overhead."""

    def __init__(self, _name: str, *_args: object, **_kwargs: object) -> None:
        pass

    def initial_prompt_ids(self, session: schema.Session) -> list[int]:
        """Return synthetic IDs at the recorded prompt length, or ten by default."""
        return [1] * (session.initial_len_tokens or 10)

    def observation_segment_ids(self, observations: list[schema.Observation], _key: object) -> list[int]:
        """Return synthetic IDs with five overhead tokens and the recorded lengths."""
        lengths = [observation.output_len_tokens for observation in observations]
        return [1] * (sum(lengths) + 5)


def synthetic_settings(monkeypatch: pytest.MonkeyPatch, max_model_len: int = 1024) -> turns.PlannerSettings:
    """Use a download-free tokenizer and a fixed context budget."""
    monkeypatch.setattr(tokens, "ChatTokenizer", SyntheticTokenizer)
    return turns.PlannerSettings(max_model_len=max_model_len, margin_tokens=0, filler_corpus=None, filler_seed=0)


def synthetic_session(benchmark: str, training: bool, turns: list[schema.Turn]) -> schema.Session:
    """Build a session whose ID hashes to the requested partition."""
    session_id = next(
        candidate
        for i in range(100)
        if predictor_split.is_training_session(candidate := f"{benchmark}:{i}") == training
    )

    return schema.Session(
        session_id=session_id,
        source=f"{benchmark}/synthetic",
        tokenizer="synthetic",
        initial_len_tokens=10,
        final_len_tokens=1,
        turns=turns,
        meta={"benchmark": benchmark},
    )


def make_turn(
    session_id: str,
    turn_idx: int,
    category: str | None,
    name: str,
    command: str,
    prefix_tokens: int = 200,
    assistant_tokens: int = 40,
) -> TurnContext:
    categories = (category,)
    tool_calls = ({"name": name, "args": {"command": command}},) if category is not None else ()

    return TurnContext(
        session_id=session_id,
        turn_idx=turn_idx,
        benchmark="synthetic",
        categories=categories,
        tool_calls=tool_calls,
        prefix_tokens=prefix_tokens,
        assistant_tokens=assistant_tokens,
    )
