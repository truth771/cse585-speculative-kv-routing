"""Synthetic replay inputs shared by the offline predictor tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from analysis import _predictor_traces, predictor_split
from replayer import tokens
from traces import schema


class SyntheticTokenizer:
    """Keep recorded output lengths while adding fixed prompt overhead."""

    def __init__(self, _name: str, *_args: object, **_kwargs: object) -> None:
        pass

    def initial_prompt_ids(self, session: schema.Session) -> list[int]:
        """Return synthetic IDs at the recorded prompt length, or ten by default."""

        return [1] * (session.initial_len_tokens or 10)

    def observation_segment_ids(
        self, observations: list[schema.Observation], _key: object
    ) -> tuple[list[int], list[int]]:
        """Return synthetic IDs with five overhead tokens and the recorded lengths."""

        lengths = [observation.output_len_tokens for observation in observations]
        return [1] * (sum(lengths) + 5), lengths


def synthetic_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, max_model_len: int = 1024
) -> _predictor_traces.ReplaySettings:
    """Use a download-free tokenizer and a constant two-second tool wait."""

    monkeypatch.setattr(tokens, "ChatTokenizer", SyntheticTokenizer)
    latency = tmp_path / "latency.yaml"
    latency.write_text("default: {dist: constant, value_s: 2}\n", encoding="utf-8")
    return _predictor_traces.ReplaySettings(max_model_len=max_model_len, margin_tokens=0, latency_model=latency)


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
