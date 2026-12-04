"""Provide a deterministic tokenizer double for capture and conversion tests."""

from __future__ import annotations

from collections.abc import Sequence

from traces.schema import Observation, Session


class SyntheticCaptureTokenizer:
    """Provide deterministic counts for synthetic capture and conversion tests."""

    chat_template_kwargs = {"enable_thinking": False}

    def count_text_tokens(self, text: str) -> int:
        return len(text.split())

    def initial_prompt_ids(self, session: Session) -> list[int]:
        assert session.initial_len_tokens is not None
        return [1] * session.initial_len_tokens

    def observation_segment_ids(self, observations: Sequence[Observation], _key: Sequence[object]) -> list[int]:
        [observation] = observations
        length = observation.output_len_tokens
        return [1] * (length + 5)
