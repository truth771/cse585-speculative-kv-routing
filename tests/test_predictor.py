"""Verify empirical history selection, updates, and preload."""

from __future__ import annotations

from pathlib import Path

import pytest

from common.util import write_jsonl
from proxy.predictor import Estimate, Predictor


def test_cutoffs_and_fractional_threshold() -> None:
    predictor = Predictor(min_history=2, default_p_long=0.1)
    assert predictor.predict(["cat"], 10) == Estimate(0.1, (), "default", 0)
    predictor.update(categories=["cat"], lengths=[9], wait_s=1)
    predictor.update(["cat"], [10], 2)
    assert predictor.predict(["cat"], 10) == Estimate(0.1, (), "default", 2)

    predictor.update(["git"], [12], 3)
    assert predictor.predict(["cat"], 10) == Estimate(2 / 3, (1, 2, 3), "global", 3)
    assert predictor.predict(["unknown"], 10.1) == Estimate(1 / 3, (1, 2, 3), "global", 3)

    before_resume = predictor.predict(["cat"], 10)
    predictor.update(["cat"], [10], 4)
    assert before_resume == Estimate(2 / 3, (1, 2, 3), "global", 3)
    assert predictor.predict(["cat"], 10) == Estimate(2 / 3, (1, 2, 4), "category", 3)
    assert predictor.predict(["cat"], float("inf")).p_long == 0


def test_multi_observation_uses_best_category_and_global_turn_wait_once() -> None:
    predictor = Predictor(min_history=0)
    predictor.update(["short"], [5], 2)
    predictor.update(["long"], [20], 3)
    predictor.update(["short", "long"], [5, 25], 7)
    predictor.update(["long", None], [15, 999], 11)
    predictor.update([None], [999], 13)

    assert predictor.predict(["short", "long", None], 10) == Estimate(1, (3,), "category", 3)
    assert predictor.predict(["short", "long"], 99) == Estimate(0, (2,), "category", 2)
    assert predictor.predict(["unknown"], 10) == Estimate(3 / 5, (2, 3, 7, 11, 13), "global", 5)
    assert predictor.predict([None], 10) == Estimate(0, (), "default", 5)


def test_preload_scales_waits_preserving_online_sample_counts(tmp_path: Path) -> None:
    path = tmp_path / "history.jsonl"
    header = {
        "benchmark": "browsecomp-plus",
        "source_sha256": "a" * 64,
        "train_session_ids": ["one", "empty"],
        "non_tool_turn_waits": [{"session_id": "one", "turn_idx": 3, "wait_s": 9}],
    }

    def row(
        turn_idx: int, category: str, length_tokens: int, wait_s: float, **extra: int
    ) -> dict[str, str | int | float]:
        return {
            "session_id": "one",
            "turn_idx": turn_idx,
            "category": category,
            "output_len_tokens": length_tokens,
            "wait_s": wait_s,
            **extra,
        }

    write_jsonl(
        path,
        [
            header,
            row(0, "search", 5, 2),
            row(1, "search", 15, 3),
            row(1, "get_document", 50, 3),
            row(2, "search", 30, 7, observation_count=2),
        ],
    )

    predictor = Predictor(min_history=0)
    assert predictor.preload(path, latency_scale=0.5) == {
        "history_file": str(path),
        "benchmark": "browsecomp-plus",
        "source_sha256": "a" * 64,
        "n_observations": 4,
        "n_training_sessions": 2,
        "latency_scale": 0.5,
    }

    assert predictor.predict(["search"], 10) == Estimate(2 / 3, (1.0,), "category", 3)
    assert predictor.predict(["get_document"], 10) == Estimate(1, (), "category", 1)
    assert predictor.predict(["unknown"], 10) == Estimate(3 / 4, (1.0, 1.5, 3.5, 4.5), "global", 4)


def test_preload_rejects_non_training_session_without_partial_mutation(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    tool = {"session_id": "train", "turn_idx": 0, "category": "cat", "output_len_tokens": 10, "wait_s": 1}
    write_jsonl(
        path,
        [
            {"benchmark": "swebench-verified", "source_sha256": "a" * 64, "train_session_ids": ["train"]},
            tool,
            {**tool, "session_id": "eval"},
        ],
    )

    predictor = Predictor(min_history=0)
    with pytest.raises(ValueError, match="invalid training session"):
        predictor.preload(path)

    assert predictor.predict(["cat"], 10) == Estimate(0, (), "default", 0)
