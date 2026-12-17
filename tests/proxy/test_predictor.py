"""Verify empirical history selection, updates, and preload."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from common.util import write_jsonl
from proxy.predictor import Estimate, TurnContext
from proxy.predictors import ProxyPredictor, make_predictor


def _turn(categories: Any) -> TurnContext:
    return TurnContext("s", 0, "b", tuple(categories) if isinstance(categories, list) else categories)


def _predict(predictor: ProxyPredictor, categories: list[str | None], threshold: float) -> Estimate:
    return predictor.predict_turn(_turn(categories), threshold)


def _update(predictor: ProxyPredictor, categories: Any, append_tokens: Any, wait_s: Any) -> None:
    predictor.update_turn(_turn(categories), append_tokens, wait_s)


def _baseline(min_history: int = 0, default_p_long: float = 0.0) -> ProxyPredictor:
    return make_predictor("baseline_empirical", min_history, default_p_long)


def test_cutoffs_and_fractional_threshold() -> None:
    predictor = _baseline(2, 0.1)
    assert _predict(predictor, ["cat"], 10) == Estimate(0.1, (), "default", 0)
    _update(predictor, ["cat"], 9, 1)
    _update(predictor, ["cat"], 10, 2)
    assert _predict(predictor, ["cat"], 10) == Estimate(0.1, (), "default", 2)

    _update(predictor, ["git"], 12, 3)
    assert _predict(predictor, ["cat"], 10) == Estimate(2 / 3, (1, 2, 3), "global", 3)
    assert _predict(predictor, ["unknown"], 10.1) == Estimate(1 / 3, (1, 2, 3), "global", 3)

    before_resume = _predict(predictor, ["cat"], 10)
    _update(predictor, ["cat"], 10, 4)
    assert before_resume == Estimate(2 / 3, (1, 2, 3), "global", 3)
    assert _predict(predictor, ["cat"], 10) == Estimate(2 / 3, (1, 2, 4), "category", 3)
    assert _predict(predictor, ["cat"], float("inf")).p_long == 0


def test_only_single_tool_turns_train_categories() -> None:
    predictor = _baseline()
    _update(predictor, ["short"], 5, 2)
    _update(predictor, ["long"], 20, 3)
    _update(predictor, ["short", "long"], 30, 7)
    _update(predictor, ["long", None], 15, 11)
    _update(predictor, [None], 999, 13)

    assert _predict(predictor, ["short", "long", None], 10) == Estimate(1, (3,), "category", 1)
    assert _predict(predictor, ["short", "long"], 99) == Estimate(0, (2,), "category", 1)
    assert _predict(predictor, ["unknown"], 10) == Estimate(3 / 4, (2, 3, 7, 11, 13), "global", 4)
    assert _predict(predictor, [None], 10) == Estimate(0, (), "default", 4)


def test_preload_scales_waits_preserving_online_sample_counts(tmp_path: Path) -> None:
    path = tmp_path / "history.jsonl"
    header = {"benchmark": "browsecomp-plus", "source_sha256": "a" * 64, "train_session_ids": ["one", "empty"]}

    def row(turn_idx: int, categories: list[str | None], append_tokens: int, wait_s: float) -> dict[str, object]:
        return {
            "session_id": "one",
            "turn_idx": turn_idx,
            "wait_s": wait_s,
            "append_tokens": append_tokens,
            "categories": categories,
        }

    write_jsonl(
        path,
        [
            header,
            row(0, ["search"], 5, 2),
            row(1, ["search", "get_document"], 50, 3),
            row(2, ["search", None], 30, 7),
            row(3, [None], 999, 9),
            row(4, ["search"], 15, 4),
        ],
    )

    predictor = _baseline()

    assert predictor.preload(path, latency_scale=0.5) == {
        "history_file": str(path),
        "benchmark": "browsecomp-plus",
        "source_sha256": "a" * 64,
        "n_turns": 5,
        "n_training_sessions": 2,
        "latency_scale": 0.5,
    }

    assert _predict(predictor, ["search"], 10) == Estimate(1 / 2, (1.0, 2.0), "category", 2)
    assert _predict(predictor, ["get_document"], 10) == Estimate(3 / 4, (1.0, 1.5, 3.5, 4.5, 2.0), "global", 4)


@pytest.mark.parametrize(
    ("row", "error"),
    [
        ({"session_id": "eval"}, "invalid training session"),
        ({"categories": "cat"}, "nonempty list"),
        ({"categories": []}, "nonempty list"),
        ({"categories": [""]}, "nonempty strings"),
        ({"append_tokens": -1}, "append_tokens"),
        ({"append_tokens": True}, "append_tokens"),
        ({"wait_s": float("nan")}, "wait_s"),
    ],
)
def test_preload_rejects_invalid_rows_without_partial_mutation(
    tmp_path: Path, row: dict[str, object], error: str
) -> None:
    path = tmp_path / "bad.jsonl"
    turn = {"session_id": "train", "turn_idx": 0, "wait_s": 1, "append_tokens": 10, "categories": ["cat"]}

    write_jsonl(
        path,
        [
            {"benchmark": "swebench-verified", "source_sha256": "a" * 64, "train_session_ids": ["train"]},
            turn,
            {**turn, "turn_idx": 1, **row},
        ],
    )

    predictor = _baseline()
    with pytest.raises(ValueError, match=error):
        predictor.preload(path)

    assert _predict(predictor, ["cat"], 10) == Estimate(0, (), "default", 0)


def test_preload_rejects_duplicate_turns(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.jsonl"
    turn = {"session_id": "train", "turn_idx": 0, "wait_s": 1, "append_tokens": 10, "categories": ["cat"]}
    header = {"benchmark": "swebench-verified", "source_sha256": "a" * 64, "train_session_ids": ["train"]}
    write_jsonl(path, [header, turn, turn])

    with pytest.raises(ValueError, match="duplicate training turn"):
        _baseline().preload(path)


@pytest.mark.parametrize(
    ("categories", "append_tokens", "wait_s", "error"),
    [
        ("cat", 1, 1.0, "nonempty list"),
        ([], 1, 1.0, "nonempty list"),
        (["cat"], True, 1.0, "append_tokens"),
        (["cat"], 1, -1.0, "wait_s"),
    ],
)
def test_update_rejects_invalid_turns(categories: Any, append_tokens: Any, wait_s: float, error: str) -> None:
    predictor = _baseline()
    with pytest.raises(ValueError, match=error):
        _update(predictor, categories, append_tokens, wait_s)

    assert _predict(predictor, ["cat"], 1) == Estimate(0, (), "default", 0)
