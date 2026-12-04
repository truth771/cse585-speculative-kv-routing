"""Verify the pinned model snapshot and its validation."""

import json
from pathlib import Path

import pytest

from analysis.model import cost, spec

ROOT = Path(__file__).parents[1]
MODEL_SNAPSHOT = ROOT / "analysis/model/qwen3_1_7b.json"


@pytest.fixture(scope="module")
def p() -> cost.Parameters:
    return spec.spec_parameters()


def test_pinned_runtime_shape_matches_unique_checkpoint_weights(p: cost.Parameters) -> None:
    stored_elements = 4_063_479_808 // 2
    duplicate_tied_head_elements = 151_936 * 2_048

    assert p.model.parameters == stored_elements - duplicate_tied_head_elements
    assert p.model.kv_bytes_per_token == 114_688
    assert p.model.attention_flops_per_pair == 229_376


@pytest.mark.parametrize(
    ("field", "invalid_value"),
    [
        ("hidden_size", None),
        ("intermediate_size", -1),
        ("vocab_size", 32.5),
        ("max_position_embeddings", True),
        ("tie_word_embeddings", "true"),
        ("attention_bias", 0),
        ("torch_dtype", "float32"),
    ],
)
def test_spec_rejects_malformed_snapshot_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, invalid_value: object
) -> None:
    snapshot = json.loads(MODEL_SNAPSHOT.read_text(encoding="utf-8"))
    if invalid_value is None:
        del snapshot[field]
    else:
        snapshot[field] = invalid_value
    (tmp_path / MODEL_SNAPSHOT.name).write_text(json.dumps(snapshot), encoding="utf-8")
    monkeypatch.setattr(spec, "__file__", str(tmp_path / "spec.py"))

    with pytest.raises(
        ValueError,
        match=field if field not in {"tie_word_embeddings", "attention_bias", "torch_dtype"} else "tied BF16",
    ):
        spec.spec_parameters()
