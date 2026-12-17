"""Verify gate request sequences."""

from __future__ import annotations

from bench.gates import sequences


def test_divergence_at_an_exact_tie_is_reported_separately() -> None:
    seq = sequences.Sequence("G1x", "salt", prefix=[1, 2], appends=[[3]], outputs=[[5, 6, 7], [8, 9]])
    seq.margins = [[1.0, 0.0, 2.0], [1.0, 1.0]]

    tied = seq.compare(0, [[5, 4, 7]])
    assert tied == {"equal": False, "first_divergence": 1, "reference_margin": 0.0, "tie": True}
    assert seq.compare(1, [[5, 4, 7], [8, 9]])["equal"] is None

    real = seq.compare(0, [[4, 6, 7]])
    assert real == {"equal": False, "first_divergence": 0, "reference_margin": 1.0, "tie": False}
