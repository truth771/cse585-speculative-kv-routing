"""Verify the contract every registered predictor design must satisfy.

Shipped designs wrap proxy predictors, which raise on negative or non-finite
waits, so their stream carries only valid or missing waits.
"""

from __future__ import annotations

import math

import pytest

from analysis.predictors import PREDICTOR_REGISTRY, ShippedPredictor
from proxy.predictor import Estimate
from proxy.predictors.base import LabeledTurn
from tests.analysis.predictor_helpers import arg_separable_dataset, make_turn

THRESHOLDS = (0.0, 32.0, 128.0, 512.0, 2048.0, 8192.0, math.inf)


def _stream(*, valid_waits_only: bool, count: int = 120) -> list[LabeledTurn]:
    """Return a mixed stream, with invalid waits unless the design rejects them."""
    waits = [0.25, None, 0.5, 0.0] if valid_waits_only else [0.25, None, -1.0, math.nan]
    return [
        LabeledTurn(make_turn(f"stream-{i % 12}", i, "bash", "bash", "git status", 400, 30), 100 + i % 50, waits[i % 4])
        for i in range(count)
    ]


@pytest.mark.parametrize("name", PREDICTOR_REGISTRY)
def test_predictor_contract(name: str) -> None:
    model = PREDICTOR_REGISTRY[name]()
    turns, short, long = arg_separable_dataset(n_sessions=12)
    non_tool = make_turn("eval-none", 0, None, "", "", 100, 10)

    assert model.predict(long, 512.0) == Estimate(0.0, (), "default", 0)

    model.fit_offline(turns)
    for item in _stream(valid_waits_only=isinstance(model, ShippedPredictor)):
        model.update(item.features, item.append_tokens, item.wait_s)

    assert model.predict(non_tool, 512.0).p_long == 0.0
    for probe in (short, long):
        probs = [_checked(model.predict(probe, threshold)) for threshold in THRESHOLDS]
        assert all(a >= b - 1e-12 for a, b in zip(probs, probs[1:], strict=False))

        assert model.predict(probe, 512.0) == model.predict(probe, 512.0)


def _checked(estimate: Estimate) -> float:
    assert 0.0 <= estimate.p_long <= 1.0 and math.isfinite(estimate.p_long)
    assert len(estimate.waits_s) <= 512
    assert all(math.isfinite(w) and w >= 0.0 for w in estimate.waits_s)
    return estimate.p_long
