"""Tests that the lab scores shipped designs through the proxy implementations."""

from __future__ import annotations

import pytest

from analysis.predictors import PREDICTOR_REGISTRY, ShippedPredictor
from proxy.predictors import PREDICTORS, make_predictor
from tests.analysis.predictor_helpers import arg_separable_dataset

THRESHOLDS = (32.0, 512.0, 2048.0)


@pytest.mark.parametrize("name", sorted(PREDICTORS))
def test_registry_wraps_each_shipped_design(name: str) -> None:
    predictor = PREDICTOR_REGISTRY[name]()

    assert isinstance(predictor, ShippedPredictor)
    assert isinstance(predictor._predictor, PREDICTORS[name])
    assert predictor.name == name
    assert predictor.family == predictor._predictor.family


@pytest.mark.parametrize("name", ["baseline_empirical", "arg_hashed_linear", "session_markov"])
def test_adapter_matches_directly_driven_proxy_predictor(name: str) -> None:
    turns, test_short, test_long = arg_separable_dataset()
    split = len(turns) // 2

    adapter = ShippedPredictor(name)
    direct = make_predictor(name)

    adapter.fit_offline(turns[:split])
    direct.fit_offline(turns[:split])

    for labeled in turns[split:]:
        adapter.update(labeled.features, labeled.append_tokens, labeled.wait_s)
        direct.update_turn(labeled.features, labeled.append_tokens, labeled.wait_s)

    for turn in (test_short, test_long):
        for threshold in THRESHOLDS:
            assert adapter.predict(turn, threshold) == direct.predict_turn(turn, threshold)
