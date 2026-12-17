"""Registry and factory for live proxy predictors."""

from __future__ import annotations

from proxy.predictors.argument import HashedLinearArgPredictor, SubcommandHierarchyPredictor
from proxy.predictors.base import LabeledTurn, ProxyPredictor
from proxy.predictors.classical import GbdtResidualPredictor, KnnTfidfPredictor
from proxy.predictors.hybrid import (
    ArgSessionLinearPredictor,
    GbdtTextStackPredictor,
    OnlineHedgeEnsemblePredictor,
)
from proxy.predictors.neural import FeatureMlpPredictor
from proxy.predictors.statistical import BaselineEmpiricalPredictor, SessionMarkovPredictor

PREDICTORS: dict[str, type[ProxyPredictor]] = {
    "baseline_empirical": BaselineEmpiricalPredictor,
    "session_markov": SessionMarkovPredictor,
    "arg_subcommand_hierarchy": SubcommandHierarchyPredictor,
    "arg_hashed_linear": HashedLinearArgPredictor,
    "classic_knn_tfidf": KnnTfidfPredictor,
    "classic_gbdt": GbdtResidualPredictor,
    "nn_feature_mlp": FeatureMlpPredictor,
}

PREDICTORS.update(
    {
        "hybrid_arg_session_linear": ArgSessionLinearPredictor,
        "hybrid_gbdt_with_text_oof": GbdtTextStackPredictor,
        "hybrid_online_hedge_ensemble": OnlineHedgeEnsemblePredictor,
    }
)

__all__ = [
    "ArgSessionLinearPredictor",
    "BaselineEmpiricalPredictor",
    "FeatureMlpPredictor",
    "GbdtResidualPredictor",
    "GbdtTextStackPredictor",
    "HashedLinearArgPredictor",
    "KnnTfidfPredictor",
    "LabeledTurn",
    "OnlineHedgeEnsemblePredictor",
    "PREDICTORS",
    "ProxyPredictor",
    "SessionMarkovPredictor",
    "SubcommandHierarchyPredictor",
    "make_predictor",
]


def make_predictor(
    name: str,
    min_history: int = 20,
    default_p_long: float = 0.0,
    *,
    online_adapt: bool = True,
) -> ProxyPredictor:
    """Instantiate a registered proxy predictor by name.

    Args:
        name: Registered predictor slug in ``PREDICTORS``.
        min_history: Minimum tool turns before non-pretrained predictions activate.
        default_p_long: Default tail probability returned during cold start.
        online_adapt: Whether live updates adapt model parameters.

    Returns:
        Configured ``ProxyPredictor`` instance.

    Raises:
        ValueError: If ``name`` is not registered in ``PREDICTORS``.
    """
    cls = PREDICTORS.get(name)
    if cls is None:
        raise ValueError(f"unknown predictor: {name}")
    return cls(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
