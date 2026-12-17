"""Registry of the 27 lab predictor designs across 6 families.

The 10 designs that ship in the proxy are scored through ``ShippedPredictor``,
which wraps the class from ``proxy.predictors`` so the lab measures deployed
behavior. The other 17 designs are lab-only and live in this package.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from analysis.predictors.argument import (
    ArgumentCapPredictor,
    AssistantTextLinearPredictor,
    CompoundKeyPredictor,
)
from analysis.predictors.base import BasePredictor, SessionRecord
from analysis.predictors.classical import (
    NaiveBayesArgPredictor,
    RandomForestBinsPredictor,
    RidgeLogLengthPredictor,
)
from analysis.predictors.hybrid import (
    LinearSessionBayesPredictor,
    PretrainedHashedLinearPredictor,
)
from analysis.predictors.neural import (
    CharCnnPredictor,
    SessionGruPredictor,
    TextEmbedMlpPredictor,
)
from analysis.predictors.pretrain import (
    PretrainedMultiCorpusMlpPredictor,
    PretrainedTextNnPredictor,
    PretrainedTraceLabPriorPredictor,
)
from analysis.predictors.shipped import ShippedPredictor
from analysis.predictors.statistical import (
    BetaShrinkagePredictor,
    EwmaRecencyPredictor,
    LogNormalPredictor,
)

PREDICTOR_REGISTRY: dict[str, Callable[[], BasePredictor]] = {
    "baseline_empirical": partial(ShippedPredictor, "baseline_empirical"),
    "beta_shrinkage": BetaShrinkagePredictor,
    "ewma_recency": EwmaRecencyPredictor,
    "lognormal_dist": LogNormalPredictor,
    "session_markov": partial(ShippedPredictor, "session_markov"),
    "arg_compound_key": CompoundKeyPredictor,
    "arg_subcommand_hierarchy": partial(ShippedPredictor, "arg_subcommand_hierarchy"),
    "arg_caps_heuristic": ArgumentCapPredictor,
    "arg_hashed_linear": partial(ShippedPredictor, "arg_hashed_linear"),
    "assistant_text_linear": AssistantTextLinearPredictor,
    "nn_feature_mlp": partial(ShippedPredictor, "nn_feature_mlp"),
    "nn_text_embed_mlp": TextEmbedMlpPredictor,
    "nn_char_cnn": CharCnnPredictor,
    "nn_session_gru": SessionGruPredictor,
    "pretrain_tracelab_prior": PretrainedTraceLabPriorPredictor,
    "pretrain_swesmith_text_nn": PretrainedTextNnPredictor,
    "pretrain_lodo_feature_mlp": PretrainedMultiCorpusMlpPredictor,
    "classic_naive_bayes": NaiveBayesArgPredictor,
    "classic_ridge_loglen": RidgeLogLengthPredictor,
    "classic_gbdt": partial(ShippedPredictor, "classic_gbdt"),
    "classic_random_forest": RandomForestBinsPredictor,
    "classic_knn_tfidf": partial(ShippedPredictor, "classic_knn_tfidf"),
    "hybrid_arg_session_linear": partial(ShippedPredictor, "hybrid_arg_session_linear"),
    "hybrid_linear_plus_session_bayes": LinearSessionBayesPredictor,
    "hybrid_gbdt_with_text_oof": partial(ShippedPredictor, "hybrid_gbdt_with_text_oof"),
    "hybrid_pretrained_hashed_linear": PretrainedHashedLinearPredictor,
    "hybrid_online_hedge_ensemble": partial(ShippedPredictor, "hybrid_online_hedge_ensemble"),
}

__all__ = ["PREDICTOR_REGISTRY", "BasePredictor", "SessionRecord", "ShippedPredictor"]
