"""Registry of the 27 lab predictor designs across 6 families.

The 20 designs in ``proxy.predictors.PREDICTORS`` are scored through
``ShippedPredictor``, which wraps the proxy class so the lab measures deployed
behavior. The other 7 designs are lab-only and live in this package: three
neural designs and four pretrained designs.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from analysis.predictors.base import BasePredictor, SessionRecord
from analysis.predictors.hybrid import PretrainedHashedLinearPredictor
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

PREDICTOR_REGISTRY: dict[str, Callable[[], BasePredictor]] = {
    "baseline_empirical": partial(ShippedPredictor, "baseline_empirical"),
    "beta_shrinkage": partial(ShippedPredictor, "beta_shrinkage"),
    "ewma_recency": partial(ShippedPredictor, "ewma_recency"),
    "lognormal_dist": partial(ShippedPredictor, "lognormal_dist"),
    "session_markov": partial(ShippedPredictor, "session_markov"),
    "arg_compound_key": partial(ShippedPredictor, "arg_compound_key"),
    "arg_subcommand_hierarchy": partial(ShippedPredictor, "arg_subcommand_hierarchy"),
    "arg_caps_heuristic": partial(ShippedPredictor, "arg_caps_heuristic"),
    "arg_hashed_linear": partial(ShippedPredictor, "arg_hashed_linear"),
    "assistant_text_linear": partial(ShippedPredictor, "assistant_text_linear"),
    "nn_feature_mlp": partial(ShippedPredictor, "nn_feature_mlp"),
    "nn_text_embed_mlp": TextEmbedMlpPredictor,
    "nn_char_cnn": CharCnnPredictor,
    "nn_session_gru": SessionGruPredictor,
    "pretrain_tracelab_prior": PretrainedTraceLabPriorPredictor,
    "pretrain_swesmith_text_nn": PretrainedTextNnPredictor,
    "pretrain_lodo_feature_mlp": PretrainedMultiCorpusMlpPredictor,
    "classic_naive_bayes": partial(ShippedPredictor, "classic_naive_bayes"),
    "classic_ridge_loglen": partial(ShippedPredictor, "classic_ridge_loglen"),
    "classic_gbdt": partial(ShippedPredictor, "classic_gbdt"),
    "classic_random_forest": partial(ShippedPredictor, "classic_random_forest"),
    "classic_knn_tfidf": partial(ShippedPredictor, "classic_knn_tfidf"),
    "hybrid_arg_session_linear": partial(ShippedPredictor, "hybrid_arg_session_linear"),
    "hybrid_linear_plus_session_bayes": partial(ShippedPredictor, "hybrid_linear_plus_session_bayes"),
    "hybrid_gbdt_with_text_oof": partial(ShippedPredictor, "hybrid_gbdt_with_text_oof"),
    "hybrid_pretrained_hashed_linear": PretrainedHashedLinearPredictor,
    "hybrid_online_hedge_ensemble": partial(ShippedPredictor, "hybrid_online_hedge_ensemble"),
}

__all__ = ["PREDICTOR_REGISTRY", "BasePredictor", "SessionRecord", "ShippedPredictor"]
