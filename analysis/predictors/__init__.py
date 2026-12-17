"""Registry and exports for all 27 predictor designs across 6 families."""

from __future__ import annotations

from collections.abc import Callable

from analysis.predictors.argument import (
    ArgumentCapPredictor,
    AssistantTextLinearPredictor,
    CompoundKeyPredictor,
    HashedLinearArgPredictor,
    SubcommandHierarchyPredictor,
)
from analysis.predictors.base import BasePredictor
from analysis.predictors.base import LabeledTurn as LabeledTurn
from analysis.predictors.base import SessionRecord as SessionRecord
from analysis.predictors.base import TurnFeatures as TurnFeatures
from analysis.predictors.classical import (
    GbdtResidualPredictor,
    KnnTfidfPredictor,
    NaiveBayesArgPredictor,
    RandomForestBinsPredictor,
    RidgeLogLengthPredictor,
)
from analysis.predictors.hybrid import (
    ArgSessionLinearPredictor,
    GbdtTextStackPredictor,
    LinearSessionBayesPredictor,
    OnlineHedgeEnsemblePredictor,
    PretrainedHashedLinearPredictor,
)
from analysis.predictors.neural import (
    CharCnnPredictor,
    FeatureMlpPredictor,
    SessionGruPredictor,
    TextEmbedMlpPredictor,
)
from analysis.predictors.pretrain import (
    PretrainedMultiCorpusMlpPredictor,
    PretrainedTextNnPredictor,
    PretrainedTraceLabPriorPredictor,
)
from analysis.predictors.statistical import (
    BaselineEmpiricalPredictor,
    BetaShrinkagePredictor,
    EwmaRecencyPredictor,
    LogNormalPredictor,
    SessionMarkovPredictor,
)

PREDICTOR_REGISTRY: dict[str, Callable[[], BasePredictor]] = {
    "baseline_empirical": BaselineEmpiricalPredictor,
    "beta_shrinkage": BetaShrinkagePredictor,
    "ewma_recency": EwmaRecencyPredictor,
    "lognormal_dist": LogNormalPredictor,
    "session_markov": SessionMarkovPredictor,
    "arg_compound_key": CompoundKeyPredictor,
    "arg_subcommand_hierarchy": SubcommandHierarchyPredictor,
}

PREDICTOR_REGISTRY.update(
    {
        "arg_caps_heuristic": ArgumentCapPredictor,
        "arg_hashed_linear": HashedLinearArgPredictor,
        "assistant_text_linear": AssistantTextLinearPredictor,
        "nn_feature_mlp": FeatureMlpPredictor,
        "nn_text_embed_mlp": TextEmbedMlpPredictor,
        "nn_char_cnn": CharCnnPredictor,
        "nn_session_gru": SessionGruPredictor,
    }
)

PREDICTOR_REGISTRY.update(
    {
        "pretrain_tracelab_prior": PretrainedTraceLabPriorPredictor,
        "pretrain_swesmith_text_nn": PretrainedTextNnPredictor,
        "pretrain_lodo_feature_mlp": PretrainedMultiCorpusMlpPredictor,
        "classic_naive_bayes": NaiveBayesArgPredictor,
        "classic_ridge_loglen": RidgeLogLengthPredictor,
        "classic_gbdt": GbdtResidualPredictor,
    }
)

PREDICTOR_REGISTRY.update(
    {
        "classic_random_forest": RandomForestBinsPredictor,
        "classic_knn_tfidf": KnnTfidfPredictor,
        "hybrid_arg_session_linear": ArgSessionLinearPredictor,
        "hybrid_linear_plus_session_bayes": LinearSessionBayesPredictor,
        "hybrid_gbdt_with_text_oof": GbdtTextStackPredictor,
        "hybrid_pretrained_hashed_linear": PretrainedHashedLinearPredictor,
    }
)

PREDICTOR_REGISTRY.update({"hybrid_online_hedge_ensemble": OnlineHedgeEnsemblePredictor})

__all__ = [
    "ArgSessionLinearPredictor",
    "ArgumentCapPredictor",
    "AssistantTextLinearPredictor",
    "BasePredictor",
    "BaselineEmpiricalPredictor",
    "BetaShrinkagePredictor",
    "CharCnnPredictor",
    "CompoundKeyPredictor",
    "EwmaRecencyPredictor",
    "FeatureMlpPredictor",
    "GbdtResidualPredictor",
    "GbdtTextStackPredictor",
    "HashedLinearArgPredictor",
    "KnnTfidfPredictor",
]

__all__.extend(
    [
        "LabeledTurn",
        "LinearSessionBayesPredictor",
        "LogNormalPredictor",
        "NaiveBayesArgPredictor",
        "OnlineHedgeEnsemblePredictor",
        "PREDICTOR_REGISTRY",
        "PretrainedHashedLinearPredictor",
        "PretrainedMultiCorpusMlpPredictor",
        "PretrainedTextNnPredictor",
        "PretrainedTraceLabPriorPredictor",
        "RandomForestBinsPredictor",
        "RidgeLogLengthPredictor",
    ]
)

__all__.extend(
    [
        "SessionGruPredictor",
        "SessionMarkovPredictor",
        "SessionRecord",
        "SubcommandHierarchyPredictor",
        "TextEmbedMlpPredictor",
        "TurnFeatures",
    ]
)
