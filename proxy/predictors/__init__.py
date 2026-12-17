"""Registry, factory, and config-driven setup for live proxy predictors."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

from common.config import resolve_path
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
    "PredictorSettings",
    "SubcommandHierarchyPredictor",
    "build_predictor",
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


class PredictorSettings(BaseModel):
    """Validate the ``predictor:`` block of a proxy or simulator config.

    Attributes:
        name: Key in ``PREDICTORS``.
        min_history: Tool turns required before leaving the cold-start default.
        default_p_long: Tail probability returned during cold start.
        history_file: Training history JSONL to preload, relative to the repo root.
        checkpoint_file: Checkpoint to load, relative to the repo root.
        online_adapt: Whether live updates change the model.
    """

    model_config = ConfigDict(strict=True)

    name: str = "baseline_empirical"
    min_history: Annotated[int, Field(ge=0)] = 20
    default_p_long: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0
    history_file: str | None = None
    checkpoint_file: str | None = None
    online_adapt: bool = True


def build_predictor(cfg: Mapping[str, Any]) -> tuple[ProxyPredictor, dict[str, Any] | None]:
    """Build the configured predictor, then load its checkpoint and preload its history.

    The checkpoint loads first, so a history file updates the loaded model.

    Args:
        cfg: Full config. Reads ``predictor`` and ``replay.latency_scale``.

    Returns:
        The predictor and the preload provenance, or ``None`` without a history file.

    Raises:
        ValueError: If the settings, predictor name, checkpoint, or history file are invalid.
    """
    settings = PredictorSettings.model_validate(cfg.get("predictor") or {})
    predictor = make_predictor(
        settings.name, settings.min_history, settings.default_p_long, online_adapt=settings.online_adapt
    )
    latency_scale = (cfg.get("replay") or {}).get("latency_scale", 1.0)

    if checkpoint := resolve_path(settings.checkpoint_file):
        predictor.load_checkpoint(checkpoint, online_adapt=settings.online_adapt, latency_scale=latency_scale)
    if history := resolve_path(settings.history_file):
        return predictor, predictor.preload(history, latency_scale)
    return predictor, None
