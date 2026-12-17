"""Offline scorer and dataset loaders for the predictor designs in ``proxy.predictors``.

``datasets`` normalizes public and local traces into ``SessionRecord`` sessions.
``scoring`` defines operating points, the prequential loop, and summary metrics.
``benchmark`` scores the designs in ``proxy.predictors.PREDICTORS`` across available
workloads in the in-domain, cold-start, and pretrained regimes.
"""

from __future__ import annotations

from proxy.predictors.turns import SessionRecord

__all__ = ["SessionRecord"]
