"""Offline scorer and dataset loaders for the predictor designs in ``proxy.predictors``.

``datasets`` normalizes the public and repo traces into ``SessionRecord`` sessions.
``scoring`` defines operating points, the prequential loop, and summary metrics.
``benchmark`` scores every design in ``proxy.predictors.PREDICTORS`` on them, in the
in-domain, cold-start and pretrained regimes. ``cost_replay`` replays the sessions through
the calibrated A100 cost model.
"""

from __future__ import annotations

from proxy.predictors.turns import SessionRecord

__all__ = ["SessionRecord"]
