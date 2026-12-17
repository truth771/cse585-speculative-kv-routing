"""Offline scorer and dataset loaders for the predictor designs in ``proxy.predictors``.

``datasets`` normalizes the public and repo traces into ``SessionRecord`` sessions.
``benchmark`` scores every design in ``proxy.predictors.PREDICTORS`` on them, in the
in-domain, cold-start and pretrained regimes. ``cost_replay`` replays the sessions through
the calibrated A100 cost model.
"""

from __future__ import annotations

from analysis.predictors.base import SessionRecord

__all__ = ["SessionRecord"]
