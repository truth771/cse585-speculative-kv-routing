"""Summarize numeric samples with the quantiles every run report uses."""

from __future__ import annotations

import numpy as np
import pandas as pd


def quantiles(values: pd.Series | np.ndarray) -> dict[str, float | int | None]:
    """Summarize numeric values with their count, mean, quantiles and maximum.

    Args:
        values: Numeric values.

    Returns:
        N, mean, p50, p90, p99, and max.
    """
    v = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy()
    if len(v) == 0:
        return {"n": 0, "mean": None, "p50": None, "p90": None, "p99": None, "max": None}

    return {
        "n": int(len(v)),
        "mean": float(v.mean()),
        "p50": float(np.percentile(v, 50)),
        "p90": float(np.percentile(v, 90)),
        "p99": float(np.percentile(v, 99)),
        "max": float(v.max()),
    }
