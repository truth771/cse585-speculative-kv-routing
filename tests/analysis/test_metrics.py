"""Tests for request-level latency metrics."""

from __future__ import annotations

import pandas as pd

from analysis import metrics


def test_resume_buckets_split_at_a_fixed_cutoff() -> None:
    resume = pd.DataFrame({"new_tokens": [10, 600, 2000], "resume_ttft_s": [0.1, 0.5, 0.9]})

    buckets = metrics.resume_buckets(resume, 512)

    assert buckets is not None
    assert buckets["short"]["n"] == 1 and buckets["long"]["n"] == 2
    assert metrics.resume_buckets(resume, None) is None
