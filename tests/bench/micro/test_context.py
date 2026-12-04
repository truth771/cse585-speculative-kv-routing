from __future__ import annotations

import pytest

from bench.client import WorkerClient
from bench.micro import context


def test_victim_gaps_overlap_a_window() -> None:
    pool = context.VictimPool(WorkerClient("http://127.0.0.1:9", "qwen"), b=1, context_tokens=1, seed=0)
    pool.times = {0: [0.0, 0.1, 0.2, 0.5, 0.6]}

    assert pool.gaps(0.25, 0.45) == pytest.approx([0.3])
    assert pool.achieved(0.0, 0.3) == 1.0
