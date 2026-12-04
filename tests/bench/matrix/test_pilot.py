from __future__ import annotations

import pytest

from bench.matrix import pilot


def test_rate_interpolation_brackets_the_target() -> None:
    assert pilot.interpolate_rate([(0.1, 4.0), (0.2, 9.0), (0.4, 20.0)], 16.0) == pytest.approx(
        0.2 * 2 ** ((16 - 9) / 11)
    )
    assert pilot.interpolate_rate([(0.1, 4.0), (0.2, 9.0)], 16.0) is None
