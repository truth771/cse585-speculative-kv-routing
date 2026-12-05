"""Verify the calibration fits on synthetic measurements with known parameters."""

from __future__ import annotations

import pytest

from analysis.model import calibrate, spec


def _transfer(n_tokens: int, phase_s: float, b: int = 0, direction: str = "d_to_p", gap_s: str = "") -> dict[str, str]:
    return {
        "n_tokens": str(n_tokens),
        "b": str(b),
        "direction": direction,
        "phase_s": str(phase_s),
        "victim_gap_mean_s": gap_s,
    }


def test_fit_link_recovers_overhead_and_rate() -> None:
    p = spec.spec_parameters()
    kappa = p.model.kv_bytes_per_token
    rows = [_transfer(n, 0.03 + n * kappa / 50e9) for n in (4096, 16384, 39936) for _ in range(3)]
    rows.append(_transfer(8192, 1.0, b=16))

    overhead, link = calibrate.fit_link(p, rows)

    assert overhead == pytest.approx(0.03)
    assert link == pytest.approx(50e9)


def test_fit_link_needs_two_unloaded_sizes() -> None:
    with pytest.raises(ValueError, match="two unloaded transfer sizes"):
        calibrate.fit_link(spec.spec_parameters(), [_transfer(4096, 0.04), _transfer(8192, 0.05, b=16)])


def test_transfer_slowdown_separates_pulls_from_pushes() -> None:
    control = 0.01
    rows = [
        _transfer(8192, 0.0, 16, "d_to_p", "0.0102"),
        _transfer(32768, 0.0, 16, "d_to_p", "0.0104"),
        _transfer(8192, 0.0, 16, "p_to_d", "0.0110"),
        _transfer(32768, 0.0, 16, "p_to_d", "0.0300"),
    ]

    pull, pushes = calibrate.fit_transfer_slowdown(rows, control)

    assert pull == pytest.approx(0.03)
    assert pushes == pytest.approx({"8192": 0.1, "32768": 2.0})
