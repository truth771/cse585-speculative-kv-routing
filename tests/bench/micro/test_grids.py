from __future__ import annotations

from bench.micro import grids

CAPS = {"P": 330_000, "D": 330_000}


def test_grids_cover_the_planned_points() -> None:
    assert len(grids.decode_grid()) == 15
    interference = grids.interference_grid()
    assert len(interference) == 35 + 12
    assert {(p["b"], p["append_tokens"]) for p in grids.interference_grid(gate_points_only=True)} == {
        (16, 8192),
        (16, 16384),
    }

    assert all(p["context_tokens"] + p["append_tokens"] <= grids.MAX_PROMPT for p in grids.prefill_grid())
    assert [p["n_tokens"] for p in grids.transfer_grid()][-1] == 39 * 1024
    assert {p["n_tokens"] for p in grids.transfer_grid(victims=True)} == {8192, 32768}
    assert len(grids.resume_grid(retention=True)) == 6
    assert [p["utilization"] for p in grids.queue_grid()] == [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def test_resume_grid_keeps_only_legal_route_combinations() -> None:
    points = grids.resume_grid()

    assert all(grids.resume_context(p) + p["append_tokens"] <= grids.MAX_PROMPT for p in points)
    assert {p["route"] for p in points if p["m_h"] == p["m_r"] == 0} == {"inline", "offload_ready"}
    assert {p["route"] for p in points if p["m_h"] + p["m_r"]} == {"inline", "pull_on_return", "staged"}
    assert {p["stage_mode"] for p in points if p["route"] == "staged"} == {"pull", "recompute"}
    assert not [p for p in points if p["m_h"] == 32 * 1024 and p["append_tokens"] == 16 * 1024]


def test_resume_smoke_grid_compares_every_route_for_long_handle_prefixes() -> None:
    points = grids.resume_smoke_grid()

    assert len(points) == 32
    assert all(p in grids.resume_grid() for p in points)
    assert {(p["route"], p["stage_mode"]) for p in points} == {
        ("inline", None),
        ("pull_on_return", None),
        ("staged", "pull"),
        ("staged", "recompute"),
    }


def test_capacity_check_counts_victims_and_held_blocks() -> None:
    big = {"b": 64, "context_tokens": 32 * 1024}
    assert (grids.exclusion("decode", big, CAPS) or "").startswith("D needs")
    assert grids.exclusion("decode", {"b": 4, "context_tokens": 2048}, CAPS) is None
    resume = {"retention": False, "m_h": 8192, "m_r": 0, "append_tokens": 16384, "b": 16}
    assert (grids.exclusion("resume", resume, {"P": 10**6, "D": 50_000}) or "").startswith("D needs")
    assert grids.exclusion("transfer", {"n_tokens": 39 * 1024, "b": 0}, CAPS) is None
