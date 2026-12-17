"""Verify the microbenchmark runner."""

from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path
from typing import cast

import pytest

from bench.client import WorkerClient, WorkerError
from bench.micro import context
from bench.micro.__main__ import main, run_benchmark, select_points
from bench.micro.context import Context
from tests.support.mock_vllm import MockState, create_app
from tests.support.servers import ServerThread, free_port

CAPS = {"P": 330_000, "D": 330_000}


def _context(p_port: int, d_port: int) -> context.Context:
    return context.Context(
        WorkerClient(f"http://127.0.0.1:{p_port}", "qwen"), WorkerClient(f"http://127.0.0.1:{d_port}", "qwen"), 16, CAPS
    )


@pytest.mark.parametrize(
    ("name", "point"),
    [
        ("transfer", {"n_tokens": 256, "b": 0, "victims": False}),
        ("transfer", {"n_tokens": 256, "b": 2, "victims": True}),
        ("decode", {"b": 2, "context_tokens": 64}),
        (
            "interference",
            {
                "b": 2,
                "prefix_tokens": 64,
                "victim_context_tokens": 64,
                "append_tokens": 128,
                "gate_point": True,
                "fit": False,
            },
        ),
        ("prefill", {"context_tokens": 128, "append_tokens": 64}),
        (
            "resume",
            {
                "retention": False,
                "route": "staged",
                "stage_mode": "pull",
                "append_tokens": 64,
                "b": 0,
                "wait_s": 0.2,
                "m_h": 256,
                "m_r": 0,
            },
        ),
        (
            "resume",
            {
                "retention": False,
                "route": "pull_on_return",
                "stage_mode": None,
                "append_tokens": 64,
                "b": 2,
                "wait_s": 0.1,
                "m_h": 256,
                "m_r": 128,
            },
        ),
        ("resume", {"retention": True, "prefix_tokens": 512, "wait_s": 0.3, "loaded": True, "b": 2}),
    ],
)
def test_benchmark_rows_carry_identifiers_and_measurements(name: str, point: dict, tmp_path: Path) -> None:
    from tests.support.mock_vllm import MockFabric

    fabric = MockFabric()
    p_port, d_port = free_port(), free_port()
    p = ServerThread(create_app(MockState("P", "producer", token_delay_s=0.001, fabric=fabric)), p_port)
    d = ServerThread(create_app(MockState("D", "consumer", token_delay_s=0.001, fabric=fabric)), d_port)
    out = tmp_path / f"{name}.csv"

    async def go() -> dict:
        ctx = _context(p_port, d_port)
        try:
            return await run_benchmark(name, ctx, [point], 2, out)
        finally:
            await ctx.p.aclose()
            await ctx.d.aclose()

    with p, d:
        result = asyncio.run(go())

    assert result["errors"] == []
    rows = list(csv.DictReader(out.open()))
    assert {r["repeat"] for r in rows} == {"0", "1"} and all(r["point"] == "0" for r in rows)
    if name == "transfer":
        assert {r["direction"] for r in rows} == {"p_to_d", "d_to_p"}
        assert all(float(r["transferred_tokens"]) > 0 and float(r["bytes"]) > 0 for r in rows)
    if name == "resume" and not point.get("retention"):
        assert all(float(r["resume_ttft_s"]) > 0 for r in rows)

        if point["route"] == "staged":
            assert all(r["ready_before_return"] == "True" for r in rows)
    if point.get("retention"):
        assert all(float(r["p_local_hit_tokens"]) > 0 and int(r["competing_requests"]) >= 0 for r in rows)


@pytest.mark.parametrize("env", ["4090", None])
def test_microbenchmarks_refuse_hosts_without_timing(env: str | None) -> None:
    args = ["decode", "--dry-run"] + (["--env", env] if env else [])
    with pytest.raises(SystemExit):
        main(args)


def test_dry_run_reports_exclusions_without_workers(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("deploy.launch.allocated_gpus", lambda: [])
    assert main(["decode", "--env", "runpod", "--dry-run"]) == 0

    text = capsys.readouterr().out
    report = json.loads(text[text.index('{\n  "benchmark"') :])
    assert report["points"] == 15 and report["excluded"] == 2


def test_a_failed_repeat_is_recorded_and_later_repeats_still_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from bench.micro.__main__ import BENCHMARKS

    async def run(_ctx: object, point: dict, index: int, repeat: int) -> list[dict]:
        if repeat == 0:
            raise WorkerError("reset failed")
        return [{"b": point["b"], "repeat": repeat, "index": index}]

    grid, _run, repeats = BENCHMARKS["decode"]
    monkeypatch.setitem(BENCHMARKS, "decode", (grid, run, repeats))

    result = asyncio.run(run_benchmark("decode", cast(Context, None), [{"b": 1}], 2, tmp_path / "rows.csv"))

    assert result["errors"] == [{"point": {"b": 1}, "repeat": 0, "error": "WorkerError: reset failed"}]
    with (tmp_path / "rows.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows == [{"b": "1", "repeat": "1", "index": "0", "point": "0"}]


def test_only_filters_combine_and_parse_scalars() -> None:
    points = [{"b": 16, "mode": None}, {"b": 16, "mode": "pull"}, {"b": 4, "mode": None}]

    assert select_points(points, ["b=16", "mode=null"]) == [{"b": 16, "mode": None}]
    assert select_points(points, ["b=4,16"]) == points
    with pytest.raises(ValueError, match="unknown field"):
        select_points(points, ["route=inline"])
    with pytest.raises(ValueError, match="KEY=V1,V2"):
        select_points(points, ["b"])
