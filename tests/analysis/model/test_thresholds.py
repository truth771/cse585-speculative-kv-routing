"""Verify routing tables, snapshot publication, and the thresholds CLI."""

from __future__ import annotations

import csv
import math
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from analysis.model import cost, routing_table, spec, thresholds
from common.config import REPO_ROOT
from proxy.cost import CostModel

PUBLISHED_TABLE = REPO_ROOT / "analysis/model/thresholds.yaml"

REPORT_NAMES = (
    "F-M2_phi.png",
    "F-M3_exposure.png",
    "tracelab_append_buckets.csv",
    "T-M2_constants.csv",
    "T-M4_thresholds.csv",
    "projected_decode.csv",
    "projected_staging.csv",
    "T-M4_grid.yaml",
)

TRACE = b'{"newly_append_tokens": 128}\n'


@pytest.fixture(scope="module")
def p() -> cost.Parameters:
    return spec.spec_parameters()


def test_published_yaml_matches_spec() -> None:
    assert yaml.safe_load(PUBLISHED_TABLE.read_text(encoding="utf-8")) == routing_table.build_routing_table(
        *spec.load_spec()
    )


def test_published_yaml_labels_the_pinned_spec_point() -> None:
    published = yaml.safe_load(PUBLISHED_TABLE.read_text(encoding="utf-8"))

    assert set(published) == {
        "objective",
        "params",
        "model_revision",
        "x_eval_tokens",
        "transfer",
        "recompute",
        "t_miss_grid_s",
        "by_b",
    }

    assert published["objective"] == "completion_time"
    assert published["params"] == "spec"
    assert published["model_revision"] == spec.load_spec()[1]


@pytest.mark.parametrize(("transfer_overhead_s", "link_bytes_per_s"), [(0.0, None), (0.05, None), (0.0, 1e9)])
def test_exposure_grid_covers_every_proxy_missing_prefix(
    p: cost.Parameters, tmp_path: Path, transfer_overhead_s: float, link_bytes_per_s: float | None
) -> None:
    point = replace(p, transfer_overhead_s=transfer_overhead_s, link_bytes_per_s=link_bytes_per_s or p.link_bytes_per_s)
    table = routing_table.build_routing_table(point, "a" * 40)
    path = tmp_path / "thresholds.yaml"
    routing_table.publish_table(path, table)
    proxy_cost = CostModel.load(path)

    limit = point.context_limit_tokens
    grid_max_s = table["t_miss_grid_s"][-1]
    assert grid_max_s >= cost.prefill_s(point, limit, 0)
    # A pull just above the cutoff followed by a long recompute is the costliest mix.
    for missing in range(0, limit + 1, 2048):
        handles = {*range(0, missing + 1, 1024), point.recompute_threshold_tokens}
        for handle in sorted(h for h in handles if h <= missing):
            assert proxy_cost.staging_cost(0, handle, missing - handle)[0] <= grid_max_s


def test_routing_table_encodes_unreachable_as_infinity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(routing_table, "exact_thresholds", lambda *args: [None] * len(args[-1]))
    table = routing_table.build_routing_table(*spec.load_spec())
    assert table["x_eval_tokens"] > 0
    assert all(tokens == math.inf for row in table["by_b"] for tokens in row["l_star_tokens"])
    assert ".inf" in routing_table.table_yaml(table)


def test_routing_table_max_load_extends_rows_without_changing_modeled_ones(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Fake crossings that depend on b keep the test fast and show which row came from which load.
    monkeypatch.setattr(routing_table, "exact_thresholds", lambda p, b, x, y, grid: [100 + b] * len(grid))
    p, revision = spec.load_spec()
    default = routing_table.build_routing_table(p, revision)
    extended = routing_table.build_routing_table(p, revision, max_load=40)

    assert [row["b"] for row in extended["by_b"]] == list(range(41))
    assert extended["by_b"][: len(default["by_b"])] == default["by_b"]
    assert extended["by_b"][40]["l_star_tokens"][0] == 140
    path = tmp_path / "thresholds.yaml"
    routing_table.publish_table(path, extended)
    assert CostModel.load(path).batch_sizes[-1] == 40

    with pytest.raises(ValueError, match="max_load"):
        routing_table.build_routing_table(p, revision, max_load=-1)


@pytest.mark.parametrize("with_trace", [False, True])
def test_cli_publishes_identical_yaml_with_or_without_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_trace: bool
) -> None:
    out = tmp_path / "reports"
    destination = tmp_path / "routing" / "thresholds.yaml"
    argv = ["thresholds", "--thresholds", str(destination), "--output-dir", str(out)]
    if with_trace:
        trace = tmp_path / "reference.jsonl"
        trace.write_text('{"newly_append_tokens": 128}\n', encoding="utf-8")
        argv.extend(("--tracelab", str(trace)))
    monkeypatch.setattr(sys, "argv", argv)

    thresholds.main()

    assert destination.read_bytes() == PUBLISHED_TABLE.read_bytes()
    if with_trace:
        assert {file.name for file in out.iterdir()} == set(REPORT_NAMES)
        assert (out / "T-M4_grid.yaml").read_bytes() == PUBLISHED_TABLE.read_bytes()
    else:
        assert not out.exists()


def _set_cli(monkeypatch: pytest.MonkeyPatch, source: Path | None, destination: Path, out: Path) -> None:
    argv = ["thresholds", "--thresholds", str(destination), "--output-dir", str(out)]
    if source is not None:
        argv.extend(("--tracelab", str(source)))
    monkeypatch.setattr(sys, "argv", argv)


def _run_cli(monkeypatch: pytest.MonkeyPatch, source: Path | None, destination: Path, out: Path) -> None:
    _set_cli(monkeypatch, source, destination, out)
    with pytest.raises(SystemExit) as exc_info:
        thresholds.main()
    assert exc_info.value.code == 2


@pytest.fixture
def worked_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    source = tmp_path / "trace.jsonl"
    source.write_bytes(TRACE + b'{"newly_append_tokens": 0}\n{"newly_append_tokens": 50000}\n')
    out = tmp_path / "reports"
    _set_cli(monkeypatch, source, tmp_path / "thresholds.yaml", out)

    thresholds.main()
    return out


def test_cli_worked_report_values(worked_reports: Path) -> None:
    with (worked_reports / "T-M4_thresholds.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert [
        tuple(int(row[key]) for key in ("b", "handle_tokens", "recompute_tokens", "l_star_tokens")) for row in rows
    ] == [
        (4, 0, 0, 452),
        (4, 8192, 0, 485),
        (4, 0, 8192, 2542),
        (16, 0, 0, 810),
        (16, 8192, 0, 819),
        (16, 0, 8192, 1273),
    ]

    assert {row["calculation_scope"] for row in rows} == {"Exact model exposure and crossing; not proxy routing"}

    assert [float(row["t_miss_s"]) for row in rows] == pytest.approx([0, 0.0031317469866666667, 0.1763578352246154] * 2)
    assert [float(row["c_w_x"]) for row in rows] == pytest.approx([0.204] * 3 + [0.756] * 3)
    assert [float(row["c_w_rc"]) for row in rows] == pytest.approx([0.3125] * 6)
    assert [float(row["p_min_pull"]) for row in rows] == pytest.approx([0.16943521595] * 3 + [0.4305239180] * 3)

    assert [float(row["p_min_recompute"]) for row in rows] == pytest.approx([0.2380952381] * 6)


def test_ttft_projection_distinguishes_forced_offload_from_reactive_choice(worked_reports: Path) -> None:
    with (worked_reports / "projected_staging.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 8
    by_case = {(int(row["b"]), int(row["handle_tokens"]), int(row["recompute_tokens"])): row for row in rows}

    recompute = by_case[4, 0, 32768]
    assert recompute["reactive_route"] == "inline"
    assert float(recompute["reactive_offload_ttft_s"]) == pytest.approx(0.979, abs=0.0005)
    assert float(recompute["ttft_share_hidden_if_offloaded"]) == pytest.approx(0.8210, abs=0.0001)
    assert float(recompute["reactive_ttft_s"]) == pytest.approx(0.166, abs=0.0005)
    assert float(recompute["staged_ttft_s"]) == pytest.approx(0.175, abs=0.0005)

    assert float(recompute["staged_minus_reactive_ttft_s"]) == pytest.approx(0.009, abs=0.0005)

    pull = by_case[4, 8192, 0]
    assert pull["reactive_route"] == "offload"
    assert pull["reactive_ttft_s"] == pull["reactive_offload_ttft_s"]
    assert float(pull["staged_minus_reactive_ttft_s"]) == pytest.approx(-0.0031317469866666667)


def test_reference_reports_read_crossings_from_routing_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p, revision = spec.load_spec()
    table = routing_table.build_routing_table(p, revision)
    rows = {row["b"]: row for row in table["by_b"]}

    first, last = spec.LOADS[0], spec.LOADS[-1]
    rows[first]["l_star_tokens"][0] = 1234
    rows[last]["l_star_tokens"] = [math.inf] * len(rows[last]["l_star_tokens"])

    reports = {name: tmp_path / name for name in ("constants", "thresholds", "decode", "staging", "grid")}
    monkeypatch.setattr(thresholds, "exact_thresholds", lambda *_: pytest.fail("reference crossing already solved"))

    thresholds._write_projections(reports, p, {"reference": p}, table)

    for name in ("constants", "thresholds", "decode"):
        with reports[name].open(newline="", encoding="utf-8") as file:
            report = list(csv.DictReader(file))

        assert {int(row["b"]) for row in report} == set(spec.LOADS)

        if name != "decode":
            # The first row for each load is the ready prefix, the edited entry.

            by_b: dict[int, str] = {}

            for row in report:
                by_b.setdefault(int(row["b"]), row["l_star_tokens"])

            assert by_b[first] == "1234"

            assert by_b[last] == ""
