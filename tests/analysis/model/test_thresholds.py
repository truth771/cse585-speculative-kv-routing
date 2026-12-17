"""Verify routing tables, snapshot publication, and the thresholds CLI."""

from __future__ import annotations

import csv
import gzip
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from stat import S_IMODE

import pytest
import yaml

from analysis.model import cost, routing_table, spec, thresholds
from common.config import REPO_ROOT
from common.util import sha256_file
from deploy.capture_env import read_model_pin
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
    "thresholds_run.json",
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
    assert ("Qwen/Qwen3-1.7B", published["model_revision"]) == read_model_pin(REPO_ROOT / "deploy/versions.lock")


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


def test_published_yaml_threshold_rows_align_with_the_exposure_grid() -> None:
    published = yaml.safe_load(PUBLISHED_TABLE.read_text(encoding="utf-8"))
    assert [row["b"] for row in published["by_b"]] == list(range(max(spec.LOADS) + 1))
    for row in published["by_b"]:
        assert set(row) == {"b", "l_star_tokens", "c_w_x", "c_w_rc"}
        assert len(row["l_star_tokens"]) == len(published["t_miss_grid_s"])
        assert row["l_star_tokens"] == sorted(row["l_star_tokens"])

        assert all((type(tokens) is int and tokens > 0) or tokens == math.inf for tokens in row["l_star_tokens"])

    # Inline decode always wins with no other decodes to delay.
    assert all(tokens == math.inf for tokens in published["by_b"][0]["l_star_tokens"])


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


def test_routing_table_rejects_nonzero_transfer_slowdown() -> None:
    p, revision = spec.load_spec()
    with pytest.raises(ValueError, match="zero transfer slowdown"):
        routing_table.build_routing_table(replace(p, transfer_slowdown=0.5), revision)


def test_routing_table_requires_room_for_append_and_output() -> None:
    p, revision = spec.load_spec()
    with pytest.raises(ValueError, match="room for an append and its first output token"):
        routing_table.build_routing_table(replace(p, context_limit_tokens=spec.X_EVAL_TOKENS + 1), revision)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_snapshot_publication_preserves_existing_permissions(tmp_path: Path) -> None:
    destination = tmp_path / "thresholds.yaml"
    destination.write_text("old")
    destination.chmod(0o640)
    routing_table.publish_table(destination, routing_table.build_routing_table(*spec.load_spec()))
    assert S_IMODE(destination.stat().st_mode) == 0o640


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
        manifest = json.loads((out / "thresholds_run.json").read_text())
        assert manifest["input"] == {"name": trace.name, "sha256": sha256_file(trace)}
        assert manifest["model_revision"] == read_model_pin()[1]

        assert manifest["settings"] == {"command": "thresholds", "params": "spec"}
        assert set(manifest["reports_sha256"]) == set(REPORT_NAMES) - {"thresholds_run.json"}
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


def test_cli_comparison_points_are_labeled_as_extrapolations(worked_reports: Path) -> None:
    with (worked_reports / "T-M2_constants.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 12
    assert {row["projection_scope"] for row in rows if row["model_hardware"] == spec.EXPERIMENT_POINT} == {
        "Reference roofline"
    }

    assert {row["projection_scope"] for row in rows if row["model_hardware"] != spec.EXPERIMENT_POINT} == {
        "Roofline extrapolation; VRAM fit not modeled"
    }


def test_cli_append_bucket_totals_include_raw_appends_outside_plot(worked_reports: Path) -> None:
    with (worked_reports / "tracelab_append_buckets.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert sum(int(row["steps"]) for row in rows) == 3
    assert sum(int(row["append_tokens"]) for row in rows) == 50_128
    assert sum(float(row["step_share"]) for row in rows) == pytest.approx(1)
    assert sum(float(row["token_share"]) for row in rows) == pytest.approx(1)

    assert rows[-1]["append_tokens_bucket"] == "outside plotted buckets"
    assert rows[-1]["steps"] == "2"
    assert rows[-1]["append_tokens"] == "50000"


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


@pytest.mark.parametrize(
    ("name", "content", "error"),
    [
        ("trace.jsonl", None, "No such file or directory"),
        ("trace.jsonl", b"not JSON\n", ":1: invalid JSON"),
        ("trace.jsonl", b"[]\n", ":1: expected a JSON object"),
        ("trace.jsonl", b"\xff\n", "invalid start byte"),
        ("trace.jsonl.gz", b"not gzip", "Not a gzipped file"),
        ("trace.jsonl.gz", gzip.compress(TRACE)[:-8], "end-of-stream marker"),
    ],
)
def test_cli_diagnoses_unreadable_trace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
    content: bytes | None,
    error: str,
) -> None:
    source = tmp_path / name
    if content is not None:
        source.write_bytes(content)
    destination = tmp_path / "thresholds.yaml"
    out = tmp_path / "reports"

    _run_cli(monkeypatch, source, destination, out)

    stderr = capsys.readouterr().err
    assert f"could not read TraceLab input {source}" in stderr
    assert error in stderr
    assert "Traceback" not in stderr
    assert not destination.exists()
    assert not out.exists()


@pytest.mark.parametrize("filename", REPORT_NAMES)
def test_cli_rejects_yaml_destination_matching_report_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    source = tmp_path / "trace.jsonl"
    source.write_bytes(TRACE)
    out = tmp_path / "reports"

    _run_cli(monkeypatch, source, out / filename, out)

    assert source.read_bytes() == TRACE
    assert not out.exists()


@pytest.mark.parametrize(
    ("destination", "message"),
    [
        ("REPORTS/t-m4_GRID.YAML", "same file"),
        ("REPORTS/T-M4_GRID.YAML/nested/thresholds.yaml", "directory needed"),
        ("REPORTS", "directory needed"),
    ],
)
def test_cli_rejects_case_alias_conflicts_before_creating_destinations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], destination: str, message: str
) -> None:
    source = tmp_path / "trace.jsonl"
    source.write_bytes(TRACE)
    _run_cli(monkeypatch, source, tmp_path / destination, tmp_path / "reports")

    assert message in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [source]
    assert source.read_bytes() == TRACE


@pytest.mark.parametrize("filename", REPORT_NAMES)
def test_cli_rejects_report_matching_source_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    out = tmp_path / "reports"
    out.mkdir()
    source = out / filename
    source.write_bytes(TRACE)
    destination = tmp_path / "snapshot" / "thresholds.yaml"

    _run_cli(monkeypatch, source, destination, out)

    assert source.read_bytes() == TRACE
    assert list(out.iterdir()) == [source]
    assert not destination.parent.exists()


def test_cli_rejects_yaml_destination_matching_source_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "trace.jsonl"
    source.write_bytes(TRACE)
    out = tmp_path / "reports"

    _run_cli(monkeypatch, source, source, out)

    assert source.read_bytes() == TRACE
    assert not out.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="symlink creation may require elevated privileges")
def test_cli_rejects_two_reports_aliasing_each_other_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "trace.jsonl"
    source.write_bytes(TRACE)

    out = tmp_path / "reports"
    out.mkdir()
    existing_report = out / "projected_decode.csv"
    existing_report.write_bytes(b"existing report")
    alias = out / "T-M4_grid.yaml"
    alias.symlink_to(existing_report.name)
    destination = tmp_path / "thresholds.yaml"

    _run_cli(monkeypatch, source, destination, out)

    assert existing_report.read_bytes() == b"existing report"
    assert set(out.iterdir()) == {existing_report, alias}
    assert not destination.exists()


def test_cli_rejects_snapshot_yaml_destination_without_trace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot = tmp_path / "model.json"
    config = spec.MODEL_SNAPSHOT.read_bytes()
    snapshot.write_bytes(config)
    monkeypatch.setattr(spec, "MODEL_SNAPSHOT", snapshot)

    _run_cli(monkeypatch, None, snapshot, tmp_path / "reports")

    assert snapshot.read_bytes() == config
    assert not (tmp_path / "reports").exists()


def test_cli_rejects_report_hard_link_to_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot = tmp_path / "model.json"
    config = spec.MODEL_SNAPSHOT.read_bytes()
    snapshot.write_bytes(config)
    monkeypatch.setattr(spec, "MODEL_SNAPSHOT", snapshot)

    out = tmp_path / "reports"
    out.mkdir()
    alias = out / "T-M4_grid.yaml"
    alias.hardlink_to(snapshot)

    source = tmp_path / "trace.jsonl"
    source.write_bytes(TRACE)
    destination = tmp_path / "thresholds.yaml"

    _run_cli(monkeypatch, source, destination, out)

    assert snapshot.read_bytes() == alias.read_bytes() == config
    assert set(out.iterdir()) == {alias}
    assert not destination.exists()


def test_cli_render_failure_preserves_previous_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "trace.jsonl"
    source.write_bytes(TRACE)

    out = tmp_path / "reports"
    out.mkdir()
    previous_reports = {
        out / "F-M2_phi.png": b"old image",
        out / "T-M4_thresholds.csv": b"old worked cases",
    }
    for path, content in previous_reports.items():
        path.write_bytes(content)

    destination = tmp_path / "thresholds.yaml"
    destination.write_bytes(b"old routing table")

    _set_cli(monkeypatch, source, destination, out)
    write_projections = thresholds._write_projections

    def fail_after_writing(
        reports: dict[str, Path],
        p: cost.Parameters,
        points: dict[str, cost.Parameters],
        table: routing_table.RoutingTable,
    ) -> None:
        write_projections(reports, p, points, table)
        raise RuntimeError("render failed")

    monkeypatch.setattr(thresholds, "_write_projections", fail_after_writing)
    with pytest.raises(RuntimeError, match="render failed"):
        thresholds.main()

    assert {path: path.read_bytes() for path in out.iterdir()} == previous_reports
    assert destination.read_bytes() == b"old routing table"
