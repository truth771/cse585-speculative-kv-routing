"""Verify routing tables, snapshot publication, and the thresholds CLI."""

import csv
import sys
from dataclasses import replace
from pathlib import Path
from stat import S_IMODE

import pytest
import yaml

from analysis.model import cost, routing_table, spec, thresholds
from deploy.capture_env import read_model_pin

ROOT = Path(__file__).parents[1]
PUBLISHED_TABLE = ROOT / "analysis/model/thresholds.yaml"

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
    assert ("Qwen/Qwen3-1.7B", published["model_revision"]) == read_model_pin(ROOT / "deploy/versions.lock")


def test_published_yaml_exposure_grid_covers_legal_proxy_inputs(p: cost.Parameters) -> None:
    published = yaml.safe_load(PUBLISHED_TABLE.read_text(encoding="utf-8"))
    grid_s = published["t_miss_grid_s"]
    transfer, recompute = published["transfer"], published["recompute"]
    assert grid_s[0] == 0
    assert all(upper_s > lower_s for lower_s, upper_s in zip(grid_s, grid_s[1:], strict=False))
    recompute_s_per_token = (
        recompute["t_rc0_s_per_token"] + recompute["t_rc1_s_per_token_per_context_token"] * published["x_eval_tokens"]
    )
    transfer_s_per_token = transfer["kappa_bytes_per_token"] / transfer["b_x_bytes_per_s"]
    assert grid_s[-1] >= max(
        cost.prefill_s(p, p.context_limit_tokens, 0),
        p.context_limit_tokens * max(recompute_s_per_token, transfer_s_per_token) + transfer["tau_x_s"],
    )


def test_published_yaml_threshold_rows_align_with_the_exposure_grid() -> None:
    published = yaml.safe_load(PUBLISHED_TABLE.read_text(encoding="utf-8"))
    assert [row["b"] for row in published["by_b"]] == sorted(set(spec.LOADS))
    for row in published["by_b"]:
        assert set(row) == {"b", "l_star_tokens", "c_w_x", "c_w_rc"}
        assert len(row["l_star_tokens"]) == len(published["t_miss_grid_s"])
        assert row["l_star_tokens"] == sorted(row["l_star_tokens"])
        assert all(type(tokens) is int and tokens > 0 for tokens in row["l_star_tokens"])


def test_routing_table_encodes_unreachable_as_context_limit(
    p: cost.Parameters, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(routing_table, "exact_thresholds", lambda *args: [None] * len(args[-1]))
    table = routing_table.build_routing_table(*spec.load_spec())
    assert table["x_eval_tokens"] > 0
    assert all(tokens == p.context_limit_tokens for row in table["by_b"] for tokens in row["l_star_tokens"])


def test_routing_table_rejects_nonzero_transfer_slowdown() -> None:
    p, revision = spec.load_spec()
    with pytest.raises(ValueError, match="zero transfer slowdown"):
        routing_table.build_routing_table(replace(p, transfer_slowdown=0.5), revision)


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


def test_cli_worked_report_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "trace.jsonl"
    source.write_bytes(TRACE)
    out = tmp_path / "reports"
    _set_cli(monkeypatch, source, tmp_path / "thresholds.yaml", out)

    thresholds.main()

    with (out / "T-M4_thresholds.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [
        tuple(int(row[key]) for key in ("b", "handle_tokens", "recompute_tokens", "l_star_tokens")) for row in rows
    ] == [
        (4, 0, 0, 537),
        (4, 8192, 0, 690),
        (4, 0, 8192, 2691),
        (16, 0, 0, 1115),
        (16, 8192, 0, 1152),
        (16, 0, 8192, 1559),
    ]
    assert [float(row["t_miss_s"]) for row in rows] == pytest.approx([0, 0.029360128, 0.3545493960593187] * 2)
    assert [float(row["c_w_x"]) for row in rows] == pytest.approx([0.204] * 3 + [0.756] * 3)
    assert [float(row["c_w_rc"]) for row in rows] == pytest.approx([0.3125] * 6)
    assert [float(row["p_min_pull"]) for row in rows] == pytest.approx([0.16943521595] * 3 + [0.4305239180] * 3)
    assert [float(row["p_min_recompute"]) for row in rows] == pytest.approx([0.2380952381] * 6)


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
