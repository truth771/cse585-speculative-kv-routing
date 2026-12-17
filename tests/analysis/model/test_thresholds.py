"""Verify routing tables, snapshot publication, and the thresholds CLI."""

from __future__ import annotations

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


def test_cli_publishes_identical_spec_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    destination = tmp_path / "routing" / "thresholds.yaml"
    monkeypatch.setattr(sys, "argv", ["thresholds", "--thresholds", str(destination)])

    thresholds.main()

    assert destination.read_bytes() == PUBLISHED_TABLE.read_bytes()
