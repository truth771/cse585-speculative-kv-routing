"""Tests for the pretrained regimes of the offline scorer."""

from __future__ import annotations

from pathlib import Path

import pytest

from analysis.predictors import benchmark as benchmark_mod
from analysis.predictors import scoring
from proxy.predictors import make_predictor
from proxy.predictors.base import LabeledTurn
from proxy.predictors.turns import SessionRecord
from tests.analysis.predictor_helpers import make_turn

DESIGNS = {source.design for source in benchmark_mod.PRETRAINED_SOURCES}


def _session(prefix: str, index: int, benchmark: str, shifted: bool = False) -> SessionRecord:
    sid = f"{prefix}-{index}"
    if shifted:
        turns = [LabeledTurn(make_turn(sid, 0, "bash", "bash", "ls -la src/", 100, 15), 4096, 3.0)]
    else:
        turns = [
            LabeledTurn(make_turn(sid, 0, "bash", "bash", "ls -la src/", 100, 15), 20, 0.1),
            LabeledTurn(make_turn(sid, 1, "bash", "bash", "pytest tests/ -vv --full-trace", 3500, 120), 3000, 2.0),
            LabeledTurn(make_turn(sid, 2, "bash", "bash", "grep -rn class analysis/ | cat", 4000, 140), 3500, 2.5),
        ]
    return SessionRecord(sid, benchmark, 100, 10, True, tuple(turns))


def _corpora() -> dict[str, list[SessionRecord]]:
    return {name: [_session(name, i, name) for i in range(12)] for name in ("tracelab", "swesmith", "openhands")}


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    return benchmark_mod.prepare_pretrain_artifacts(tmp_path_factory.mktemp("pretrained"), _corpora())


def test_each_source_gets_a_checkpoint_per_group(artifacts: dict[str, str]) -> None:
    fixed = {"arg_subcommand_hierarchy_tracelab", "nn_text_embed_mlp_swesmith"}
    lodo = {
        f"{design}_lodo_{group}"
        for design in ("nn_feature_mlp", "arg_hashed_linear")
        for group in ("tracelab", "swesmith", "openhands", "taubench", "repo")
    }

    assert set(artifacts) == fixed | lodo
    assert all(Path(path).is_file() for path in artifacts.values())


def test_leave_one_dataset_out_excludes_the_scored_group_and_caps_each_corpus() -> None:
    corpora = _corpora()
    source = benchmark_mod.PretrainedSource("nn_feature_mlp", None, 10)

    pooled = benchmark_mod._pretraining_turns(source, "openhands", corpora)

    assert {t.features.session_id.split("-")[0] for t in pooled} == {"tracelab", "swesmith"}
    assert len(pooled) == 20
    assert benchmark_mod._lodo_group("tracelab-claude") == "tracelab"
    assert benchmark_mod._lodo_group("repo-browsecomp-plus") == "repo"


def test_tasks_cover_each_pretrained_source_where_a_checkpoint_exists(artifacts: dict[str, str]) -> None:
    splits = {
        "openhands": {"train": [], "eval": [_session("eval", 0, "openhands")]},
        "tracelab-claude": {"train": [], "eval": [_session("eval", 1, "tracelab-claude")]},
    }

    eval_tasks = benchmark_mod._evaluation_tasks(splits, artifacts)
    cost_tasks = benchmark_mod._cost_replay_tasks(splits, artifacts)

    for bm in splits:
        for design in DESIGNS:
            for regime in benchmark_mod.PRETRAINED_REGIMES:
                assert (design, bm, regime) in eval_tasks
            assert (design, bm, "pretrained_online", 4, False) in cost_tasks
    assert not any(regime == "in_domain" for _, _, regime in eval_tasks)
    assert benchmark_mod._evaluation_tasks(splits, {}) == [
        (name, bm, "cold_start")
        for bm in sorted(splits)
        for name in benchmark_mod.PREDICTORS
        if name in benchmark_mod._COLD_START_PREDICTORS
    ]


def test_pretrained_regimes_load_the_checkpoint_and_freeze_or_adapt(artifacts: dict[str, str]) -> None:
    probe = make_turn("eval", 0, "bash", "bash", "ls -la src/", 100, 15)
    shifted = [_session("shift", i, "openhands", shifted=True).turns[0] for i in range(24)]

    trained = make_predictor("arg_subcommand_hierarchy")
    trained.fit_offline([t for s in _corpora()["tracelab"] for t in s.turns])

    def build(regime: str):
        return benchmark_mod._build_predictor_for_task("arg_subcommand_hierarchy", "openhands", regime, artifacts)

    frozen, adaptive = build("pretrained_zero_shot"), build("pretrained_online")
    before = frozen.predict_turn(probe, 512.0)

    assert before.p_long == trained.predict_turn(probe, 512.0).p_long
    assert before.p_long < 0.5
    assert not frozen.online_adapt and adaptive.online_adapt

    for turn in shifted:
        frozen.update_turn(turn.features, turn.append_tokens, turn.wait_s)
        adaptive.update_turn(turn.features, turn.append_tokens, turn.wait_s)

    assert frozen.predict_turn(probe, 512.0) == before
    assert adaptive.predict_turn(probe, 512.0).p_long > before.p_long


def test_pretrained_regime_requires_a_source_and_checkpoint(artifacts: dict[str, str]) -> None:
    with pytest.raises(KeyError):
        benchmark_mod._build_predictor_for_task("baseline_empirical", "openhands", "pretrained_online", artifacts)
    with pytest.raises(KeyError, match="no pretrained checkpoint"):
        benchmark_mod._build_predictor_for_task("arg_subcommand_hierarchy", "openhands", "pretrained_online", {})


@pytest.mark.parametrize("design", sorted(DESIGNS))
def test_scoring_a_pretrained_design_reports_the_pretrain_family(design: str, artifacts: dict[str, str]) -> None:
    points = [scoring.OperatingPoint(8, "pull", 8192, 0, "pull", 1000.0, 0.2, 0.1, 0.5, 0.3)]
    sessions = [_session("eval", i, "openhands") for i in range(3)]

    rows = benchmark_mod.evaluate_predictor_on_benchmark(
        design, "openhands", "pretrained_zero_shot", [], sessions, points, artifacts
    )

    assert [(row["predictor"], row["family"], row["regime"]) for row in rows] == [
        (design, "pretrain", "pretrained_zero_shot")
    ]
    assert rows[0]["n_turns"] == 9
