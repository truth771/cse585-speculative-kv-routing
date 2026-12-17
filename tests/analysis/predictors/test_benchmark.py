"""Unit and integration tests for the parallel predictor benchmarking harness."""

from __future__ import annotations

import math
from functools import partial
from typing import Any

import pytest

import proxy.predictors
from analysis.model import gap
from analysis.model.tracelab import ReplayWindow, ToolResume
from analysis.predictor_split import is_training_session
from analysis.predictors import benchmark as benchmark_mod
from analysis.predictors import scoring
from analysis.predictors.cost_replay import load_calibrated_setup, replay_policy_cost
from proxy.predictor import Estimate, TurnContext
from proxy.predictors import make_predictor
from proxy.predictors.base import LabeledTurn, ProxyPredictor
from proxy.predictors.turns import SessionRecord


def _make_turn(
    session_id: str,
    turn_idx: int,
    benchmark: str,
    command: str,
    append_tokens: int,
    wait_s: float | None = None,
    *,
    prefix_tokens: int = 1000,
    assistant_tokens: int = 40,
    tool_name: str = "shell",
    category: str | None = "shell",
) -> LabeledTurn:
    call: dict[str, Any] = {
        "kind": "tool",
        "name": tool_name,
        "args": {"command": command},
        "args_raw": command,
        "input_chars": len(command),
        "executables": None,
        "command_skeleton": None,
    }

    features = TurnContext(
        session_id=session_id,
        turn_idx=turn_idx,
        benchmark=benchmark,
        categories=(category,),
        tool_calls=(call,),
        prefix_tokens=prefix_tokens,
        assistant_tokens=assistant_tokens,
        assistant_text=f"run {command}",
    )

    return LabeledTurn(features=features, append_tokens=append_tokens, wait_s=wait_s)


def _sessions_to_windows(sessions: list[SessionRecord]) -> tuple[ReplayWindow, ...]:
    windows: list[ReplayWindow] = []

    for idx, sess in enumerate(sessions):
        resumes: list[ToolResume] = []

        for k, turn in enumerate(sess.turns):
            out_tok = (
                int(sess.turns[k + 1].features.assistant_tokens or 32)
                if k + 1 < len(sess.turns)
                else max(1, sess.final_tokens)
            )

            tools = tuple(cat or "tool" for cat in turn.features.categories) or ("tool",)

            resumes.append(
                ToolResume(
                    prefix_tokens=int(turn.features.prefix_tokens or sess.initial_tokens),
                    append_tokens=turn.append_tokens,
                    output_tokens=out_tok,
                    wait_s=float(turn.wait_s or 0.0),
                    tools=tools,
                )
            )

        windows.append(
            ReplayWindow(
                provider=sess.benchmark,
                start_s=1_000_000.0 + idx * 1000.0,
                resumes=tuple(resumes),
                source_order=idx,
            )
        )

    return tuple(windows)


def _empty_benchmarks() -> dict[str, list[SessionRecord]]:
    return {}


def _build_synthetic_sessions(benchmark: str, prefix_id: str, *, has_real_waits: bool) -> list[SessionRecord]:
    train_id = next(f"{prefix_id}:{i}" for i in range(100) if is_training_session(f"{prefix_id}:{i}", 25))
    eval_id = next(f"{prefix_id}:{i}" for i in range(100) if not is_training_session(f"{prefix_id}:{i}", 25))

    t0 = _make_turn(
        train_id,
        0,
        benchmark,
        "pytest -q",
        append_tokens=2400,
        wait_s=2.5 if has_real_waits else None,
        prefix_tokens=2050,
        assistant_tokens=50,
    )

    t1 = _make_turn(
        train_id,
        1,
        benchmark,
        "cat notes.txt | head -n 10",
        append_tokens=150,
        wait_s=1.8 if has_real_waits else None,
        prefix_tokens=4500,
        assistant_tokens=50,
    )

    train_sess = SessionRecord(train_id, benchmark, 2000, 40, has_real_waits, (t0, t1))

    e0 = _make_turn(
        eval_id,
        0,
        benchmark,
        "cat notes.txt | head -n 10",
        append_tokens=120,
        wait_s=0.4 if has_real_waits else None,
        prefix_tokens=2050,
        assistant_tokens=50,
    )

    e1 = _make_turn(
        eval_id,
        1,
        benchmark,
        "pytest -q",
        append_tokens=2200,
        wait_s=2.2 if has_real_waits else None,
        prefix_tokens=2220,
        assistant_tokens=50,
    )

    e2 = _make_turn(
        eval_id,
        2,
        benchmark,
        "pytest -q",
        append_tokens=2500,
        wait_s=2.4 if has_real_waits else None,
        prefix_tokens=4470,
        assistant_tokens=50,
    )

    eval_sess = SessionRecord(eval_id, benchmark, 2000, 40, has_real_waits, (e0, e1, e2))

    return [train_sess, eval_sess]


def test_scoring_metrics_exact_values_and_waits() -> None:
    point = scoring.OperatingPoint(
        b=8,
        mode="pull",
        m_h=8192,
        m_r=0,
        effective_mode="pull",
        l_star_0_tokens=1000.0,
        t_stage_s=0.5,
        c_waste_s=0.25,
        t_miss_s=1.5,
        p_threshold=0.4,
    )

    # Threshold comparison is strict, so 0.4 does not predict positive.
    run = scoring.ScoredRun(
        cutoffs=(1000.0,),
        turns=[
            scoring.ScoredTurn((0.8,), 1200, (0.4, 0.6, 0.8), True, ("shell",), True),
            scoring.ScoredTurn((0.4,), 1200, (0.1, 0.2, 0.9), True, ("shell",), True),
            scoring.ScoredTurn((0.6,), 100, (2.0,), True, ("shell",), True),
            scoring.ScoredTurn((0.1,), 100, (2.0,), True, ("shell",), True),
        ],
        infer_ns=[100, 100, 100, 100],
    )

    scores = run.point_scores(point)
    metrics = benchmark_mod._point_summary(scores, point, has_real_waits=True)

    assert metrics["n_turns"] == 4
    assert metrics["n_long"] == 2
    assert metrics["base_rate"] == pytest.approx(0.5)
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)

    assert metrics["brier"] == pytest.approx(0.1925)
    assert metrics["net_gain_s"] == pytest.approx(1.25)
    assert metrics["oracle_gain_capture_pct"] == pytest.approx(100.0 * 1.25 / 3.0)
    assert metrics["wait_cover_rate_true_long"] == pytest.approx(0.5)
    assert metrics["wait_cover_prob_true_long"] == pytest.approx(0.5)

    no_waits = benchmark_mod._point_summary(scores, point, has_real_waits=False)
    assert no_waits["wait_cover_rate_true_long"] is None
    assert no_waits["wait_cover_prob_true_long"] is None

    empty = benchmark_mod._point_summary([], point, has_real_waits=True)
    assert empty["n_turns"] == 0
    assert empty["roc_auc"] == 0.5
    assert empty["wait_cover_rate_true_long"] is None


def test_evaluate_strict_no_leakage_and_first_seen_order(monkeypatch: pytest.MonkeyPatch) -> None:
    call_logs: list[list[tuple[str, str, int, float | int]]] = []

    class _SpyPredictor(ProxyPredictor):
        name = "test_spy"
        family = "statistical"

        def __init__(self, min_history: int = 20, default_p_long: float = 0.0, *, online_adapt: bool = True) -> None:
            super().__init__(min_history, default_p_long, online_adapt=online_adapt)
            self.events: list[tuple[str, str, int, float | int]] = []
            self.updated: list[tuple[str, int, int]] = []
            call_logs.append(self.events)

        def fit_offline(self, turns: Any) -> None:
            self.events.append(("fit_offline", "batch", len(turns), 0))
            for turn in turns:
                self.update_turn(turn.features, turn.append_tokens, turn.wait_s)

        def predict_turn(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
            self.events.append(("predict", turn.session_id, turn.turn_idx, threshold_tokens))
            # Verify no current or future evaluation turns exist in updated history.
            for seen_sid, seen_idx, _ in self.updated:
                assert (seen_sid, seen_idx) != (turn.session_id, turn.turn_idx)
            seen_long = sum(1 for _, _, tok in self.updated if tok >= threshold_tokens)
            p_long = 0.9 if seen_long > 0 else 0.1
            return Estimate(p_long, (1.0,), "global", len(self.updated))

        def update_turn(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
            self.events.append(("update", turn.session_id, turn.turn_idx, append_tokens))
            self.updated.append((turn.session_id, turn.turn_idx, append_tokens))

        def _reset(self) -> None:
            raise NotImplementedError

        def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
            raise NotImplementedError

        def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
            raise NotImplementedError

        def _state(self) -> dict[str, Any]:
            raise NotImplementedError

        def _load_state(self, state: Any) -> None:
            raise NotImplementedError

    monkeypatch.setitem(proxy.predictors.PREDICTORS, "test_spy", _SpyPredictor)

    train_sessions = [
        SessionRecord(
            "train-1",
            "synthetic",
            500,
            20,
            False,
            (_make_turn("train-1", 0, "synthetic", "cmd train", 3000),),
        )
    ]

    eval_sessions = [
        SessionRecord(
            "eval-1",
            "synthetic",
            500,
            20,
            False,
            (
                _make_turn("eval-1", 0, "synthetic", "cmd A", 200),
                _make_turn("eval-1", 1, "synthetic", "cmd B", 2000),
                _make_turn("eval-1", 2, "synthetic", "cmd A", 2000),
            ),
        ),
        SessionRecord(
            "eval-2",
            "synthetic",
            500,
            20,
            False,
            (_make_turn("eval-2", 0, "synthetic", "cmd A", 2000),),
        ),
    ]

    points = [
        scoring.OperatingPoint(4, "pull", 8192, 0, "pull", 500.0, 0.2, 0.1, 0.5, 0.3),
        scoring.OperatingPoint(8, "pull", 8192, 0, "pull", 1000.0, 0.2, 0.1, 0.5, 0.3),
    ]

    cold_rows = benchmark_mod.evaluate_predictor_on_benchmark(
        "test_spy", "synthetic", "cold_start", train_sessions, eval_sessions, points, {}
    )
    cold_events = call_logs[0]
    assert not any(ev[0] == "fit_offline" for ev in cold_events)

    expected_eval_order = [("eval-1", 0), ("eval-1", 1), ("eval-1", 2), ("eval-2", 0)]
    actual_update_order = [(ev[1], ev[2]) for ev in cold_events if ev[0] == "update"]
    assert actual_update_order == expected_eval_order

    for sid, tidx in expected_eval_order:
        pred_indices = [i for i, ev in enumerate(cold_events) if ev[:3] == ("predict", sid, tidx)]
        upd_indices = [i for i, ev in enumerate(cold_events) if ev[:3] == ("update", sid, tidx)]
        assert len(pred_indices) == 2
        assert len(upd_indices) == 1
        assert max(pred_indices) < upd_indices[0]

    assert cold_rows[0]["n_turns"] == 4
    assert cold_rows[0]["n_long"] == 3
    # Repeated cmd A in eval-1 is excluded, while eval-2 starts a fresh session.
    assert cold_rows[0]["first_seen_n_turns"] == 3
    assert cold_rows[0]["first_seen_n_turns"] < cold_rows[0]["n_turns"]
    assert cold_rows[0]["first_seen_n_long"] == 2

    in_domain_rows = benchmark_mod.evaluate_predictor_on_benchmark(
        "test_spy", "synthetic", "in_domain", train_sessions, eval_sessions, points, {}
    )
    in_events = call_logs[1]
    assert in_events[0] == ("fit_offline", "batch", 1, 0)
    assert in_events[1] == ("update", "train-1", 0, 3000)
    assert in_domain_rows[0]["precision"] == pytest.approx(0.75)
    assert in_domain_rows[0]["recall"] == pytest.approx(1.0)


def test_replay_policy_cost_policies_and_predictors() -> None:
    p, waste = load_calibrated_setup()

    _items = (
        _make_turn(
            "cr-s1",
            0,
            "tracelab-claude",
            "ls -la",
            append_tokens=150,
            wait_s=2.0,
            prefix_tokens=2050,
            assistant_tokens=50,
            tool_name="ls",
            category="ls",
        ),
        _make_turn(
            "cr-s1",
            1,
            "tracelab-claude",
            "grep -rn needle src",
            append_tokens=2500,
            wait_s=2.5,
            prefix_tokens=2240,
            assistant_tokens=40,
            tool_name="grep",
            category="grep",
        ),
    )

    _items += (
        _make_turn(
            "cr-s1",
            2,
            "tracelab-claude",
            "ls -la",
            append_tokens=120,
            wait_s=0.01,
            prefix_tokens=4790,
            assistant_tokens=50,
            tool_name="ls",
            category="ls",
        ),
    )

    sessions = [
        SessionRecord(
            session_id="cr-s1",
            benchmark="tracelab-claude",
            initial_tokens=2000,
            final_tokens=40,
            has_real_waits=True,
            turns=_items,
        )
    ]

    train_turns = [
        _make_turn(f"tr-{i}", 0, "tracelab-claude", "grep -rn a b", 2400, 2.5, tool_name="grep", category="grep")
        for i in range(25)
    ] + [_make_turn(f"tr-{i}", 1, "tracelab-claude", "ls", 100, 0.2, tool_name="ls", category="ls") for i in range(25)]

    reactive = replay_policy_cost(sessions, p, waste, 16, "reactive")
    stage_always = replay_policy_cost(sessions, p, waste, 16, "stage_always")
    oracle = replay_policy_cost(sessions, p, waste, 16, "oracle")
    ewma = replay_policy_cost(
        sessions,
        p,
        waste,
        16,
        "predictor",
        predictor_factory=partial(make_predictor, "ewma_recency"),
        train_turns=train_turns,
    )

    beta = replay_policy_cost(
        sessions,
        p,
        waste,
        16,
        "predictor",
        predictor_factory=partial(make_predictor, "beta_shrinkage"),
        train_turns=train_turns,
    )

    assert reactive["n_turns"] == 3
    assert reactive["n_staged"] == 0
    assert reactive["wasted_s"] == 0.0

    assert stage_always["n_staged"] == 2
    assert stage_always["n_staged_used"] == 1
    assert stage_always["wasted_s"] > 0.0

    assert oracle["n_staged"] == 1
    assert oracle["n_staged_used"] == 1
    assert oracle["wasted_s"] == 0.0
    assert oracle["cost_s"] <= reactive["cost_s"]
    assert oracle["cost_s"] <= stage_always["cost_s"]

    for pred_res, expected_name in ((ewma, "ewma_recency"), (beta, "beta_shrinkage")):
        assert pred_res["policy"] == expected_name
        assert pred_res["n_staged"] == 1
        assert pred_res["n_staged_used"] == 1
        assert pred_res["wasted_s"] == 0.0
        assert pred_res["cost_s"] < reactive["cost_s"]
        assert math.isclose(pred_res["cost_s"], oracle["cost_s"], rel_tol=1e-9)

    with pytest.raises(ValueError, match="unsupported policy_mode"):
        replay_policy_cost(sessions, p, waste, 16, "unknown_policy")

    with pytest.raises(ValueError, match="predictor_factory is required"):
        replay_policy_cost(sessions, p, waste, 16, "predictor")


@pytest.mark.parametrize(("b", "inline_handles"), [(4, False), (16, True)])
def test_cost_replay_reactive_matches_gap_replay(b: int, inline_handles: bool) -> None:
    p, waste = load_calibrated_setup()

    _fields = {
        "session_id": "g-s1",
        "benchmark": "tracelab-claude",
        "initial_tokens": 2000,
        "final_tokens": 40,
        "has_real_waits": True,
    }

    _fields.update(
        {
            "turns": (
                _make_turn("g-s1", 0, "tracelab-claude", "cmd 1", 200, 1.5, prefix_tokens=2050, assistant_tokens=50),
                _make_turn("g-s1", 1, "tracelab-claude", "cmd 2", 2500, 2.0, prefix_tokens=2290, assistant_tokens=40),
                _make_turn("g-s1", 2, "tracelab-claude", "cmd 3", 1800, 3.5, prefix_tokens=4850, assistant_tokens=60),
            )
        }
    )

    sessions = [
        SessionRecord(**_fields),
        SessionRecord(
            session_id="g-s2",
            benchmark="tracelab-claude",
            initial_tokens=3000,
            final_tokens=30,
            has_real_waits=True,
            turns=(
                _make_turn("g-s2", 0, "tracelab-claude", "cmd 4", 3000, 5.0, prefix_tokens=3050, assistant_tokens=50),
                _make_turn("g-s2", 1, "tracelab-claude", "cmd 5", 150, 0.5, prefix_tokens=6090, assistant_tokens=40),
            ),
        ),
    ]

    cost_res = replay_policy_cost(sessions, p, waste, b, "reactive", inline_handles=inline_handles)
    windows = _sessions_to_windows(sessions)
    gap_df = gap.replay(p, windows, b, "reactive", prediction_s=0.05, inline_handles=inline_handles, waste=waste)

    assert cost_res["n_sessions"] == int(gap_df["window"].nunique())
    assert cost_res["n_turns"] == len(gap_df)
    assert cost_res["n_long"] == int(gap_df["long"].sum())
    assert math.isclose(cost_res["cost_s"], float(gap_df["cost_s"].sum()), rel_tol=1e-6)
    assert math.isclose(cost_res["bound_s"], float(gap_df["bound_s"].sum()), rel_tol=1e-6)

    assert math.isclose(cost_res["offload_frac"], float(gap_df["offload"].mean()), rel_tol=1e-6)
