"""Unit and integration tests for ``analysis.predictors.benchmark`` and ``datasets``."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

import proxy.predictors
from analysis.predictor_split import is_training_session
from analysis.predictors import benchmark as benchmark_mod
from analysis.predictors import datasets, scoring
from proxy.predictor import Estimate, TurnContext
from proxy.predictors import make_predictor
from proxy.predictors.base import LabeledTurn, ProxyPredictor
from proxy.predictors.turns import SessionRecord, save_sessions_jsonl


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


def _synthetic_sessions(benchmark: str, prefix_id: str, *, has_real_waits: bool) -> list[SessionRecord]:
    train_id = next(f"{prefix_id}:{i}" for i in range(100) if is_training_session(f"{prefix_id}:{i}", 25))
    eval_id = next(f"{prefix_id}:{i}" for i in range(100) if not is_training_session(f"{prefix_id}:{i}", 25))

    train_turns = (
        _make_turn(train_id, 0, benchmark, "pytest -q", 2400, 2.5 if has_real_waits else None),
        _make_turn(train_id, 1, benchmark, "cat notes.txt | head -n 10", 150, 1.8 if has_real_waits else None),
    )
    eval_turns = (
        _make_turn(eval_id, 0, benchmark, "cat notes.txt | head -n 10", 120, 0.4 if has_real_waits else None),
        _make_turn(eval_id, 1, benchmark, "pytest -q", 2200, 2.2 if has_real_waits else None),
        _make_turn(eval_id, 2, benchmark, "pytest -q", 2500, 2.4 if has_real_waits else None),
    )
    return [
        SessionRecord(train_id, benchmark, 2000, 40, has_real_waits, train_turns),
        SessionRecord(eval_id, benchmark, 2000, 40, has_real_waits, eval_turns),
    ]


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
            for seen_sid, seen_idx, _ in self.updated:
                assert (seen_sid, seen_idx) != (turn.session_id, turn.turn_idx)
            seen_long = sum(1 for _, _, tok in self.updated if tok >= threshold_tokens)
            return Estimate(0.9 if seen_long > 0 else 0.1, (1.0,), "global", len(self.updated))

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
        "test_spy", "synthetic", "cold_start", train_sessions, eval_sessions, points
    )
    cold_events = call_logs[0]
    assert not any(ev[0] == "fit_offline" for ev in cold_events)

    expected_order = [("eval-1", 0), ("eval-1", 1), ("eval-1", 2), ("eval-2", 0)]
    assert [(ev[1], ev[2]) for ev in cold_events if ev[0] == "update"] == expected_order
    for sid, tidx in expected_order:
        pred_indices = [i for i, ev in enumerate(cold_events) if ev[:3] == ("predict", sid, tidx)]
        upd_indices = [i for i, ev in enumerate(cold_events) if ev[:3] == ("update", sid, tidx)]
        assert len(pred_indices) == 2
        assert len(upd_indices) == 1
        assert max(pred_indices) < upd_indices[0]

    assert cold_rows[0]["n_turns"] == 4
    assert cold_rows[0]["n_long"] == 3
    assert cold_rows[0]["first_seen_n_turns"] == 3
    assert cold_rows[0]["first_seen_n_long"] == 2

    in_domain_rows = benchmark_mod.evaluate_predictor_on_benchmark(
        "test_spy", "synthetic", "in_domain", train_sessions, eval_sessions, points
    )
    assert call_logs[1][0] == ("fit_offline", "batch", 1, 0)
    assert in_domain_rows[0]["precision"] == pytest.approx(0.75)
    assert in_domain_rows[0]["recall"] == pytest.approx(1.0)


def test_run_benchmark_writes_csv_summary_and_supports_pretrained_checkpoints(tmp_path: Path) -> None:
    sessions = _synthetic_sessions("synth", "s", has_real_waits=True)
    ckpt = tmp_path / "arg_hashed_linear.npz"
    model = make_predictor("arg_hashed_linear", min_history=0)
    model.fit_offline([t for s in sessions for t in s.turns])
    model.save_checkpoint(ckpt)

    points = [scoring.OperatingPoint(8, "pull", 8192, 0, "pull", 1000.0, 0.5, 0.25, 1.5, 0.4)]
    out_dir = tmp_path / "out"
    rows, summary = benchmark_mod.run_benchmark(
        {"synth": sessions},
        predictors=("baseline_empirical", "arg_hashed_linear"),
        points=points,
        checkpoints={"arg_hashed_linear": ckpt},
        out_dir=out_dir,
    )

    regimes_by_pred = {(r["predictor"], r["regime"], r["family"]) for r in rows}
    assert regimes_by_pred == {
        ("baseline_empirical", "in_domain", "statistical"),
        ("baseline_empirical", "cold_start", "statistical"),
        ("arg_hashed_linear", "in_domain", "argument"),
        ("arg_hashed_linear", "cold_start", "argument"),
        ("arg_hashed_linear", "pretrained_zero_shot", "pretrain"),
        ("arg_hashed_linear", "pretrained_online", "pretrain"),
    }

    with (out_dir / "metrics.csv").open(encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == len(rows)
    saved_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved_summary == summary
    assert saved_summary["n_metric_rows"] == len(rows)


def test_datasets_loaders_and_dialogue_parsers(tmp_path: Path) -> None:
    # eval_turns.json loads cleanly with real waits.
    eval_path = tmp_path / "eval_turns.json"
    eval_path.write_text(
        json.dumps(
            [
                {
                    "benchmark": "swebench-verified",
                    "session_id": "s1",
                    "initial_tokens": 500,
                    "final_max_tokens": 32,
                    "turns": [
                        {"turn_idx": 0, "output_tokens": 40, "tools": ["bash"], "append_tokens": 1200, "wait_s": 1.5}
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    repo = datasets.load_repo_eval_turns(eval_path)
    assert repo
    assert all(sess.has_real_waits for sessions in repo.values() for sess in sessions)

    # Normalized SessionRecord JSONL round-trips through load_benchmark_file.
    sessions = _synthetic_sessions("synth", "norm", has_real_waits=True)
    norm_path = tmp_path / "synth.jsonl"
    save_sessions_jsonl(norm_path, sessions)
    assert datasets.load_benchmark_file(norm_path) == sessions

    # Format parsers handle SWE-smith bash fences, OpenHands XML tags, and Tau-bench tool calls.
    swe = datasets._parse_swesmith_assistant("Check git status\n```bash\ngit status\n```")
    assert swe is not None and swe[1][0]["args"] == {"command": "git status"}

    oh = datasets._parse_openhands_assistant(
        "Inspect files <function=execute_bash><parameter=command>ls -la</parameter></function>"
    )
    assert oh is not None and oh[1][0]["name"] == "execute_bash" and oh[1][0]["args"] == {"command": "ls -la"}

    texts: list[str] = []
    tau_turns, init_text = datasets._extract_taubench_dialogue(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "lookup",
                "tool_calls": [{"function": {"name": "search", "arguments": '{"q": "abc"}'}}],
            },
            {"role": "tool", "content": "result body"},
        ],
        texts,
    )
    assert init_text == "sys\nhi"
    assert len(tau_turns) == 1
    assert tau_turns[0].categories == ("search",)
    assert tau_turns[0].tool_calls[0]["args"] == {"q": "abc"}


def test_score_prequential_needed_waits_matches_full_waits() -> None:
    sessions = _synthetic_sessions("synth", "w", has_real_waits=True)
    point = scoring.OperatingPoint(8, "pull", 8192, 0, "pull", 1000.0, 0.5, 0.25, 1.5, 0.4)

    full = scoring.score_prequential(make_predictor("baseline_empirical", min_history=0), sessions, [1000.0])
    fast = scoring.score_prequential(
        make_predictor("baseline_empirical", min_history=0),
        sessions,
        [1000.0],
        needed_waits_s=[point.t_stage_s],
    )
    assert all(turn.waits_s == () for turn in fast.turns)
    assert fast.point_scores(point) == full.point_scores(point)
