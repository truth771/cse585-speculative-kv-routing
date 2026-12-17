"""Unit tests for Family B argument-aware and assistant-text predictors."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from analysis.predictors.argument import (
    ArgumentCapPredictor,
    HashedLinearArgPredictor,
    SubcommandHierarchyPredictor,
    improved_category_key,
)
from analysis.predictors.base import TurnFeatures
from proxy.predictor import Estimate


def _bash_turn(
    command: str,
    *,
    name: str = "bash",
    category: str | None = "bash",
    input_chars: int = 0,
    assistant_text: str | None = None,
) -> TurnFeatures:
    return TurnFeatures(
        session_id="sess-0",
        turn_idx=0,
        benchmark="swebench-verified",
        categories=(category,),
        tool_calls=({"name": name, "args": {"command": command}, "input_chars": input_chars or len(command)},),
        assistant_text=assistant_text,
    )


def _tool_turn(
    name: str,
    args: dict[str, Any],
    *,
    category: str | None = None,
    assistant_text: str | None = None,
) -> TurnFeatures:
    return TurnFeatures(
        session_id="sess-0",
        turn_idx=0,
        benchmark="swebench-verified",
        categories=(category or name,),
        tool_calls=({"name": name, "args": args, "input_chars": len(str(args))},),
        assistant_text=assistant_text,
    )


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("cd /workspace && pytest tests/", "pytest"),
        ("cd /workspace && cd sub; git status", "git"),
        ("export FOO=bar && python3 -m unittest", "python"),
        ("export FOO=bar && ENV=1 B=two pip3 install -e .", "pip"),
        ("ENV=1 /usr/bin/python3.11 script.py", "python"),
        ("FOO=1 BAR=2 rg 'needle' src/", "grep"),
        ("cd /repo && export X=1 && echo ready && rg pattern", "grep"),
        ("git diff | head -n 10", "git|head"),
        ("pytest tests/ | wc -l", "pytest|wc"),
        ("cat README.md > out.txt", "cat>file"),
        ("cat << 'EOF'\nhello\nEOF", "cat|heredoc"),
        ("cd /app && export ENV=1 && python3 script.py | head -n 5", "python|head"),
        ("pytest tests/ | tail -n 10", "pytest|tail"),
        ("cat app.log | grep ERROR", "cat|grep"),
        ("echo line >> log.txt", "echo>file"),
        ("pytest tests/ 2>&1", "pytest"),
    ],
)
def test_improved_category_key_normalizes_wrappers_exes_and_modifiers(command: str, expected: str) -> None:
    assert improved_category_key(_bash_turn(command)) == expected
    assert improved_category_key(_bash_turn(command, name="Bash")) == expected
    assert improved_category_key(_bash_turn(command, name="execute_bash")) == expected


def test_subcommand_hierarchy_predictor_three_level_backoff() -> None:
    predictor = SubcommandHierarchyPredictor(m_coarse=4.0, m_fine=4.0)
    assert predictor.predict(_bash_turn("git diff"), 500.0) == Estimate(0.0, (), "default", 0)

    cat_read = _bash_turn("cat small.txt")
    git_diff = _bash_turn("git diff")
    git_status = _bash_turn("git status")
    git_show = _bash_turn("git show HEAD")
    unseen_ls = _bash_turn("ls -la")

    for _ in range(10):
        predictor.update(cat_read, append_tokens=20, wait_s=0.1)
    for _ in range(8):
        predictor.update(git_diff, append_tokens=2000, wait_s=0.5)
        predictor.update(git_status, append_tokens=20, wait_s=0.2)

    p_diff = predictor.predict(git_diff, 500.0)
    p_status = predictor.predict(git_status, 500.0)
    p_show = predictor.predict(git_show, 500.0)
    p_ls = predictor.predict(unseen_ls, 500.0)

    # Verify fine > coarse backoff > global fallback ordering.
    assert p_diff.source == "category"
    assert p_status.source == "category"
    assert p_show.source == "category"
    assert p_ls.source == "global"
    assert p_ls.history_n == 26
    assert p_status.p_long < p_show.p_long < p_diff.p_long

    # Verify exact 3-level Bayesian shrinkage formulas at unseen fine and unseen coarse levels.
    p_g_expected = (8 + 0.5) / (26 + 1.0)
    p_c_expected = (8 + 4.0 * p_g_expected) / (16 + 4.0)
    assert p_ls.p_long == pytest.approx(p_g_expected)
    assert p_show.p_long == pytest.approx(p_c_expected)
    assert p_show.p_long > p_ls.p_long

    # Non-shell tool fine keys also separate.
    view_turn = _tool_turn("str_replace_editor", {"command": "view", "path": "a.py"})
    edit_turn = _tool_turn("str_replace_editor", {"command": "str_replace", "path": "a.py"})
    for _ in range(6):
        predictor.update(view_turn, append_tokens=1500, wait_s=0.2)
        predictor.update(edit_turn, append_tokens=30, wait_s=0.2)

    assert predictor.predict(view_turn, 500.0).p_long > predictor.predict(edit_turn, 500.0).p_long


def test_argument_cap_predictor_separates_capped_vs_unbounded_calls() -> None:
    predictor = ArgumentCapPredictor(m_cap=4.0, m_pair=4.0)
    assert predictor.predict(_bash_turn("head -n 5 a.py"), 500.0) == Estimate(0.0, (), "default", 0)

    capped_calls = [
        _bash_turn("head -n 5 app.log"),
        _bash_turn("tail -10 app.log"),
        _bash_turn("sed -n '1,20p' app.log"),
        _tool_turn("str_replace_editor", {"command": "view", "view_range": [1, 15]}),
    ]

    unbounded_calls = [
        _bash_turn("cat app.log"),
        _bash_turn("grep pattern app.log"),
        _tool_turn("str_replace_editor", {"command": "view", "path": "app.log"}),
    ]

    for round_idx in range(6):
        for turn in capped_calls:
            predictor.update(turn, append_tokens=30, wait_s=0.1 + 0.01 * round_idx)
        for turn in unbounded_calls:
            predictor.update(turn, append_tokens=2000, wait_s=0.5)

    for capped in capped_calls:
        for unbounded in unbounded_calls:
            assert predictor.predict(capped, 500.0).p_long < 0.2
            assert predictor.predict(unbounded, 500.0).p_long > 0.8
            assert predictor.predict(capped, 500.0).p_long < predictor.predict(unbounded, 500.0).p_long

    # Unseen category inherits cap_tiny vs unbounded rates from the cap level.
    unseen_capped = _bash_turn("find . | head -n 5", category="find")
    unseen_unbounded = _bash_turn("find .", category="find")
    assert predictor.predict(unseen_capped, 500.0).p_long < predictor.predict(unseen_unbounded, 500.0).p_long

    # Cold-start suppression receives a 0.25x discount relative to the global fallback rate.
    suppressed = _bash_turn("pytest > /dev/null")
    p_g_expected = (18 + 0.5) / (42 + 1.0)
    assert predictor.predict(suppressed, 500.0).p_long == pytest.approx(0.25 * p_g_expected)
    assert predictor.predict(suppressed, 500.0).p_long < predictor.predict(unseen_unbounded, 500.0).p_long


def test_hashed_linear_arg_predictor_converges_without_mutating_weights_on_predict() -> None:
    predictor = HashedLinearArgPredictor(dim=1024, lr=0.25, l2=1e-4)
    short_turn = _bash_turn("git status --short", category="bash", input_chars=17)
    long_turn = _bash_turn("pytest tests/integration --verbose --tb=long", category="bash", input_chars=48)

    assert predictor.predict(short_turn, 500.0) == Estimate(0.0, (), "default", 0)

    # Non-tool turns do not increment model step count.
    predictor.update(TurnFeatures("s", 0, "swebench-verified", (None,), ()), append_tokens=100, wait_s=0.5)
    assert predictor.predict(short_turn, 500.0) == Estimate(0.0, (), "default", 0)

    for _ in range(50):
        predictor.update(short_turn, append_tokens=20, wait_s=0.1)
        predictor.update(long_turn, append_tokens=3000, wait_s=1.0)

    weights_before = predictor._model.weights.copy()
    bias_before = predictor._model.bias.copy()
    acc_w_before = predictor._model.acc_w.copy()
    acc_b_before = predictor._model.acc_b.copy()
    n_seen_before = predictor._model.n_seen

    short_est = predictor.predict(short_turn, 500.0)
    long_est = predictor.predict(long_turn, 500.0)
    unseen_est = predictor.predict(_bash_turn("echo ok", category="bash"), 1000.0)

    assert np.array_equal(predictor._model.weights, weights_before)
    assert np.array_equal(predictor._model.bias, bias_before)
    assert np.array_equal(predictor._model.acc_w, acc_w_before)
    assert np.array_equal(predictor._model.acc_b, acc_b_before)
    assert predictor._model.n_seen == n_seen_before == 100

    assert short_est.source == "category"
    assert long_est.source == "category"
    assert unseen_est.history_n == 100
    assert short_est.p_long < 0.2
    assert long_est.p_long > 0.8
    assert long_est.p_long - short_est.p_long > 0.6
