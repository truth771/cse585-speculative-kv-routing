from __future__ import annotations

import numpy as np
import pytest

from common.config import REPO_ROOT
from replayer.latency import LatencyModel, PlaceholderError, fit_from_sessions
from tests.conftest import FIXTURES, TEST_LATENCY
from traces.schema import Observation, Session, Turn, load_sessions


def test_fixtures_validate():
    sessions = load_sessions(FIXTURES)
    assert [s.session_id for s in sessions] == ["fixture:swe-like", "fixture:parallel", "fixture:textless"]
    assert sessions[2].has_text is False


@pytest.mark.parametrize(
    "bad",
    [
        dict(kind="tool", output_len_tokens=3),  # tool without a name
        dict(kind="tool", name="bash", output_len_tokens=3, latency_source="recorded"),  # recorded without value
        dict(kind="tool", name="bash", output_len_tokens=3, latency_s=1.0),  # value but source "missing"
        dict(kind="tool", name="bash", output_len_tokens=-1),
        dict(kind="tool", name="bash", output_len_tokens=3, surprise=1),  # unknown field
    ],
)
def test_observation_rejects(bad):
    with pytest.raises(ValueError):
        Observation(**bad)


def test_session_rejects_textless_without_length():
    turn = Turn(turn_idx=0, assistant_len_tokens=5, observations=[Observation(kind="user", output_len_tokens=2)])
    with pytest.raises(ValueError):
        Session(session_id="x", source="s", tokenizer="t", turns=[turn], final_len_tokens=3)


def test_session_rejects_misnumbered_turns():
    turn = Turn(turn_idx=1, assistant_len_tokens=5, observations=[Observation(kind="user", output_len_tokens=2)])
    with pytest.raises(ValueError):
        Session(session_id="x", source="s", tokenizer="t", initial_len_tokens=10, turns=[turn], final_len_tokens=3)


def _turn(parallel: bool, wait_s=None) -> Turn:
    return Turn(
        turn_idx=0, assistant_len_tokens=5, parallel=parallel, wait_s=wait_s,
        observations=[
            Observation(kind="tool", name="bash", output_len_tokens=1, latency_s=0.5, latency_source="recorded"),
            Observation(kind="tool", name="bash", output_len_tokens=1, latency_s=0.2, latency_source="recorded"),
        ],
    )


def test_turn_wait_parallel_vs_sequential_vs_recorded_gap():
    lm = LatencyModel(TEST_LATENCY)
    assert lm.turn_wait(_turn(parallel=True), ("s", 0)).wait_s == pytest.approx(0.5)
    assert lm.turn_wait(_turn(parallel=False), ("s", 0)).wait_s == pytest.approx(0.7)
    w = lm.turn_wait(_turn(parallel=False, wait_s=1.25), ("s", 0))
    assert (w.wait_s, w.source) == (1.25, "recorded")


def test_placeholders_in_shipped_latency_file_fail_loudly():
    lm = LatencyModel.from_file(REPO_ROOT / "deploy" / "latency.yaml")
    obs = Observation(kind="tool", name="bash", output_len_tokens=1)  # no recorded latency
    with pytest.raises(PlaceholderError, match="unfilled placeholder"):
        lm.obs_latency(obs, ("s", 0, 0))
    # Recorded latency never touches the model.
    rec = Observation(kind="tool", name="bash", output_len_tokens=1, latency_s=0.3, latency_source="recorded")
    assert lm.obs_latency(rec, ("s", 0, 0)) == (0.3, "recorded")


def test_sampling_is_seeded_per_key():
    spec = {"default": {"dist": "lognormal", "median_s": 1.0, "sigma": 0.8}}
    a, b = LatencyModel(spec, seed=7), LatencyModel(spec, seed=7)
    obs = Observation(kind="tool", name="x", output_len_tokens=1)
    assert a.obs_latency(obs, ("s1", 3, 0)) == b.obs_latency(obs, ("s1", 3, 0))
    assert a.obs_latency(obs, ("s1", 3, 0)) != a.obs_latency(obs, ("s1", 4, 0))
    assert LatencyModel(spec, seed=8).obs_latency(obs, ("s1", 3, 0)) != a.obs_latency(obs, ("s1", 3, 0))


def test_fit_lognormal_from_recorded(tmp_path):
    rng = np.random.default_rng(0)
    vals = rng.lognormal(np.log(0.2), 0.5, size=400)
    turns = [Turn(turn_idx=i, assistant_len_tokens=3, observations=[
        Observation(kind="tool", name="bash", output_len_tokens=1, latency_s=float(v), latency_source="recorded")])
        for i, v in enumerate(vals)]
    s = Session(session_id="f", source="t", tokenizer="t", initial_len_tokens=5, turns=turns, final_len_tokens=2)
    path = tmp_path / "s.jsonl"
    from traces.schema import write_sessions

    write_sessions(path, [s])
    spec = fit_from_sessions([path])
    assert spec["tools"]["bash"]["median_s"] == pytest.approx(0.2, rel=0.1)
    assert spec["tools"]["bash"]["sigma"] == pytest.approx(0.5, rel=0.15)
    assert spec["kinds"]["user"]["median_s"] is None  # left as a placeholder
