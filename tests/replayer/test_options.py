"""Reject replay settings that cannot describe a run."""

from __future__ import annotations

import pytest

from common.config import load_config
from replayer.options import ReplayOptions
from tests.support.config import FIXTURES

SESSIONS = f"replay.sessions_file={FIXTURES}"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ([], "sessions_file is not set"),
        ([SESSIONS, "replay.duration_s=0"], "positive finite"),
        ([SESSIONS, "replay.duration_s=true"], "positive finite"),
        ([SESSIONS, "replay.mode=closed", "replay.duration_s=10"], "open-loop"),
        ([SESSIONS, "replay.duration_s=10", "replay.load_check_s=10"], "between zero and duration"),
        (
            [SESSIONS, "replay.duration_s=10", "replay.load_check_s=1", "deployment=single", "replay.target=vllm"],
            "proxy replay",
        ),
        ([SESSIONS, "replay.load_target_b=1"], "requires load_check_s"),
        ([SESSIONS, "replay.load_target_b=-1", "replay.duration_s=10", "replay.load_check_s=1"], "must be positive"),
        ([SESSIONS, "replay.background_target_b=-1"], "nonnegative integer"),
        (
            [SESSIONS, "replay.duration_s=60", "replay.background_decodes_by_minute=[1, 0]"],
            "one nonnegative count per minute",
        ),
        (
            [SESSIONS, "replay.duration_s=60", "replay.measurement_window_s=[10, 10]"],
            "increasing bounds",
        ),
        (
            [SESSIONS, "replay.duration_s=60", "replay.measurement_window_s=[0, 10]", "replay.preroll_s=11"],
            "scoring window",
        ),
        ([SESSIONS, "replay.target=other"], "unknown replay.target"),
        ([SESSIONS, "replay.target=vllm"], "single-instance"),
    ],
)
def test_replay_options_reject_invalid_settings(overrides: list[str], message: str) -> None:
    cfg = load_config(None, overrides)

    with pytest.raises(ValueError, match=message):
        ReplayOptions.from_config(cfg, "test")
