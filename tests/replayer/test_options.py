"""Reject replay settings that cannot describe a run."""

from __future__ import annotations

import pytest

from common.config import load_config
from replayer.options import ReplayOptions, metrics_servers
from tests.support.config import FIXTURES

SESSIONS = f"replay.sessions_file={FIXTURES}"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ([], "sessions_file is not set"),
        ([SESSIONS, "replay.duration_s=0"], "positive finite"),
        ([SESSIONS, "replay.duration_s=true"], "positive finite"),
        ([SESSIONS, "replay.mode=closed", "replay.duration_s=10"], "open-loop"),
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


def test_replay_options_ignore_keys_of_removed_features() -> None:
    cfg = load_config(None, [SESSIONS])
    cfg["replay"].update({"load_check_s": None, "background_target_b": 0, "background_decodes_by_minute": None})

    assert ReplayOptions.from_config(cfg, "test").mode == "open"


def test_metrics_servers_are_empty_without_a_deployment() -> None:
    assert metrics_servers({"replay": {}}) == {}


def test_metrics_servers_require_each_instance_port() -> None:
    cfg = {"deployment": "pd", "deployments": {"pd": {"instances": {"P": {"host": "127.0.0.1"}}}}}
    with pytest.raises(KeyError, match="port"):
        metrics_servers(cfg)
