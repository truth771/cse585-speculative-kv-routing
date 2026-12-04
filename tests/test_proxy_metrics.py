"""Verify the analysis boundary for optional proxy event logs."""

from __future__ import annotations

from pathlib import Path

import pytest

from analysis.metrics import load_proxy_events


def test_missing_proxy_log_is_optional(tmp_path: Path) -> None:
    assert list(load_proxy_events(tmp_path)) == []


@pytest.mark.parametrize("line", ['["request"]', "{}", '{"event": ""}', '{"event": 1}'])
def test_malformed_proxy_event_is_rejected(tmp_path: Path, line: str) -> None:
    (tmp_path / "proxy.jsonl").write_text(f'{{"event": "request"}}\n{line}\n', encoding="utf-8")

    with pytest.raises(ValueError, match=r"proxy\.jsonl: record 2 must have a nonempty event label"):
        list(load_proxy_events(tmp_path))
