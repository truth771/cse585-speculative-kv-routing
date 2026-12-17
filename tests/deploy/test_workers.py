"""Reset replies that are not a success object must not count as a cleared cache."""

from __future__ import annotations

import httpx

from deploy.workers import reset_succeeded


def test_empty_and_successful_reset_bodies_count_as_success() -> None:
    assert reset_succeeded(httpx.Response(200, content=b"")) is True
    assert reset_succeeded(httpx.Response(200, json={"success": True})) is True
    assert reset_succeeded(httpx.Response(200, json={})) is True


def test_invalid_or_unsuccessful_reset_bodies_do_not_count_as_success() -> None:
    assert reset_succeeded(httpx.Response(200, json={"success": False})) is False
    assert reset_succeeded(httpx.Response(200, text="not-json")) is False
    assert reset_succeeded(httpx.Response(200, json=["ok"])) is False
