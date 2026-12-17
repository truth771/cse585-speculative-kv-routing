"""Reset replies that are not a success object must not count as a cleared cache."""

from __future__ import annotations

import httpx
import pytest

from deploy.workers import reset_succeeded


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (httpx.Response(200, content=b""), True),
        (httpx.Response(200, json={"success": True}), True),
        (httpx.Response(200, json={}), True),
        (httpx.Response(200, json={"success": False}), False),
        (httpx.Response(200, text="not-json"), False),
        (httpx.Response(200, json=["ok"]), False),
    ],
)
def test_only_empty_or_successful_reset_bodies_count_as_success(response: httpx.Response, expected: bool) -> None:
    assert reset_succeeded(response) is expected
