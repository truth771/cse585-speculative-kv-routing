"""Verify session cache coverage and single-use handle ownership."""

from __future__ import annotations

from proxy.records import HandleState
from proxy.session import DHandle, SessionState, Turn


def test_stale_warmup_cannot_restore_previous_cache_coverage() -> None:
    prompt = list(range(128))
    session = SessionState("s", "qwen", "before", Turn(0), decode_worker="D", prefix=prompt, p_len=len(prompt))
    old_epoch = session.cache_epoch

    session.invalidate_cache()
    session.cache_salt = "after"
    session.record_warmed_prefix(prompt, old_epoch)

    assert session.p_len == 0


def test_handle_is_taken_at_most_once() -> None:
    handle = DHandle({"remote_request_id": "request"}, covered_tokens=8, t_issued=0)
    session = SessionState("s", "qwen", None, Turn(0), decode_worker="D", d_handle=handle)

    assert session.take_handle(now_s=1, ttl_s=2) is handle
    assert session.take_handle(now_s=1, ttl_s=2) is None


def test_taking_an_expired_handle_clears_it_without_returning_it() -> None:
    handle = DHandle({"remote_request_id": "request"}, covered_tokens=8, t_issued=0)
    session = SessionState("s", "qwen", None, Turn(0), decode_worker="D", d_handle=handle)

    assert session.handle_state(now_s=2, ttl_s=2) is HandleState.EXPIRED
    assert session.take_handle(now_s=2, ttl_s=2) is None
    assert session.handle_state(now_s=2, ttl_s=2) is HandleState.ABSENT
