from __future__ import annotations

import asyncio
from collections.abc import Callable

import pytest

from proxy.admission import Admission, AdmissionSettings, AdmissionUnavailable


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def _connected() -> bool:
    return False


def test_resume_reserve_must_be_smaller_than_capacity() -> None:
    with pytest.raises(ValueError, match="smaller than decode_capacity_tokens"):
        AdmissionSettings(decode_capacity_tokens=100, resume_reserve_tokens=100)


@pytest.mark.anyio
async def test_waiting_resume_has_priority_and_uses_reserved_headroom() -> None:
    usage = 0.0

    async def read_usage() -> float:
        return usage

    admission = Admission(AdmissionSettings(decode_capacity_tokens=100, resume_reserve_tokens=20), read_usage)
    release = await admission.acquire(70, resume=False, disconnected=_connected)
    first = asyncio.create_task(admission.acquire(20, resume=False, disconnected=_connected))
    await asyncio.sleep(0)
    resume = await admission.acquire(30, resume=True, disconnected=_connected)
    assert not first.done()

    usage = 0.65
    release()
    resume()
    await asyncio.sleep(0)
    assert not first.done()

    usage = 0.0
    next_release = await asyncio.wait_for(first, 2)
    next_release()
    next_release()


@pytest.mark.anyio
async def test_resume_is_dispatched_before_an_earlier_waiting_start() -> None:
    async def read_usage() -> float:
        return 0.0

    admission = Admission(AdmissionSettings(decode_capacity_tokens=100, resume_reserve_tokens=20), read_usage)
    release = await admission.acquire(70, resume=False, disconnected=_connected)
    first = asyncio.create_task(admission.acquire(70, resume=False, disconnected=_connected))
    await asyncio.sleep(0)

    resumed = asyncio.create_task(admission.acquire(40, resume=True, disconnected=_connected))
    await asyncio.sleep(0)
    assert not first.done() and not resumed.done()
    release()

    resume_release = await asyncio.wait_for(resumed, 2)
    assert not first.done()
    resume_release()
    start_release = await asyncio.wait_for(first, 2)
    start_release()


@pytest.mark.anyio
@pytest.mark.parametrize("departure", ["disconnect", "cancel", "timeout"])
async def test_departing_waiter_releases_its_place(departure: str) -> None:
    usage = 0.85
    disconnected = asyncio.Event()

    async def read_usage() -> float:
        return usage

    async def connection_lost() -> bool:
        return disconnected.is_set()

    admission = Admission(
        AdmissionSettings(decode_capacity_tokens=100, resume_reserve_tokens=20, wait_timeout_s=1), read_usage
    )

    waiting: asyncio.Task[Callable[[], None]] = asyncio.create_task(
        admission.acquire(20, resume=False, disconnected=connection_lost)
    )

    await asyncio.sleep(0)

    if departure == "cancel":
        waiting.cancel()

        with pytest.raises(asyncio.CancelledError):
            await waiting
    else:
        if departure == "disconnect":
            disconnected.set()

        with pytest.raises(AdmissionUnavailable, match="disconnected" if departure == "disconnect" else "timed out"):
            await waiting

    usage = 0.0
    release = await admission.acquire(20, resume=False, disconnected=_connected)
    release()
