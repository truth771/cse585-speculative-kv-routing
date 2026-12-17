"""Replay converted agent sessions against a vLLM server or the proxy.

Replay builds each prompt by appending generated tokens and the observation
segment after the recorded tool wait. The last request generates the final
answer. Open-loop arrivals follow a Poisson process. Closed-loop arrivals
use a fixed concurrency.

The run directory contains ``requests.jsonl`` and ``sessions.jsonl`` for timing
and outcomes. ``plan_report.json`` summarizes truncation and drops.
``metrics/*.prom`` contains worker snapshots.

``replay_summary.json`` records the arrival interval on the run clock. For
open-loop replay it is the planned interval: the first and last planned
arrival times, ``t0 + offset``, which depend only on the seed, rate and session
count. Analysis takes the load window from this interval, so runs with the
same seed share the window rule regardless of how their sessions progress.

Run ``python -m replayer.replay --sessions FILE --run-dir runs/x``.
Use ``--plan-only`` to check the trace without contacting workers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from collections.abc import AsyncGenerator, Coroutine
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from common.config import ROUTE_HEADER, get_dotted, load_config, resolve_runs_dir
from common.util import JsonlWriter, now, stable_hash
from replayer.options import ReplayOptions
from replayer.planning import build_plans
from replayer.session import SessionPlan, TurnPlan

log = logging.getLogger("replayer")
LOAD_CHECK_INTERVAL_S = 60.0


def arrival_offsets(count: int, rate: float, seed: int) -> np.ndarray:
    """Return the seeded Poisson arrival schedule, starting at offset zero.

    Args:
        count: Count as a number.
        rate: Rate as a number.
        seed: Seed as a number.

    Returns:
        The arrival offsets.
    """
    if count == 0:
        return np.empty(0)
    rng = np.random.default_rng([seed, stable_hash("arrivals")])
    gaps = rng.exponential(1.0 / rate, size=count - 1)
    return np.concatenate([[0.0], np.cumsum(gaps)])


def background_schedule(plans: list[SessionPlan], rate: float, seed: int, duration: float, target: int) -> list[int]:
    """Estimate foreground decode occupancy per minute and complement it to the target.

    Args:
        plans: Plans used by this function.
        rate: Rate passed to arrival offsets.
        seed: Seed passed to arrival offsets.
        duration: Duration as a number.
        target: Target as a number.

    Returns:
        The counts.
    """
    spans = []
    for plan, offset in zip(plans, arrival_offsets(len(plans), rate, seed), strict=True):
        t = float(offset)
        if t >= duration:
            break
        for turn in plan.turns:
            end = t + turn.max_tokens * 0.0087
            spans.append((t, end))

            t = end + turn.wait_s
        spans.append((t, t + plan.final_max_tokens * 0.0087))

    counts = []
    start = 0.0
    while start < duration:
        end = min(start + 60, duration)
        decode_s = sum(max(0.0, min(end, hi) - max(start, lo)) for lo, hi in spans)
        counts.append(max(0, round(target - decode_s / (end - start))))
        start = end
    return counts


class RequestFailed(Exception):
    """Indicate that the HTTP response or completion stream failed."""


@dataclass
class GenResult:
    """Hold a completion and the timings observed by the client.

    Attributes:
        token_ids: Generated tokens in stream order.
        t_send: Client timestamp at request dispatch.
        t_first_token: Client timestamp for the first generated token, if any.
        t_last_token: Client timestamp for the last generated token, if any.
        token_times: Absolute client timestamps, one per generated token.
        finish_reason: Last finish reason reported by the server.
        routed_to: Route header reported by the proxy, if available.
        usage: Usage object reported by the server, if available.
        server_metrics: Per-request timing reported by the server, if available.
    """

    token_ids: list[int]
    t_send: float
    t_first_token: float | None
    t_last_token: float | None
    token_times: list[float]

    finish_reason: str | None
    routed_to: str | None
    usage: dict[str, Any] | None
    server_metrics: dict[str, Any] | None


def _session_steps(plan: SessionPlan) -> list[tuple[str, int, int]]:
    """Return the initial, resume, and final requests for one plan.

    Args:
        plan: Session plan whose turns become ordered requests.

    Returns:
        Kind, turn index, and max tokens for each request.
    """
    steps: list[tuple[str, int, int]] = []
    for index, turn in enumerate(plan.turns):
        steps.append(("initial" if index == 0 else "resume", index, turn.max_tokens))

    steps.append(("initial" if not plan.turns else "final", len(plan.turns), plan.final_max_tokens))
    return steps


def _record_completion_chunk(
    chunk: dict[str, Any],
    token_ids: list[int],
    token_times: list[float],
    sent_at: float,
    finish_reason: str | None,
    usage: dict[str, Any] | None,
    server_metrics: dict[str, Any] | None,
) -> tuple[str | None, dict[str, Any] | None, dict[str, Any] | None]:
    """Append streamed tokens and keep the latest finish reason, usage, and metrics.

    Args:
        chunk: One decoded server-sent event.
        token_ids: Token ids accumulated for this completion.
        token_times: Client arrival time of each accumulated token.
        sent_at: Client time when this event was read.
        finish_reason: Finish reason seen on an earlier event.
        usage: Usage object seen on an earlier event.
        server_metrics: Metrics object seen on an earlier event.

    Returns:
        The updated finish reason, usage, and server metrics.
    """
    for choice in chunk.get("choices") or []:
        ids = choice.get("token_ids") or []
        if ids:
            token_ids.extend(ids)
            token_times.extend([sent_at] * len(ids))

        if choice.get("finish_reason"):
            finish_reason = choice["finish_reason"]

    if chunk.get("usage"):
        usage = chunk["usage"]

    if chunk.get("metrics"):
        server_metrics = chunk["metrics"]

    return finish_reason, usage, server_metrics


class CompletionClient:
    """Own the HTTP connection pool for completions and proxy events.

    Configure the HTTP pool for the resolved replay target.

    Args:
        opts: Options whose target url is read.
    """

    def __init__(self, opts: ReplayOptions) -> None:
        self.opts = opts
        self.http = httpx.AsyncClient(
            base_url=opts.target_url,
            timeout=httpx.Timeout(opts.request_timeout_s, connect=30.0),
            limits=httpx.Limits(max_connections=4096, max_keepalive_connections=512),
        )

    async def close(self) -> None:
        """Close the HTTP pool after the replay is finished."""
        await self.http.aclose()

    async def generate(
        self, prompt: list[int], max_tokens: int, meta: dict[str, Any], seed: int, cache_salt: str | None
    ) -> GenResult:
        """Stream a token-ID completion and record client timing.

        Args:
            prompt: Prompt used by this function.
            max_tokens: Max tokens as a number.
            meta: Meta used by this function.
            seed: Seed as a number.
            cache_salt: Cache salt text.

        Returns:
            The Gen Result.

        Raises:
            RequestFailed: If the server rejects the request or reports a stream error.
        """
        payload: dict[str, Any] = {
            "model": self.opts.served_model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "ignore_eos": self.opts.ignore_eos,
            "temperature": self.opts.temperature,
            "seed": seed,
            "stream": True,
            "stream_options": {"include_usage": True},
            "return_token_ids": True,
        }

        if cache_salt:
            payload["cache_salt"] = cache_salt
        if self.opts.target == "proxy":
            payload["agentic"] = meta

        token_ids: list[int] = []
        token_times: list[float] = []
        finish_reason = None
        usage = None
        server_metrics = None

        t_send = now()

        async with self.http.stream("POST", "/v1/completions", json=payload) as resp:
            routed_to = resp.headers.get(ROUTE_HEADER)

            if resp.status_code != 200:
                body = (await resp.aread()).decode(errors="replace")[:2000]

                raise RequestFailed(f"HTTP {resp.status_code}: {body}")

            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue

                data = line[6:]

                if data == "[DONE]":
                    break

                t = now()
                chunk = json.loads(data)
                if "error" in chunk and "choices" not in chunk:
                    raise RequestFailed(f"stream error: {chunk['error']}")

                finish_reason, usage, server_metrics = _record_completion_chunk(
                    chunk, token_ids, token_times, t, finish_reason, usage, server_metrics
                )

        return GenResult(
            token_ids=token_ids,
            t_send=t_send,
            t_first_token=token_times[0] if token_times else None,
            t_last_token=token_times[-1] if token_times else None,
            token_times=token_times,
            finish_reason=finish_reason,
            routed_to=routed_to,
            usage=usage,
            server_metrics=server_metrics,
        )

    async def post_event(self, path: str, body: dict[str, Any]) -> None:
        """Send a proxy event and log any delivery failure.

        Args:
            path: Path passed to post.
            body: Body passed to post.
        """
        if self.opts.target != "proxy":
            return
        try:
            r = await self.http.post(path, json=body)
            if r.status_code != 200:
                log.warning("event %s failed: HTTP %s %s", path, r.status_code, r.text[:200])
        except httpx.HTTPError as e:
            log.warning("event %s failed: %s", path, e)


class Replayer:
    """Schedule replay plans and own the request and session logs.

    Open the run logs and create a client for the replay target.

    Args:
        opts: Options passed to Completion Client.
        run_dir: Filesystem path of the run directory.
    """

    def __init__(self, opts: ReplayOptions, run_dir: Path) -> None:
        self.opts = opts
        self.run_dir = run_dir
        self.req_log = JsonlWriter(run_dir / "requests.jsonl")
        self.sess_log = JsonlWriter(run_dir / "sessions.jsonl")
        self.client = CompletionClient(opts)

        self._bg: set[asyncio.Task] = set()
        self.arrival_interval: dict[str, Any] | None = None
        self.started = 0
        self.load_checks: list[dict[str, Any]] = []

    def _spawn(self, coro: Coroutine[Any, Any, Any]) -> None:
        """Start a background task and keep it until the replayer closes.

        Args:
            coro: Coro passed to create task.
        """
        task = asyncio.create_task(coro)
        self._bg.add(task)
        task.add_done_callback(self._bg.discard)

    async def close(self) -> None:
        """Wait for pending events and release the client and logs."""
        if self._bg:
            await asyncio.gather(*self._bg, return_exceptions=True)
        await self.client.close()
        self.req_log.close()
        self.sess_log.close()

    def _row(self, plan: SessionPlan, **kw: Any) -> dict[str, Any]:
        """Compute the row.

        Args:
            plan: Plan whose replay identifier is read.
            **kw: Extra keyword arguments accepted by this function.

        Returns:
            Run id, policy, session id, trace session id, and source.
        """
        return {
            "run_id": self.opts.run_id,
            "policy": self.opts.policy_label,
            "session_id": plan.replay_id,
            "trace_session_id": plan.session_id,
            "source": plan.source,
            **kw,
        }

    async def run_session(
        self, plan: SessionPlan, t_arrival: float, planned_offset_s: float | None = None
    ) -> dict[str, Any]:
        """Replay one session in order and return its logged outcome.

        Args:
            plan: Plan whose initial ids is read.
            t_arrival: T arrival as a number.
            planned_offset_s: Planned offset s as a number.

        Returns:
            The run session.
        """
        opts = self.opts
        t_start = now()
        tokens = list(plan.initial_ids)

        status, error = "ok", None
        n_req = 0
        # Keep the preceding turn so the next request can attribute its wait and observations.
        prev: TurnPlan | None = None
        t_tool_call = t_tool_return = None
        scaled_wait = None

        # The final request has no following observations.
        steps = _session_steps(plan)

        for kind, turn_idx, max_tokens in steps:
            new_tokens = len(tokens) if prev is None else len(prev.segment_ids)
            obs = prev.observations if prev else []

            meta = {
                "session_id": plan.replay_id,
                "source": plan.source,
                "turn_idx": turn_idx,
                "request_kind": kind,
                "prompt_len": len(tokens),
                "new_tokens": new_tokens,
                "observations": obs,
            }

            seed = stable_hash(opts.seed, plan.replay_id, turn_idx) % (2**31)

            row = self._row(
                plan,
                turn_idx=turn_idx,
                request_kind=kind,
                prompt_len=len(tokens),
                new_tokens=new_tokens,
                expected_output_len=max_tokens,
                trace_output_len=prev.trace_output_len if prev else None,
                tool_name=",".join(str(o["name"]) for o in obs) if obs else None,
                n_observations=len(obs),
                tool_latency_s=scaled_wait,
                t_tool_call=t_tool_call,
                t_tool_return=t_tool_return,
            )

            n_req += 1
            try:
                res = await self.client.generate(tokens, max_tokens, meta, seed, plan.cache_salt)
            except (RequestFailed, httpx.HTTPError, json.JSONDecodeError) as e:
                row.update(error=f"{type(e).__name__}: {e}", t_send=None)
                self.req_log.write(row)
                status, error = "failed", row["error"]
                break

            details = (res.usage or {}).get("prompt_tokens_details") or {}
            length_error = None
            if opts.ignore_eos and len(res.token_ids) != max_tokens:
                length_error = f"length_mismatch: expected {max_tokens}, got {len(res.token_ids)}"

            row.update(
                t_send=res.t_send,
                t_first_token=res.t_first_token,
                t_last_token=res.t_last_token,
                token_times=[round(t - res.t_send, 6) for t in res.token_times],
                output_len=len(res.token_ids),
                finish_reason=res.finish_reason,
                routed_to=res.routed_to,
                cached_tokens=details.get("cached_tokens"),
                usage_prompt_tokens=(res.usage or {}).get("prompt_tokens"),
                server_metrics=res.server_metrics,
                error=length_error,
            )

            if opts.log_token_ids:
                row["output_token_ids"] = res.token_ids
            self.req_log.write(row)

            if length_error is not None:
                status, error = "failed", length_error
                break

            tokens.extend(res.token_ids)

            if kind == "final" or (kind == "initial" and not plan.turns):
                break
            turn = plan.turns[turn_idx]
            t_tool_call = res.t_last_token or now()
            scaled_wait = turn.wait_s * opts.latency_scale

            self._spawn(
                self.client.post_event(
                    "/agentic/tool_call",
                    {
                        "session_id": plan.replay_id,
                        "turn_idx": turn_idx,
                        "tool_calls": turn.tool_calls,
                        "prefix_len": len(tokens),
                        "oracle": {
                            "wait_s": scaled_wait,
                            "new_tokens": len(turn.segment_ids),
                        },
                    },
                )
            )

            await asyncio.sleep(scaled_wait)

            t_tool_return = now()
            tokens.extend(turn.segment_ids)
            prev = turn

        self._spawn(self.client.post_event("/agentic/session_end", {"session_id": plan.replay_id, "status": status}))
        t_end = now()

        out = {
            "run_id": opts.run_id,
            "policy": opts.policy_label,
            **plan.summary(),
            "status": status,
            "error": error,
            "n_requests": n_req,
            "t_arrival": t_arrival,
            "planned_offset_s": planned_offset_s,
            "t_start": t_start,
            "t_end": t_end,
            "admission_delay_s": t_start - t_arrival,
            "final_context_tokens": len(tokens),
        }

        self.sess_log.write(out)
        return out

    async def run(self, plans: list[SessionPlan]) -> dict[str, Any]:
        """Run the configured arrival schedule and return aggregate results.

        Args:
            plans: Plans passed to open loop.

        Returns:
            The summary.

        Raises:
            ValueError: Unknown replay.mode.
        """
        t0 = now()
        if self.opts.mode == "open":
            results = await self._open_loop(plans)
        elif self.opts.mode == "closed":
            results = await self._closed_loop(plans)
        else:
            raise ValueError(f"unknown replay.mode {self.opts.mode!r}")

        t1 = now()
        arrivals = [r["t_arrival"] for r in results]
        interval = self.arrival_interval or {
            "planned": False,
            "t_first": min(arrivals, default=t0),
            "t_last": max(arrivals, default=t0),
        }

        summary = {
            "run_id": self.opts.run_id,
            "mode": self.opts.mode,
            "n_sessions": len(results),
            "n_ok": sum(r["status"] == "ok" for r in results),
            "n_failed": sum(r["status"] != "ok" for r in results),
            "t_start": t0,
            "t_end": t1,
            "duration_s": t1 - t0,
            "arrival_interval": interval,
        }

        if self.opts.duration_s is not None:
            summary["duration_limit_s"] = self.opts.duration_s

            summary["n_scheduled"] = interval["n_sessions"]

            summary["n_started"] = self.started

            summary["n_censored"] = self.started - len(results)

            summary["n_not_started"] = len(plans) - self.started

        checkpoint = None

        if self.opts.load_check_s is not None and self.opts.duration_s is not None:
            summary["load_checks"] = self.load_checks

            checkpoint = (
                self.load_checks[-1].copy()
                if self.load_checks
                else {
                    "ok": False,
                    "reasons": ["trial ended before checkpoint"],
                }
            )

            summary["load_checkpoint"] = checkpoint

            if checkpoint["ok"] and self.opts.measurement_window_s is None:
                start = interval["t_first"] + self.opts.load_check_s

                tail = (self.opts.duration_s - self.opts.load_check_s) / 4

                end = min(interval["t_last"], interval["t_first"] + self.opts.duration_s - tail)

                if end > start:
                    summary["measurement_window"] = [start, end]
                else:
                    checkpoint["ok"] = False

                    checkpoint["reasons"].append("no arrivals after the checkpoint")

        window = self.opts.measurement_window_s

        if window is not None:
            start = interval["t_first"]

            complete = t1 >= start + window[1] and (checkpoint is None or checkpoint["ok"])

            summary["measurement_window"] = [start + bound for bound in window] if complete else None

        return summary

    async def _check_load(self, delay: float, duration: float, start: float, limit: asyncio.Timeout) -> None:
        """Check the load.

        Args:
            delay: Delay as a number.
            duration: Duration as a number.
            start: Start as a number.
            limit: Limit whose reschedule is read.
        """
        from replayer.load_checkpoint import assess_load

        settle = min(120.0, delay * 2 / 3)
        while delay < duration:
            await asyncio.sleep(max(0.0, start + delay - now()))

            check = assess_load(
                self.run_dir,
                start + delay,
                min(180.0, delay - settle),
                self.opts.load_target_b,
                self.opts.decode_workers,
            )

            check["elapsed_s"] = delay
            self.load_checks.append(check)
            if not check["ok"]:
                log.warning("stopping at load checkpoint: %s", check)
                limit.reschedule(asyncio.get_running_loop().time())
                return
            delay += LOAD_CHECK_INTERVAL_S

    async def _open_loop(self, plans: list[SessionPlan]) -> list[dict[str, Any]]:
        """Open the loop.

        Args:
            plans: Plans used by this function.

        Returns:
            The results.

        Raises:
            TimeoutError: Raised when this operation cannot continue.
            ValueError: Open-loop replay needs replay.rate > 0 (sessions per second).
        """
        if self.opts.rate <= 0:
            raise ValueError("open-loop replay needs replay.rate > 0 (sessions per second)")

        offsets = arrival_offsets(len(plans), self.opts.rate, self.opts.seed)
        sem = asyncio.Semaphore(self.opts.max_in_flight) if self.opts.max_in_flight else None
        t0 = now()
        last_offset = float(offsets[-1]) if len(plans) else 0.0
        duration = self.opts.duration_s
        scheduled = len(plans) if duration is None else int(np.searchsorted(offsets, duration))

        self.arrival_interval = {
            "planned": True,
            "t_first": t0 + float(offsets[0]) if len(plans) else t0,
            "t_last": t0 + (min(last_offset, duration) if duration is not None else last_offset),
            "rate": self.opts.rate,
            "n_sessions": scheduled,
        }

        if self.opts.preroll_s:
            count = int(np.searchsorted(offsets, self.opts.preroll_s))

            self.arrival_interval["preroll_s"] = self.opts.preroll_s

            self.arrival_interval["preroll_session_ids"] = [p.replay_id for p in plans[:count]]

        results: list[dict[str, Any]] = []

        async def start(plan: SessionPlan, t_arrival: float, offset: float) -> None:
            """Run one session and store its result.

            Args:
                plan: Plan passed to run session.
                t_arrival: T arrival passed to run session.
                offset: Offset passed to run session.
            """
            self.started += 1
            results.append(await self.run_session(plan, t_arrival, offset))

        async def one(plan: SessionPlan, offset: float) -> None:
            """Wait until the planned arrival, then start the session.

            Args:
                plan: Plan passed to start.
                offset: Offset passed to start.
            """
            await asyncio.sleep(max(0.0, t0 + offset - now()))
            t_arrival = now()
            if sem is None:
                await start(plan, t_arrival, offset)
            else:
                async with sem:
                    await start(plan, t_arrival, offset)

        deadline = None if duration is None else max(0.0, duration - (now() - t0))
        limit = asyncio.timeout(deadline)
        try:
            async with limit:
                check = self.opts.load_check_s

                monitor = (
                    asyncio.create_task(self._check_load(check, duration, t0, limit))
                    if check is not None and duration is not None
                    else None
                )

                try:
                    await asyncio.gather(
                        *(one(p, float(o)) for p, o in zip(plans[:scheduled], offsets[:scheduled], strict=True))
                    )

                    if self.opts.measurement_window_s is not None:
                        await asyncio.sleep(max(0.0, t0 + self.opts.measurement_window_s[1] - now()))
                finally:
                    if monitor is not None:
                        monitor.cancel()

                        with suppress(asyncio.CancelledError):
                            await monitor
        except TimeoutError:
            if not limit.expired():
                raise

        return results

    async def _closed_loop(self, plans: list[SessionPlan]) -> list[dict[str, Any]]:
        """Compute the closed loop.

        Args:
            plans: Plans walked one p at a time.

        Returns:
            The results.
        """
        queue: asyncio.Queue[SessionPlan] = asyncio.Queue()
        for p in plans:
            queue.put_nowait(p)
        results: list[dict[str, Any]] = []

        async def worker() -> None:
            """Compute the worker."""
            while True:
                try:
                    plan = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                results.append(await self.run_session(plan, now()))

        await asyncio.gather(*(worker() for _ in range(max(1, self.opts.concurrency))))
        return results


async def snapshot_metrics(servers: dict[str, str], out_dir: Path, tag: str) -> None:
    """Save each worker metrics response under the given tag.

    Args:
        servers: Servers used by this function.
        out_dir: Out directory whose mkdir is read.
        tag: Tag text.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    async with httpx.AsyncClient(timeout=30.0) as http:
        for name, url in servers.items():
            try:
                r = await http.get(f"{url}/metrics")

                r.raise_for_status()

                (out_dir / f"{name}_{tag}.prom").write_text(r.text)
            except httpx.HTTPError as e:
                log.warning("metrics snapshot %s (%s) failed: %s", name, url, e)


async def poll_metrics(servers: dict[str, str], out_path: Path, interval_s: float, stop: asyncio.Event) -> None:
    """Sample cache and queue gauges until the replay stops.

    Periodic samples show where pressure builds during a run.

    Args:
        servers: Servers used by this function.
        out_path: Out path passed to Jsonl Writer.
        interval_s: Interval s passed to wait for.
        stop: Stop whose is set is read.
    """
    from analysis.metrics import prom_parse

    keep = (
        "vllm:kv_cache_usage_perc",
        "vllm:num_requests_running",
        "vllm:num_requests_waiting",
        "vllm:num_preemptions_total",
        "vllm:num_preemptions",
    )

    with JsonlWriter(out_path) as writer:
        async with httpx.AsyncClient(timeout=5.0) as http:
            while not stop.is_set():
                for name, url in servers.items():
                    try:
                        r = await http.get(f"{url}/metrics")

                        r.raise_for_status()

                        vals = prom_parse(r.text)

                        writer.write({"t": now(), "server": name, **{k: vals[k] for k in keep if k in vals}})
                    except httpx.HTTPError as exc:
                        log.warning("metrics poll %s (%s) failed: %s", name, url, exc)
                try:
                    await asyncio.wait_for(stop.wait(), timeout=interval_s)
                except TimeoutError:
                    pass


@asynccontextmanager
async def warm_background(opts: ReplayOptions, plans: list[SessionPlan]) -> AsyncGenerator[list[int]]:
    """Pre-roll background streams distributed evenly across the decode workers.

    Args:
        opts: Options whose decode workers is read.
        plans: Plans passed to background schedule.

    Returns:
        Nothing.

    Yields:
        The collected values.
    """
    decoders = opts.decode_workers
    schedule = list(opts.background_decodes_by_minute)
    if not schedule and opts.background_target_b and opts.duration_s is not None:
        target = opts.background_target_b * len(decoders)
        schedule = background_schedule(plans, opts.rate, opts.seed, opts.duration_s, target)
    if not any(schedule):
        yield []
        return

    from bench.client import WorkerClient
    from bench.micro.context import VictimPool

    def share(count: int, index: int) -> int:
        """Compute the share.

        Args:
            count: Count passed to divmod.
            index: Index as a number.

        Returns:
            The sum.
        """
        quotient, remainder = divmod(count, len(decoders))
        return quotient + (index < remainder)

    async with AsyncExitStack() as cleanup:
        pools = []
        for index, name in enumerate(decoders):
            worker = WorkerClient(opts.metrics_servers[name], opts.served_model)
            pool = VictimPool(worker, share(schedule[0], index), 4096, opts.seed + index)
            cleanup.push_async_callback(worker.aclose)
            cleanup.push_async_callback(pool.stop)
            pools.append(pool)

        async with asyncio.TaskGroup() as startup:
            for pool in pools:
                startup.create_task(pool.start(min_tokens=32, timeout_s=60))
        log.info("started %d background decodes; per-minute totals: %s", schedule[0], schedule)

        async def follow_schedule() -> None:
            """Resize each background pool at the later minutes of the schedule."""
            clock = asyncio.get_running_loop()
            start = clock.time()
            for minute, count in enumerate(schedule[1:], start=1):
                await asyncio.sleep(max(0.0, start + minute * 60 - clock.time()))
                for index, pool in enumerate(pools):
                    await pool.resize(share(count, index))

        taper = asyncio.create_task(follow_schedule())
        try:
            yield schedule
        finally:
            taper.cancel()
            with suppress(asyncio.CancelledError):
                await taper


async def replay(
    cfg: dict[str, Any],
    run_dir: Path,
    run_id: str,
    planned: tuple[list[SessionPlan], dict[str, Any]] | None = None,
    *,
    final_snapshot: bool = True,
) -> dict[str, Any]:
    """Replay sessions and capture metrics unless the caller owns the final snapshot.

    Args:
        cfg: Configuration passed to from configuration.
        run_dir: Run directory whose mkdir is read.
        run_id: Run identifier passed to from configuration.
        planned: Planned used by this function.
        final_snapshot: Whether final snapshot is enabled.

    Returns:
        The summary.
    """
    opts = ReplayOptions.from_config(cfg, run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    plans, report = planned if planned is not None else build_plans(opts)

    (run_dir / "plan_report.json").write_text(json.dumps(report, indent=2) + "\n")
    log.info(
        "planned %d sessions (%d truncated, %d dropped)",
        report["n_planned"],
        report["n_truncated"],
        report["n_dropped"],
    )
    await snapshot_metrics(opts.metrics_servers, run_dir / "metrics", "before")

    poll_s = get_dotted(cfg, "replay.metrics_poll_s")
    stop = asyncio.Event()
    poller = (
        asyncio.create_task(poll_metrics(opts.metrics_servers, run_dir / "metrics" / "poll.jsonl", float(poll_s), stop))
        if poll_s and opts.metrics_servers
        else None
    )
    rep = Replayer(opts, run_dir)

    try:
        async with warm_background(opts, plans) as background:
            summary = await rep.run(plans)
    finally:
        await rep.close()
        stop.set()
        if poller is not None:
            await poller

    if final_snapshot:
        await snapshot_metrics(opts.metrics_servers, run_dir / "metrics", "after")

    summary["plan"] = {k: report[k] for k in ("n_planned", "n_truncated", "n_dropped")}
    if background:
        summary["background_decodes_by_minute"] = background
    (run_dir / "replay_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    """Run the replay CLI and report whether any session failed.

    Args:
        argv: Command-line arguments passed to parse arguments.

    Returns:
        The main.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="config file (default deploy/config.yaml)")
    p.add_argument("--sessions", help="session JSONL file (sets replay.sessions_file)")
    p.add_argument("--run-dir", help="output directory (default runs/<run_id>)")
    p.add_argument("--run-id", default=None)

    p.add_argument("--plan-only", action="store_true", help="plan and report truncation; send nothing")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="config override")

    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    overrides = list(args.set)
    if args.sessions:
        overrides.append(f"replay.sessions_file={args.sessions}")
    cfg = load_config(args.config, overrides)
    run_id = args.run_id or f"replay-{int(now())}"

    if args.plan_only:
        opts = ReplayOptions.from_config(cfg, run_id)
        _, report = build_plans(opts)
        print(json.dumps(report, indent=2))
        return 0

    run_dir = Path(args.run_dir) if args.run_dir else resolve_runs_dir(cfg) / run_id
    summary = asyncio.run(replay(cfg, run_dir, run_id))
    print(json.dumps(summary, indent=2))
    return 0 if summary["n_failed"] == 0 and summary.get("load_checkpoint", {}).get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(main())
