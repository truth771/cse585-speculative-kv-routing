"""Replay converted agent sessions against a vLLM server or the proxy.

Per session: send the initial prompt as token IDs, stream the generation,
append the generated token IDs, sleep the tool wait (x latency_scale), append
the observation segment, and repeat; then a final generation.

Arrival modes: open loop (Poisson session arrivals at ``rate``) and closed
loop (``concurrency`` sessions in flight).

Outputs in the run directory:
    requests.jsonl      one row per request (timestamps, lengths, route, errors)
    sessions.jsonl      one row per session (plan summary, status, timing)
    plan_report.json    how many sessions were planned, truncated or dropped
    metrics/*.prom      Prometheus snapshots of each server before and after

Usage:
    python -m replayer.replay --sessions FILE --run-dir runs/x [--set key=value ...]
    python -m replayer.replay --sessions FILE --plan-only     # no servers needed
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from common.config import ROUTE_HEADER, get_dotted, load_config, resolve_path
from common.util import JsonlWriter, now, stable_hash
from replayer.options import ReplayOptions
from replayer.planning import build_plans
from replayer.session import SessionPlan, TurnPlan

log = logging.getLogger("replayer")


# ---- HTTP client --------------------------------------------------------------------


class RequestFailed(Exception):
    pass


@dataclass
class GenResult:
    token_ids: list[int]
    t_send: float
    t_first_token: float | None
    t_last_token: float | None
    token_times: list[float]  # absolute, one per generated token
    finish_reason: str | None
    routed_to: str | None
    usage: dict[str, Any] | None
    server_metrics: dict[str, Any] | None


class CompletionClient:
    def __init__(self, opts: ReplayOptions):
        self.opts = opts
        self.http = httpx.AsyncClient(
            base_url=opts.target_url,
            timeout=httpx.Timeout(opts.request_timeout_s, connect=30.0),
            limits=httpx.Limits(max_connections=4096, max_keepalive_connections=512),
        )

    async def close(self) -> None:
        await self.http.aclose()

    async def generate(self, prompt: list[int], max_tokens: int, meta: dict[str, Any], seed: int,
                       cache_salt: str | None) -> GenResult:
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
                for choice in chunk.get("choices") or []:
                    ids = choice.get("token_ids") or []
                    if ids:
                        token_ids.extend(ids)
                        token_times.extend([t] * len(ids))
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
                if chunk.get("usage"):
                    usage = chunk["usage"]
                if chunk.get("metrics"):
                    server_metrics = chunk["metrics"]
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
        if self.opts.target != "proxy":
            return
        try:
            r = await self.http.post(path, json=body)
            if r.status_code != 200:
                log.warning("event %s failed: HTTP %s %s", path, r.status_code, r.text[:200])
        except httpx.HTTPError as e:
            log.warning("event %s failed: %s", path, e)


# ---- per-session loop --------------------------------------------------------------


class Replayer:
    def __init__(self, opts: ReplayOptions, run_dir: Path):
        self.opts = opts
        self.run_dir = run_dir
        self.req_log = JsonlWriter(run_dir / "requests.jsonl")
        self.sess_log = JsonlWriter(run_dir / "sessions.jsonl")
        self.client = CompletionClient(opts)
        self._bg: set[asyncio.Task] = set()

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._bg.add(task)
        task.add_done_callback(self._bg.discard)

    async def close(self) -> None:
        if self._bg:
            await asyncio.gather(*self._bg, return_exceptions=True)
        await self.client.close()
        self.req_log.close()
        self.sess_log.close()

    def _row(self, plan: SessionPlan, **kw: Any) -> dict[str, Any]:
        return {
            "run_id": self.opts.run_id,
            "policy": self.opts.policy_label,
            "session_id": plan.replay_id,
            "trace_session_id": plan.session_id,
            "source": plan.source,
            **kw,
        }

    async def run_session(self, plan: SessionPlan, t_arrival: float) -> dict[str, Any]:
        opts = self.opts
        t_start = now()
        tokens = list(plan.initial_ids)
        status, error = "ok", None
        n_req = 0
        prev: TurnPlan | None = None  # turn whose observations precede this request
        t_tool_call = t_tool_return = None
        scaled_wait = None

        # Request k generates turn k's assistant message; the last request is the final generation.
        steps: list[tuple[str, int, int]] = []
        for i, turn in enumerate(plan.turns):
            steps.append(("initial" if i == 0 else "resume", i, turn.max_tokens))
        steps.append(("initial" if not plan.turns else "final", len(plan.turns), plan.final_max_tokens))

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
                "observations": [{"kind": o["kind"], "name": o["name"], "output_len_tokens": o["output_len_tokens"]} for o in obs],
                "tool_output_len": prev.trace_output_len if prev else None,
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
                wait_source=prev.wait_source if prev else None,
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
                        "t_tool_call": t_tool_call,
                        "tool_calls": turn.tool_calls,
                        "predicted_latency_s": (turn.predicted_wait_s * opts.latency_scale
                                                if turn.predicted_wait_s is not None else None),
                        "prefix_len": len(tokens),
                        # Ground truth for the oracle policy only (Step 5).
                        "oracle": {
                            "wait_s": scaled_wait,
                            "new_tokens": len(turn.segment_ids),
                            "output_len_tokens": turn.trace_output_len,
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
            "t_start": t_start,
            "t_end": t_end,
            "admission_delay_s": t_start - t_arrival,
            "final_context_tokens": len(tokens),
        }
        self.sess_log.write(out)
        return out

    async def run(self, plans: list[SessionPlan]) -> dict[str, Any]:
        t0 = now()
        if self.opts.mode == "open":
            results = await self._open_loop(plans)
        elif self.opts.mode == "closed":
            results = await self._closed_loop(plans)
        else:
            raise ValueError(f"unknown replay.mode {self.opts.mode!r}")
        t1 = now()
        return {
            "run_id": self.opts.run_id,
            "mode": self.opts.mode,
            "n_sessions": len(results),
            "n_ok": sum(r["status"] == "ok" for r in results),
            "n_failed": sum(r["status"] != "ok" for r in results),
            "t_start": t0,
            "t_end": t1,
            "duration_s": t1 - t0,
        }

    async def _open_loop(self, plans: list[SessionPlan]) -> list[dict[str, Any]]:
        if self.opts.rate <= 0:
            raise ValueError("open-loop replay needs replay.rate > 0 (sessions per second)")
        rng = np.random.default_rng([self.opts.seed, stable_hash("arrivals")])
        gaps = rng.exponential(1.0 / self.opts.rate, size=len(plans))
        offsets = np.concatenate([[0.0], np.cumsum(gaps[:-1])])
        sem = asyncio.Semaphore(self.opts.max_in_flight) if self.opts.max_in_flight else None
        t0 = now()

        async def one(plan: SessionPlan, offset: float) -> dict[str, Any]:
            await asyncio.sleep(max(0.0, t0 + offset - now()))
            t_arrival = now()
            if sem is None:
                return await self.run_session(plan, t_arrival)
            async with sem:
                return await self.run_session(plan, t_arrival)

        return list(await asyncio.gather(*(one(p, float(o)) for p, o in zip(plans, offsets))))

    async def _closed_loop(self, plans: list[SessionPlan]) -> list[dict[str, Any]]:
        queue: asyncio.Queue[SessionPlan] = asyncio.Queue()
        for p in plans:
            queue.put_nowait(p)
        results: list[dict[str, Any]] = []

        async def worker() -> None:
            while True:
                try:
                    plan = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                results.append(await self.run_session(plan, now()))

        await asyncio.gather(*(worker() for _ in range(max(1, self.opts.concurrency))))
        return results


# ---- metrics snapshots ----------------------------------------------------------


async def snapshot_metrics(servers: dict[str, str], out_dir: Path, tag: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(timeout=30.0) as http:
        for name, url in servers.items():
            try:
                r = await http.get(f"{url}/metrics")
                r.raise_for_status()
                (out_dir / f"{name}_{tag}.prom").write_text(r.text)
            except httpx.HTTPError as e:
                log.warning("metrics snapshot %s (%s) failed: %s", name, url, e)


# ---- entry points -------------------------------------------------------------------


async def poll_metrics(servers: dict[str, str], out_path: Path, interval_s: float, stop: asyncio.Event) -> None:
    """Sample a few gauges during the run (KV usage, queue depth, preemptions)
    so held blocks or cache pressure show up over time, not just at the end."""
    from analysis.metrics import prom_parse

    keep = ("vllm:kv_cache_usage_perc", "vllm:num_requests_running", "vllm:num_requests_waiting",
            "vllm:num_preemptions_total", "vllm:num_preemptions")
    writer = JsonlWriter(out_path)
    async with httpx.AsyncClient(timeout=5.0) as http:
        while not stop.is_set():
            for name, url in servers.items():
                try:
                    r = await http.get(f"{url}/metrics")
                    vals = prom_parse(r.text)
                    writer.write({"t": now(), "server": name, **{k: vals[k] for k in keep if k in vals}})
                except httpx.HTTPError:
                    pass
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval_s)
            except asyncio.TimeoutError:
                pass
    writer.close()


async def replay(
    cfg: dict[str, Any],
    run_dir: Path,
    run_id: str,
    planned: tuple[list[SessionPlan], dict[str, Any]] | None = None,
    *,
    final_snapshot: bool = True,
) -> dict[str, Any]:
    """Replay sessions and capture metrics unless the caller owns the final snapshot."""
    opts = ReplayOptions.from_config(cfg, run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    plans, report = planned if planned is not None else build_plans(opts)
    (run_dir / "plan_report.json").write_text(json.dumps(report, indent=2) + "\n")
    log.info("planned %d sessions (%d truncated, %d dropped)", report["n_planned"], report["n_truncated"], report["n_dropped"])
    await snapshot_metrics(opts.metrics_servers, run_dir / "metrics", "before")
    poll_s = get_dotted(cfg, "replay.metrics_poll_s")
    stop = asyncio.Event()
    poller = (asyncio.create_task(poll_metrics(opts.metrics_servers, run_dir / "metrics" / "poll.jsonl", float(poll_s), stop))
              if poll_s and opts.metrics_servers else None)
    rep = Replayer(opts, run_dir)
    try:
        summary = await rep.run(plans)
    finally:
        await rep.close()
        stop.set()
        if poller is not None:
            await poller
    if final_snapshot:
        await snapshot_metrics(opts.metrics_servers, run_dir / "metrics", "after")
    summary["plan"] = {k: report[k] for k in ("n_planned", "n_truncated", "n_dropped")}
    (run_dir / "replay_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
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
    run_dir = Path(args.run_dir) if args.run_dir else resolve_path(get_dotted(cfg, "paths.runs_dir", "runs")) / run_id  # type: ignore[operator]
    summary = asyncio.run(replay(cfg, run_dir, run_id))
    print(json.dumps(summary, indent=2))
    return 0 if summary["n_failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
