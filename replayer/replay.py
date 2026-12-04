"""Replay converted agent sessions against a vLLM server or the router.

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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from common.config import (
    ROUTE_HEADER,
    deployment_instances,
    get_dotted,
    instance_url,
    load_config,
    resolve_path,
    router_url,
)
from common.util import JsonlWriter, now, sha256_file, stable_hash
from replayer.latency import LatencyModel
from replayer.session import DroppedSession, SessionPlan, TurnPlan, plan_session
from replayer.tokens import ChatTokenizer
from traces.schema import load_sessions

log = logging.getLogger("replayer")


# ---- options ------------------------------------------------------------------


@dataclass
class ReplayOptions:
    sessions_file: Path
    target: str  # "router" | "vllm"
    target_url: str
    served_model: str
    tokenizer: str
    max_model_len: int
    margin_tokens: int
    mode: str  # "open" | "closed"
    rate: float
    concurrency: int
    num_sessions: int | None
    max_in_flight: int | None
    latency_scale: float
    seed: int
    filler_seed: int
    filler_corpus: Path | None
    temperature: float
    allow_repeat: bool
    ignore_eos: bool
    log_token_ids: bool
    request_timeout_s: float
    latency_model: Path
    policy_label: str
    run_id: str
    metrics_servers: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg: dict[str, Any], run_id: str) -> "ReplayOptions":
        r = cfg["replay"]
        target = r.get("target", "router")
        target_url = r.get("target_url") or default_target_url(cfg, target)
        sessions_file = resolve_path(r.get("sessions_file"))
        if sessions_file is None:
            raise ValueError("replay.sessions_file is not set (use --sessions or --set replay.sessions_file=...)")
        return cls(
            sessions_file=sessions_file,
            target=target,
            target_url=target_url.rstrip("/"),
            served_model=cfg["model"]["served_name"],
            tokenizer=cfg["model"].get("tokenizer") or cfg["model"]["name"],
            max_model_len=int(cfg["model"]["max_model_len"]),
            margin_tokens=int(r.get("margin_tokens", 512)),
            mode=r.get("mode", "open"),
            rate=float(r.get("rate") or 0.0),
            concurrency=int(r.get("concurrency") or 1),
            num_sessions=r.get("num_sessions"),
            max_in_flight=r.get("max_in_flight"),
            latency_scale=float(r.get("latency_scale", 1.0)),
            seed=int(r.get("seed", 0)),
            filler_seed=int(r.get("filler_seed", 0)),
            filler_corpus=resolve_path(r.get("filler_corpus")),
            temperature=float(r.get("temperature", 0.0)),
            allow_repeat=bool(r.get("allow_repeat", False)),
            ignore_eos=bool(r.get("ignore_eos", True)),
            log_token_ids=bool(r.get("log_token_ids", False)),
            request_timeout_s=float(r.get("request_timeout_s", 900)),
            latency_model=resolve_path(r.get("latency_model", "deploy/latency.yaml")),  # type: ignore[arg-type]
            policy_label=(cfg.get("router", {}).get("policy") if target == "router" else "direct") or "unknown",
            run_id=run_id,
            metrics_servers=metrics_servers(cfg),
        )


def metrics_servers(cfg: dict[str, Any]) -> dict[str, str]:
    try:
        return {name: instance_url(cfg, inst) for name, inst in deployment_instances(cfg).items()}
    except KeyError:
        return {}


def default_target_url(cfg: dict[str, Any], target: str) -> str:
    if target == "router":
        return router_url(cfg)
    if target == "vllm":
        insts = deployment_instances(cfg)
        if len(insts) != 1:
            raise ValueError("replay.target=vllm needs a single-instance deployment (or set replay.target_url)")
        return instance_url(cfg, next(iter(insts.values())))
    raise ValueError(f"unknown replay.target {target!r}")


# ---- planning -------------------------------------------------------------------


def build_plans(
    opts: ReplayOptions, *, session_ids: set[str] | None = None
) -> tuple[list[SessionPlan], dict[str, Any]]:
    """Plan a trace file, optionally limiting capture planning to raw-validated IDs."""
    sessions = load_sessions(opts.sessions_file)
    n_in_file = len(sessions)
    if session_ids is not None:
        sessions = [s for s in sessions if s.session_id in session_ids]
    if not sessions:
        raise ValueError(f"{opts.sessions_file} has no sessions")
    pinned_mismatches = sorted(
        {s.tokenizer for s in sessions if s.meta.get("tokenizer_revision") and s.tokenizer != opts.tokenizer}
    )
    if pinned_mismatches:
        raise ValueError(f"pinned trace tokenizer {pinned_mismatches} does not match replay tokenizer {opts.tokenizer}")
    template_kwargs = sessions[0].chat_template_kwargs or {}
    if any((session.chat_template_kwargs or {}) != template_kwargs for session in sessions):
        raise ValueError(f"{opts.sessions_file} mixes chat_template_kwargs")
    revisions = {s.meta.get("tokenizer_revision") for s in sessions if s.tokenizer == opts.tokenizer}
    if len(revisions) > 1:
        raise ValueError(f"{opts.sessions_file} mixes revisions of {opts.tokenizer}")
    tok = ChatTokenizer(
        opts.tokenizer,
        opts.filler_corpus,
        opts.filler_seed,
        revision=next(iter(revisions), None),
        chat_template_kwargs=template_kwargs,
    )
    latency = LatencyModel.from_file(opts.latency_model, seed=opts.seed)
    mismatched = sorted({s.tokenizer for s in sessions if s.tokenizer != opts.tokenizer})
    if mismatched:
        log.warning(
            "sessions were tokenized with %s, serving tokenizer is %s; lengths are used as given",
            mismatched,
            opts.tokenizer,
        )

    rng = np.random.default_rng([opts.seed, stable_hash("session-order")])
    order = rng.permutation(len(sessions)).tolist()
    want = opts.num_sessions or len(sessions)
    if want > len(sessions) and not opts.allow_repeat:
        raise ValueError(f"num_sessions={want} > {len(sessions)} sessions in file; set replay.allow_repeat=true to reuse")

    plans: list[SessionPlan] = []
    dropped: dict[str, str] = {}
    copy_idx = 0
    pos = 0
    # Walk the shuffled order (cycling if repeats are allowed) until we have
    # `want` plans or run out of distinct sessions.
    while len(plans) < want:
        if pos == len(order):
            if not opts.allow_repeat or not plans:
                break
            copy_idx += 1
            pos = 0
        s = sessions[order[pos]]
        pos += 1
        replay_id = s.session_id if copy_idx == 0 else f"{s.session_id}#{copy_idx}"
        # Repeated copies get a cache salt so they cannot hit each other's
        # prefix cache (identical token sequences would otherwise share KV).
        salt = None if copy_idx == 0 else f"copy{copy_idx}-{stable_hash(replay_id)}"
        try:
            plans.append(plan_session(s, tok, latency, opts.max_model_len, opts.margin_tokens, replay_id, salt))
        except DroppedSession as e:
            dropped[replay_id] = str(e)

    n_trunc = sum(p.truncated for p in plans)
    report = {
        "sessions_file": str(opts.sessions_file),
        "sessions_file_sha256": sha256_file(opts.sessions_file),
        "n_in_file": n_in_file,
        "n_eligible": len(sessions),
        "n_planned": len(plans),
        "n_dropped": len(dropped),
        "dropped": dropped,
        "n_truncated": n_trunc,
        "turns_trace": sum(p.n_turns_trace for p in plans),
        "turns_planned": sum(len(p.turns) for p in plans),
        "max_model_len": opts.max_model_len,
        "margin_tokens": opts.margin_tokens,
        "budget_tokens": opts.max_model_len - opts.margin_tokens,
        "total_tokens_p50": float(np.median([p.total_tokens for p in plans])) if plans else None,
        "total_tokens_max": max((p.total_tokens for p in plans), default=None),
        "wait_sources": _count(t.wait_source for p in plans for t in p.turns),
    }
    return plans, report


def _count(items) -> dict[str, int]:
    out: dict[str, int] = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return out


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
        if self.opts.target == "router":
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
        if self.opts.target != "router":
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
                error=(None if len(res.token_ids) == max_tokens or not opts.ignore_eos
                       else f"length_mismatch: got {len(res.token_ids)}"),
            )
            if opts.log_token_ids:
                row["output_token_ids"] = res.token_ids
            self.req_log.write(row)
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


async def replay(cfg: dict[str, Any], run_dir: Path, run_id: str,
                 planned: tuple[list[SessionPlan], dict[str, Any]] | None = None) -> dict[str, Any]:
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
