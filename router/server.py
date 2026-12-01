"""Router: async HTTP proxy between the replayer and the vLLM instances.

Endpoints
    POST /v1/completions        route by policy; prefill phases on P, generate
                                phase streamed back (header x-agentic-route)
    POST /agentic/tool_call     tool-call event (policy.on_tool_call)
    POST /agentic/session_end   session finished (policy.on_session_end)
    GET  /health, /agentic/state

Request conventions follow vLLM's disaggregated proxies
(tests/v1/kv_connector/nixl_integration/toy_proxy_server.py and
examples/disaggregated/disaggregated_serving/disagg_proxy_multiturn.py):
the P call is non-streaming with max_tokens=1 and returns
kv_transfer_params; those go to D with remote_host set to P's host; D's
final stream chunk carries its own kv_transfer_params (vLLM >= 0.33).

Usage:
    python -m router.server [--config deploy/config.yaml] [--policy NAME] [--log FILE] [--set key=value]
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import logging
import re
import sys
import uuid
from dataclasses import dataclass
from typing import Any, Awaitable

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from common.config import ROUTE_HEADER, deployment_instances, instance_host, load_config
from common.util import JsonlWriter, now
from router.policies import make_policy
from router.policies.base import (
    FROM_PREVIOUS,
    AgenticMeta,
    Phase,
    RequestResult,
    RoutedRequest,
    RoutePlan,
    pull_from_d_params,
    summarize_kv,
)
from router.state import SessionState, SessionStore

log = logging.getLogger("router")

_KV_RE = re.compile(r'"kv_transfer_params"\s*:\s*\{')
_USAGE_RE = re.compile(r'"usage"\s*:\s*\{')
# Fields that only make sense for the streamed, generating call.
_PREFILL_DROP = ("stream_options", "min_tokens", "max_completion_tokens", "return_token_ids")


class PhaseError(Exception):
    def __init__(self, status: int, body: str):
        super().__init__(f"HTTP {status}: {body[:500]}")
        self.status = status
        self.body = body


@dataclass
class Instance:
    name: str
    url: str
    host: str
    kv_role: str | None
    client: httpx.AsyncClient


class Router:
    """Owns instances, session state and the policy; implements PolicyContext."""

    def __init__(self, cfg: dict[str, Any], policy_name: str | None = None, log_path: str | None = None,
                 transports: dict[str, httpx.AsyncBaseTransport] | None = None):
        rt = cfg["router"]
        self.cfg = cfg
        self.run_id = cfg.get("run_id")
        self.policy = make_policy(policy_name or rt["policy"], cfg)
        self.served_model = cfg["model"]["served_name"]
        self.release_enabled = bool(rt.get("release_d_blocks", False))
        self.release_token_id = int(rt.get("release_prompt_token_id", 0))
        timeout = httpx.Timeout(float(rt.get("upstream_timeout_s", 900)), connect=30.0)
        limits = httpx.Limits(max_connections=4096, max_keepalive_connections=512)
        self.instances: dict[str, Instance] = {}
        for name, inst in deployment_instances(cfg).items():
            host = instance_host(cfg, inst)
            url = f"http://{host}:{inst['port']}"
            transport = (transports or {}).get(name)
            client = httpx.AsyncClient(base_url=url, timeout=timeout, limits=limits, transport=transport)
            self.instances[name] = Instance(name, url, host, inst.get("kv_role"), client)
        self.instance_names = list(self.instances)
        producers = [i.name for i in self.instances.values() if i.kv_role == "kv_producer"]
        consumers = [i.name for i in self.instances.values() if i.kv_role == "kv_consumer"]
        self.prefill_instance = producers[0] if producers else None
        self.decode_instance = consumers[0] if consumers else None
        if self.policy.needs_pd and (len(producers) != 1 or len(consumers) != 1):
            raise ValueError(
                f"policy {self.policy.name} needs exactly one kv_producer and one kv_consumer instance; "
                f"deployment {cfg.get('deployment')!r} has producers={producers} consumers={consumers}"
            )
        self.sessions = SessionStore()
        self.log = JsonlWriter(log_path)
        self._bg: set[asyncio.Task] = set()

    # ---- PolicyContext ------------------------------------------------------------

    def spawn(self, coro: Awaitable[Any], label: str) -> None:
        async def wrapped() -> None:
            try:
                await coro
            except Exception as e:  # noqa: BLE001 - background errors are logged, not raised
                log.exception("background task %s failed", label)
                self.log_event("background_error", label=label, error=f"{type(e).__name__}: {e}")

        task = asyncio.create_task(wrapped())
        self._bg.add(task)
        task.add_done_callback(self._bg.discard)

    def log_event(self, event: str, **fields: Any) -> None:
        self.log.write({"event": event, "t": now(), "run_id": self.run_id, "policy": self.policy.name, **fields})

    async def release_d_blocks(self, session: SessionState, reason: str) -> bool:
        """Free D's held blocks by sending P a 1-token request carrying D's
        params. 1 token < kv_recompute_threshold, so P skips the pull and
        only notifies D. Off unless router.release_d_blocks is true (verify
        on the tiny model first)."""
        params = session.d_kv_params
        session.d_kv_params = None
        if not params:
            return False
        if not self.release_enabled or self.prefill_instance is None:
            self.log_event("release_skipped", session_id=session.session_id, reason=reason, kv=summarize_kv(params))
            return False
        inst = self.instances[self.prefill_instance]
        payload = {
            "model": self.served_model,
            "prompt": [self.release_token_id],
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": False,
            "kv_transfer_params": pull_from_d_params(params),
        }
        t0 = now()
        status, error = None, None
        try:
            r = await inst.client.post("/v1/completions", json=payload, headers={"X-Request-Id": f"release-{uuid.uuid4().hex}"})
            status = r.status_code
            if r.status_code != 200:
                error = r.text[:500]
        except httpx.HTTPError as e:
            error = f"{type(e).__name__}: {e}"
        self.log_event("release", session_id=session.session_id, reason=reason, kv=summarize_kv(params),
                       status=status, error=error, latency_s=now() - t0)
        return error is None

    # ---- request handling -----------------------------------------------------------

    async def handle_completion(self, body: dict[str, Any]) -> Response:
        t_recv = now()
        meta = AgenticMeta.parse(body.pop("agentic", None))
        req = RoutedRequest(request_id=uuid.uuid4().hex, body=body, meta=meta, t_recv=t_recv)
        session = None
        if meta is not None:
            session = self.sessions.get(meta.session_id)
            if session is None:
                session = self.sessions.get_or_create(meta.session_id)
                await self.policy.on_session_start(session, self)
        try:
            plan = self.policy.route(session, req, self)
        except Exception as e:  # noqa: BLE001
            log.exception("route failed")
            return JSONResponse({"error": f"route failed: {e}"}, status_code=500)
        record: dict[str, Any] = {
            "request_id": req.request_id,
            "session_id": meta.session_id if meta else None,
            "turn_idx": meta.turn_idx if meta else None,
            "request_kind": meta.request_kind if meta else None,
            "new_tokens": meta.new_tokens if meta else None,
            "prompt_len": meta.prompt_len if meta else None,
            "route": plan.label,
            "route_info": plan.info,
            "t_recv": t_recv,
            "phases": [],
        }
        prev_kv: dict[str, Any] | None = None
        try:
            for phase in plan.phases[:-1]:
                prev_kv = await self._prefill(phase, req, self._resolve_kv(phase, prev_kv), record)
        except (PhaseError, httpx.HTTPError) as e:
            return await self._fail(session, req, plan, record, e)
        final = plan.phases[-1]
        kv_in = self._resolve_kv(final, prev_kv)
        if body.get("stream"):
            return await self._generate_stream(final, req, kv_in, plan, record, session)
        return await self._generate_once(final, req, kv_in, plan, record, session)

    @staticmethod
    def _resolve_kv(phase: Phase, prev_kv: dict[str, Any] | None) -> dict[str, Any] | None:
        if phase.kv_params == FROM_PREVIOUS:
            return prev_kv
        return phase.kv_params  # type: ignore[return-value]

    def _headers(self, req: RoutedRequest) -> dict[str, str]:
        return {"X-Request-Id": req.request_id}

    async def _prefill(self, phase: Phase, req: RoutedRequest, kv_in: dict[str, Any] | None,
                       record: dict[str, Any]) -> dict[str, Any] | None:
        inst = self.instances[phase.instance]
        payload = copy.deepcopy(req.body)
        for key in _PREFILL_DROP:
            payload.pop(key, None)
        payload["stream"] = False
        payload["max_tokens"] = 1
        if kv_in is not None:
            payload["kv_transfer_params"] = kv_in
        entry: dict[str, Any] = {"instance": inst.name, "role": "prefill", "kv_in": summarize_kv(kv_in), "t_send": now()}
        record["phases"].append(entry)
        r = await inst.client.post("/v1/completions", json=payload, headers=self._headers(req))
        entry["t_done"] = now()
        entry["status"] = r.status_code
        if r.status_code != 200:
            entry["error"] = r.text[:500]
            raise PhaseError(r.status_code, r.text)
        data = r.json()
        kv_out = data.get("kv_transfer_params")
        if kv_out:
            kv_out["remote_host"] = inst.host
        entry["kv_out"] = summarize_kv(kv_out)
        usage = data.get("usage") or {}
        entry["prompt_tokens"] = usage.get("prompt_tokens")
        entry["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        if data.get("metrics"):
            entry["server_metrics"] = data["metrics"]
        return kv_out

    def _generate_payload(self, req: RoutedRequest, kv_in: dict[str, Any] | None) -> dict[str, Any]:
        payload = copy.deepcopy(req.body)
        if kv_in is not None:
            payload["kv_transfer_params"] = kv_in
        return payload

    async def _generate_stream(self, phase: Phase, req: RoutedRequest, kv_in: dict[str, Any] | None,
                               plan: RoutePlan, record: dict[str, Any], session: SessionState | None) -> Response:
        inst = self.instances[phase.instance]
        payload = self._generate_payload(req, kv_in)
        entry: dict[str, Any] = {"instance": inst.name, "role": "generate", "kv_in": summarize_kv(kv_in), "t_send": now()}
        record["phases"].append(entry)
        try:
            upstream_req = inst.client.build_request("POST", "/v1/completions", json=payload, headers=self._headers(req))
            resp = await inst.client.send(upstream_req, stream=True)
        except httpx.HTTPError as e:
            return await self._fail(session, req, plan, record, e)
        entry["status"] = resp.status_code
        if resp.status_code != 200:
            text = (await resp.aread()).decode(errors="replace")
            await resp.aclose()
            entry["error"] = text[:500]
            return await self._fail(session, req, plan, record, PhaseError(resp.status_code, text))

        state: dict[str, Any] = {"kv_out": None, "usage": None, "t_first": None, "error": None}

        async def body_iter():
            try:
                async for line in resp.aiter_lines():
                    if state["t_first"] is None and line.startswith("data: "):
                        state["t_first"] = now()
                    if line.startswith("data: ") and (_KV_RE.search(line) or _USAGE_RE.search(line)):
                        try:
                            chunk = json.loads(line[6:])
                        except json.JSONDecodeError:
                            chunk = {}
                        if chunk.get("kv_transfer_params"):
                            kv = chunk["kv_transfer_params"]
                            kv["remote_host"] = inst.host
                            state["kv_out"] = kv
                        if chunk.get("usage"):
                            state["usage"] = chunk["usage"]
                    yield line + "\n"
            except httpx.HTTPError as e:
                state["error"] = f"{type(e).__name__}: {e}"
                raise
            finally:
                await resp.aclose()
                await self._finish(session, req, plan, record, entry, inst.name, state)

        return StreamingResponse(body_iter(), media_type="text/event-stream", headers=self._route_headers(plan, req))

    async def _generate_once(self, phase: Phase, req: RoutedRequest, kv_in: dict[str, Any] | None,
                             plan: RoutePlan, record: dict[str, Any], session: SessionState | None) -> Response:
        inst = self.instances[phase.instance]
        payload = self._generate_payload(req, kv_in)
        entry: dict[str, Any] = {"instance": inst.name, "role": "generate", "kv_in": summarize_kv(kv_in), "t_send": now()}
        record["phases"].append(entry)
        try:
            r = await inst.client.post("/v1/completions", json=payload, headers=self._headers(req))
        except httpx.HTTPError as e:
            return await self._fail(session, req, plan, record, e)
        entry["status"] = r.status_code
        if r.status_code != 200:
            entry["error"] = r.text[:500]
            return await self._fail(session, req, plan, record, PhaseError(r.status_code, r.text))
        data = r.json()
        kv = data.get("kv_transfer_params")
        if kv:
            kv["remote_host"] = inst.host
        state = {"kv_out": kv, "usage": data.get("usage"), "t_first": now(), "error": None}
        await self._finish(session, req, plan, record, entry, inst.name, state)
        return JSONResponse(data, headers=self._route_headers(plan, req))

    def _route_headers(self, plan: RoutePlan, req: RoutedRequest) -> dict[str, str]:
        return {ROUTE_HEADER: plan.label, "x-agentic-request-id": req.request_id}

    async def _finish(self, session: SessionState | None, req: RoutedRequest, plan: RoutePlan,
                      record: dict[str, Any], entry: dict[str, Any], instance: str, state: dict[str, Any]) -> None:
        t_done = now()
        entry["t_done"] = t_done
        entry["t_first_chunk"] = state["t_first"]
        entry["kv_out"] = summarize_kv(state["kv_out"])
        usage = state["usage"] or {}
        entry["prompt_tokens"] = usage.get("prompt_tokens")
        entry["completion_tokens"] = usage.get("completion_tokens")
        entry["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        result = RequestResult(plan.label, instance, state["kv_out"], state["usage"], state["error"], state["t_first"], t_done)
        try:
            await self.policy.on_response(session, req, result, self)
        except Exception as e:  # noqa: BLE001
            log.exception("on_response failed")
            record["policy_error"] = f"{type(e).__name__}: {e}"
        record["t_done"] = t_done
        record["error"] = state["error"]
        self.log_event("request", **record)

    async def _fail(self, session: SessionState | None, req: RoutedRequest, plan: RoutePlan,
                    record: dict[str, Any], exc: Exception) -> Response:
        status = exc.status if isinstance(exc, PhaseError) else 502
        record["t_done"] = now()
        record["error"] = f"{type(exc).__name__}: {exc}"
        result = RequestResult(plan.label, plan.phases[-1].instance, None, None, record["error"], None, record["t_done"])
        try:
            await self.policy.on_response(session, req, result, self)
        except Exception:  # noqa: BLE001
            log.exception("on_response failed")
        self.log_event("request", **record)
        return JSONResponse({"error": record["error"]}, status_code=status, headers=self._route_headers(plan, req))

    # ---- events -----------------------------------------------------------------------

    async def handle_tool_call(self, event: dict[str, Any]) -> dict[str, Any]:
        sid = event.get("session_id")
        if not sid:
            return {"ok": False, "error": "missing session_id"}
        session = self.sessions.get(sid)
        if session is None:
            session = self.sessions.get_or_create(sid)
            await self.policy.on_session_start(session, self)
        await self.policy.on_tool_call(session, event, self)
        self.log_event(
            "tool_call",
            session_id=sid,
            turn_idx=event.get("turn_idx"),
            t_tool_call=event.get("t_tool_call"),
            tools=[c.get("name") for c in event.get("tool_calls") or []],
            predicted_latency_s=event.get("predicted_latency_s"),
            prefix_len=event.get("prefix_len"),
        )
        return {"ok": True}

    async def handle_session_end(self, event: dict[str, Any]) -> dict[str, Any]:
        sid = event.get("session_id")
        session = self.sessions.pop(sid) if sid else None
        if session is not None:
            await self.policy.on_session_end(session, self)
        self.log_event("session_end", session_id=sid, status=event.get("status"), known=session is not None)
        return {"ok": True}

    async def aclose(self) -> None:
        if self._bg:
            await asyncio.gather(*self._bg, return_exceptions=True)
        for inst in self.instances.values():
            await inst.client.aclose()
        self.log.close()


def create_app(router: Router) -> FastAPI:
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        await router.aclose()

    app = FastAPI(title="agentic P/D router", lifespan=lifespan)
    app.state.router = router

    @app.post("/v1/completions")
    async def completions(request: Request) -> Response:
        return await router.handle_completion(await request.json())

    @app.post("/agentic/tool_call")
    async def tool_call(request: Request) -> dict[str, Any]:
        return await router.handle_tool_call(await request.json())

    @app.post("/agentic/session_end")
    async def session_end(request: Request) -> dict[str, Any]:
        return await router.handle_session_end(await request.json())

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "policy": router.policy.name, "sessions": len(router.sessions)}

    @app.get("/agentic/state")
    async def state() -> dict[str, Any]:
        return {"policy": router.policy.name, "sessions": [s.snapshot() for s in router.sessions]}

    return app


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--policy", default=None, help="overrides router.policy")
    p.add_argument("--log", default=None, help="router JSONL log path")
    p.add_argument("--run-id", default=None)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = load_config(args.config, args.set)
    if args.run_id:
        cfg["run_id"] = args.run_id
    router = Router(cfg, policy_name=args.policy, log_path=args.log)
    app = create_app(router)
    import uvicorn

    rt = cfg["router"]
    log.info("router: policy=%s instances=%s on %s:%s", router.policy.name,
             {n: i.url for n, i in router.instances.items()}, rt.get("host", "127.0.0.1"), rt["port"])
    uvicorn.run(app, host=rt.get("host", "127.0.0.1"), port=int(rt["port"]), log_level="warning", access_log=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
