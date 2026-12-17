# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Own routing proxy HTTP boundaries, turn sequencing, and service lifetime.

The worker sequence follows vLLM's ``disagg_proxy_multiturn.py`` at commit
``62d4bc3c7e33b1b6c906e233e6af2d3506c482ca``. Agentic metadata describes one
sequential completion per session and is never forwarded to workers.

``uv run python -m proxy.server --policy reactive``
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import AsyncExitStack, ExitStack, aclosing, asynccontextmanager, suppress
from dataclasses import replace
from functools import partial
from pathlib import Path
from statistics import mean
from time import monotonic
from typing import Annotated, Any, Literal
from uuid import uuid4

import httpx
import uvicorn
from anyio import CancelScope
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator
from starlette.types import Send

from common.config import (
    ROUTE_HEADER,
    deployment_instances,
    instance_serve_args,
    instance_url,
    load_config,
    pd_worker_names,
    resolve_path,
)
from common.util import now
from proxy.admission import Admission, AdmissionSettings, AdmissionUnavailable
from proxy.category import category_key
from proxy.cost import CostModel
from proxy.executor import (
    DecodeCapture,
    Executor,
    WorkerError,
    WorkerPhase,
    fresh_remote_decode_params,
    handle_tokens,
    inline_decode_export_params,
    nonstream_body,
    pull_from_d_params,
)
from proxy.policies import COST_POLICIES, POLICIES, STAGING_POLICIES, make_policy
from proxy.policies.base import OracleTruth, Phase, RoutePlan, ToolEvent, ValidatedRequest
from proxy.predictor import PredictorProtocol, TurnContext
from proxy.predictors import PREDICTORS, make_predictor
from proxy.records import (
    DecisionLog,
    DecodeAdmission,
    HandleState,
    Load,
    PredictorPreload,
    PredictorUpdate,
    ProxyDrained,
    Reason,
    RequestRecord,
    SessionEnd,
    StageState,
    ToolCallRecord,
)
from proxy.session import DHandle, MatchedToolEvent, SessionState, Turn
from proxy.staging import StagingConfig, StagingManager, Warmup

_TokenCount = Annotated[int, Field(ge=0)]
_Seconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]
_NonEmpty = Annotated[str, Field(min_length=1)]
_Kind = Literal["tool", "scaffold", "user"]


class _Metadata(BaseModel):
    model_config = ConfigDict(strict=True)


class _NamedObservation(_Metadata):
    kind: _Kind
    name: _NonEmpty | None = None

    @model_validator(mode="after")
    def _require_tool_name(self) -> _NamedObservation:
        if self.kind == "tool" and self.name is None:
            raise ValueError("tool observations require a name")
        return self


class _Observation(_NamedObservation):
    output_len_tokens: _TokenCount


class _Call(_NamedObservation):
    args: dict[str, Any] | None = None


class _Completion(_Metadata):
    """Describe the submitted prompt before validating it against session state."""

    session_id: _NonEmpty
    source: _NonEmpty = ""
    turn_idx: _TokenCount
    request_kind: Literal["initial", "resume", "final"]
    prompt_len: _TokenCount
    new_tokens: _TokenCount
    observations: list[_Observation] = Field(default_factory=list)


class _Truth(_Metadata):
    new_tokens: _TokenCount
    wait_s: _Seconds


class _ToolCall(_Metadata):
    """Identify a completed turn and the observations expected on its resume."""

    session_id: _NonEmpty
    turn_idx: _TokenCount
    prefix_len: _TokenCount
    tool_calls: Annotated[list[_Call], Field(min_length=1)]
    oracle: _Truth | None = None


class _End(_Metadata):
    session_id: _NonEmpty
    status: _NonEmpty


class _StagingSettings(_Metadata):
    """Validate warm-up options for staging policies.

    Attributes:
        mode: Requested prefix pull or recompute.
        p_inflight_cap: Maximum outstanding P requests at warm-up admission.
        warmup_priority: vLLM priority sent with warm-ups; 0 sends none. Positive values need priority scheduling on P.
    """

    mode: Literal["pull", "recompute"]
    p_inflight_cap: Annotated[int, Field(gt=0)]
    warmup_priority: Annotated[int, Field(ge=0)] = 0
    warmup_overhead_s: Annotated[float, Field(ge=0)] = 0.0
    preempt_on_p_arrival: bool = False
    preserve_reactive_routing: bool = False


class _ProxySettings(_Metadata):
    """Validate the proxy's policy and timing configuration.

    Attributes:
        policy: Policy selected for the life of the proxy process.
        upstream_timeout_s: Positive worker HTTP timeout in seconds.
        d_handle_ttl_s: Nonnegative proxy lifetime for a D handle in seconds.
        load_log_s: Positive interval between worker load samples in seconds.
        admission: Optional decode capacity and resume headroom for agentic completions.
        inline_d_handles: Request a fresh D handle on agentic inline turns.
    """

    policy: str = "upstream_offload"
    upstream_timeout_s: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 900
    d_handle_ttl_s: _Seconds
    load_log_s: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 1.0
    admission: AdmissionSettings | None = None
    inline_d_handles: bool = False


class _PredictorSettings(_Metadata):
    """Validate proxy predictor selection and initialization options."""

    name: str = "baseline_empirical"
    min_history: _TokenCount = 20
    default_p_long: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0
    history_file: str | None = None
    checkpoint_file: str | None = None
    online_adapt: bool = True


def _prefill_scheduling_policy(cfg: dict[str, Any]) -> str | None:
    """Return the prefill worker's vLLM scheduling policy, or None when it uses vLLM's default."""
    instances = deployment_instances(cfg)
    prefill, _ = pd_worker_names(instances)
    return instance_serve_args(cfg, instances[prefill]).get("scheduling-policy")


def _staging_block_size(vllm: dict[str, Any]) -> int:
    serve_args = vllm.get("serve_args") or {}
    extra_args = vllm.get("extra_args") or []
    if "block_size" in serve_args or any(
        str(arg).split("=", 1)[0].replace("_", "-") == "--block-size" for arg in extra_args
    ):
        raise ValueError("set the worker block-size only in vllm.serve_args.block-size for staging")

    block_size = serve_args.get("block-size")
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("staging requires a positive integer vllm.serve_args.block-size")
    return block_size


async def _json_object(request: Request) -> dict[str, Any]:
    data = await request.json()
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    return data


def _bad_request(exc: ValueError) -> JSONResponse:
    return JSONResponse({"error": str(exc)}, status_code=400)


class _DecodeResponse(StreamingResponse):
    """Keep the upstream cleanup attached to the downstream stream."""

    def __init__(
        self, chunks: AsyncGenerator[bytes, None], cleanup: Callable[[], Awaitable[None]], headers: dict[str, str]
    ) -> None:
        super().__init__(chunks, media_type="text/event-stream", headers=headers)
        self._chunks = chunks
        self._cleanup = cleanup

    async def stream_response(self, send: Send) -> None:
        """Close the relay and worker response even when the client disconnects."""
        try:
            await super().stream_response(send)
        finally:
            # A disconnect can occur while the generator is suspended at a
            # yield, so close it explicitly before releasing the HTTP stream.
            with CancelScope(shield=True):
                try:
                    await self._chunks.aclose()
                finally:
                    await self._cleanup()


class _Service:
    """Coordinate HTTP requests and replay events for one proxy process."""

    def __init__(self, cfg: dict[str, Any], log_path: str | Path | None, run_id: str) -> None:
        settings = cfg.get("proxy", {})
        vllm = cfg.get("vllm", {})
        kv = vllm.get("kv_transfer", {}).get("kv_connector_extra_config", {})
        self.d_handles_enabled = kv.get("bidirectional_kv_xfer", False) is True

        worker_ttl_s = kv.get("decoder_kv_blocks_ttl", 480)
        if type(worker_ttl_s) not in (int, float) or not 0 < worker_ttl_s < float("inf"):
            raise ValueError("decoder_kv_blocks_ttl must be finite and positive")
        proxy_settings = _ProxySettings.model_validate({"d_handle_ttl_s": max(0, worker_ttl_s - 30), **settings})
        if proxy_settings.d_handle_ttl_s >= worker_ttl_s:
            raise ValueError("proxy.d_handle_ttl_s must be shorter than decoder_kv_blocks_ttl")

        policy_name = proxy_settings.policy
        self.ttl_s = proxy_settings.d_handle_ttl_s
        self.worker_ttl_s = worker_ttl_s

        self.admission_settings = proxy_settings.admission
        self.admission_block_size = vllm.get("serve_args", {}).get("block-size", 16)
        self.inline_d_handles = proxy_settings.inline_d_handles
        if self.inline_d_handles and not self.d_handles_enabled:
            raise ValueError("proxy.inline_d_handles requires bidirectional_kv_xfer")
        if self.admission_settings and (type(self.admission_block_size) is not int or self.admission_block_size <= 0):
            raise ValueError("admission requires a positive worker block-size")

        self.timeout_s = proxy_settings.upstream_timeout_s
        self.load_log_s = proxy_settings.load_log_s

        staging_settings = cfg.get("staging", {})
        self.response_wait_s = TypeAdapter(_Seconds).validate_python(
            staging_settings.get("response_wait_s", 1.0), strict=True
        )

        self.cost = None
        if policy_name in COST_POLICIES:
            path = resolve_path(cfg.get("cost", {}).get("thresholds_file", "analysis/model/thresholds.yaml"))
            if path is None or not path.is_file():
                raise ValueError(f"{policy_name} requires a thresholds file: {path}")
            self.cost = CostModel.load(path)

        self.stage_config = None
        self.block_size = None
        preserve_routing = False
        if policy_name in STAGING_POLICIES:
            validated = _StagingSettings.model_validate(staging_settings)
            preserve_routing = validated.preserve_reactive_routing
            self.block_size = _staging_block_size(vllm)
            mode = validated.mode if self.d_handles_enabled else "recompute"
            if validated.warmup_priority and _prefill_scheduling_policy(cfg) != "priority":
                raise ValueError(
                    "staging.warmup_priority requires the prefill worker's scheduling-policy to be priority"
                )
            self.stage_config = StagingConfig(
                mode,
                validated.p_inflight_cap,
                validated.warmup_priority,
                validated.warmup_overhead_s,
                validated.preempt_on_p_arrival,
            )

        self.threshold_tokens = kv.get("kv_recompute_threshold", 64)
        if self.cost is not None and (type(self.threshold_tokens) is not int or self.threshold_tokens < 0):
            raise ValueError("kv_recompute_threshold must be a nonnegative integer")
        if self.cost is not None and self.cost.theta_r_tokens != self.threshold_tokens:
            raise ValueError("the cost table's theta_r_tokens must match kv_recompute_threshold")

        self.predictor: PredictorProtocol | None = None
        self.preload = None
        if policy_name == "predictive":
            pred_settings = _PredictorSettings.model_validate(cfg.get("predictor", {}))
            predictor = make_predictor(
                pred_settings.name,
                pred_settings.min_history,
                pred_settings.default_p_long,
                online_adapt=pred_settings.online_adapt,
            )
            scale = cfg.get("replay", {}).get("latency_scale", 1.0)
            if ckpt_path := resolve_path(pred_settings.checkpoint_file):
                predictor.load_checkpoint(ckpt_path, online_adapt=pred_settings.online_adapt, latency_scale=scale)
            if path := resolve_path(pred_settings.history_file):
                self.preload = PredictorPreload(**predictor.preload(path, scale))
            self.predictor = predictor

        self.policy = make_policy(policy_name, self.cost, self.predictor, preserve_reactive_routing=preserve_routing)
        self.sessions: dict[str, SessionState] = {}
        replay = cfg.get("replay", {})
        self.count_worker_load = bool(replay.get("background_target_b") or replay.get("background_decodes_by_minute"))
        self.worker_running: dict[str, int | None] = {}
        self.log_path = log_path
        self.run_id = run_id

    def start(self, executor: Executor, log: DecisionLog) -> None:
        """Bind worker execution and logging for the application lifespan."""
        self.executor = executor
        self.log = log
        settings = self.admission_settings
        self.admissions = (
            {name: Admission(settings, partial(executor.decode_kv_usage, name)) for name in executor.decode_names}
            if settings is not None
            else {}
        )
        if self.preload is not None:
            self.log.write(self.preload)

        self.staging = None
        if self.stage_config is not None:
            self.staging = StagingManager(executor, self.log, self.stage_config, self.ttl_s, self.threshold_tokens)

    def least_loaded_decoder(self) -> str:
        """Choose the decoder for a new session by the context its open sessions hold.

        Sessions stay on one decoder for their cache, and agent sessions differ widely in length, so a fixed
        rotation can overfill one decoder while another idles. Each open session counts its committed prefix or,
        before that commits, its latest prompt. Ties go to the earlier decoder in the deployment.
        """
        tokens = dict.fromkeys(self.executor.decode_names, 0)
        for session in self.sessions.values():
            if not session.ended:
                tokens[session.decode_worker] += max(len(session.prefix), session.context_tokens)
        return min(tokens, key=tokens.__getitem__)

    def decode_load(self, worker: str) -> int:
        """Include direct decoder traffic when the benchmark supplies it."""
        return max(self.executor.decode_active(worker), self.worker_running.get(worker) or 0)

    async def sample_load(self) -> None:
        """Record worker load until the lifespan cancels this sampler."""
        names = self.executor.decode_names
        while True:
            if self.count_worker_load:
                counts = await asyncio.gather(*(self.executor.decode_running(name) for name in names))
                self.worker_running = dict(zip(names, counts, strict=True))
            average = mean(self.decode_load(name) for name in names)
            self.log.write(Load(average, self.executor.p_inflight))
            await asyncio.sleep(self.load_log_s)

    async def stop(self) -> None:
        """Close staging records and drain sent warm-ups before worker teardown."""
        if self.staging is not None:
            try:
                for session in self.sessions.values():
                    self._abandon(session)
            finally:
                await self.staging.aclose()

    def _abandon(self, session: SessionState) -> int:
        session.ended = True
        session.turn.finalized.set()
        session.d_handle = None

        count = 0
        if self.staging is not None:
            for warmup in (session.turn.staging, session.resuming_warmup):
                if warmup is not None and warmup.fields.final_state is None:
                    self.staging.close(warmup, StageState.ABANDONED)
                    count += 1
        return count

    async def end(self, request: Request) -> JSONResponse:
        """Validate a session-end event and close the session if it exists."""
        try:
            event = _End.model_validate(await _json_object(request))
        except ValueError as exc:
            return _bad_request(exc)

        session = self.sessions.pop(event.session_id, None)
        count = self._abandon(session) if session is not None else 0
        self.log.write(SessionEnd(event.status, session is not None, count), event.session_id)
        return JSONResponse({"ok": True})

    async def tool_call(self, request: Request) -> JSONResponse:
        """Match a validated tool event to a committed turn and consider staging.

        A well-formed but unmatched event is acknowledged and logged without
        changing the session. Malformed events return HTTP 400.
        """
        event_at = monotonic()

        try:
            event = _ToolCall.model_validate(await _json_object(request))
        except ValueError as exc:
            return _bad_request(exc)

        session = self.sessions.get(event.session_id)
        turn = session.turn if session is not None else None
        source = session.source if session is not None else ""
        tool_calls = tuple(call.model_dump() for call in event.tool_calls)
        categories = [category_key(source, call) for call in tool_calls]
        log = ToolCallRecord(event.turn_idx, event.prefix_len, len(categories), categories)

        if event.oracle is not None:
            log.truth_new_tokens = event.oracle.new_tokens
            log.truth_wait_s = event.oracle.wait_s

        if session is None or turn is None:
            log.reason = Reason.UNKNOWN_SESSION
        elif turn.idx != event.turn_idx:
            log.reason = Reason.STALE_EVENT
        elif rejected := await self._tool_event_rejection(session, turn, event.prefix_len):
            log.reason = rejected
        else:
            matched = MatchedToolEvent(
                event_at,
                tuple(categories),
                tuple((call.kind, call.name) for call in event.tool_calls),
                tool_calls=tool_calls,
                prefix_len=event.prefix_len,
                source=source,
                assistant_tokens=turn.assistant_tokens,
            )
            turn.tool_event = matched
            if self.staging is not None:
                await self._stage_tool(self.staging, session, turn, event, matched, log)

        self.log.write(log, event.session_id)
        return JSONResponse({"ok": True})

    async def _tool_event_rejection(self, session: SessionState, turn: Turn, prefix_len: int) -> Reason | None:
        """Check the committed prefix and recheck turn ownership after waiting."""
        if not turn.finalized.is_set():
            try:
                await asyncio.wait_for(turn.finalized.wait(), self.response_wait_s)
            except TimeoutError:
                return Reason.RESPONSE_NOT_READY

        if session.ended or session.turn is not turn or turn.tool_event is not None:
            return Reason.STALE_EVENT
        if not turn.succeeded:
            return Reason.RESPONSE_NOT_READY
        if len(session.prefix) != prefix_len:
            return Reason.PREFIX_MISMATCH
        return None

    async def _stage_tool(
        self,
        stage: StagingManager,
        session: SessionState,
        turn: Turn,
        event: _ToolCall,
        matched: MatchedToolEvent,
        log: ToolCallRecord,
    ) -> None:
        if not any(matched.categories):
            log.reason = Reason.NON_TOOL
            stage.skip(session, turn)
            return

        log.m_h, log.m_r = session.missing(monotonic(), self.ttl_s)
        unstaged_miss = session.missing(monotonic(), self.ttl_s, warmups=False)
        mode = stage.mode(log.m_h)

        truth = None
        if self.policy.name == "oracle" and event.oracle is not None:
            truth = OracleTruth(event.oracle.new_tokens, event.oracle.wait_s)
        inputs = ToolEvent(
            categories=matched.categories,
            b=self.decode_load(session.decode_worker),
            m_h=log.m_h,
            m_r=log.m_r,
            mode=mode,
            oracle=truth,
            t_pred_s=(monotonic() - matched.received_at_s) + stage.config.warmup_overhead_s,
            session_id=session.session_id,
            turn_idx=turn.idx,
            source=matched.source,
            tool_calls=matched.tool_calls,
            prefix_len=matched.prefix_len,
            assistant_tokens=matched.assistant_tokens,
            unstaged_miss=unstaged_miss,
        )
        decision = self.policy.decide_staging(inputs)

        log.decode_worker = session.decode_worker
        log.b = inputs.b
        log.l_star_0 = decision.l_star_0

        log.category_source = decision.source
        log.history_n = decision.history_n
        log.p_long = decision.p_long
        log.wait_q50_s = decision.wait_q50_s
        log.wait_cover_prob = decision.wait_cover_prob

        log.mode = decision.mode

        denied = stage.admission_reason(log.m_h, log.m_r) if decision.stage else None
        log.reason = denied or decision.reason
        log.decision = decision.stage and denied is None

        if log.decision:
            warmup = stage.start(session, turn, decision.mode or mode, unstaged_miss)
            await warmup.dispatched.wait()
            log.mode = warmup.fields.mode
            if warmup.fields.t_send is None:
                log.decision = False
                log.reason = (
                    Reason.P_INFLIGHT_CAP if warmup.fields.status == Reason.P_INFLIGHT_CAP else Reason.STALE_EVENT
                )
        else:
            stage.skip(session, turn, mode)

    async def complete(self, request: Request) -> Response:
        """Validate, route, and relay one completion.

        Agentic requests must describe one token-ID prompt. Only a completed
        decode commits the generated IDs as part of the next reusable prefix.
        """
        t_recv = now()
        recv_mono = monotonic()

        try:
            body = await _json_object(request)
            meta = _Completion.model_validate(body.pop("agentic")) if "agentic" in body else None
            body.pop("conversation_id", None)
            if meta is not None:
                prompt_ids = self._validate_prompt(meta, body, request.url.path)
                n = meta.new_tokens
            else:
                prompt_ids = None
                raw_prompt = body.get("prompt")
                n = len(raw_prompt) if isinstance(raw_prompt, list) else 0
        except ValueError as exc:
            return _bad_request(exc)

        sid = meta.session_id if meta else None
        current = self.sessions.get(sid) if sid else None
        previous = current.turn if current is not None else None

        if current is not None and previous is not None and meta is not None:
            if meta.turn_idx != previous.idx + 1:
                return _bad_request(ValueError("agentic.turn_idx must advance by one within a session"))

            if not previous.finalized.is_set():
                try:
                    await asyncio.wait_for(previous.finalized.wait(), self.timeout_s)
                except TimeoutError:
                    return JSONResponse({"error": "previous turn is still active"}, status_code=409)

            if current.ended or current.turn is not previous:
                return JSONResponse({"error": "session already advanced or ended"}, status_code=409)

        kind = meta.request_kind if meta else "initial"
        mismatch = False
        if prompt_ids is not None and kind != "initial":
            mismatch = (
                current is None
                or previous is None
                or not previous.succeeded
                or current.model != body["model"]
                or current.cache_salt != body.get("cache_salt")
                or prompt_ids[: len(current.prefix)] != current.prefix
            )

            if mismatch:
                n = len(prompt_ids)
            elif current is not None and len(prompt_ids) - len(current.prefix) != n:
                return _bad_request(ValueError("agentic.new_tokens must match the appended prompt length"))

        matched_event = previous.tool_event if previous is not None and not mismatch else None
        if matched_event is not None and meta is not None:
            if tuple((obs.kind, obs.name) for obs in meta.observations) != matched_event.observations:
                return _bad_request(ValueError("observations must match the previous tool_call by position"))

        decoder = current.decode_worker if current is not None else self.least_loaded_decoder()
        admission = self.admissions.get(decoder)
        resume = kind != "initial" and not mismatch
        try:
            reserved_tokens = self._reservation_tokens(admission, meta, body, resume=resume)
        except ValueError as exc:
            return _bad_request(exc)

        if mismatch and current is not None:
            current.invalidate_cache()

        entry = RequestRecord(
            request_id=str(uuid4()),
            turn_idx=meta.turn_idx if meta else None,
            request_kind=kind,
            prompt_len=meta.prompt_len if meta else None,
            n=n,
            t_recv=t_recv,
            decode_worker=decoder,
        )

        warmup = previous.staging if previous is not None else None
        turn = Turn(meta.turn_idx) if meta else None
        if meta is not None and turn is not None:
            if current is None:
                current = SessionState(
                    meta.session_id,
                    body["model"],
                    body.get("cache_salt"),
                    turn,
                    source=meta.source,
                    decode_worker=decoder,
                    context_tokens=meta.prompt_len,
                )
                self.sessions[meta.session_id] = current
            else:
                current.turn = turn
                current.model = body["model"]
                current.cache_salt = body.get("cache_salt")
                current.context_tokens = meta.prompt_len

        release = None
        streaming = False
        try:
            if reserved_tokens is not None and admission is not None:
                queued_at = monotonic()
                release = await admission.acquire(reserved_tokens, resume=resume, disconnected=request.is_disconnected)
                self.log.write(DecodeAdmission(entry.request_id, kind, reserved_tokens, monotonic() - queued_at), sid)
            if current is not None and current.ended:
                raise ValueError("session ended before the request was dispatched")

            stamp = monotonic()
            state = current.handle_state(stamp, self.ttl_s) if current else HandleState.ABSENT
            m_h, m_r = current.missing(stamp, self.ttl_s) if current and not mismatch else (0, 0)
            unstaged_miss = None
            if warmup is not None and warmup.unstaged_miss is not None:
                unstaged_miss = warmup.unstaged_miss
            elif current is not None and not mismatch:
                unstaged_miss = current.missing(stamp, self.ttl_s, warmups=False)
            snapshot = ValidatedRequest(
                kind,
                n,
                m_h,
                m_r,
                self.decode_load(decoder),
                state,
                warmup.progress if warmup else None,
                mismatch,
                unstaged_miss,
            )

            plan = self.policy.route(snapshot)
            entry.b, entry.m_h, entry.m_r, entry.handle_state = snapshot.b, m_h, m_r, state
            if current is not None and current.d_handle is not None:
                entry.handle_covered_tokens = current.d_handle.covered_tokens

            if warmup is not None and current is not None:
                plan = await self._settle_staging(current, warmup, snapshot, plan, entry)
            if plan.thresholds is not None:
                entry.l_star_0, entry.l_star_m = plan.thresholds
            entry.route, entry.route_reason = plan.label, plan.reason

            if current is not None and current.ended:
                raise ValueError("session ended before the request was dispatched")
            if matched_event is not None and meta is not None and previous is not None:
                self._update(meta, previous.idx, matched_event, recv_mono)

            response = await self._execute(
                body, request.url.path, plan, entry, current, turn, prompt_ids, release, decoder
            )
            streaming = isinstance(response, _DecodeResponse)
            return response
        except AdmissionUnavailable as exc:
            entry.error = str(exc)
            self._finish(entry, current, turn)
            return JSONResponse({"error": entry.error}, status_code=503)
        except asyncio.CancelledError:
            entry.error = "request cancelled"
            self._finish(entry, current, turn)
            raise
        except (WorkerError, httpx.HTTPError, ValueError) as exc:
            entry.error = str(exc)
            phase = getattr(exc, "phase", None)
            if phase is not None and phase not in entry.phases:
                entry.phases.append(phase)
            self._finish(entry, current, turn)
            return JSONResponse({"error": entry.error}, status_code=502, headers=self._headers(entry))
        finally:
            if warmup is not None and self.staging is not None and warmup.fields.final_state is None:
                self.staging.close(warmup, StageState.ABANDONED)
            if release is not None and not streaming:
                release()

    def _reservation_tokens(
        self, admission: Admission | None, meta: _Completion | None, body: dict[str, Any], *, resume: bool
    ) -> int | None:
        if admission is None or meta is None:
            return None
        generation = body.get("max_tokens")
        if type(generation) is not int or generation <= 0:
            raise ValueError("admission requires a positive integer max_tokens")

        block = self.admission_block_size
        tokens = ((meta.prompt_len + generation + block - 1) // block) * block
        limit = admission.capacity_tokens if resume else admission.initial_limit_tokens
        if tokens > limit:
            raise ValueError(f"request requires {tokens} KV tokens but the admission budget is {limit}")
        return tokens

    async def _settle_staging(
        self, session: SessionState, warmup: Warmup, snapshot: ValidatedRequest, plan: RoutePlan, entry: RequestRecord
    ) -> RoutePlan:
        """Resolve a provisional staged route and close the previous turn's warm-up."""
        assert self.staging is not None

        if plan.label == "Pstaged>D":
            # Wait no longer than recomputing the missing prefix at resume would take, so an unfinished warm-up
            # never makes the resume slower than routing without staging.
            limit_s = None
            if self.cost is not None:
                limit_s, _ = self.cost.staging_cost(snapshot.b, snapshot.m_h, snapshot.m_r, warmup.fields.mode)
            session.resuming_warmup = warmup
            try:
                entry.late_wait_s, settled = await self.staging.wait(warmup, limit_s)
            finally:
                session.resuming_warmup = None

            if not settled:
                unstaged = self.policy.route(replace(snapshot, staging_state=StageState.SKIPPED))
                plan = RoutePlan(unstaged.label, Reason.WARMUP_LATE, unstaged.thresholds)
            elif warmup.progress == StageState.FAILED:
                plan = RoutePlan("P>D", Reason.WARMUP_FAILED, plan.thresholds)
            elif warmup.progress == StageState.SKIPPED:
                refreshed = replace(snapshot, staging_state=StageState.SKIPPED)
                plan = self.policy.route(refreshed)

        if warmup.fields.final_state is None:
            if snapshot.prefix_mismatch:
                disposition = StageState.ABANDONED
            elif plan.label == "Pstaged>D":
                disposition = StageState.USED
            elif plan.label == "D":
                disposition = StageState.UNUSED
            else:
                disposition = StageState.FALLBACK
            self.staging.close(warmup, disposition, cancel=plan.reason == Reason.WARMUP_LATE)

        entry.staging_state = warmup.fields.final_state
        return plan

    @staticmethod
    def _validate_prompt(meta: _Completion, body: dict[str, Any], endpoint: str) -> list[int]:
        """Return the unmodified token-ID prompt after checking turn metadata."""
        prompt = body.get("prompt")
        if (
            endpoint != "/v1/completions"
            or not isinstance(prompt, list)
            or not prompt
            or any(type(token) is not int or token < 0 for token in prompt)
        ):
            raise ValueError("agentic requests require a nonempty flat token-ID completion prompt")

        if not isinstance(body.get("model"), str) or not body["model"]:
            raise ValueError("agentic requests require a model")
        if body.get("cache_salt") is not None and not isinstance(body["cache_salt"], str):
            raise ValueError("cache_salt must be a string")

        for field in ("n", "best_of"):
            count = body.get(field, 1)
            if count is not None and (type(count) is not int or count != 1):
                raise ValueError(f"agentic requests require {field}=1")

        if body.get("return_token_ids") is not True or body.get("echo", False) is not False:
            raise ValueError("agentic requests require return_token_ids=true and echo=false")
        if body.get("truncate_prompt_tokens") is not None:
            raise ValueError("agentic requests do not support truncate_prompt_tokens")
        if type(body.get("stream", False)) is not bool:
            raise ValueError("stream must be a boolean")

        if meta.prompt_len != len(prompt) or meta.new_tokens > meta.prompt_len:
            raise ValueError("agentic token counts do not match the prompt")
        if meta.request_kind == "initial":
            if meta.turn_idx != 0 or meta.new_tokens != meta.prompt_len or meta.observations:
                raise ValueError("initial metadata must describe all prompt tokens and no observations")
        elif meta.turn_idx == 0:
            raise ValueError("resume and final requests must follow an initial turn")
        return prompt

    def _update(self, meta: _Completion, previous_idx: int, event: MatchedToolEvent, recv_mono: float) -> None:
        if self.predictor is None:
            return

        wait_s = max(0.0, recv_mono - event.received_at_s)
        turn_ctx = TurnContext(
            session_id=meta.session_id,
            turn_idx=previous_idx,
            benchmark=event.source or meta.source,
            categories=event.categories,
            tool_calls=event.tool_calls,
            prefix_tokens=event.prefix_len,
            assistant_tokens=event.assistant_tokens,
        )
        self.predictor.update_turn(turn_ctx, meta.new_tokens, wait_s)
        self.log.write(PredictorUpdate(previous_idx, list(event.categories), meta.new_tokens, wait_s), meta.session_id)

    @staticmethod
    def _headers(entry: RequestRecord) -> dict[str, str]:
        return {ROUTE_HEADER: entry.route, "x-agentic-request-id": entry.request_id}

    async def _prefill_for_decode(
        self, body: dict[str, Any], endpoint: str, plan: RoutePlan, entry: RequestRecord, session: SessionState | None
    ) -> dict[str, Any]:
        """Run the planned prefill and return the transfer params D should use."""
        params = fresh_remote_decode_params()
        handle = None
        if plan.label == "D>P>D" and session is not None:
            handle = session.take_handle(monotonic(), self.ttl_s)
            if handle is None:
                entry.handle_state = HandleState.EXPIRED
                entry.route, entry.route_reason = "P>D", Reason.NO_HANDLE
            else:
                params = pull_from_d_params(handle.params)
                entry.handle_state = HandleState.TAKEN

        if self.staging is not None and self.staging.config.preempt_on_p_arrival:
            self.staging.preempt_active()

        prefill_request = partial(
            self.executor.prefill, body, endpoint=endpoint, require_export=self.policy.name != "upstream_offload"
        )
        try:
            response, prefill = await prefill_request(params, entry.request_id)
        except WorkerError as exc:
            if handle is None or exc.phase.status != 500 or not handle.worker_expired(monotonic(), self.worker_ttl_s):
                if plan.label == "Pstaged>D" and session is not None:
                    session.p_len = 0
                raise
            entry.phases.append(exc.phase)
            entry.handle_state = HandleState.EXPIRED
            entry.route, entry.route_reason = "P>D", Reason.HANDLE_EXPIRED
            response, prefill = await prefill_request(fresh_remote_decode_params(), f"{entry.request_id}-retry")
        except asyncio.CancelledError:
            if plan.label == "Pstaged>D" and session is not None:
                session.p_len = 0
            raise

        entry.phases.append(prefill)
        if session is not None:
            if plan.label == "Pstaged>D" and self.block_size is not None:
                entry.reuse_expected = len(session.prefix) // self.block_size * self.block_size
                entry.reuse_cached = prefill.cached_tokens
                entry.reuse_miss = (prefill.cached_tokens or 0) < entry.reuse_expected
            session.p_len = session.prefill_len = len(body["prompt"])

        p_params = response.get("kv_transfer_params")
        return {**p_params, "remote_host": self.executor.p_host} if p_params else params

    async def _execute(
        self,
        body: dict[str, Any],
        endpoint: str,
        plan: RoutePlan,
        entry: RequestRecord,
        session: SessionState | None,
        turn: Turn | None,
        prompt_ids: list[int] | None,
        release: Callable[[], None] | None,
        decoder: str,
    ) -> Response:
        wants_stream = body.get("stream", False)
        agentic = prompt_ids is not None

        if Phase.PREFILL in plan.phases:
            body["kv_transfer_params"] = await self._prefill_for_decode(body, endpoint, plan, entry, session)
        elif self.inline_d_handles and agentic and plan.label == "D":
            body["kv_transfer_params"] = inline_decode_export_params()
        else:
            body.pop("kv_transfer_params", None)

        phase = WorkerPhase(decoder, "decode")
        entry.phases.append(phase)
        upstream = await self.executor.open_decode(body, entry.request_id, phase, endpoint)
        capture = DecodeCapture()

        async def chunks() -> AsyncGenerator[bytes, None]:
            needs_delimiter = False
            try:
                relay = self.executor.relay(
                    upstream,
                    phase,
                    capture,
                    require_token_ids=agentic,
                    on_complete=partial(self._commit_decode, prompt_ids, capture, entry, session, turn),
                )
                async with aclosing(relay) as lines:
                    async for chunk in lines:
                        needs_delimiter = chunk != b"\n"
                        yield chunk
            except WorkerError as exc:
                entry.error = str(exc)
                self._finish(entry, session, turn)

                if not wants_stream:
                    raise
                if needs_delimiter:
                    yield b"\n"
                yield f"data: {json.dumps({'error': entry.error})}\n\n".encode()
            except BaseException as exc:
                if entry.t_done is None:
                    entry.error = str(exc) or type(exc).__name__
                raise
            finally:
                if entry.t_done is None:
                    entry.error = entry.error or phase.error or "decode stream did not complete successfully"
                    self._finish(entry, session, turn)

        if wants_stream:

            async def close_stream() -> None:
                try:
                    await upstream.aclose()
                finally:
                    if release is not None:
                        release()
                    if entry.t_done is None:
                        phase.t_done = now()
                        entry.error = phase.error = "decode stream closed before relay"
                        self._finish(entry, session, turn)

            return _DecodeResponse(chunks(), close_stream, self._headers(entry))

        async for _ in chunks():
            pass

        include_token_ids = agentic and self.policy.name != "upstream_offload"
        result = nonstream_body(body, entry.request_id, capture, include_token_ids=include_token_ids)
        return JSONResponse(result, headers=self._headers(entry))

    def _commit_decode(
        self,
        prompt_ids: list[int] | None,
        capture: DecodeCapture,
        entry: RequestRecord,
        session: SessionState | None,
        turn: Turn | None,
    ) -> None:
        """Publish the finalized session before the client receives the terminal event."""
        if prompt_ids is not None and session is not None and turn is not None and not session.ended:
            prefix = prompt_ids + capture.token_ids
            if (
                self.inline_d_handles
                and entry.route == "D"
                and (not capture.params or not handle_tokens(capture.params, self.admission_block_size))
            ):
                raise ValueError("inline decode did not export usable KV coverage")
            session.prefix = prefix
            turn.assistant_tokens = len(capture.token_ids)
            turn.succeeded = True
            if (
                self.d_handles_enabled
                and capture.params
                and capture.t_issued is not None
                and self.policy.name != "decode_inline"
            ):
                # The upstream lease can still be forwarded without a coverage
                # count; it contributes no estimated tokens to the cost model.
                covered = (
                    min(len(prefix), handle_tokens(capture.params, self.admission_block_size))
                    if self.inline_d_handles
                    else capture.params.get("remote_num_tokens") or 0
                )
                session.d_handle = DHandle(capture.params, covered, capture.t_issued)

        self._finish(entry, session, turn)

    def _finish(self, entry: RequestRecord, session: SessionState | None, turn: Turn | None) -> None:
        if entry.t_done is not None:
            return
        entry.t_done = now()
        if turn is not None:
            turn.finalized.set()
        self.log.write(entry, session.session_id if session else None)


def create_app(
    cfg: dict[str, Any],
    log_path: str | Path | None = None,
    run_id: str = "local",
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Create the proxy with one prefill worker and one or more decode workers.

    Args:
        cfg: Resolved deploy configuration with one producer and at least one consumer.
        log_path: JSONL decision log location, or none to disable disk logging.
        run_id: Correlation ID for all log events in this process.
        transport: Optional HTTP transport for in-process worker tests.

    Returns:
        An ASGI app whose lifetime owns the worker clients and background tasks.

    Raises:
        ValueError: If worker roles or policy dependencies are invalid.
    """
    service = _Service(cfg, log_path, cfg.get("run_id") or run_id)
    instances = deployment_instances(cfg)
    p_name, decode_names = pd_worker_names(instances)
    prefill_url = instance_url(cfg, instances[p_name])
    decoders = {name: instance_url(cfg, instances[name]) for name in decode_names}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
        with ExitStack() as logs:
            async with AsyncExitStack() as cleanup:
                executor = Executor(
                    prefill_url,
                    decoders,
                    service.timeout_s,
                    transport,
                    p_name=p_name,
                )
                cleanup.push_async_callback(executor.aclose)

                log = DecisionLog(service.log_path, service.run_id, service.policy.name)
                logs.callback(log.close)
                service.start(executor, log)
                cleanup.push_async_callback(service.stop)

                monitor = asyncio.create_task(service.sample_load())
                try:
                    yield
                finally:
                    monitor.cancel()
                    with suppress(asyncio.CancelledError):
                        await monitor

            log.write(ProxyDrained())

    app = FastAPI(lifespan=lifespan)
    app.add_api_route("/v1/completions", service.complete, methods=["POST"], response_model=None)
    app.add_api_route("/v1/chat/completions", service.complete, methods=["POST"], response_model=None)
    app.add_api_route("/agentic/tool_call", service.tool_call, methods=["POST"])
    app.add_api_route("/agentic/session_end", service.end, methods=["POST"])

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


def main() -> None:
    """Start the HTTP proxy with the configured policy and workers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--policy", choices=POLICIES)
    parser.add_argument("--predictor", choices=sorted(PREDICTORS.keys()))
    parser.add_argument("--log")
    parser.add_argument("--run-id", default="local")
    parser.add_argument("--set", dest="overrides", action="append", default=[])

    args = parser.parse_args()

    overrides = list(args.overrides)
    if args.policy:
        overrides.append(f"proxy.policy={args.policy}")
    if args.predictor:
        overrides.append(f"predictor.name={args.predictor}")
    cfg = load_config(args.config, overrides)
    settings = cfg.get("proxy", {})
    uvicorn.run(
        create_app(cfg, args.log, args.run_id), host=settings.get("host", "127.0.0.1"), port=settings.get("port", 8000)
    )


if __name__ == "__main__":
    main()
