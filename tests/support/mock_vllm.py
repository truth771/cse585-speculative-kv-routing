"""Simulate the vLLM endpoints used by the proxy and replayer in local tests.

The mock accepts token-ID prompts at ``/v1/completions``. With ``return_token_ids``,
the first chunk echoes the prompt IDs. Output lengths are deterministic.
When usage is requested, ``prompt_tokens_details.cached_tokens`` reports hits
from a block-level prefix cache.

A producer returns its own ``kv_transfer_params`` on a request with
``do_remote_decode``. Its response includes ``do_remote_prefill`` and block IDs.
If the request carries the consumer's block IDs, the producer records a pull
for tokens missing locally when the count meets ``kv_recompute_threshold``.

A consumer records a pull from the producer on a request with
``do_remote_prefill``. In bidirectional mode, the final chunk carries the
consumer's connector parameters, including ``do_remote_decode``, expiry, and
optional ``remote_num_tokens``. Plain servers have no connector.

The mock rejects the top-level ``agentic`` field with HTTP 400. A shared
``MockFabric`` enforces the consumer handle lifetime and single use by request ID.
The mock does not validate transferred block contents or producer handles.
Tests must compare prompts separately from generated IDs, which depend only
on prompt length.

    python -m tests.support.mock_vllm --port 8100 --role producer --name P
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse

BLOCK = 16
# Bytes per transferred token reported in the mock NIXL byte counter.
MOCK_KV_BYTES = 1000


@dataclass
class _PrefillFault:
    """Inject one fault into the next matching P request.

    Attributes:
        predicate: Match on a request JSON object.
        status_code: Failure status to return, if set.
        gate: Test-controlled pause, if set.
    """

    predicate: Callable[[dict[str, Any]], bool]
    status_code: int | None = None
    gate: PrefillGate | None = None


@dataclass
class PrefillGate:
    """Pause one P request in a test running on the same event loop.

    Attributes:
        arrived: Signal set when the mock receives the matching request.
        release: Signal that allows the paused request to continue.
    """

    arrived: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)

    async def wait_for_arrival(self) -> None:
        """Wait up to two seconds for the matching request to reach P."""
        await asyncio.wait_for(self.arrived.wait(), timeout=2)


@dataclass
class MockFabric:
    """Track single-use D handles and ordered worker traffic.

    Attributes:
        handle_ttl_s: Lifetime of exported D handles.
        direct_returns_handle: Whether an inline D request may export a handle.
        cache_align_tokens: Full cache block size.
        clock: Monotonic time source, injectable for deterministic expiry.
        requests: Traffic across both workers in arrival order. Records
            gain cache, pull, and export details as the request progresses.
    """

    handle_ttl_s: float = 480
    direct_returns_handle: bool = False
    cache_align_tokens: int = BLOCK
    clock: Callable[[], float] = time.monotonic

    requests: list[dict[str, Any]] = field(default_factory=list)
    _handles: dict[str, tuple[float, dict[str, int]]] = field(default_factory=dict, init=False)
    _prefill_faults: list[_PrefillFault] = field(default_factory=list, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.cache_align_tokens < 1:
            raise ValueError("cache_align_tokens must be positive")

    def fail_next_prefill(self, predicate: Callable[[dict[str, Any]], bool], status_code: int = 500) -> None:
        """Return the given status for the next P request whose body matches."""
        with self._lock:
            self._prefill_faults.append(_PrefillFault(predicate, status_code=status_code))

    @contextmanager
    def gate_next_prefill(self, predicate: Callable[[dict[str, Any]], bool]) -> Generator[PrefillGate, None, None]:
        """Pause the next matching P request until released or the context exits."""
        gate = PrefillGate()

        fault = _PrefillFault(predicate, gate=gate)

        with self._lock:
            self._prefill_faults.append(fault)

        try:
            yield gate
        finally:
            with self._lock:
                if fault in self._prefill_faults:
                    self._prefill_faults.remove(fault)

            gate.release.set()

    async def prefill_fault(self, body: dict[str, Any]) -> int | None:
        """Apply and remove the first queued fault whose predicate matches."""
        with self._lock:
            for i, fault in enumerate(self._prefill_faults):
                if fault.predicate(body):
                    self._prefill_faults.pop(i)
                    break
            else:
                return None

        if fault.gate is not None:
            fault.gate.arrived.set()
            await fault.gate.release.wait()
        return fault.status_code

    def expire_handles(self) -> None:
        """Drop expired D handles and release their accounting entries."""
        with self._lock:
            self._expire_handles()

    def _expire_handles(self) -> None:
        now = self.clock()
        for request_id, (expiry, held) in list(self._handles.items()):
            if now >= expiry:
                del self._handles[request_id]
                held.pop(request_id, None)

    def issue_handle(self, request_id: str, held: dict[str, int], n_blocks: int) -> float:
        """Track an exported D lease and return its monotonic expiry."""
        with self._lock:
            self._expire_handles()
            expiry = self.clock() + self.handle_ttl_s
            held[request_id] = n_blocks
            self._handles[request_id] = (expiry, held)
            return expiry

    def consume_handle(self, request_id: str | None) -> bool:
        """Consume an unexpired handle once and report whether it existed."""
        with self._lock:
            self._expire_handles()
            if request_id is None or (entry := self._handles.pop(request_id, None)) is None:
                return False
            _, held = entry
            held.pop(request_id, None)
            return True


@dataclass
class MockState:
    """Hold one mock worker's configuration, cache, and request counters.

    Attributes:
        name: Worker label recorded in traffic.
        role: Producer, consumer, or plain.
        token_delay_s: Delay between generated tokens.
        cache_enabled: Whether the worker reuses blocks from previous requests.
        recompute_threshold: Minimum missing tokens for a physical KV pull.
        engine_id: Connector engine identifier.
        side_port: Connector side-channel port.
        requests: Requests received by this worker.
        block_hashes: Cached full-block hashes, including cache namespace.
        prefix_queries: Number of input tokens checked for prefix hits.
        prefix_hits: Number of cached input tokens reported.
        held: Connector request IDs mapped to the number of held blocks.
        sources: Prompt tokens by source, as ``vllm:prompt_tokens_by_source_total`` reports them.
        running: Requests currently being served.
        fabric: Shared lease state, if testing both workers together.
        report_decode_coverage: Include the optional token count in D's lease.
        omit_kv_export: Omit the worker's KV response field on matching requests.
        export_decode_handles: Allow D to return a reverse-transfer lease.
    """

    name: str
    role: str
    token_delay_s: float = 0.0
    cache_enabled: bool = True
    recompute_threshold: int = 64
    engine_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    side_port: int = 5600

    requests: list[dict[str, Any]] = field(default_factory=list)
    block_hashes: set[bytes] = field(default_factory=set)
    prefix_queries: int = 0
    prefix_hits: int = 0
    held: dict[str, int] = field(default_factory=dict)
    sources: dict[str, int] = field(
        default_factory=lambda: {"local_compute": 0, "local_cache_hit": 0, "external_kv_transfer": 0}
    )

    running: int = 0

    fabric: MockFabric | None = None
    report_decode_coverage: bool = True
    omit_kv_export: Callable[[dict[str, Any]], bool] | None = None
    export_decode_handles: bool = True

    @property
    def block_size(self) -> int:
        """Return the cache block size in tokens."""
        return self.fabric.cache_align_tokens if self.fabric is not None else BLOCK

    def cached_prefix(self, prompt: list[int], namespace: bytes = b"") -> int:
        """Count cached prefix tokens in the namespace, excluding the last token."""
        if not self.cache_enabled:
            return 0
        h = namespace
        hits = 0
        block = self.block_size
        # vLLM always computes at least the last prompt token.
        for i in range(max(0, len(prompt) - 1) // block):
            h = hashlib.blake2b(h + json.dumps(prompt[i * block : (i + 1) * block]).encode(), digest_size=16).digest()

            if h not in self.block_hashes:
                break
            hits += 1
        return hits * block

    def insert(self, tokens: list[int], namespace: bytes = b"") -> None:
        """Cache complete token blocks in the namespace when caching is enabled."""
        if not self.cache_enabled:
            return
        h = namespace
        block = self.block_size
        for i in range(len(tokens) // block):
            h = hashlib.blake2b(h + json.dumps(tokens[i * block : (i + 1) * block]).encode(), digest_size=16).digest()
            self.block_hashes.add(h)


def gen_tokens(prompt: list[int], n: int) -> list[int]:
    """Generate ``n`` deterministic token IDs using only the prompt length."""
    base = len(prompt)
    return [1000 + (base + i) % 5000 for i in range(n)]


def create_app(state: MockState) -> FastAPI:
    """Serve mock completion, health, and cache-metrics endpoints."""
    app = FastAPI()
    app.state.mock = state

    @app.get("/health")
    async def health() -> Response:
        return PlainTextResponse("")

    @app.get("/metrics")
    async def metrics() -> Response:
        if state.fabric is not None:
            state.fabric.expire_handles()

        lines = [
            f'vllm:prefix_cache_queries_total{{engine="0",model_name="qwen"}} {state.prefix_queries}',
            f'vllm:prefix_cache_hits_total{{engine="0",model_name="qwen"}} {state.prefix_hits}',
            f'vllm:request_success_total{{engine="0",finished_reason="length"}} {len(state.requests)}',
            f'vllm:kv_cache_usage_perc{{engine="0"}} {min(1.0, len(state.held) / 100):.3f}',
        ]

        lines.extend(
            [
                f'vllm:num_requests_running{{engine="0"}} {state.running}',
                'vllm:num_requests_waiting{engine="0"} 0',
                'vllm:num_preemptions_total{engine="0"} 0',
                'vllm:nixl_bytes_transferred_sum{engine="0"} '
                f"{state.sources['external_kv_transfer'] * MOCK_KV_BYTES}",
                f'vllm:nixl_xfer_time_seconds_sum{{engine="0"}} {state.sources["external_kv_transfer"] * 1e-6}',
            ]
        )

        lines.extend(
            ['vllm:nixl_num_failed_transfers_total{engine="0"} 0', 'vllm:nixl_num_kv_expired_reqs_total{engine="0"} 0']
        )

        lines += [
            f'vllm:prompt_tokens_by_source_total{{engine="0",source="{source}"}} {count}'
            for source, count in state.sources.items()
        ]
        return PlainTextResponse("\n".join(lines) + "\n")

    @app.post("/reset_prefix_cache")
    async def reset() -> Response:
        state.block_hashes.clear()
        return JSONResponse({"success": True})

    @app.post("/v1/completions")
    async def completions(request: Request) -> Response:
        body = await request.json()
        if "agentic" in body:
            return JSONResponse({"error": "unknown field 'agentic' (proxy must strip it)"}, status_code=400)

        prompt = body.get("prompt")
        if not isinstance(prompt, list) or not all(isinstance(t, int) for t in prompt):
            return JSONResponse({"error": "mock only supports token-ID prompts"}, status_code=400)

        max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 16)
        kv_in = body.get("kv_transfer_params")
        req_id = request.headers.get("x-request-id") or uuid.uuid4().hex

        rec: dict[str, Any] = {
            "t": time.time(),
            "request_id": req_id,
            "prompt": list(prompt),
            "prompt_len": len(prompt),
            "instance": state.name,
            "endpoint": request.url.path,
            "body": body,
            "max_tokens": max_tokens,
            "stream": bool(body.get("stream")),
            "kv_in": kv_in,
            "kv_out": None,
            "cached": None,
            "pulled_from": None,
            "pulled_tokens": 0,
            "pull_skipped": False,
        }

        state.requests.append(rec)

        fabric = state.fabric
        if fabric is not None:
            fabric.requests.append(rec)
            if state.role == "producer" and (failure := await fabric.prefill_fault(body)) is not None:
                return JSONResponse({"error": "injected prefill failure"}, status_code=failure)

        namespace = json.dumps([body.get("model"), body.get("cache_salt")]).encode()
        cached = state.cached_prefix(prompt, namespace)
        rec["cached"] = cached
        state.prefix_queries += len(prompt)
        state.prefix_hits += cached

        block = state.block_size

        kv_out: dict[str, Any] | None = None

        remote_decode = state.role == "producer" and kv_in and kv_in.get("do_remote_decode")

        omit_export = bool(state.omit_kv_export and state.omit_kv_export(body))

        if remote_decode:
            if kv_in.get("remote_block_ids"):
                if fabric is not None and not fabric.consume_handle(kv_in.get("remote_request_id")):
                    return JSONResponse({"error": "unknown, expired or consumed decode handle"}, status_code=500)

                remote = min(int(kv_in.get("remote_num_tokens") or 0), len(prompt)) - cached

                if remote > 0 and remote >= state.recompute_threshold:
                    rec["pulled_from"] = kv_in.get("remote_engine_id")

                    rec["pulled_tokens"] = remote
                else:
                    rec["pull_skipped"] = True

        if remote_decode and not omit_export:
            n_blocks = (len(prompt) + block - 1) // block
            state.held[req_id] = n_blocks

            kv_out = {
                "do_remote_prefill": True,
                "do_remote_decode": False,
                "remote_block_ids": [list(range(n_blocks))],
                "remote_engine_id": state.engine_id,
                "remote_request_id": req_id,
                "remote_host": "localhost",
                "remote_port": state.side_port,
                "remote_num_tokens": len(prompt),
                "tp_size": 1,
            }

            rec["kv_out"] = kv_out

        if state.role == "consumer" and kv_in and kv_in.get("do_remote_prefill"):
            rec["pulled_from"] = kv_in.get("remote_engine_id")
            rec["pulled_tokens"] = len(prompt) - cached

        local_hit = min(cached, len(prompt))
        state.sources["local_cache_hit"] += local_hit
        state.sources["external_kv_transfer"] += rec["pulled_tokens"]
        state.sources["local_compute"] += max(0, len(prompt) - local_hit - rec["pulled_tokens"])

        out = gen_tokens(prompt, max_tokens)
        exports = (
            state.role == "consumer"
            and state.export_decode_handles
            and not omit_export
            and (bool(kv_in) or (fabric is not None and fabric.direct_returns_handle))
        )

        def publish_decode_handle() -> dict[str, Any]:
            n_blocks = (len(prompt) + len(out) + block - 1) // block
            if fabric is not None:
                expiry = fabric.issue_handle(req_id, state.held, n_blocks)
            else:
                expiry = time.monotonic() + 480
                state.held[req_id] = n_blocks

            # NIXL classifies the request as P if this input flag is set.
            as_prefill = bool(kv_in and kv_in.get("do_remote_decode"))

            lease = {
                "do_remote_prefill": as_prefill,
                "do_remote_decode": not as_prefill,
                "remote_block_ids": [list(range(n_blocks))],
                "remote_engine_id": state.engine_id,
                "remote_request_id": req_id,
                "remote_host": "localhost",
                "remote_port": state.side_port,
                "remote_blocks_expiry_time": expiry,
                "tp_size": 1,
            }

            if state.report_decode_coverage:
                lease["remote_num_tokens"] = len(prompt) + len(out) - 1
            rec["kv_out"] = lease
            return lease

        usage = {
            "prompt_tokens": len(prompt),
            "completion_tokens": len(out),
            "total_tokens": len(prompt) + len(out),
            "prompt_tokens_details": {"cached_tokens": cached + rec["pulled_tokens"]},
        }
        rid = f"cmpl-{req_id}"

        if not body.get("stream"):
            state.insert(prompt + out[:-1], namespace)
            if exports:
                kv_out = publish_decode_handle()

            return JSONResponse(
                {
                    "id": rid,
                    "object": "text_completion",
                    "model": body.get("model"),
                    "choices": [{"index": 0, "text": "x" * len(out), "token_ids": out, "finish_reason": "length"}],
                    "usage": usage,
                    **({} if omit_export else {"kv_transfer_params": kv_out}),
                }
            )

        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        echo_prompt = bool(body.get("return_token_ids"))

        async def stream() -> AsyncIterator[str]:
            state.running += 1
            try:
                async for line in _chunks():
                    yield line
            finally:
                state.running -= 1

        async def _chunks() -> AsyncIterator[str]:
            for i, tid in enumerate(out):
                if state.token_delay_s:
                    await asyncio.sleep(state.token_delay_s)
                last = i == len(out) - 1

                choice: dict[str, Any] = {
                    "index": 0,
                    "text": "x",
                    "finish_reason": "length" if last else None,
                }

                if echo_prompt:
                    choice["token_ids"] = [tid]
                    if i == 0:
                        choice["prompt_token_ids"] = list(prompt)

                chunk: dict[str, Any] = {
                    "id": rid,
                    "object": "text_completion",
                    "created": 1,
                    "model": body.get("model"),
                    "choices": [choice],
                }

                if last and exports:
                    chunk["kv_transfer_params"] = publish_decode_handle()

                if last:
                    state.insert(prompt + out[:-1], namespace)

                yield f"data: {json.dumps(chunk, separators=(',', ':'))}\n\n"

            if include_usage:
                yield f"data: {json.dumps({'id': rid, 'choices': [], 'usage': usage}, separators=(',', ':'))}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app


def main() -> None:
    """Run one mock worker with the requested connector role."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--role", choices=["producer", "consumer", "plain"], default="plain")
    p.add_argument("--name", default="mock")
    p.add_argument("--token-delay", type=float, default=0.002)

    p.add_argument("--no-decode-handles", action="store_true")

    args = p.parse_args()

    uvicorn.run(
        create_app(MockState(args.name, args.role, args.token_delay, export_decode_handles=not args.no_decode_handles)),
        host=args.host,
        port=args.port,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
