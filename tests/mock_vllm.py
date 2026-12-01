"""Mock vLLM server for laptop tests and smoke runs (no GPU).

Imitates what the replayer and router rely on in vLLM 0.34's /v1/completions:
token-ID prompts, streaming with ``return_token_ids`` (prompt IDs echoed in the
first chunk), ``ignore_eos`` lengths, ``include_usage`` with
``prompt_tokens_details.cached_tokens`` from a block-level prefix cache, and
the NixlConnector kv_transfer_params handshake:

    role=producer (P): a request with do_remote_decode returns P's params
        (do_remote_prefill=True, remote_block_ids, ...). If the request also
        carries D's remote_block_ids, P "pulls" the tokens it lacks locally
        (recorded), unless that count is below kv_recompute_threshold: then
        it skips the pull and only notifies D (the router's release request
        uses this path with a 1-token prompt).
    role=consumer (D): a request with do_remote_prefill pulls from P
        (recorded); in bidirectional mode the final stream chunk carries D's
        params (do_remote_decode=True, remote_num_tokens, expiry).
    role=plain: no connector.

It rejects any unknown top-level field named "agentic" (HTTP 400), so a
router that forgets to strip metadata fails the tests.

    python -m tests.mock_vllm --port 8100 --role producer --name P
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse

BLOCK = 16


@dataclass
class MockState:
    name: str
    role: str  # producer | consumer | plain
    token_delay_s: float = 0.0
    cache_enabled: bool = True  # False: a cold prefix cache (nothing is ever reused)
    recompute_threshold: int = 64
    engine_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    side_port: int = 5600
    requests: list[dict[str, Any]] = field(default_factory=list)
    block_hashes: set[bytes] = field(default_factory=set)
    prefix_queries: int = 0
    prefix_hits: int = 0
    held: dict[str, int] = field(default_factory=dict)  # request id -> blocks held for a remote pull
    released: list[str] = field(default_factory=list)

    def cached_prefix(self, prompt: list[int]) -> int:
        if not self.cache_enabled:
            return 0
        h = b""
        hits = 0
        for i in range(len(prompt) // BLOCK):
            h = hashlib.blake2b(h + json.dumps(prompt[i * BLOCK:(i + 1) * BLOCK]).encode(), digest_size=16).digest()
            if h not in self.block_hashes:
                break
            hits += 1
        # vLLM always computes at least the last prompt token.
        return min(hits * BLOCK, max(0, len(prompt) - 1))

    def insert(self, tokens: list[int]) -> None:
        if not self.cache_enabled:
            return
        h = b""
        for i in range(len(tokens) // BLOCK):
            h = hashlib.blake2b(h + json.dumps(tokens[i * BLOCK:(i + 1) * BLOCK]).encode(), digest_size=16).digest()
            self.block_hashes.add(h)


def gen_tokens(prompt: list[int], n: int) -> list[int]:
    base = len(prompt)
    return [1000 + (base + i) % 5000 for i in range(n)]


def create_app(state: MockState) -> FastAPI:
    app = FastAPI()
    app.state.mock = state

    @app.get("/health")
    async def health() -> Response:
        return PlainTextResponse("")

    @app.get("/metrics")
    async def metrics() -> Response:
        lines = [
            f'vllm:prefix_cache_queries_total{{engine="0",model_name="qwen"}} {state.prefix_queries}',
            f'vllm:prefix_cache_hits_total{{engine="0",model_name="qwen"}} {state.prefix_hits}',
            f'vllm:request_success_total{{engine="0",finished_reason="length"}} {len(state.requests)}',
            f'vllm:kv_cache_usage_perc{{engine="0"}} {min(1.0, len(state.held) / 100):.3f}',
            f'vllm:num_requests_running{{engine="0"}} 0',
            f'vllm:num_requests_waiting{{engine="0"}} 0',
        ]
        return PlainTextResponse("\n".join(lines) + "\n")

    @app.post("/reset_prefix_cache")
    async def reset() -> Response:
        state.block_hashes.clear()
        return PlainTextResponse("")

    @app.post("/v1/completions")
    async def completions(request: Request) -> Response:
        body = await request.json()
        if "agentic" in body:
            return JSONResponse({"error": "unknown field 'agentic' (router must strip it)"}, status_code=400)
        prompt = body.get("prompt")
        if not isinstance(prompt, list) or not all(isinstance(t, int) for t in prompt):
            return JSONResponse({"error": "mock only supports token-ID prompts"}, status_code=400)
        max_tokens = int(body.get("max_tokens") or 16)
        kv_in = body.get("kv_transfer_params")
        req_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        cached = state.cached_prefix(prompt)
        state.prefix_queries += len(prompt)
        state.prefix_hits += cached
        rec: dict[str, Any] = {
            "t": time.time(), "request_id": req_id, "prompt": list(prompt), "prompt_len": len(prompt),
            "max_tokens": max_tokens, "stream": bool(body.get("stream")), "kv_in": kv_in, "cached": cached,
            "pulled_from": None, "pulled_tokens": 0, "pull_skipped": False,
        }
        kv_out: dict[str, Any] | None = None
        if state.role == "producer" and kv_in and kv_in.get("do_remote_decode"):
            if kv_in.get("remote_block_ids"):
                remote = min(int(kv_in.get("remote_num_tokens") or 0), len(prompt)) - cached
                if remote > 0 and remote >= state.recompute_threshold:
                    rec["pulled_from"] = kv_in.get("remote_engine_id")
                    rec["pulled_tokens"] = remote
                else:
                    # Fewer remote tokens than kv_recompute_threshold: no pull,
                    # P recomputes them and just notifies D to free its blocks.
                    rec["pull_skipped"] = True
            n_blocks = (len(prompt) + BLOCK - 1) // BLOCK
            state.held[req_id] = n_blocks
            kv_out = {
                "do_remote_prefill": True, "do_remote_decode": False,
                "remote_block_ids": [list(range(n_blocks))], "remote_engine_id": state.engine_id,
                "remote_request_id": req_id, "remote_host": "localhost", "remote_port": state.side_port,
                "remote_num_tokens": len(prompt), "tp_size": 1,
            }
        if state.role == "consumer" and kv_in and kv_in.get("do_remote_prefill"):
            rec["pulled_from"] = kv_in.get("remote_engine_id")
            rec["pulled_tokens"] = len(prompt) - cached
        state.requests.append(rec)

        out = gen_tokens(prompt, max_tokens)
        state.insert(prompt + out[:-1])
        if state.role == "consumer" and kv_in:
            n_blocks = (len(prompt) + len(out) + BLOCK - 1) // BLOCK
            state.held[req_id] = n_blocks
            kv_out = {
                "do_remote_prefill": False, "do_remote_decode": True,
                "remote_block_ids": [list(range(n_blocks))], "remote_engine_id": state.engine_id,
                "remote_request_id": req_id, "remote_host": "localhost", "remote_port": state.side_port,
                "remote_num_tokens": len(prompt) + len(out) - 1, "remote_blocks_expiry_time": time.monotonic() + 480,
                "tp_size": 1,
            }
        usage = {"prompt_tokens": len(prompt), "completion_tokens": len(out), "total_tokens": len(prompt) + len(out),
                 "prompt_tokens_details": {"cached_tokens": cached}}
        rid = f"cmpl-{req_id}"
        if not body.get("stream"):
            return JSONResponse({
                "id": rid, "object": "text_completion", "model": body.get("model"),
                "choices": [{"index": 0, "text": "x" * len(out), "token_ids": out, "finish_reason": "length"}],
                "usage": usage, "kv_transfer_params": kv_out,
            })

        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        echo_prompt = bool(body.get("return_token_ids"))

        async def stream():
            for i, tid in enumerate(out):
                if state.token_delay_s:
                    await asyncio.sleep(state.token_delay_s)
                last = i == len(out) - 1
                choice: dict[str, Any] = {"index": 0, "text": "x", "token_ids": [tid], "finish_reason": "length" if last else None}
                if i == 0 and echo_prompt:
                    choice["prompt_token_ids"] = list(prompt)
                chunk: dict[str, Any] = {"id": rid, "object": "text_completion", "model": body.get("model"), "choices": [choice]}
                if last and kv_out:
                    chunk["kv_transfer_params"] = kv_out
                yield f"data: {json.dumps(chunk, separators=(',', ':'))}\n\n"
            if include_usage:
                yield f"data: {json.dumps({'id': rid, 'choices': [], 'usage': usage}, separators=(',', ':'))}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--role", choices=["producer", "consumer", "plain"], default="plain")
    p.add_argument("--name", default="mock")
    p.add_argument("--token-delay", type=float, default=0.002)
    args = p.parse_args()
    import uvicorn

    uvicorn.run(create_app(MockState(args.name, args.role, args.token_delay)), host=args.host, port=args.port,
                log_level="warning")


if __name__ == "__main__":
    main()
