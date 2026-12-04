"""Resolve the configuration shared by offline planning and live replay.

Loading options resolves paths and server URLs without starting a client or
contacting a server.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from common.config import deployment_instances, instance_url, resolve_path, router_url


@dataclass
class ReplayOptions:
    """Hold the resolved settings for one replay run.

    Attributes:
        sessions_file: Input session JSONL.
        target: Deployment target, either router or vLLM.
        target_url: Base URL for generation requests.
        served_model: Model name in generation requests.
        tokenizer: Model repository or local tokenizer directory.
        max_model_len: Model context limit in tokens.
        margin_tokens: Tokens reserved below the context limit.
        mode: Open-loop or closed-loop arrivals.
        rate: Open-loop session arrivals per second.
        concurrency: Number of concurrent closed-loop sessions.
        num_sessions: Number of plans requested, or None to use all eligible sessions.
        max_in_flight: Open-loop concurrency limit, or None for no limit.
        latency_scale: Multiplier applied to planned waits at replay time.
        seed: Seed for session order, arrivals, and generation.
        filler_seed: Seed for synthetic observation tokens.
        filler_corpus: Optional corpus for synthetic observation text.
        temperature: Sampling temperature for generation.
        allow_repeat: Whether planning may reuse sessions.
        ignore_eos: Whether generation ignores the end-of-sequence token.
        log_token_ids: Whether to include token IDs in request logs.
        request_timeout_s: HTTP request timeout in seconds.
        latency_model: Path to the tool latency configuration.
        policy_label: Routing policy label recorded with the replay.
        run_id: Identifier for the replay run.
        metrics_servers: Server base URLs keyed by deployment instance.
    """

    sessions_file: Path
    target: str
    target_url: str
    served_model: str
    tokenizer: str
    max_model_len: int
    margin_tokens: int
    mode: str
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
    def from_config(cls, cfg: dict[str, Any], run_id: str) -> ReplayOptions:
        """Resolve replay settings from the merged project configuration."""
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
    """Return metrics endpoints by instance, or an empty mapping without a deployment."""
    try:
        return {name: instance_url(cfg, inst) for name, inst in deployment_instances(cfg).items()}
    except KeyError:
        return {}


def default_target_url(cfg: dict[str, Any], target: str) -> str:
    """Return the proxy or single vLLM instance URL for the configured target."""
    if target == "router":
        return router_url(cfg)
    if target == "vllm":
        insts = deployment_instances(cfg)
        if len(insts) != 1:
            raise ValueError("replay.target=vllm needs a single-instance deployment (or set replay.target_url)")
        return instance_url(cfg, next(iter(insts.values())))

    raise ValueError(f"unknown replay.target {target!r}")
