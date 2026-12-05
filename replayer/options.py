"""Resolve the configuration shared by offline planning and live replay.

Loading options resolves paths and server URLs without starting a client or
contacting a server.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, isfinite
from pathlib import Path
from typing import Any

from common.config import deployment_instances, instance_url, proxy_url, resolve_path


@dataclass
class ReplayOptions:
    """Hold the resolved settings for one replay run.

    Attributes:
        sessions_file: Input session JSONL.
        target: Deployment target, either proxy or vLLM.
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
        policy_label: Routing policy label recorded with the replay.
        run_id: Identifier for the replay run.
        metrics_servers: Server base URLs keyed by deployment instance.
        decode_workers: Instance names for background load and capacity checks.
        duration_s: Optional wall-clock limit for an open-loop replay.
        load_check_s: Optional elapsed time for the early P/D load checkpoint.
        load_target_b: Optional target D load at the checkpoint.
        background_target_b: Target occupancy per decoder for the scheduled background taper.
        background_decodes_by_minute: Fixed background stream totals per minute across all decoders.
        measurement_window_s: Optional scoring bounds relative to the start of replay.
        preroll_s: Initial arrivals that contribute load but are excluded from paired scoring.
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
    policy_label: str
    run_id: str

    metrics_servers: dict[str, str] = field(default_factory=dict)
    decode_workers: tuple[str, ...] = ()

    duration_s: float | None = None
    load_check_s: float | None = None
    load_target_b: float | None = None
    background_target_b: int = 0
    background_decodes_by_minute: tuple[int, ...] = ()
    measurement_window_s: tuple[float, float] | None = None
    preroll_s: float = 0

    @classmethod
    def from_config(cls, cfg: dict[str, Any], run_id: str) -> ReplayOptions:
        """Resolve replay settings from the merged project configuration."""
        r = cfg["replay"]
        target = r.get("target", "proxy")
        target_url = r.get("target_url") or default_target_url(cfg, target)
        sessions_file = resolve_path(r.get("sessions_file"))
        if sessions_file is None:
            raise ValueError("replay.sessions_file is not set (use --sessions or --set replay.sessions_file=...)")

        mode = r.get("mode", "open")
        duration = r.get("duration_s")
        if duration is not None and (
            isinstance(duration, bool)
            or not isinstance(duration, (int, float))
            or not isfinite(duration)
            or duration <= 0
        ):
            raise ValueError("replay.duration_s must be a positive finite number")
        if duration is not None and mode != "open":
            raise ValueError("replay.duration_s requires open-loop replay")

        load_check = r.get("load_check_s")
        target_b = r.get("load_target_b")
        if load_check is not None and (
            isinstance(load_check, bool)
            or not isinstance(load_check, (int, float))
            or duration is None
            or not 0 < load_check < duration
            or target != "proxy"
        ):
            raise ValueError("replay.load_check_s requires a proxy replay and must be between zero and duration_s")
        if target_b is not None and (
            isinstance(target_b, bool)
            or not isinstance(target_b, (int, float))
            or not isfinite(target_b)
            or target_b <= 0
            or load_check is None
        ):
            raise ValueError("replay.load_target_b must be positive and requires load_check_s")

        background = r.get("background_target_b", 0)
        schedule = r.get("background_decodes_by_minute")
        window = r.get("measurement_window_s")
        preroll = r.get("preroll_s", 0)
        servers = metrics_servers(cfg)
        decoders = (
            tuple(name for name, inst in deployment_instances(cfg).items() if inst.get("kv_role") == "kv_consumer")
            if servers
            else ()
        )

        if type(background) is not int or background < 0:
            raise ValueError("replay.background_target_b must be a nonnegative integer")
        if (background or schedule is not None) and (
            target != "proxy" or not decoders or duration is None or mode != "open"
        ):
            raise ValueError("background decodes require a timed open-loop P/D proxy replay")
        if schedule is not None and (
            background
            or not isinstance(schedule, list)
            or duration is None
            or len(schedule) != ceil(duration / 60)
            or any(type(count) is not int or count < 0 for count in schedule)
        ):
            raise ValueError("replay.background_decodes_by_minute must give one nonnegative count per minute")

        if window is not None and (
            not isinstance(window, list)
            or len(window) != 2
            or duration is None
            or any(isinstance(bound, bool) or not isinstance(bound, (int, float)) for bound in window)
            or not 0 <= window[0] < window[1] <= duration
        ):
            raise ValueError("replay.measurement_window_s must give increasing bounds within the replay")
        if (
            isinstance(preroll, bool)
            or not isinstance(preroll, (int, float))
            or not isfinite(preroll)
            or preroll < 0
            or (preroll > 0 and (window is None or preroll > window[0]))
        ):
            raise ValueError("replay.preroll_s must be nonnegative and end by the explicit scoring window")

        return cls(
            sessions_file=sessions_file,
            target=target,
            target_url=target_url.rstrip("/"),
            served_model=cfg["model"]["served_name"],
            tokenizer=cfg["model"].get("tokenizer") or cfg["model"]["name"],
            max_model_len=int(cfg["model"]["max_model_len"]),
            margin_tokens=int(r.get("margin_tokens", 512)),
            mode=mode,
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
            policy_label=(cfg.get("proxy", {}).get("policy") if target == "proxy" else "direct") or "unknown",
            run_id=run_id,
            metrics_servers=servers,
            decode_workers=decoders,
            duration_s=duration,
            load_check_s=load_check,
            load_target_b=target_b,
            background_target_b=background,
            background_decodes_by_minute=tuple(schedule or ()),
            measurement_window_s=(window[0], window[1]) if window is not None else None,
            preroll_s=preroll,
        )


def metrics_servers(cfg: dict[str, Any]) -> dict[str, str]:
    """Return metrics endpoints by instance, or an empty mapping without a deployment."""
    try:
        return {name: instance_url(cfg, inst) for name, inst in deployment_instances(cfg).items()}
    except KeyError:
        return {}


def default_target_url(cfg: dict[str, Any], target: str) -> str:
    """Return the proxy or single vLLM instance URL for the configured target."""
    if target == "proxy":
        return proxy_url(cfg)
    if target == "vllm":
        insts = deployment_instances(cfg)
        if len(insts) != 1:
            raise ValueError("replay.target=vllm needs a single-instance deployment (or set replay.target_url)")
        return instance_url(cfg, next(iter(insts.values())))

    raise ValueError(f"unknown replay.target {target!r}")
