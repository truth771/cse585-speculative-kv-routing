"""Translate a run configuration and a calibration into simulator settings.

This module is the simulator's validation boundary. It accepts the same
configuration as ``deploy.run`` plus an optional ``sim`` section, fills the
section from ``sim/defaults.yaml``, and rejects features the simulator does
not model. Everything downstream can rely on ``SimSettings``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any

from vidur import ClusterConfig, LinkConfig, ModelConfig, ReplicaConfig, RooflineConfig, SchedulingPolicy

from common.config import (
    deep_merge,
    deployment_instances,
    instance_serve_args,
    load_config,
    load_yaml,
    resolve_path,
)
from proxy.policies import COST_POLICIES, POLICIES, STAGING_POLICIES

DEFAULTS = Path(__file__).with_name("defaults.yaml")


@dataclass(frozen=True)
class StagingSettings:
    """Mirror the proxy's warm-up settings.

    Attributes:
        mode: Requested warm-up mechanism; always ``recompute`` without D handles.
        p_inflight_cap: Maximum outstanding P requests when a warm-up is admitted.
        warmup_priority: P scheduling priority of warm-ups.
        warmup_overhead_s: Delay added to the prediction time in the staging decision.
        preempt_on_p_arrival: Cancel running warm-ups when a real request goes to P.
        preserve_reactive_routing: Keep the unstaged offload cutoff for staged resumes.
    """

    mode: str
    p_inflight_cap: int
    warmup_priority: int
    warmup_overhead_s: float
    preempt_on_p_arrival: bool
    preserve_reactive_routing: bool


@dataclass(frozen=True)
class SimSettings:
    """Hold everything a simulated run needs besides the session plans.

    Attributes:
        cfg: Resolved configuration, including the merged ``sim`` section.
        cluster: Engine description of the workers and the links from each prefill worker to each decoder.
        prefills: Prefill worker names in deployment order. Live P/D has one; the simulator allows several.
        decoders: Decode worker names in deployment order.
        policy: Proxy policy name.
        thresholds_file: Routing table, for threshold-based policies.
        staging: Warm-up settings, for staging policies.
        theta_r_tokens: Worker recompute cutoff, which the table must match.
        request_overhead_s: Fixed delay before a worker schedules a request.
        request_overhead_s_per_token: Additional delay per prompt token.
        round_trip_s: Extra proxy time between P's response and D's request.
        load_log_s: Interval of the proxy's load records.
        poll_s: Interval of worker gauge samples.
        placement: Decoder and prefill worker per session, replayed from an earlier run (``sim.placement_from``).
            Sessions it does not name get the least-loaded workers, as in the live proxy.
    """

    cfg: dict[str, Any]
    cluster: ClusterConfig
    prefills: tuple[str, ...]
    decoders: tuple[str, ...]
    policy: str
    thresholds_file: Path | None
    staging: StagingSettings | None
    theta_r_tokens: int

    request_overhead_s: float
    request_overhead_s_per_token: float
    round_trip_s: float
    load_log_s: float
    poll_s: float
    placement: dict[str, tuple[str, str]] | None = None


def load_run_config(
    path: str | Path | None = None, overrides: list[str] | None = None, env: str | None = None
) -> dict[str, Any]:
    """Load a run configuration with the simulator defaults underneath it.

    Args:
        path: Path passed to load configuration.
        overrides: Overrides passed to load configuration.
        env: Environment passed to load configuration.

    Returns:
        The deep merge.
    """
    cfg = load_config(path, overrides, env)
    return deep_merge(load_yaml(DEFAULTS), cfg)


def _number(value: Any, key: str, *, positive: bool = False) -> float:
    """Compute the number.

    Args:
        value: Value used by this function.
        key: Key text.
        positive: When true, reject the input.

    Returns:
        The number.

    Raises:
        ValueError: Must be a nonnegative finite number.
    """
    if isinstance(value, bool) or not isinstance(value, int | float) or not isfinite(value) or value < 0:
        raise ValueError(f"{key} must be a nonnegative finite number")
    if positive and value == 0:
        raise ValueError(f"{key} must be positive")
    return float(value)


def _reject_unsupported(cfg: dict[str, Any]) -> None:
    """Reject invalid reject unsupported.

    Args:
        cfg: Configuration used by this function.

    Raises:
        ValueError: The simulator does not model:.
    """
    kv = ((cfg.get("vllm") or {}).get("kv_transfer") or {}).get("kv_connector_extra_config") or {}
    proxy = cfg.get("proxy") or {}
    replay = cfg.get("replay") or {}

    unsupported = {
        "deployment other than pd": cfg.get("deployment") != "pd",
        "vllm.kv_transfer.kv_connector_extra_config.bidirectional_kv_xfer": kv.get("bidirectional_kv_xfer") is True,
        "proxy.admission": proxy.get("admission") is not None,
        "proxy.inline_d_handles": bool(proxy.get("inline_d_handles")),
        "replay.mode other than open": replay.get("mode", "open") != "open",
    }

    unsupported.update(
        {
            "replay.target other than proxy": replay.get("target", "proxy") != "proxy",
            "replay.duration_s unset": replay.get("duration_s") is None,
            "replay.load_check_s": replay.get("load_check_s") is not None,
            "replay.background_target_b": bool(replay.get("background_target_b")),
        }
    )

    unsupported.update({"replay.background_decodes_by_minute": replay.get("background_decodes_by_minute") is not None})

    if found := [name for name, present in unsupported.items() if present]:
        raise ValueError(f"the simulator does not model: {', '.join(found)}")


def _pd_workers(instances: dict[str, dict[str, Any]]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    # Like common.config.pd_worker_names, but the simulator allows more than one prefill worker.
    """Compute the pd workers.

    Args:
        instances: Instances used by this function.

    Returns:
        The prefills and the decoders.

    Raises:
        ValueError: P/D requires at least one kv_producer, at least one kv_consumer and no other
            workers.
    """
    prefills = tuple(name for name, inst in instances.items() if inst.get("kv_role") == "kv_producer")
    decoders = tuple(name for name, inst in instances.items() if inst.get("kv_role") == "kv_consumer")
    if not prefills or not decoders or len(prefills) + len(decoders) != len(instances):
        raise ValueError("P/D requires at least one kv_producer, at least one kv_consumer and no other workers")
    return prefills, decoders


def _calibration(sim: dict[str, Any]) -> dict[str, Any]:
    """Compute the calibration.

    Args:
        sim: Sim used by this function.

    Returns:
        The parameters.

    Raises:
        ValueError: Sim.calibration must name a calibration JSON file:.
    """
    path = resolve_path(sim.get("calibration"))
    if path is None or not path.is_file():
        raise ValueError(f"sim.calibration must name a calibration JSON file: {path}")
    params = json.loads(path.read_text()).get("parameters")
    if not isinstance(params, dict) or not isinstance(params.get("model"), dict):
        raise ValueError(f"{path} has no parameters.model mapping")
    return params


def _kv_capacity(sim: dict[str, Any], name: str) -> int:
    """Compute the kv capacity.

    Args:
        sim: Sim used by this function.
        name: Name text.

    Returns:
        The kv capacity.

    Raises:
        ValueError: Sim.kv_capacity_tokens needs a positive integer for or a default.
    """
    capacities = sim.get("kv_capacity_tokens") or {}
    value = capacities.get(name, capacities.get("default"))
    if type(value) is not int or value <= 0:
        raise ValueError(f"sim.kv_capacity_tokens needs a positive integer for {name} or a default")
    return value


def _placement(
    sim: dict[str, Any], prefills: tuple[str, ...], decoders: tuple[str, ...]
) -> dict[str, tuple[str, str]] | None:
    """Read each session's workers from the first request of each session in an earlier run's decision log.

    Replaying another policy's placement removes placement differences from a paired comparison. Least-loaded
    placement depends on when sessions grow, which staging shifts.

    Args:
        sim: Sim used by this function.
        prefills: Prefills used by this function.
        decoders: Decoders used by this function.

    Returns:
        The placement, or nothing when it is absent.

    Raises:
        ValueError: Sim.placement_from must name a run directory with proxy.jsonl:.
    """
    run = resolve_path(sim.get("placement_from"))
    if run is None:
        return None
    log = run / "proxy.jsonl"
    if not log.is_file():
        raise ValueError(f"sim.placement_from must name a run directory with proxy.jsonl: {run}")

    placement: dict[str, tuple[str, str]] = {}
    with log.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            if record["event"] != "request" or record["request_kind"] != "initial" or record["session_id"] in placement:
                continue
            prefill = next(phase["instance"] for phase in record["phases"] if phase["role"] == "prefill")
            placement[record["session_id"]] = (record["decode_worker"], prefill)

    workers = {worker for pair in placement.values() for worker in pair}
    if unknown := workers - set(prefills) - set(decoders):
        raise ValueError(f"sim.placement_from names workers this deployment lacks: {sorted(unknown)}")
    return placement


def _staging(cfg: dict[str, Any], policy: str) -> StagingSettings | None:
    """Compute the staging.

    Args:
        cfg: Configuration used by this function.
        policy: Policy text.

    Returns:
        The Staging Settings, or nothing when it is absent.

    Raises:
        ValueError: Staging.mode must be pull or recompute.
    """
    if policy not in STAGING_POLICIES:
        return None

    raw = cfg.get("staging") or {}

    cap = raw.get("p_inflight_cap")

    priority = raw.get("warmup_priority", 0)

    if raw.get("mode") not in ("pull", "recompute"):
        raise ValueError("staging.mode must be pull or recompute")

    if type(cap) is not int or cap <= 0:
        raise ValueError("staging.p_inflight_cap must be a positive integer")

    if type(priority) is not int or priority < 0:
        raise ValueError("staging.warmup_priority must be a nonnegative integer")

    # Without D handles a warm-up can only recompute, as in the live proxy.
    return StagingSettings(
        mode="recompute",
        p_inflight_cap=cap,
        warmup_priority=priority,
        warmup_overhead_s=_number(raw.get("warmup_overhead_s", 0.0), "staging.warmup_overhead_s"),
        preempt_on_p_arrival=bool(raw.get("preempt_on_p_arrival", False)),
        preserve_reactive_routing=bool(raw.get("preserve_reactive_routing", False)),
    )


def build_settings(cfg: dict[str, Any]) -> SimSettings:
    """Validate a merged configuration and derive the simulator's settings.

    Args:
        cfg: Result of ``load_run_config``.

    Returns:
        Settings for one simulated run.

    Raises:
        ValueError: If the configuration uses an unsupported feature or a setting is invalid.
    """
    _reject_unsupported(cfg)
    sim = cfg["sim"]
    params = _calibration(sim)
    shape = params["model"]

    policy = (cfg.get("proxy") or {}).get("policy", "upstream_offload")
    if policy not in POLICIES:
        raise ValueError(f"unknown policy: {policy}")
    thresholds = resolve_path((cfg.get("cost") or {}).get("thresholds_file")) if policy in COST_POLICIES else None
    if policy in COST_POLICIES and (thresholds is None or not thresholds.is_file()):
        raise ValueError(f"{policy} requires a thresholds file: {thresholds}")

    instances = deployment_instances(cfg)
    prefills, decoders = _pd_workers(instances)
    block_size = (cfg.get("vllm") or {}).get("serve_args", {}).get("block-size", 16)
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("vllm.serve_args.block-size must be a positive integer")

    overheads = {
        **dict.fromkeys(prefills, sim.get("prefill_overhead_s")),
        **dict.fromkeys(decoders, sim.get("decode_overhead_s")),
    }
    replicas = []
    tensor_parallel = {}
    for name in (*prefills, *decoders):
        args = instance_serve_args(cfg, instances[name])

        if int(args.get("pipeline-parallel-size", 1)) != 1 or args.get("enable-expert-parallel"):
            raise ValueError("the simulator does not model pipeline or expert parallelism")
        tensor_parallel[name] = int(args.get("tensor-parallel-size", 1))
        overhead = overheads[name]

        _fields_3 = {
            "peak_flops_per_s": params["peak_flops_per_s"],
            "memory_bytes_per_s": params["memory_bytes_per_s"],
            "eta": params["eta_p"] if name in prefills else params["eta_d"],
            "overhead_s": params["overhead_s"] if overhead is None else _number(overhead, "sim overhead"),
            "tensor_parallel": tensor_parallel[name],
        }

        _fields_3.update(
            {
                "allreduce_bytes_per_s": _number(
                    sim.get("allreduce_bytes_per_s"), "sim.allreduce_bytes_per_s", positive=True
                ),
                "allreduce_latency_s": _number(sim.get("allreduce_latency_s", 0.0), "sim.allreduce_latency_s"),
                "attention_flops_per_s": params.get("attention_flops_per_s"),
            }
        )

        timing = RooflineConfig(**_fields_3)

        replicas.append(
            ReplicaConfig(
                name=name,
                num_blocks=_kv_capacity(sim, name) // block_size,
                block_size=block_size,
                max_num_batched_tokens=int(args.get("max-num-batched-tokens", 2048)),
                timing=timing,
                max_num_seqs=int(sim.get("max_num_seqs", 256)),
                scheduling_policy=SchedulingPolicy(args.get("scheduling-policy", "fcfs")),
            )
        )

    # Each GPU of a tensor-parallel group moves its own KV shard, so a transfer
    # runs on as many parallel GPU pairs as the smaller group has.
    links = tuple(
        LinkConfig(
            src,
            dst,
            params.get("transfer_overhead_s", 0.0),
            params["link_bytes_per_s"] * min(tensor_parallel[src], tensor_parallel[dst]),
        )
        for src in prefills
        for dst in decoders
    )

    _fields_2 = {
        "parameters": shape["parameters"],
        "layers": shape["layers"],
        "query_heads": shape["query_heads"],
        "kv_heads": shape["kv_heads"],
        "head_dim": shape["head_dim"],
        "element_bytes": shape.get("element_bytes", 2),
        "hidden_size": shape.get("hidden_size"),
        "weight_element_bytes": shape.get("weight_element_bytes"),
    }

    _fields_2.update(
        {
            "expert_parameters": shape.get("expert_parameters", 0),
            "experts": shape.get("experts", 0),
            "active_experts": shape.get("active_experts", 0),
        }
    )

    model = ModelConfig(**_fields_2)

    kv = ((cfg.get("vllm") or {}).get("kv_transfer") or {}).get("kv_connector_extra_config") or {}
    replay = cfg["replay"]

    _fields = {
        "cfg": cfg,
        "cluster": ClusterConfig(model, tuple(replicas), links),
        "prefills": prefills,
        "decoders": decoders,
        "policy": policy,
        "thresholds_file": thresholds,
        "staging": _staging(cfg, policy),
        "theta_r_tokens": int(kv.get("kv_recompute_threshold", 64)),
        "request_overhead_s": _number(sim.get("request_overhead_s", 0.0), "sim.request_overhead_s"),
    }

    _fields.update(
        {
            "request_overhead_s_per_token": _number(
                sim.get("request_overhead_s_per_token", 0.0), "sim.request_overhead_s_per_token"
            ),
            "round_trip_s": _number(params.get("round_trip_s", 0.0), "round_trip_s"),
            "load_log_s": _number((cfg.get("proxy") or {}).get("load_log_s", 1.0), "proxy.load_log_s", positive=True),
        }
    )

    _fields.update(
        {
            "poll_s": _number(replay.get("metrics_poll_s", 2.0), "replay.metrics_poll_s", positive=True),
            "placement": _placement(sim, prefills, decoders),
        }
    )

    return SimSettings(**_fields)


def request_delay_s(settings: SimSettings, prompt_tokens: int) -> float:
    """Return the delay between the proxy sending a worker request and the worker scheduling it.

    Args:
        settings: Settings whose request overhead s is read.
        prompt_tokens: Prompt tokens as a number.

    Returns:
        The sum.
    """
    return settings.request_overhead_s + settings.request_overhead_s_per_token * prompt_tokens
