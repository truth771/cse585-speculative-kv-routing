"""The projection study specification: hardware, models, layouts and sweep settings.

``load_study`` validates ``study.yaml`` once. Downstream code relies on the returned
objects being complete and consistent: every layout names a known model, every model
a known GPU, and every decoder group holds a full-length prompt.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from common.config import REPO_ROOT, load_yaml

STUDY_FILE = Path(__file__).with_name("study.yaml")
REFERENCE_LABEL = "a100-qwen3-8b-1p1-3d1"
POLICIES = ("reactive", "oracle")


@dataclass(frozen=True)
class Gpu:
    """Rates and memory of one GPU type."""

    hbm_bytes: float
    bf16_flops_per_s: float
    fp8_flops_per_s: float
    memory_bytes_per_s: float
    allreduce_bytes_per_s: float


@dataclass(frozen=True)
class Model:
    """Shape of one served model. Expert fields are zero for dense models."""

    name: str
    gpu: str
    weight_bytes: int
    parameters: float
    layers: int
    query_heads: int
    kv_heads: int
    head_dim: int

    hidden_size: int
    expert_parameters: float = 0.0
    experts: int = 0
    active_experts: int = 0

    @property
    def kv_bytes_per_token(self) -> int:
        """KV bytes per token at 16-bit precision."""
        return 2 * self.layers * self.kv_heads * self.head_dim * 2

    @property
    def active_parameters(self) -> float:
        """Parameters one token multiplies: all dense weights and the active experts."""
        if not self.experts:
            return self.parameters
        return self.parameters - self.expert_parameters * (1 - self.active_experts / self.experts)


@dataclass(frozen=True)
class Layout:
    """One deployment: prefill and decode workers, each a tensor-parallel group.

    The reference layout has no model or GPU of its own: it reuses the live calibration
    and capacities unchanged.
    """

    label: str
    model: Model | None
    n_p: int
    tp_p: int
    n_d: int
    tp_d: int
    cap_p: int
    cap_d: int

    loads_per_gpu: tuple[int, ...]

    @property
    def gpus(self) -> int:
        """GPUs the layout occupies."""
        return self.n_p * self.tp_p + self.n_d * self.tp_d

    @property
    def is_reference(self) -> bool:
        """Whether this is the validated live layout."""
        return self.model is None


@dataclass(frozen=True)
class Variant:
    """One changed assumption for the sensitivity study."""

    name: str
    calibration: dict[str, float] = field(default_factory=dict)
    sets: tuple[str, ...] = ()


@dataclass(frozen=True)
class Trial:
    """A live trial pair to repeat in simulation, and its measured staged-turn effect."""

    name: str
    reactive: Path
    oracle: Path
    sessions: int
    gpus: int
    staged_turn_median_ms: float
    staged_turns: int


@dataclass(frozen=True)
class Study:
    """The validated study specification."""

    reference_config: Path
    reference_calibration: Path
    reference_capacity: int
    gpus: dict[str, Gpu]
    layouts: dict[str, Layout]
    seeds: tuple[int, ...]
    processes: int
    window_s: tuple[float, float]

    overload_factor: float
    growing_factor: float
    max_decoder_kv: float
    sensitivity_points: tuple[tuple[str, int], ...]
    variants: dict[str, Variant]
    trials: dict[str, Trial]

    def gpus_by_label(self) -> dict[str, int]:
        """GPUs of every layout and trial label.

        Returns:
            The gpus by label.
        """
        return {**{k: v.gpus for k, v in self.layouts.items()}, **{k: v.gpus for k, v in self.trials.items()}}

    def max_load(self, layout: Layout) -> int:
        """Largest decode batch per decoder the sweep can reach, for the routing table.

        Args:
            layout: Layout whose loads per gpu is read.

        Returns:
            The ceil.
        """
        return math.ceil(max(layout.loads_per_gpu) * layout.gpus / layout.n_d)


def _capacity(model: Model, gpu: Gpu, tp: int, utilization: float, reserve: float) -> int:
    """Compute the capacity.

    Args:
        model: Model whose parameters is read.
        gpu: Gpu whose hbm bytes is read.
        tp: Tp as a number.
        utilization: Utilization as a number.
        reserve: Reserve as a number.

    Returns:
        The scaled value.
    """
    free = tp * (utilization * gpu.hbm_bytes - reserve) - model.parameters * model.weight_bytes
    return int(free / model.kv_bytes_per_token) // 16 * 16


def _pair(value: Any, key: str) -> tuple[int, int]:
    """Compute the pair.

    Args:
        value: Value used by this function.
        key: Key text.

    Returns:
        The pair.

    Raises:
        ValueError: Must be [count, tensor-parallel size] with positive integers.
    """
    if not (isinstance(value, list) and len(value) == 2 and all(isinstance(v, int) and v > 0 for v in value)):
        raise ValueError(f"{key} must be [count, tensor-parallel size] with positive integers")
    return value[0], value[1]


def _study_layouts(
    raw: dict[str, Any],
    gpus: dict[str, Gpu],
    models: dict[str, Model],
    context: int,
    cap: int,
    loads: tuple[int, ...],
) -> dict[str, Layout]:
    """Build the reference layout and every layout named in the study file.

    Args:
        raw: Parsed study document.
        gpus: GPU specs keyed by name.
        models: Model specs keyed by name.
        context: Prompt length a group must be able to hold.
        cap: KV capacity of the reference layout.
        loads: Default per-GPU loads when a layout does not set its own.

    Returns:
        Layouts keyed by label, including the reference layout.

    Raises:
        ValueError: If a model, GPU, capacity, or load list is not usable.
    """
    for model in models.values():
        if model.gpu not in gpus:
            raise ValueError(f"model {model.name} names unknown GPU {model.gpu}")

    layouts = {REFERENCE_LABEL: Layout(REFERENCE_LABEL, None, 1, 1, 3, 1, cap, cap, loads)}
    for spec in raw["layouts"]:
        model = models.get(spec["model"])
        if model is None:
            raise ValueError(f"layout names unknown model {spec['model']}")

        (n_p, tp_p), (n_d, tp_d) = _pair(spec["prefill"], "prefill"), _pair(spec["decode"], "decode")
        caps = [
            _capacity(model, gpus[model.gpu], tp, raw["gpu_memory_utilization"], raw["reserve_bytes_per_gpu"])
            for tp in (tp_p, tp_d)
        ]

        label = f"{model.name}-{n_p}p{tp_p}-{n_d}d{tp_d}"
        if min(caps) < context:
            raise ValueError(f"{label}: a TP{min(tp_p, tp_d)} group cannot hold a {context}-token prompt")

        own = tuple(spec.get("loads_per_gpu", loads))
        if not own or any(not isinstance(item, int) or item <= 0 for item in own):
            raise ValueError(f"{label}: loads_per_gpu must be positive integers")
        layouts[label] = Layout(label, model, n_p, tp_p, n_d, tp_d, caps[0], caps[1], own)

    return layouts


def _study_trials(raw: dict[str, Any]) -> dict[str, Trial]:
    """Load the paired reactive and oracle runs used to check the projection.

    Args:
        raw: Parsed study document.

    Returns:
        Validation trials keyed by name.

    Raises:
        ValueError: If a run's policy, session count, or worker count disagrees.
    """
    trials = {}
    for name, spec in raw["validation"].items():
        dirs = {}
        for policy in POLICIES:
            run = REPO_ROOT / spec[policy]
            cfg = load_yaml(run / "config.yaml")
            if cfg["proxy"]["policy"] != policy:
                raise ValueError(f"validation {name}: {run} is not a {policy} run")

            dirs[policy] = (run, cfg["replay"]["max_in_flight"], len(cfg["deployments"]["pd"]["instances"]))

        if dirs["reactive"][1:] != dirs["oracle"][1:]:
            raise ValueError(f"validation {name}: the runs differ in sessions or workers")

        trials[name] = Trial(
            name=name,
            reactive=dirs["reactive"][0],
            oracle=dirs["oracle"][0],
            sessions=int(dirs["reactive"][1]),
            gpus=int(dirs["reactive"][2]),
            staged_turn_median_ms=float(spec["staged_turn_median_ms"]),
            staged_turns=int(spec["staged_turns"]),
        )

    return trials


def load_study(path: Path = STUDY_FILE) -> Study:
    """Load and validate the study specification.

    Args:
        path: YAML file describing models, layouts, and validation runs.

    Returns:
        The validated study.

    Raises:
        ValueError: If a layout names an unknown model, a model an unknown GPU, a decoder
            or prefill group cannot hold a full-length prompt, or a sweep setting is invalid.
    """
    raw = load_yaml(path)
    ref = raw["reference"]
    context = load_yaml(REPO_ROOT / ref["config"])["model"]["max_model_len"]
    gpus = {name: Gpu(**spec) for name, spec in raw["gpus"].items()}
    models = {name: Model(name=name, **spec) for name, spec in raw["models"].items()}

    cap = int(ref["kv_capacity_tokens"])
    loads = tuple(raw["sweep"]["loads_per_gpu"])
    # The live trials' layout: one prefill and three decode A100s.
    layouts = _study_layouts(raw, gpus, models, context, cap, loads)
    sweep, analysis, sens = raw["sweep"], raw["analysis"], raw["sensitivity"]

    if tuple(sweep["policies"]) != POLICIES:
        raise ValueError(f"sweep.policies must be {list(POLICIES)}: the analysis pairs them")

    if len(sweep["seeds"]) < 2:
        raise ValueError("sweep.seeds needs at least two seeds for an interval")

    points = tuple((p["layout"], int(p["per_gpu"])) for p in sens["points"])

    for label, _ in points:
        if label not in layouts:
            raise ValueError(f"sensitivity point names unknown layout {label}")

    trials = _study_trials(raw)

    variants = {
        name: Variant(
            name=name,
            calibration=dict(spec.get("calibration", {})),
            sets=tuple(spec.get("set", ())),
        )
        for name, spec in sens["variants"].items()
    }

    _fields = {
        "reference_config": REPO_ROOT / ref["config"],
        "reference_calibration": REPO_ROOT / ref["calibration"],
        "reference_capacity": cap,
        "gpus": gpus,
        "layouts": layouts,
        "seeds": tuple(sweep["seeds"]),
        "processes": int(sweep["processes"]),
        "window_s": (float(analysis["window_s"][0]), float(analysis["window_s"][1])),
    }

    _fields.update(
        {
            "overload_factor": float(analysis["overload_factor"]),
            "growing_factor": float(analysis["growing_factor"]),
            "max_decoder_kv": float(analysis["max_decoder_kv"]),
            "sensitivity_points": points,
            "variants": variants,
            "trials": trials,
        }
    )

    return Study(**_fields)
