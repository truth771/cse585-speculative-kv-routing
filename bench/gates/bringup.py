"""Run the bring-up check and the same-GPU NIXL probe.

Bring-up checks package versions, the tokenizer, the bundled UCX transport,
the workers' effective settings and the required metrics. The same-GPU probe
runs one transfer in each direction against a plain-server reference.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
from typing import Any

from bench.client import PDPair, WorkerError
from bench.gates.deployment import BIDIRECTIONAL_KV_OVERRIDE, block_size, clients, close_clients, gate_config, workers
from bench.gates.pd_correctness import check_d_to_p, check_p_to_d, guarded, run_pd_correctness
from bench.gates.sequences import GEN_TOKENS, Sequence, run_references, sequences
from bench.gates.verdict import Check, overall
from common.config import deployment_instances, pd_worker_names, read_model_pin
from deploy.capture_env import capture, read_lock, torch_cuda_version

REQUIRED_METRICS = (
    "vllm:prefix_cache_hits_total",
    "vllm:prefix_cache_queries_total",
    "vllm:kv_cache_usage_perc",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:nixl_bytes_transferred_sum",
    "vllm:nixl_xfer_time_seconds_sum",
    "vllm:nixl_num_failed_transfers_total",
    "vllm:nixl_num_kv_expired_reqs_total",
)


def ucx_transports(run_dir: Path) -> dict[str, Any]:
    """Return the UCX transports parsed from both workers' logs in ``run_dir/env.json``.

    Args:
        run_dir: Run dir.

    Returns:
        The computed result.
    """
    path = run_dir / "env.json"
    if not path.exists():
        return {}
    workers_ = (json.loads(path.read_text()).get("effective_vllm") or {}).get("workers") or {}
    return {name: info.get("ucx_transports") for name, info in workers_.items()}


def run_transfer_pair(env: str | None, run_dir: Path, overrides: list[str], extra_env: dict[str, str]) -> list[Check]:
    """Run a single-server reference, then one P-to-D and one D-to-P transfer.

    Args:
        env: Env.
        run_dir: Run dir.
        overrides: Overrides.
        extra_env: Extra env.

    Returns:
        The computed result.
    """
    single = gate_config(env, "single", overrides)
    block = block_size(single)
    seqs = {k: v for k, v in sequences(block).items() if k.startswith("probe_")}

    async def on_single() -> None:
        """On single."""
        cs = clients(single)

        try:
            await run_references(next(iter(cs.values())), seqs)
        finally:
            await close_clients(cs)

    with workers(single, run_dir / "single"):
        asyncio.run(on_single())
    pd = gate_config(env, "pd", [BIDIRECTIONAL_KV_OVERRIDE, *overrides])
    prefill, decoders = pd_worker_names(deployment_instances(pd))
    primary = "D" if "D" in decoders else decoders[0]
    results: list[Check] = []

    async def on_pd() -> None:
        """On pd."""
        cs = clients(pd)
        pair = PDPair(cs[prefill], cs[primary])

        try:
            b = await guarded("P-to-D", check_p_to_d(pair, seqs["probe_p_to_d"]))

            c = await guarded("D-to-P", check_d_to_p(pair, seqs["probe_d_to_p"], block))
            results.extend([b, c])

        finally:
            await close_clients(cs)

    with workers(pd, run_dir / "pd", extra_env=extra_env):
        asyncio.run(on_pd())
    return results


def run_nixl_same_gpu(env: str | None, run_root: Path, overrides: list[str]) -> tuple[str, dict[str, Any]]:
    """Run the same-GPU probe once and record the UCX transports the workers chose.

    Args:
        env: Env.
        run_root: Run root.
        overrides: Overrides.

    Returns:
        The computed result.
    """
    run_dir = run_root / "default"
    extra = {"UCX_PROTO_INFO": "y"}

    try:
        checks = run_transfer_pair(env, run_dir, overrides, extra)

        error = None

    except Exception as exc:  # noqa: BLE001 - recorded in the verdict
        checks, error = [], f"{type(exc).__name__}: {exc}"

    ok = bool(checks) and overall(checks) == "pass"

    attempt = {
        "label": "default",
        "env": extra,
        "run_dir": run_dir,
        "checks": checks,
        "error": error,
        "ucx_transports": ucx_transports(run_dir / "pd"),
        "ok": ok,
    }

    verdict = "pass" if ok else "fail"
    note = None if ok else "P/D correctness checks and functional P/D runs move to RunPod"
    return verdict, {"attempts": [attempt], "note": note}


def nixl_has_cuda_ipc() -> dict[str, Any]:
    """Check the ``nixl`` wheel matching torch's CUDA major version for UCX ``cuda_ipc``.

    UCX builds ``cuda_ipc`` into ``libuct_cuda``, so the check looks for the
    transport name in that library of the matching ``nixl_cuXX`` variant.

    Returns:
        The computed result.
    """
    cuda = torch_cuda_version()
    variant = f"nixl_cu{cuda.split('.')[0]}" if cuda else None
    spec = importlib.util.find_spec(variant) if variant else None
    libraries: list[str] = []
    if spec is not None and spec.submodule_search_locations:
        site = Path(next(iter(spec.submodule_search_locations))).parent

        libraries = [
            str(lib)
            for lib in sorted(site.glob(f"{variant}.libs/ucx/libuct_cuda.so*"))
            if b"cuda_ipc" in lib.read_bytes()
        ]

    return {
        "torch_cuda": cuda,
        "nixl_variant": variant,
        "variant_installed": spec is not None,
        "cuda_ipc_libraries": libraries,
        "ok": spec is not None and bool(libraries),
    }


def tokenizer_check() -> dict[str, Any]:
    """Load the pinned Qwen3 tokenizer and chat template with the installed transformers.

    Returns:
        The computed result.
    """
    from importlib import metadata

    from replayer.tokens import ChatTokenizer

    model, revision = read_model_pin()

    try:
        tok = ChatTokenizer(model, revision=revision, chat_template_kwargs={"enable_thinking": False})

        prompt = tok.hf.apply_chat_template(
            [{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

        ok = isinstance(prompt, str) and "<|im_start|>assistant" in prompt

        error = None

    except Exception as exc:  # noqa: BLE001 - recorded in the verdict
        ok, error = False, f"{type(exc).__name__}: {exc}"

    version = metadata.version("transformers")
    pinned = read_lock()["transformers"]
    return {"transformers": version, "pinned": pinned, "ok": ok and version == pinned, "error": error}


async def _metric_presence(pd: dict[str, Any], seq: Sequence) -> dict[str, Any]:
    """Check the reset endpoint on the fresh workers, then the metrics after one P-to-D transfer.

    The reset runs before any transfer leaves D holding handle blocks, which
    would make D decline it (see ``deploy.workers.reset_prefix_caches``).

    Args:
        pd: Pd.
        seq: Seq.

    Returns:
        The computed result.
    """
    prefill, decoders = pd_worker_names(deployment_instances(pd))
    cs = clients(pd)
    reset_error = None

    try:
        try:
            for client in cs.values():
                await client.reset_prefix_cache(timeout_s=30.0)

        except WorkerError as exc:
            reset_error = str(exc)

        for name in decoders:
            pair = PDPair(cs[prefill], cs[name])
            salt = seq.salt if name == "D" else f"{seq.salt}-{name}"
            await pair.p_to_d(seq.prompt(0), GEN_TOKENS, cache_salt=salt)
        names: set[str] = set()
        sources: set[str] = set()
        for client in cs.values():
            samples = await client.counters()

            names |= {name for name, _ in samples}
            sources |= {
                dict(labels).get("source", "")
                for name, labels in samples
                if name == "vllm:prompt_tokens_by_source_total"
            }

    finally:
        await close_clients(cs)

    missing = [name for name in REQUIRED_METRICS if name not in names]
    missing_sources = sorted({"local_compute", "local_cache_hit", "external_kv_transfer"} - sources)
    return {
        "missing": missing,
        "missing_sources": missing_sources,
        "reset_prefix_cache": reset_error is None,
        "reset_error": reset_error,
    }


def run_bringup(env: str | None, run_dir: Path, overrides: list[str], transfer_checks: bool) -> tuple[str, dict]:
    """Run the bring-up check on the P/D deployment, plus the P-to-D and D-to-P checks when requested.

    Args:
        env: Env.
        run_dir: Run dir.
        overrides: Overrides.
        transfer_checks: Transfer checks.

    Returns:
        The computed result.
    """
    pd = gate_config(env, "pd", overrides)

    checks: list[Check] = []

    info = capture(run_dir, env)

    checks.append(
        Check(
            "versions",
            ok=not info["version_mismatches"],
            criteria="capture_env reports no versions.lock mismatches",
            values={"mismatches": info["version_mismatches"], "nixl_variants": info["nixl_variants"]},
        )
    )

    checks.append(Check("tokenizer", criteria="transformers 5.22.2 loads the tokenizer and template"))
    checks[-1].values = tokenizer_check()
    checks[-1].ok = checks[-1].values["ok"]
    checks.append(Check("nixl_cuda_ipc", criteria="the nixl wheel's bundled UCX includes cuda_ipc"))
    checks[-1].values = nixl_has_cuda_ipc()
    checks[-1].ok = checks[-1].values["ok"]
    seq = sequences(block_size(pd))["probe_p_to_d"]

    with workers(pd, run_dir / "pd", extra_env={"UCX_PROTO_INFO": "y"}):
        effective = json.loads((run_dir / "pd" / "env.json").read_text()).get("effective_vllm") or {}
        dtypes = {name: w.get("dtype") for name, w in (effective.get("workers") or {}).items()}

        checks.append(
            Check(
                "server_settings",
                ok=not effective.get("problems") and all(d == "bfloat16" for d in dtypes.values()),
                criteria="vLLM 0.34.0 loads the model in BF16 with every server setting; "
                "KV capacity >= 40,960 tokens; block size matches the proxy",
                values={"effective": effective, "dtype": dtypes},
            )
        )

        presence = asyncio.run(_metric_presence(pd, seq))

        checks.append(
            Check(
                "metrics",
                ok=not presence["missing"] and not presence["missing_sources"] and presence["reset_prefix_cache"],
                criteria="required metrics and source labels exist; POST /reset_prefix_cache succeeds",
                values=presence,
            )
        )

    payload: dict[str, Any] = {"env": env, "run_dir": run_dir, "checks": checks}
    if transfer_checks:
        transfer_results = run_pd_correctness(env, {"p_to_d", "d_to_p"}, run_dir / "pd_correctness", overrides)
        checks.extend(transfer_results)
    return overall(checks), payload
