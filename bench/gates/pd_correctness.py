"""Run the P/D correctness checks against a plain server and a P/D pair.

``prefix_cache`` checks prefix caching across turns on the plain server.
``p_to_d``, ``d_to_p`` and ``staged_reuse`` check P-to-D transfer, D-to-P
transfer and staged reuse on the P/D pair. ``direct_d_probe`` probes which
direct-D request forms return a usable handle.

The pass rules read worker token counts and transfer counters only. Each
check also compares the generated tokens with the plain-server reference and
records where they first differ and whether the reference's top-2 logprobs
tie there. That comparison is informational: an exact tie makes greedy output
depend on tie-breaks that differ between deployments.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from bench.client import CounterDelta, PDPair, WorkerClient
from bench.gates.deployment import BIDIRECTIONAL_KV_OVERRIDE, block_size, clients, close_clients, gate_config, workers
from bench.gates.sequences import (
    GEN_TOKENS,
    TOOL_WAIT_S,
    Sequence,
    run_references,
    sequences,
)
from bench.gates.verdict import Check
from common.config import deployment_instances, pd_worker_names

FAILED_TRANSFERS = "vllm:nixl_num_failed_transfers_total"
BYTES = "vllm:nixl_bytes_transferred_sum"


async def check_prefix_cache(client: WorkerClient, seq: Sequence, block: int) -> Check:
    """Check prefix caching across turns on the plain server.

    Args:
        client: Client.
        seq: Seq.
        block: Block.

    Returns:
        The computed result.
    """
    check = Check("prefix_cache", criteria="resume cached_tokens >= (prompt_len - new_tokens) - B")
    await client.complete(seq.prompt(0), GEN_TOKENS, cache_salt=seq.salt)
    prompt = seq.prompt(1)
    resume = await client.complete(prompt, GEN_TOKENS, cache_salt=seq.salt)
    new_tokens = len(seq.appends[0])
    need = len(prompt) - new_tokens - block
    check.values = {"prompt_len": len(prompt), "new_tokens": new_tokens, "cached_tokens": resume.cached_tokens}

    check.ok = resume.cached_tokens is not None and resume.cached_tokens >= need
    return check


async def check_p_to_d(pair: PDPair, seq: Sequence) -> Check:
    """Check P-to-D transfer of a fresh prefill.

    Args:
        pair: Pair.
        seq: Seq.

    Returns:
        The computed result.
    """
    check = Check("p_to_d", criteria="D external count and bytes > 0; no failed transfers")
    p0, d0 = await pair.p.counters(), await pair.d.counters()
    result = await pair.p_to_d(seq.prompt(0), GEN_TOKENS, cache_salt=seq.salt)
    p_delta, d_delta = CounterDelta(p0, await pair.p.counters()), CounterDelta(d0, await pair.d.counters())
    output = seq.compare(0, [result.decode.token_ids])

    check.values = {
        "d_sources": d_delta.sources(),
        "d_bytes": d_delta.value(BYTES),
        "failed_transfers": p_delta.value(FAILED_TRANSFERS) + d_delta.value(FAILED_TRANSFERS),
        "output": output,
        "d_handle_tokens": (result.d_handle or {}).get("remote_num_tokens"),
    }

    transfer_ok = (
        check.values["d_sources"]["external_kv_transfer"] > 0
        and check.values["d_bytes"] > 0
        and check.values["failed_transfers"] == 0
    )
    check.ok = transfer_ok
    return check


def handle_tokens(handle: dict[str, Any], block: int) -> int:
    """Return the tokens a D handle covers, from ``remote_num_tokens`` or its block count.

    Args:
        handle: Handle.
        block: Block.

    Returns:
        The computed result.
    """
    covered = handle.get("remote_num_tokens")
    if isinstance(covered, int):
        return covered
    blocks = handle.get("remote_block_ids") or []
    group = blocks[0] if blocks and isinstance(blocks[0], list) else blocks
    return len(group) * block


async def check_pull(
    pair: PDPair, seq: Sequence, block: int, name: str, generated: list[list[int]], handle: dict[str, Any]
) -> Check:
    """Reset P, then resume the session on P with D's handle and decode on D (the D-to-P procedure).

    Args:
        pair: P/D workers.
        seq: Sequence being resumed.
        block: Worker block size.
        name: Check label.
        generated: Every earlier turn's P/D generation; the resume is the next turn.
        handle: D's handle covering the session so far.

    Returns:
        The computed result.
    """
    check = Check(
        name,
        criteria="P external count >= handle's reusable full blocks - B; P bytes > 0; no failed transfers",
    )
    turn = len(generated)
    check.values["reset_wait_s"] = await pair.p.reset_prefix_cache()
    p0, d0 = await pair.p.counters(), await pair.d.counters()
    result = await pair.p_to_d(seq.prompt(turn, generated), GEN_TOKENS, pull_handle=handle, cache_salt=seq.salt)

    p_delta, d_delta = CounterDelta(p0, await pair.p.counters()), CounterDelta(d0, await pair.d.counters())
    covered = handle_tokens(handle, block)
    reusable = covered // block * block
    output = seq.compare(turn, [*generated, result.decode.token_ids])

    check.values.update(
        {
            "handle_tokens": covered,
            "reusable_tokens": reusable,
            "p_sources": p_delta.sources(),
            "p_bytes": p_delta.value(BYTES),
            "failed_transfers": p_delta.value(FAILED_TRANSFERS) + d_delta.value(FAILED_TRANSFERS),
            "output": output,
        }
    )

    transfer_ok = (
        check.values["p_sources"]["external_kv_transfer"] >= reusable - block
        and check.values["p_bytes"] > 0
        and check.values["failed_transfers"] == 0
    )

    check.ok = transfer_ok

    return check


async def check_d_to_p(pair: PDPair, seq: Sequence, block: int) -> Check:
    """Check D-to-P transfer of a seeded session's handle.

    Args:
        pair: Pair.
        seq: Seq.
        block: Block.

    Returns:
        The computed result.
    """
    seed = await pair.p_to_d(seq.prompt(0), GEN_TOKENS, cache_salt=seq.salt)
    if seed.d_handle is None:
        return Check("d_to_p", ok=False, criteria="D returns a handle after P>D", values={"d_handle": None})
    check = await check_pull(pair, seq, block, "d_to_p", [seed.decode.token_ids], seed.d_handle)
    seed_output = seq.compare(0, [seed.decode.token_ids])
    check.values["seed_output"] = seed_output
    return check


async def check_staged_reuse(pair: PDPair, seq: Sequence, block: int, wait_s: float = TOOL_WAIT_S) -> Check:
    """Check that a pull warm-up during the tool wait leaves the prefix reusable on P.

    P's cache is cleared before the tool call, so the warm-up must pull the
    whole prefix. The tool wait starts after the seed turn's generation.

    Args:
        pair: Pair.
        seq: Seq.
        block: Block.
        wait_s: Wait s.

    Returns:
        The computed result.
    """
    check = Check(
        "staged_reuse",
        criteria="warm-up external count >= prefix - B; resume external count = 0 and local-hit count >= prefix - B",
    )
    seed = await pair.p_to_d(seq.prompt(0), GEN_TOKENS, cache_salt=seq.salt)
    if seed.d_handle is None:
        check.ok, check.values = False, {"d_handle": None}
        return check

    generated = [seed.decode.token_ids]
    stored_prefix = seq.prefix + seed.decode.token_ids
    reset_wait_s = await pair.p.reset_prefix_cache()
    t_tool = time.monotonic()
    p0 = await pair.p.counters()
    await pair.prefill(stored_prefix, pull_handle=seed.d_handle, cache_salt=seq.salt)
    warmup_s = time.monotonic() - t_tool
    p1 = await pair.p.counters()

    await asyncio.sleep(max(0.0, wait_s - (time.monotonic() - t_tool)))
    result = await pair.p_to_d(seq.prompt(1, generated), GEN_TOKENS, cache_salt=seq.salt)
    p2 = await pair.p.counters()
    warm, resume = CounterDelta(p0, p1).sources(), CounterDelta(p1, p2).sources()
    need = len(stored_prefix) - block
    seed_output = seq.compare(0, generated)
    output = seq.compare(1, [*generated, result.decode.token_ids])

    check.values = {
        "prefix_tokens": len(stored_prefix),
        "warmup_sources": warm,
        "resume_sources": resume,
        "wait_s": wait_s,
        "warmup_s": warmup_s,
        "reset_wait_s": reset_wait_s,
        "seed_output": seed_output,
        "output": output,
    }

    reuse_ok = (
        warm["external_kv_transfer"] >= need
        and resume["external_kv_transfer"] == 0
        and resume["local_cache_hit"] >= need
    )
    check.ok = reuse_ok
    return check


DIRECT_D_FORMS: dict[str, dict[str, Any] | None] = {
    "plain": None,
    "placeholder": {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None,
    },
}


async def probe_direct_d(pair: PDPair, seqs: dict[str, Sequence], block: int) -> Check:
    """Probe which direct-D request forms return a usable handle.

    Args:
        pair: Pair.
        seqs: Seqs.
        block: Block.

    Returns:
        The computed result.
    """
    check = Check(
        "direct_d_probe",
        criteria="probe: a form works when its params cover the whole context and a later pull meets "
        "the D-to-P criteria",
    )
    for form, params in DIRECT_D_FORMS.items():
        seq = seqs[f"direct_d-{form}"]
        entry: dict[str, Any] = {}

        check.values[form] = entry

        try:
            seed = await pair.p_to_d(seq.prompt(0), GEN_TOKENS, cache_salt=seq.salt)

            generated = [seed.decode.token_ids]
            direct = await pair.d.complete(seq.prompt(1, generated), GEN_TOKENS, kv_params=params, cache_salt=seq.salt)
            generated.append(direct.token_ids)
            entry["kv_transfer_params"] = direct.kv_transfer_params
            entry["seed_output"] = seq.compare(0, generated)
            entry["output"] = seq.compare(1, generated)
            context = len(seq.prompt(2, generated)) - len(seq.appends[1])

            if direct.kv_transfer_params:
                handle = {**direct.kv_transfer_params, "remote_host": pair.d.host}
                covered = handle_tokens(handle, block)
                entry["handle_tokens"] = covered
                entry["covers_context"] = covered >= context - 1
                pull = await check_pull(pair, seq, block, f"direct_d-{form}-pull", generated, handle)
                entry["pull"] = asdict(pull)
                entry["works"] = entry["covers_context"] and bool(pull.ok)

            else:
                entry["works"] = False

        except Exception as exc:  # noqa: BLE001 - a probe records every outcome
            entry["error"] = f"{type(exc).__name__}: {exc}"

            entry["works"] = False

    check.values["working_forms"] = [form for form in DIRECT_D_FORMS if check.values[form].get("works")]
    return check


async def guarded(name: str, coro: Any) -> Check:
    """Await a check, recording an exception as a failed check instead of raising it.

    Args:
        name: Name.
        coro: Coro.

    Returns:
        The computed result.
    """
    try:
        result = await coro

        result.name = name
        return result

    except Exception as exc:  # noqa: BLE001 - a failed check is recorded, not raised
        return Check(name, ok=False, error=f"{type(exc).__name__}: {exc}")


CHECKS = ("prefix_cache", "p_to_d", "d_to_p", "staged_reuse", "direct_d_probe")


async def _on_single_checks(single: dict, seqs: dict, checks: set[str], block: int, results: list[Check]) -> None:
    """Run reference prompts and the optional prefix-cache check.

    Args:
        single: Single.
        seqs: Seqs.
        checks: Checks.
        block: Block.
        results: Results.
    """
    cs = clients(single)

    try:
        [client] = cs.values()

        await run_references(client, seqs)
        if "prefix_cache" in checks:
            results.append(await guarded("prefix_cache", check_prefix_cache(client, seqs["prefix_cache"], block)))

    finally:
        await close_clients(cs)


async def _on_pd_checks(
    pd: dict,
    decoders: list[str],
    prefill: str,
    primary: str,
    seqs: dict,
    pd_checks: set[str],
    block: int,
    results: list[Check],
) -> None:
    """Run the selected P/D checks on every decoder.

    Args:
        pd: Pd.
        decoders: Decoders.
        prefill: Prefill.
        primary: Primary.
        seqs: Seqs.
        pd_checks: Pd checks.
        block: Block.
        results: Results.
    """
    cs = clients(pd)

    try:
        for decoder in decoders:
            pair = PDPair(cs[prefill], cs[decoder])

            suffix = f"_{decoder}" if decoder != primary else ""
            sequences_for_d = {key: replace(seq, salt=seq.salt + suffix) for key, seq in seqs.items()}
            if "p_to_d" in pd_checks:
                results.append(await guarded(f"p_to_d{suffix}", check_p_to_d(pair, sequences_for_d["p_to_d"])))
            if "d_to_p" in pd_checks:
                results.append(await guarded(f"d_to_p{suffix}", check_d_to_p(pair, sequences_for_d["d_to_p"], block)))

            if "staged_reuse" in pd_checks:
                results.append(
                    await guarded(
                        f"staged_reuse{suffix}", check_staged_reuse(pair, sequences_for_d["staged_reuse"], block)
                    )
                )
            if "direct_d_probe" in pd_checks:
                results.append(await guarded(f"direct_d_probe{suffix}", probe_direct_d(pair, sequences_for_d, block)))

    finally:
        await close_clients(cs)


def run_pd_correctness(env: str | None, checks: set[str], run_dir: Path, overrides: list[str]) -> list[Check]:
    """Run the selected checks: references and ``prefix_cache`` on single, then the P/D checks.

    Args:
        env: Environment overlay.
        checks: Names from ``CHECKS``.
        run_dir: Directory for both deployments' logs.
        overrides: Extra ``--set`` overrides for both deployments.

    Returns:
        One check per selected letter, in order.
    """
    single = gate_config(env, "single", overrides)
    block = block_size(single)
    seqs = sequences(block)
    results: list[Check] = []
    with workers(single, run_dir / "single"):
        asyncio.run(_on_single_checks(single, seqs, checks, block, results))
    (run_dir / "references.json").write_text(json.dumps({k: v.outputs for k, v in seqs.items()}) + "\n")
    pd_checks = checks - {"prefix_cache"}

    if not pd_checks:
        return results
    if pd_checks & {"d_to_p", "staged_reuse", "direct_d_probe"}:
        overrides = [BIDIRECTIONAL_KV_OVERRIDE, *overrides]
    pd = gate_config(env, "pd", overrides)
    prefill, decoders = pd_worker_names(deployment_instances(pd))
    primary = "D" if "D" in decoders else decoders[0]

    with workers(pd, run_dir / "pd"):
        asyncio.run(_on_pd_checks(pd, decoders, prefill, primary, seqs, pd_checks, block, results))
    return results
