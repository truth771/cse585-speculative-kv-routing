"""End to end on the laptop: replayer -> (proxy ->) mock vLLM servers.

Checks the request flow each policy must produce, the exact-prefix property
of replayed prompts, prefix-cache hits on resume, metadata stripping, and
that analysis runs on the resulting logs.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
import yaml

from analysis.equivalence import compare
from analysis.metrics import load_requests, summarize_run
from analysis.plots import plot_run
from common.util import read_jsonl
from proxy.server import create_app
from replayer.replay import replay
from tests.support.config import ConfigFactory
from tests.support.mock_vllm import MockFabric, MockState, gen_tokens
from tests.support.mock_vllm import create_app as create_mock
from tests.support.servers import ServerThread, free_port

pytestmark = [pytest.mark.tokenizer, pytest.mark.usefixtures("needs_tokenizer")]

N_SESSIONS = 3
# Fixture sessions have 4, 2 and 3 turns -> requests = turns + 1 (final).
N_REQUESTS = (4 + 1) + (2 + 1) + (3 + 1)


def _events(run_dir: Path, name: str) -> list[dict[str, Any]]:
    return [r for r in read_jsonl(run_dir / "proxy.jsonl") if r["event"] == name]


def _by_session(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        out.setdefault(r["session_id"], []).append(r)
    for v in out.values():
        v.sort(key=lambda r: r["turn_idx"])
    return out


def run_with_proxy(
    cfg_factory: ConfigFactory,
    run_dir: Path,
    policy: str,
    *,
    p_cache_enabled: bool = True,
    **cfg_kw: Any,
) -> tuple[dict[str, Any], dict[str, MockState]]:
    fabric = MockFabric()
    states = {
        "P": MockState("P", "producer", fabric=fabric, cache_enabled=p_cache_enabled),
        "D": MockState("D", "consumer", fabric=fabric, side_port=5601),
    }

    ports = {name: free_port() for name in states}
    proxy_port = free_port()
    cfg = cfg_factory("pd", ports, policy=policy, proxy_port=proxy_port, **cfg_kw)
    cfg["vllm"]["kv_transfer"]["kv_connector_extra_config"]["bidirectional_kv_xfer"] = True
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
    app = create_app(cfg, log_path=run_dir / "proxy.jsonl", run_id="test")

    _context = ServerThread(create_mock(states["P"]), ports["P"])

    _context_2 = ServerThread(create_mock(states["D"]), ports["D"])

    _context_3 = ServerThread(app, proxy_port)

    with _context, _context_2, _context_3:
        summary = asyncio.run(replay(cfg, run_dir, "test"))
    return summary, states


def test_direct_replay_builds_exact_prefixes(cfg_factory: ConfigFactory, run_dir: Path) -> None:
    state = MockState("S0", "plain")
    port = free_port()
    cfg = cfg_factory("single", {"S0": port}, target="vllm", latency_scale=0.5)
    with ServerThread(create_mock(state), port):
        summary = asyncio.run(replay(cfg, run_dir, "test"))
    assert summary["n_failed"] == 0 and summary["n_sessions"] == N_SESSIONS
    assert len(state.requests) == N_REQUESTS

    # Each request's prompt + its generated tokens is an exact prefix of every
    # later request in its session: all but the final request of each session
    # are extended, and exactly one request per session extends nothing.
    recs = state.requests

    def extends(b: dict[str, Any], a: dict[str, Any]) -> bool:
        ext = a["prompt"] + gen_tokens(a["prompt"], a["max_tokens"])
        return len(b["prompt"]) > len(ext) and b["prompt"][: len(ext)] == ext

    extended = sum(any(extends(b, a) for b in recs) for a in recs)
    heads = sum(not any(extends(a, b) for b in recs) for a in recs)
    assert extended == N_REQUESTS - N_SESSIONS
    assert heads == N_SESSIONS

    df = load_requests(run_dir)
    assert df["error"].isna().all()
    assert (df["output_len"] == df["expected_output_len"]).all()
    resume = df[df["request_kind"].isin(["resume", "final"])]
    assert (resume["prefix_hit_ratio"] > 0.9).all()

    # latency_scale applies to the recorded 0.15 s wait of the swe fixture's first tool call.
    first = resume[(resume["trace_session_id"] == "fixture:swe-like") & (resume["turn_idx"] == 1)].iloc[0]
    assert first["tool_latency_s"] == pytest.approx(0.075)
    assert first["t_tool_return"] - first["t_tool_call"] >= 0.07

    plan = (run_dir / "plan_report.json").read_text()
    assert '"n_planned": 3' in plan
    assert (run_dir / "metrics" / "S0_before.prom").exists() and (run_dir / "metrics" / "S0_after.prom").exists()


def test_decode_inline_flow(cfg_factory: ConfigFactory, run_dir: Path) -> None:
    summary, st = run_with_proxy(cfg_factory, run_dir, "decode_inline")
    # The mock rejects any request that still carries agentic metadata.
    assert summary["n_failed"] == 0

    p, d = st["P"], st["D"]
    reqs = _by_session(_events(run_dir, "request"))
    assert len(reqs) == N_SESSIONS
    for rows in reqs.values():
        assert rows[0]["route"] == "P>D"
        assert all(r["route"] == "D" for r in rows[1:])

    # P computed only the initial prompts, with no blocks to pull.
    assert len(p.requests) == N_SESSIONS
    assert all(r["kv_in"]["do_remote_decode"] and r["kv_in"]["remote_block_ids"] is None for r in p.requests)

    # D pulled from P on the initial request only; resumes are plain requests.
    initial_d = [r for r in d.requests if r["kv_in"]]
    assert len(initial_d) == N_SESSIONS
    prefill_by_id = {r["request_id"]: r for r in p.requests}
    for rec in initial_d:
        prefill = prefill_by_id.pop(rec["request_id"])
        assert rec["prompt"] == prefill["prompt"]
        assert rec["kv_in"] == {**prefill["kv_out"], "remote_host": "127.0.0.1"}

        assert rec["pulled_from"] == p.engine_id
    assert not prefill_by_id
    assert len([r for r in d.requests if not r["kv_in"]]) == N_REQUESTS - N_SESSIONS

    df = load_requests(run_dir)
    assert (df[df["request_kind"] != "initial"]["prefix_hit_ratio"] > 0.9).all()
    assert set(df["routed_to"]) == {"P>D", "D"}


def test_upstream_offload_flow(cfg_factory: ConfigFactory, run_dir: Path) -> None:
    summary, st = run_with_proxy(cfg_factory, run_dir, "upstream_offload")
    assert summary["n_failed"] == 0

    p, d = st["P"], st["D"]

    reqs = _by_session(_events(run_dir, "request"))

    prefill_by_id = {r["request_id"]: r for r in p.requests}

    decode_by_id = {r["request_id"]: r for r in d.requests}

    for rows in reqs.values():
        assert rows[0]["route"] == "P>D"

        assert all(r["route"] == "D>P>D" for r in rows[1:])

        for previous, current in zip(rows[:-1], rows[1:], strict=True):
            previous_id = previous["request_id"]

            prefill = prefill_by_id[current["request_id"]]

            assert prefill["kv_in"] == {**decode_by_id[previous_id]["kv_out"], "remote_host": "127.0.0.1"}

            assert previous_id not in d.held

    assert len(p.requests) == N_REQUESTS
    with_d = [r for r in p.requests if r["kv_in"].get("remote_block_ids")]
    # Every resume and final request carries D's blocks.
    assert len(with_d) == N_REQUESTS - N_SESSIONS

    # P's own prefix cache still holds the previous prompt, so it lacks only the
    # tokens D generated since; below kv_recompute_threshold it skips the pull.
    assert all((r["pulled_from"] == d.engine_id) != r["pull_skipped"] for r in with_d)
    assert all(r["pulled_tokens"] < 64 + 16 for r in with_d)
    for rec in d.requests:
        prefill = prefill_by_id.pop(rec["request_id"])
        assert rec["prompt"] == prefill["prompt"]

        assert rec["kv_in"] == {**prefill["kv_out"], "remote_host": "127.0.0.1"}
        assert rec["pulled_from"] == p.engine_id
    assert not prefill_by_id


def test_upstream_offload_pulls_whole_prefix_when_p_cache_is_cold(cfg_factory: ConfigFactory, run_dir: Path) -> None:
    """With nothing cached on P, every resume pulls the session's context from D."""
    summary, states = run_with_proxy(cfg_factory, run_dir, "upstream_offload", p_cache_enabled=False)
    assert summary["n_failed"] == 0
    pulls = [r for r in states["P"].requests if r["kv_in"].get("remote_block_ids")]
    assert len(pulls) == N_REQUESTS - N_SESSIONS
    assert all(r["pulled_from"] == states["D"].engine_id for r in pulls)
    assert all(r["pulled_tokens"] == r["kv_in"]["remote_num_tokens"] for r in pulls)


def test_tool_call_events_reach_the_proxy(cfg_factory: ConfigFactory, run_dir: Path) -> None:
    summary, _ = run_with_proxy(cfg_factory, run_dir, "decode_inline")
    assert summary["n_failed"] == 0
    events = _events(run_dir, "tool_call")
    assert len(events) == N_REQUESTS - N_SESSIONS  # one per turn
    assert all(e["n_observations"] > 0 and e["prefix_len"] > 0 for e in events)
    assert len(_events(run_dir, "session_end")) == N_SESSIONS


def test_analysis_on_a_run(cfg_factory: ConfigFactory, run_dir: Path) -> None:
    summary, _ = run_with_proxy(cfg_factory, run_dir, "upstream_offload")
    assert summary["n_failed"] == 0

    s = summarize_run(run_dir)
    assert s["n_requests"] == N_REQUESTS and s["n_errors"] == 0
    assert s["resume_ttft_s"]["n"] == N_REQUESTS - N_SESSIONS
    assert s["sessions"]["n_ok"] == N_SESSIONS
    assert s["policy"] == "upstream_offload"

    assert s["proxy_events"]["request"] == N_REQUESTS
    assert s["prometheus_deltas"]["D"]["vllm:prefix_cache_queries_total"] > 0

    made = plot_run(run_dir)
    assert {p.name for p in made} == {"new_tokens_vs_trace.png", "resume_ttft_cdf.png", "tpot_cdf.png"}
    assert (run_dir / "metrics" / "poll.jsonl").exists()


def test_equivalence_check_across_policies(cfg_factory: ConfigFactory, tmp_path: Path) -> None:
    dirs = {}
    for policy in ("decode_inline", "upstream_offload"):
        d = tmp_path / policy
        d.mkdir()
        summary, _ = run_with_proxy(cfg_factory, d, policy, ignore_eos=False, log_token_ids=True)
        assert summary["n_failed"] == 0
        dirs[policy] = d
    r = compare(dirs["upstream_offload"], dirs["decode_inline"])

    assert r["sessions"] == N_SESSIONS and r["identical"] == N_SESSIONS and r["verdict"] == "ok"
    assert (r["reference_policy"], r["other_policy"]) == ("upstream_offload", "decode_inline")
