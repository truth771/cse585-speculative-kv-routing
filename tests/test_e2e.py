"""End to end on the laptop: replayer -> (router ->) mock vLLM servers.

Checks the request flow each policy must produce, the exact-prefix property
of replayed prompts, prefix-cache hits on resume, metadata stripping, the
D-block release, and that analysis runs on the resulting logs.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
import yaml

from analysis.metrics import load_requests, summarize_run
from analysis.plots import plot_run
from common.util import read_jsonl
from replayer.replay import replay
from router.server import Router, create_app
from tests.conftest import ServerThread, free_port
from tests.mock_vllm import MockState, create_app as create_mock, gen_tokens

pytestmark = pytest.mark.usefixtures("needs_tokenizer")

N_SESSIONS = 3
# Fixture sessions have 4, 2 and 3 turns -> requests = turns + 1 (final).
N_REQUESTS = (4 + 1) + (2 + 1) + (3 + 1)


def _router_requests(run_dir: Path) -> list[dict[str, Any]]:
    return [r for r in read_jsonl(run_dir / "router.jsonl") if r["event"] == "request"]


def _events(run_dir: Path, name: str) -> list[dict[str, Any]]:
    return [r for r in read_jsonl(run_dir / "router.jsonl") if r["event"] == name]


def _by_session(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        out.setdefault(r["session_id"], []).append(r)
    for v in out.values():
        v.sort(key=lambda r: r["turn_idx"])
    return out


def run_with_router(cfg_factory, run_dir: Path, deployment: str, policy: str, roles: dict[str, str],
                    **cfg_kw: Any) -> tuple[dict[str, Any], dict[str, MockState]]:
    states = {name: MockState(name, role) for name, role in roles.items()}
    ports = {name: free_port() for name in roles}
    router_port = free_port()
    cfg = cfg_factory(deployment, ports, policy=policy, router_port=router_port, **cfg_kw)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
    servers = [ServerThread(create_mock(states[n]), ports[n]) for n in roles]
    for s in servers:
        s.__enter__()
    try:
        router = Router(cfg, log_path=str(run_dir / "router.jsonl"))
        with ServerThread(create_app(router), router_port):
            summary = asyncio.run(replay(cfg, run_dir, "test"))
    finally:
        for s in servers:
            s.__exit__(None, None, None)
    return summary, states


def _releases(state: MockState) -> list[dict[str, Any]]:
    """The router's release requests: 1-token prompts carrying D's params."""
    return [r for r in state.requests if r["prompt_len"] == 1]


def _real(state: MockState) -> list[dict[str, Any]]:
    return [r for r in state.requests if r["prompt_len"] > 1]


# ---- direct replay (Step 1) ---------------------------------------------------------


def test_direct_replay_builds_exact_prefixes(cfg_factory, run_dir):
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

    def extends(b: dict, a: dict) -> bool:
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


# ---- Step 2 policies --------------------------------------------------------------------


def test_baseline_disagg_flow(cfg_factory, run_dir):
    summary, st = run_with_router(cfg_factory, run_dir, "pd", "baseline_disagg", {"P": "producer", "D": "consumer"})
    assert summary["n_failed"] == 0  # also proves the router stripped "agentic" (mock rejects it)
    P, D = st["P"], st["D"]
    reqs = _by_session(_router_requests(run_dir))
    assert len(reqs) == N_SESSIONS
    for rows in reqs.values():
        assert rows[0]["route"] == "P>D"
        assert all(r["route"] == "D" for r in rows[1:])
    # P computed only the initial prompts, with no blocks to pull.
    assert len(_real(P)) == N_SESSIONS
    assert all(r["kv_in"]["do_remote_decode"] and r["kv_in"]["remote_block_ids"] is None for r in _real(P))
    # D pulled from P on the initial request only; resumes are plain requests.
    initial_d = [r for r in D.requests if r["kv_in"]]
    assert len(initial_d) == N_SESSIONS
    assert all(r["kv_in"]["remote_engine_id"] == P.engine_id and r["pulled_from"] == P.engine_id for r in initial_d)
    assert len([r for r in D.requests if not r["kv_in"]]) == N_REQUESTS - N_SESSIONS
    df = load_requests(run_dir)
    assert (df[df["request_kind"] != "initial"]["prefix_hit_ratio"] > 0.9).all()
    assert set(df["routed_to"]) == {"P>D", "D"}


@pytest.mark.parametrize("release", [False, True])
def test_release_of_d_blocks(cfg_factory, tmp_path, release):
    run_dir = tmp_path / f"run-{release}"
    run_dir.mkdir()
    summary, st = _run_pd_with_release(cfg_factory, run_dir, "baseline_disagg", release)
    assert summary["n_failed"] == 0
    P, D = st["P"], st["D"]
    releases = _releases(P)
    if release:
        assert len(releases) == N_SESSIONS
        assert all(r["pull_skipped"] and r["kv_in"]["remote_engine_id"] == D.engine_id for r in releases)
        assert len(_events(run_dir, "release")) == N_SESSIONS
        assert all(e["status"] == 200 for e in _events(run_dir, "release"))
    else:
        assert releases == []
        assert len(_events(run_dir, "release_skipped")) == N_SESSIONS


def _run_pd_with_release(cfg_factory, run_dir: Path, policy: str, release: bool):
    def factory(*a: Any, **kw: Any) -> dict[str, Any]:
        cfg = cfg_factory(*a, **kw)
        cfg["router"]["release_d_blocks"] = release
        return cfg

    return run_with_router(factory, run_dir, "pd", policy, {"P": "producer", "D": "consumer"})


@pytest.mark.parametrize("release", [False, True])
def test_always_offload_flow(cfg_factory, tmp_path, release):
    run_dir = tmp_path / f"run-{release}"
    run_dir.mkdir()
    summary, st = _run_pd_with_release(cfg_factory, run_dir, "always_offload", release)
    assert summary["n_failed"] == 0
    P, D = st["P"], st["D"]
    reqs = _by_session(_router_requests(run_dir))
    for rows in reqs.values():
        assert rows[0]["route"] == "P>D"
        assert all(r["route"] == "D>P>D" and r["route_info"]["pull_from_d"] for r in rows[1:])
    real_p = _real(P)
    assert len(real_p) == N_REQUESTS
    with_d = [r for r in real_p if r["kv_in"].get("remote_block_ids")]
    assert len(with_d) == N_REQUESTS - N_SESSIONS  # every resume/final carries D's blocks
    assert all(r["kv_in"]["remote_engine_id"] == D.engine_id for r in with_d)
    # P's own prefix cache still holds the previous prompt, so it lacks only the
    # tokens D generated since; below kv_recompute_threshold it skips the pull.
    assert all((r["pulled_from"] == D.engine_id) != r["pull_skipped"] for r in with_d)
    assert all(r["pulled_tokens"] < 64 + 16 for r in with_d)
    assert all(r["kv_in"] and r["kv_in"]["do_remote_prefill"] and r["pulled_from"] == P.engine_id for r in D.requests)
    releases = _releases(P)
    # Final-turn blocks on D: released at session end only when enabled.
    assert len(releases) == (N_SESSIONS if release else 0)
    if not release:
        assert len(_events(run_dir, "release_skipped")) == N_SESSIONS


def test_always_offload_pulls_whole_prefix_when_p_cache_is_cold(cfg_factory, tmp_path):
    """With nothing cached on P, every resume pulls the session's context from D."""
    run_dir = tmp_path / "cold"
    run_dir.mkdir()
    states = {"P": MockState("P", "producer", cache_enabled=False), "D": MockState("D", "consumer")}
    ports = {n: free_port() for n in states}
    router_port = free_port()
    cfg = cfg_factory("pd", ports, policy="always_offload", router_port=router_port)
    servers = [ServerThread(create_mock(states[n]), ports[n]) for n in states]
    for s in servers:
        s.__enter__()
    try:
        with ServerThread(create_app(Router(cfg, log_path=str(run_dir / "router.jsonl"))), router_port):
            summary = asyncio.run(replay(cfg, run_dir, "test"))
    finally:
        for s in servers:
            s.__exit__(None, None, None)
    assert summary["n_failed"] == 0
    pulls = [r for r in _real(states["P"]) if r["kv_in"].get("remote_block_ids")]
    assert len(pulls) == N_REQUESTS - N_SESSIONS
    assert all(r["pulled_from"] == states["D"].engine_id for r in pulls)
    assert all(r["pulled_tokens"] == r["kv_in"]["remote_num_tokens"] for r in pulls)


def test_colocated_affinity(cfg_factory, run_dir):
    summary, st = run_with_router(cfg_factory, run_dir, "colocated", "colocated", {"S0": "plain", "S1": "plain"})
    assert summary["n_failed"] == 0
    reqs = _by_session(_router_requests(run_dir))
    used = set()
    for rows in reqs.values():
        targets = {r["route"] for r in rows}
        assert len(targets) == 1  # a session never moves
        used |= targets
    assert used == {"S0", "S1"}
    assert len(st["S0"].requests) + len(st["S1"].requests) == N_REQUESTS
    assert all(not r["kv_in"] for s in st.values() for r in s.requests)


def test_tool_call_events_reach_the_router(cfg_factory, run_dir):
    summary, _ = run_with_router(cfg_factory, run_dir, "pd", "baseline_disagg", {"P": "producer", "D": "consumer"})
    events = _events(run_dir, "tool_call")
    assert len(events) == N_REQUESTS - N_SESSIONS  # one per turn
    assert all(e["tools"] and e["prefix_len"] > 0 for e in events)
    assert len(_events(run_dir, "session_end")) == N_SESSIONS


def test_analysis_on_a_run(cfg_factory, run_dir):
    run_with_router(cfg_factory, run_dir, "pd", "always_offload", {"P": "producer", "D": "consumer"})
    s = summarize_run(run_dir)
    assert s["n_requests"] == N_REQUESTS and s["n_errors"] == 0
    assert s["resume_ttft_s"]["n"] == N_REQUESTS - N_SESSIONS
    assert s["sessions"]["n_ok"] == N_SESSIONS
    assert s["prometheus_deltas"]["D"]["vllm:prefix_cache_queries_total"] > 0
    made = plot_run(run_dir)
    assert {p.name for p in made} == {"new_tokens_vs_trace.png", "resume_ttft_cdf.png", "tpot_cdf.png"}
    assert (run_dir / "metrics" / "poll.jsonl").exists()


def test_equivalence_check_across_policies(cfg_factory, tmp_path):
    from analysis.equivalence import compare

    dirs = {}
    for policy in ("baseline_disagg", "always_offload"):
        d = tmp_path / policy
        d.mkdir()

        def factory(*a: Any, **kw: Any) -> dict[str, Any]:
            return cfg_factory(*a, ignore_eos=False, log_token_ids=True, **kw)

        summary, _ = run_with_router(factory, d, "pd", policy, {"P": "producer", "D": "consumer"})
        assert summary["n_failed"] == 0
        dirs[policy] = d
    r = compare(dirs["baseline_disagg"], dirs["always_offload"])
    assert r["sessions"] == N_SESSIONS and r["identical"] == N_SESSIONS and r["verdict"] == "ok"
