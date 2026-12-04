"""Replay a synthetic workload through each policy and real mock worker apps."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from analysis.equivalence import compare
from common.config import REPO_ROOT
from common.util import read_jsonl
from proxy.server import create_app
from replayer.latency import LatencyModel
from replayer.replay import replay
from replayer.session import plan_session
from tests.conftest import ServerThread, free_port
from tests.mock_vllm import MockFabric, MockState
from tests.mock_vllm import create_app as mock_app
from traces.schema import Observation, Session, iter_sessions


class FixtureTokenizer:
    def initial_prompt_ids(self, session: Session) -> list[int]:
        return list(range(session.initial_len_tokens))

    def observation_segment_ids(
        self, observations: list[Observation], seed: tuple[str, int]
    ) -> tuple[list[int], list[int]]:
        lengths = [observation.output_len_tokens for observation in observations]
        return [6000] * sum(lengths), lengths


def _preload(path: Path) -> None:
    rows = [
        {"benchmark": "browsecomp-plus", "source_sha256": "e" * 64, "train_session_ids": ["training"]},
        {"session_id": "training", "turn_idx": 0, "category": "search", "output_len_tokens": 24, "wait_s": 0.3},
        {"session_id": "training", "turn_idx": 1, "category": "get_document", "output_len_tokens": 1, "wait_s": 0.3},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_real_replayer_routes_and_equivalent_outputs(cfg_factory, tmp_path):
    latency = LatencyModel.from_file(cfg_factory("pd", {})["replay"]["latency_model"])
    source = REPO_ROOT / "traces/fixtures/staging_sessions.jsonl"
    [session] = iter_sessions(source)
    planned = [plan_session(session, FixtureTokenizer(), latency, 40960, 512)]
    plan_report = {"n_planned": 1, "n_truncated": 0, "n_dropped": 0}
    expectations = {
        "upstream_offload": ["P>D", "D>P>D", "D>P>D", "D>P>D"],
        "decode_inline": ["P>D", "D", "D", "D"],
        "reactive": ["P>D", "D", "D>P>D", "D>P>D"],
        "predictive": ["P>D", "D", "P>D", "Pstaged>D"],
        "stage_always": ["P>D", "D", "Pstaged>D", "Pstaged>D"],
        "oracle": ["P>D", "D", "Pstaged>D", "Pstaged>D"],
    }
    thresholds = REPO_ROOT / "tests/fixtures/staging_thresholds.yaml"
    history = tmp_path / "history.jsonl"
    _preload(history)
    baseline = tmp_path / "upstream_offload"

    for policy, routes in expectations.items():
        run_dir = tmp_path / policy
        fabric = MockFabric()
        p = MockState("P", "producer", fabric=fabric)
        d = MockState("D", "consumer", fabric=fabric)
        p_port, d_port, proxy_port = free_port(), free_port(), free_port()
        cfg = cfg_factory(
            "pd",
            {"P": p_port, "D": d_port},
            policy,
            proxy_port=proxy_port,
            latency_scale=1,
            log_token_ids=True,
            metrics_poll_s=None,
        )
        cfg["cost"]["thresholds_file"] = str(thresholds)
        cfg["staging"]["reuse_align_tokens"] = fabric.cache_align_tokens
        cfg["predictor"].update(min_history=0, history_file=str(history))
        path = run_dir / "proxy.jsonl"
        with (
            ServerThread(mock_app(p), p_port),
            ServerThread(mock_app(d), d_port),
            ServerThread(create_app(cfg, path), proxy_port),
        ):
            summary = asyncio.run(replay(cfg, run_dir, "mock", (planned, plan_report)))
        assert summary["n_failed"] == 0, policy
        records = list(read_jsonl(path))
        requests = [row for row in records if row["event"] == "request"]
        assert [row["route"] for row in requests] == routes, policy
        assert not any(row["reuse_miss"] for row in requests), policy
        if policy == "reactive":
            assert requests[2]["m_h"] == 95 and requests[2]["m_r"] == 98
            assert p.requests[1]["pulled_tokens"] == 95
        if policy == "predictive":
            events = [row["event"] for row in records]
            assert events.count("predictor_preload") == 1
            assert events.count("predictor_update") == 3
            tool = [row for row in records if row["event"] == "tool_call"]
            assert [row["decision"] for row in tool] == [True, False, True]
            stages = [row for row in records if row["event"] == "staging"]
            assert [row["final_state"] for row in stages] == ["UNUSED", "SKIPPED", "USED"]
        if policy != "upstream_offload":
            assert compare(baseline, run_dir)["verdict"] == "ok"
