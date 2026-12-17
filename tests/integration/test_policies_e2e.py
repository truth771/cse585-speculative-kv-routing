"""Replay a synthetic workload through each policy and real mock worker apps."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from common.config import REPO_ROOT, instance_host
from common.util import read_jsonl
from proxy.server import create_app
from replayer import planning
from replayer import replay as replay_module
from replayer.session import SessionPlan
from tests.support.mock_vllm import MockFabric, MockState, gen_tokens
from tests.support.mock_vllm import create_app as mock_app
from tests.support.servers import ServerThread, free_port
from traces.schema import Observation, Session


class FixtureTokenizer:
    """Provide deterministic prompt segments without downloading a tokenizer."""

    def initial_prompt_ids(self, session: Session) -> list[int]:
        """Return one token ID per initial prompt token."""
        assert session.initial_len_tokens is not None
        return list(range(session.initial_len_tokens))

    def observation_segment_ids(self, observations: list[Observation], seed: tuple[str, int]) -> list[int]:
        """Return one seed-derived token ID per observation token."""
        lengths = [observation.output_len_tokens for observation in observations]
        return [6000 + seed[1]] * sum(lengths)


def _preload(path: Path) -> None:
    rows = [
        {"benchmark": "browsecomp-plus", "source_sha256": "e" * 64, "train_session_ids": ["training"]},
        {"session_id": "training", "turn_idx": 0, "wait_s": 0.3, "append_tokens": 24, "categories": ["search"]},
        {"session_id": "training", "turn_idx": 1, "wait_s": 0.3, "append_tokens": 1, "categories": ["get_document"]},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _assert_worker_traffic(
    plan: SessionPlan,
    run_dir: Path,
    p: MockState,
    d: MockState,
    records: list[dict[str, Any]],
    *,
    p_host: str,
    d_host: str,
) -> None:
    decode_outputs = list(read_jsonl(run_dir / "requests.jsonl"))
    max_tokens = [turn.max_tokens for turn in plan.turns] + [plan.final_max_tokens]
    prefill_by_id = {rec["request_id"]: rec for rec in p.requests}
    sent_stages = [row for row in records if row["event"] == "staging" and row["t_send"] is not None]
    stage_by_turn = {stage["turn_idx"]: stage for stage in sent_stages}

    assert len(prefill_by_id) == len(p.requests)
    assert len(stage_by_turn) == len(sent_stages)
    assert len(d.requests) == len(decode_outputs) == len(max_tokens)

    prompt = plan.initial_ids.copy()
    available_export: dict[str, Any] | None = None

    def assert_pull(params: dict[str, Any]) -> None:
        nonlocal available_export
        assert available_export is not None
        assert params == {**available_export, "remote_host": d_host}
        assert available_export["remote_request_id"] not in d.held
        available_export = None

    for turn_idx, (decode, row, limit) in enumerate(zip(d.requests, decode_outputs, max_tokens, strict=True)):
        assert row["turn_idx"] == turn_idx
        assert decode["prompt"] == prompt
        assert decode["max_tokens"] == limit
        assert row["output_token_ids"] == gen_tokens(prompt, limit)

        kv_in = decode["kv_in"]
        if row["routed_to"] == "D":
            assert kv_in is None
            assert decode["request_id"] not in prefill_by_id
        else:
            prefill = prefill_by_id.pop(decode["request_id"])
            assert prefill["prompt"] == prompt
            assert prefill["kv_out"] is not None

            assert kv_in == {**prefill["kv_out"], "remote_host": p_host}
            params = prefill["kv_in"]
            if row["routed_to"] == "D>P>D":
                assert_pull(params)
            else:
                assert params["remote_block_ids"] is None

        # An inline decode may not export a lease, leaving the previous export available.
        if decode["kv_out"] is not None:
            available_export = decode["kv_out"]

        prefix = prompt + row["output_token_ids"]
        if stage := stage_by_turn.pop(turn_idx, None):
            warmup = prefill_by_id.pop(stage["staging_id"])
            assert warmup["prompt"] == prefix
            if stage["handle_consumed"]:
                assert_pull(warmup["kv_in"])
            else:
                assert warmup["kv_in"] is None

        if turn_idx < len(plan.turns):
            prompt = prefix + plan.turns[turn_idx].segment_ids

    assert not stage_by_turn
    assert not prefill_by_id


def test_real_replayer_routes_each_policy_with_exact_worker_traffic(
    cfg_factory: Callable[..., dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def tokenizer(
        name: str,
        filler_corpus: Path | None,
        filler_seed: int,
        *,
        revision: str | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> FixtureTokenizer:
        assert name == "synthetic" and revision is None
        return FixtureTokenizer()

    monkeypatch.setattr(planning, "ChatTokenizer", tokenizer)
    source = REPO_ROOT / "tests/fixtures/staging_sessions.jsonl"

    expectations = {
        "upstream_offload": ["P>D", "D>P>D", "D>P>D", "D>P>D"],
        "decode_inline": ["P>D", "D", "D", "D"],
        "reactive": ["P>D", "D", "D>P>D", "D>P>D"],
        "predictive": ["P>D", "D", "P>D", "Pstaged>D"],
        "stage_always": ["P>D", "D", "Pstaged>D", "Pstaged>D"],
        "oracle": ["P>D", "D", "Pstaged>D", "Pstaged>D"],
    }

    thresholds = REPO_ROOT / "tests/fixtures/staging_thresholds.yaml"
    baseline: dict[tuple[str, int], list[int]] | None = None
    history = tmp_path / "history.jsonl"
    _preload(history)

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
            sessions_file=str(source),
            latency_scale=1,
            log_token_ids=True,
            metrics_poll_s=None,
        )

        cfg["model"]["tokenizer"] = "synthetic"
        cfg["cost"]["thresholds_file"] = str(thresholds)
        cfg["vllm"]["kv_transfer"]["kv_connector_extra_config"]["bidirectional_kv_xfer"] = True
        cfg["vllm"]["serve_args"]["block-size"] = fabric.cache_align_tokens
        cfg["predictor"].update(min_history=0, history_file=str(history))
        cfg["staging"]["mode"] = "pull"

        planned = replay_module.build_plans(replay_module.ReplayOptions.from_config(cfg, "mock"))
        [session_plan] = planned[0]
        assert planned[1]["n_truncated"] == planned[1]["n_dropped"] == 0

        path = run_dir / "proxy.jsonl"

        _context = ServerThread(mock_app(p), p_port)

        _context_2 = ServerThread(mock_app(d), d_port)

        _context_3 = ServerThread(create_app(cfg, path), proxy_port)

        with _context, _context_2, _context_3:
            summary = asyncio.run(replay_module.replay(cfg, run_dir, "mock", planned))

        assert summary["n_failed"] == 0, policy
        records = list(read_jsonl(path))
        requests = [row for row in records if row["event"] == "request"]
        assert [row["route"] for row in requests] == routes, policy
        assert not any(row["reuse_miss"] for row in requests), policy

        instances = cfg["deployments"]["pd"]["instances"]

        _assert_worker_traffic(
            session_plan,
            run_dir,
            p,
            d,
            records,
            p_host=instance_host(cfg, instances["P"]),
            d_host=instance_host(cfg, instances["D"]),
        )

        outputs = {
            (row["session_id"], row["turn_idx"]): row["output_token_ids"]
            for row in read_jsonl(run_dir / "requests.jsonl")
        }
        baseline = baseline or outputs
        assert outputs == baseline, policy

        if policy == "reactive":
            assert requests[2]["m_h"] == 95 and requests[2]["m_r"] == 98
            assert p.requests[1]["pulled_tokens"] == 95
            assert p.requests[1]["kv_in"]["remote_request_id"] == d.requests[0]["request_id"]

        if policy == "predictive":
            events = [row["event"] for row in records]
            assert events.count("predictor_preload") == 1

            updates = [row for row in records if row["event"] == "predictor_update"]
            n_by_turn = {row["turn_idx"]: row["n"] for row in requests}
            assert len(updates) == 3
            # Each update records the routed append of the resume after its tool call.
            assert [row["append_tokens"] for row in updates] == [n_by_turn[row["turn_idx"] + 1] for row in updates]

            tool = [row for row in records if row["event"] == "tool_call"]
            assert [row["decision"] for row in tool] == [True, False, True]
            stages = [row for row in records if row["event"] == "staging"]
            assert [row["final_state"] for row in stages] == ["UNUSED", "SKIPPED", "USED"]
