"""End-to-end tests of the simulator adapter on hand-built session plans."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from analysis.metrics import summarize_run
from common.config import REPO_ROOT
from replayer.options import ReplayOptions
from replayer.session import SessionPlan, TurnPlan
from sim.config import build_settings, load_run_config
from sim.run import simulate

ARCHIVE = REPO_ROOT / "results" / "copilot-vastai-8b-2026-12-05" / "trials-c16"


def archived_config(policy: str) -> Path:
    (path,) = ARCHIVE.glob(f"*-pd-{policy}-*/config.yaml")
    return path


def turn(idx: int, tool_tokens: int, wait_s: float) -> TurnPlan:
    observation = {"kind": "tool", "name": "bash", "output_len_tokens": tool_tokens}
    return TurnPlan(idx, 32, [1] * tool_tokens, [observation], [{"name": "bash", "kind": "tool", "args": {}}], wait_s)


def session(idx: int, turns: list[TurnPlan]) -> SessionPlan:
    total = 4000 + sum(32 + len(t.segment_ids) for t in turns) + 32
    return SessionPlan(f"r{idx}", f"s{idx}", "test", [1] * 4000, turns, 32, len(turns), False, total)


def plans() -> list[SessionPlan]:
    # Short tool outputs resume on D; long ones are large enough to offload or stage.
    return [session(i, [turn(0, 200, 0.5), turn(1, 30000, 8.0), turn(2, 300, 0.2)]) for i in range(6)]


def run(tmp_path: Path, policy: str, *overrides: str) -> dict:
    cfg = load_run_config(
        archived_config(policy),
        [
            "paths.hf_home=null",
            "replay.duration_s=120",
            "replay.measurement_window_s=null",
            "replay.max_in_flight=4",
            *overrides,
        ],
    )

    settings = build_settings(cfg)
    opts = ReplayOptions.from_config(cfg, f"test-{policy}")
    summary = simulate(settings, opts, plans(), tmp_path)
    assert summary["n_ok"] == 6
    return summarize_run(tmp_path)


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_reactive_run_directory_is_readable_by_analysis(tmp_path):
    summary = run(tmp_path, "reactive")

    for name in ("requests.jsonl", "sessions.jsonl", "proxy.jsonl", "replay_summary.json", "config.yaml"):
        assert (tmp_path / name).exists(), name
    requests = rows(tmp_path / "requests.jsonl")
    assert len(requests) == 6 * 4
    assert all(r["token_times"] and len(r["token_times"]) == 32 for r in requests)
    assert summary["routes"]


def test_upstream_offload_sends_every_request_through_p(tmp_path):
    summary = run(tmp_path, "upstream_offload")

    assert set(summary["routes"]) == {"P>D"}
    assert summary["bytes_transferred"]["P"] is None


def test_oracle_warms_p_during_a_long_tool_wait(tmp_path):
    run(tmp_path, "oracle")

    records = rows(tmp_path / "proxy.jsonl")
    staged = [r for r in records if r["event"] == "tool_call" and r["reason"] == "staged"]
    warmups = [r for r in records if r["event"] == "staging" and r["status"] == "ready"]
    assert staged, "a 30k-token tool output with an 8 s wait should be staged"
    assert len(warmups) == len(staged)
    assert all(w["final_state"] in {"USED", "UNUSED"} and w["t_done"] < w["t"] for w in warmups)


def test_unsupported_options_are_rejected():
    cfg = load_run_config(
        archived_config("reactive"),
        ["paths.hf_home=null", "vllm.kv_transfer.kv_connector_extra_config.bidirectional_kv_xfer=true"],
    )
    with pytest.raises(ValueError, match="bidirectional"):
        build_settings(cfg)


def test_a_run_directory_is_never_appended_to(tmp_path):
    run(tmp_path, "reactive")
    with pytest.raises(FileExistsError):
        run(tmp_path, "reactive")


def test_sessions_spread_over_several_prefill_workers(tmp_path):
    two_prefills = (
        "deployments.pd.instances.D3.kv_role=kv_producer",
        "deployments.pd.instances.D3.serve_args.scheduling-policy=priority",
    )
    run(tmp_path, "oracle", *two_prefills)

    requests = rows(tmp_path / "proxy.jsonl")
    prefill_workers = {
        phase["instance"]
        for r in requests
        if r["event"] == "request"
        for phase in r["phases"]
        if phase["role"] == "prefill"
    }

    decode_workers = {r["decode_worker"] for r in requests if r["event"] == "request"}
    assert prefill_workers == {"P", "D3"}
    assert "D3" not in decode_workers


def test_tensor_parallel_workers_scale_their_kv_links():
    cfg = load_run_config(archived_config("reactive"), ["paths.hf_home=null", "vllm.serve_args.tensor-parallel-size=2"])
    settings = build_settings(cfg)

    single = build_settings(load_run_config(archived_config("reactive"), ["paths.hf_home=null"]))
    assert all(r.timing.tensor_parallel == 2 for r in settings.cluster.replicas)
    assert settings.cluster.links[0].bytes_per_s == 2 * single.cluster.links[0].bytes_per_s


def placement_log(run_dir: Path, decoder: str) -> Path:
    run_dir.mkdir()

    records = [
        {
            "event": "request",
            "request_kind": "initial",
            "session_id": f"r{i}",
            "decode_worker": decoder,
            "phases": [{"instance": "P", "role": "prefill"}, {"instance": decoder, "role": "decode"}],
        }
        for i in range(6)
    ]

    (run_dir / "proxy.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    return run_dir


def test_a_run_can_replay_another_runs_placement(tmp_path):
    # Least-loaded placement would spread these sessions over all three decoders.
    source = placement_log(tmp_path / "source", "D2")
    run(tmp_path / "run", "oracle", f"sim.placement_from={source}")

    requests = [r for r in rows(tmp_path / "run" / "proxy.jsonl") if r["event"] == "request"]
    assert {r["decode_worker"] for r in requests} == {"D2"}


def test_replayed_placement_must_name_deployed_workers(tmp_path):
    source = placement_log(tmp_path / "source", "D9")
    cfg = load_run_config(archived_config("oracle"), ["paths.hf_home=null", f"sim.placement_from={source}"])
    with pytest.raises(ValueError, match="D9"):
        build_settings(cfg)
