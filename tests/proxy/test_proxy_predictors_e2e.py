"""End-to-end proxy, policy, checkpoint, and deploy wiring tests for all predictors."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from common.util import read_jsonl, sha256_file, write_jsonl
from deploy import run as deploy_run
from proxy import server
from proxy.predictor import TurnContext
from proxy.predictors import PREDICTORS, make_predictor
from proxy.predictors.base import LabeledTurn
from tests.support.config import ConfigFactory
from tests.support.mock_vllm import MockFabric, MockState, gen_tokens
from tests.support.mock_vllm import create_app as mock_app

pytestmark = pytest.mark.anyio

ALL_PREDICTOR_NAMES = tuple(sorted(PREDICTORS.keys()))


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _write_thresholds(path: Path, *, l_star_0: float = 512.0, l_star_1: float = 1024.0) -> Path:
    data = {
        "objective": "completion_time",
        "x_eval_tokens": 100,
        "transfer": {
            "tau_x_s": 0.0001,
            "b_x_bytes_per_s": 1_000_000_000,
            "kappa_bytes_per_token": 1000,
            "theta_r_tokens": 64,
        },
        "recompute": {
            "t_rc0_s_per_token": 0.0001,
            "t_rc1_s_per_token_per_context_token": 0,
        },
        "t_miss_grid_s": [0.0, 0.1],
        "by_b": [
            {"b": 0, "l_star_tokens": [l_star_0, l_star_1], "c_w_x": 0.2, "c_w_rc": 0.3},
        ],
    }

    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def _make_training_turns(n_pairs: int = 60, *, benchmark: str = "tracelab-claude") -> list[LabeledTurn]:
    turns: list[LabeledTurn] = []
    for idx in range(n_pairs):
        sid = f"train_s{idx % 10}"

        turns.append(
            LabeledTurn(
                features=TurnContext(
                    session_id=sid,
                    turn_idx=2 * (idx // 10),
                    benchmark=benchmark,
                    categories=("bash",),
                    tool_calls=({"kind": "tool", "name": "bash", "args": {"command": "ls -a"}},),
                    prefix_tokens=512,
                    assistant_tokens=48,
                ),
                append_tokens=32,
                wait_s=2.0,
            )
        )

        turns.append(
            LabeledTurn(
                features=TurnContext(
                    session_id=sid,
                    turn_idx=2 * (idx // 10) + 1,
                    benchmark=benchmark,
                    categories=("bash",),
                    tool_calls=({"kind": "tool", "name": "bash", "args": {"command": "cat logs/full_trace.log"}},),
                    prefix_tokens=600,
                    assistant_tokens=48,
                ),
                append_tokens=2048,
                wait_s=2.0,
            )
        )

    return turns


@asynccontextmanager
async def _proxy_pair(
    cfg_factory: ConfigFactory,
    tmp_path: Path,
    *,
    predictor_name: str,
    thresholds_path: Path,
    min_history: int = 0,
    default_p_long: float = 0.0,
    history_file: Path | None = None,
    checkpoint_file: Path | None = None,
    online_adapt: bool = True,
    latency_scale: float = 1.0,
) -> AsyncGenerator[tuple[httpx.AsyncClient, MockState, MockState, Path], None]:
    p_port, d_port = 8110, 8210
    cfg = cfg_factory("pd", {"P": p_port, "D": d_port}, policy="predictive", latency_scale=latency_scale)
    cfg["cost"]["thresholds_file"] = str(thresholds_path)
    cfg["staging"]["mode"] = "pull"

    cfg["predictor"] = {
        "name": predictor_name,
        "min_history": min_history,
        "default_p_long": default_p_long,
        "history_file": str(history_file) if history_file is not None else None,
        "checkpoint_file": str(checkpoint_file) if checkpoint_file is not None else None,
        "online_adapt": online_adapt,
    }

    fabric = MockFabric()
    p = MockState("P", "producer", fabric=fabric)
    d = MockState("D", "consumer", fabric=fabric)
    p_transport = httpx.ASGITransport(app=mock_app(p))
    d_transport = httpx.ASGITransport(app=mock_app(d))

    async def workers(request: httpx.Request) -> httpx.Response:
        transport = p_transport if request.url.port == p_port else d_transport
        return await transport.handle_async_request(request)

    log_path = tmp_path / f"proxy_{predictor_name}.jsonl"
    app = server.create_app(cfg, log_path, transport=httpx.MockTransport(workers))

    _context = app.router.lifespan_context(app)

    _context_2 = httpx.AsyncClient(base_url="http://proxy", transport=httpx.ASGITransport(app=app))

    async with _context, _context_2 as client:
        yield client, p, d, log_path


def _completion_body(
    prompt: list[int],
    turn_idx: int,
    new_tokens: int,
    *,
    sid: str,
    source: str = "tracelab-claude",
    maximum: int = 64,
) -> dict[str, Any]:
    return {
        "model": "qwen",
        "prompt": prompt,
        "max_tokens": maximum,
        "return_token_ids": True,
        "stream": True,
        "agentic": {
            "session_id": sid,
            "source": source,
            "turn_idx": turn_idx,
            "prompt_len": len(prompt),
            "new_tokens": new_tokens,
            "request_kind": "resume" if turn_idx else "initial",
            "observations": [{"kind": "tool", "name": "bash", "output_len_tokens": new_tokens}] if turn_idx else [],
        },
    }


async def _run_initial(
    client: httpx.AsyncClient,
    *,
    sid: str,
    source: str = "tracelab-claude",
    maximum: int = 64,
) -> list[int]:
    prompt = list(range(32))
    resp = await client.post(
        "/v1/completions",
        json=_completion_body(prompt, 0, len(prompt), sid=sid, source=source, maximum=maximum),
    )
    assert resp.status_code == 200
    assert resp.headers["x-agentic-route"] == "P>D"
    return prompt + gen_tokens(prompt, maximum)


async def _post_bash_tool_call(
    client: httpx.AsyncClient,
    *,
    sid: str,
    turn_idx: int,
    prefix: list[int],
    command: str,
) -> None:
    resp = await client.post(
        "/agentic/tool_call",
        json={
            "session_id": sid,
            "turn_idx": turn_idx,
            "prefix_len": len(prefix),
            "tool_calls": [{"kind": "tool", "name": "bash", "args": {"command": command}}],
        },
    )

    assert resp.status_code == 200


@pytest.mark.parametrize("predictor_name", ALL_PREDICTOR_NAMES)
async def test_all_predictors_run_end_to_end_through_proxy(
    cfg_factory: ConfigFactory,
    tmp_path: Path,
    predictor_name: str,
) -> None:
    thresholds_path = _write_thresholds(tmp_path / "thresholds.yaml")

    _context_3 = _proxy_pair(
        cfg_factory,
        tmp_path,
        predictor_name=predictor_name,
        thresholds_path=thresholds_path,
        min_history=0,
    )

    async with _context_3 as (client, _p, _d, log_path):
        prefix0 = await _run_initial(client, sid="s0")

        await _post_bash_tool_call(client, sid="s0", turn_idx=0, prefix=prefix0, command="cat logs/full_trace.log")

        resume_prompt = prefix0 + [7000] * 32
        resp = await client.post("/v1/completions", json=_completion_body(resume_prompt, 1, 32, sid="s0"))
        assert resp.status_code == 200

        prefix1 = resume_prompt + gen_tokens(resume_prompt, 64)
        await _post_bash_tool_call(client, sid="s0", turn_idx=1, prefix=prefix1, command="ls -a")

        resp2 = await client.post("/v1/completions", json=_completion_body(prefix1 + [7001] * 24, 2, 24, sid="s0"))
        assert resp2.status_code == 200

    records = list(read_jsonl(log_path))
    tool_events = [r for r in records if r.get("event") == "tool_call"]
    updates = [r for r in records if r.get("event") == "predictor_update"]
    assert len(tool_events) == 2
    assert len(updates) == 2
    assert [u["append_tokens"] for u in updates] == [32, 24]
    assert all(u["categories"] == ["bash"] for u in updates)


@pytest.mark.parametrize("predictor_name", ("arg_hashed_linear", "hybrid_arg_session_linear"))
async def test_checkpoint_arg_predictor_differentiates_staging_decisions(
    cfg_factory: ConfigFactory,
    tmp_path: Path,
    predictor_name: str,
) -> None:
    thresholds_path = _write_thresholds(tmp_path / "thresholds.yaml", l_star_0=512.0, l_star_1=1024.0)
    ckpt_path = tmp_path / f"{predictor_name}.npz"

    trained = make_predictor(predictor_name, min_history=0)
    trained.fit_offline(_make_training_turns(n_pairs=60))
    trained.save_checkpoint(ckpt_path)

    _context_4 = _proxy_pair(
        cfg_factory,
        tmp_path,
        predictor_name=predictor_name,
        thresholds_path=thresholds_path,
        min_history=20,
        checkpoint_file=ckpt_path,
        online_adapt=False,
    )

    async with _context_4 as (client, _p, _d, log_path):
        short_prefix = await _run_initial(client, sid="s_short")

        await _post_bash_tool_call(client, sid="s_short", turn_idx=0, prefix=short_prefix, command="ls -a")

        long_prefix = await _run_initial(client, sid="s_long")
        await _post_bash_tool_call(
            client, sid="s_long", turn_idx=0, prefix=long_prefix, command="cat logs/full_trace.log"
        )

    records = list(read_jsonl(log_path))
    decisions = {r["session_id"]: r for r in records if r.get("event") == "tool_call"}
    assert set(decisions.keys()) == {"s_short", "s_long"}

    assert decisions["s_short"]["categories"] == ["bash"]
    assert decisions["s_long"]["categories"] == ["bash"]
    assert decisions["s_short"]["decision"] is False
    assert decisions["s_long"]["decision"] is True
    assert decisions["s_long"]["p_long"] > decisions["s_short"]["p_long"] + 0.5


async def test_proxy_preload_and_rich_turn_context_threading(
    cfg_factory: ConfigFactory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    thresholds_path = _write_thresholds(tmp_path / "thresholds.yaml")
    hist_path = tmp_path / "history.jsonl"
    turns = _make_training_turns(n_pairs=10, benchmark="tracelab-claude")

    _items = [
        {
            "benchmark": "tracelab-claude",
            "source_sha256": "b" * 64,
            "train_session_ids": list(dict.fromkeys(t.features.session_id for t in turns)),
        }
    ]

    _items.extend(
        [
            *[
                {
                    "session_id": t.features.session_id,
                    "turn_idx": t.features.turn_idx,
                    "wait_s": t.wait_s,
                    "append_tokens": t.append_tokens,
                    "categories": list(t.features.categories),
                    "tool_calls": [dict(c) for c in t.features.tool_calls],
                    "prefix_len": t.features.prefix_tokens,
                    "assistant_tokens": t.features.assistant_tokens,
                }
                for t in turns
            ]
        ]
    )

    write_jsonl(hist_path, _items)

    seen_predict: list[TurnContext] = []
    seen_update: list[TurnContext] = []
    real_make_predictor = server.make_predictor

    def spy_make_predictor(*args: Any, **kwargs: Any) -> Any:
        pred = real_make_predictor(*args, **kwargs)
        orig_predict = pred.predict_turn
        orig_update = pred.update_turn

        def spy_predict(turn: TurnContext, threshold_tokens: float) -> Any:
            seen_predict.append(turn)
            return orig_predict(turn, threshold_tokens)

        def spy_update(turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
            seen_update.append(turn)
            orig_update(turn, append_tokens, wait_s)

        pred.predict_turn = spy_predict  # type: ignore[method-assign]
        pred.update_turn = spy_update  # type: ignore[method-assign]
        return pred

    monkeypatch.setattr(server, "make_predictor", spy_make_predictor)

    p_port, d_port = 8120, 8220
    cfg = cfg_factory("pd", {"P": p_port, "D": d_port}, policy="predictive", latency_scale=0.5)
    cfg["cost"]["thresholds_file"] = str(thresholds_path)

    cfg["predictor"] = {
        "name": "hybrid_arg_session_linear",
        "min_history": 0,
        "default_p_long": 0.0,
        "history_file": str(hist_path),
        "checkpoint_file": None,
        "online_adapt": True,
    }

    fabric = MockFabric()
    p = MockState("P", "producer", fabric=fabric)
    d = MockState("D", "consumer", fabric=fabric)
    p_transport = httpx.ASGITransport(app=mock_app(p))
    d_transport = httpx.ASGITransport(app=mock_app(d))

    async def workers(request: httpx.Request) -> httpx.Response:
        transport = p_transport if request.url.port == p_port else d_transport
        return await transport.handle_async_request(request)

    log_path = tmp_path / "preload_proxy.jsonl"
    app = server.create_app(cfg, log_path, transport=httpx.MockTransport(workers))

    _context_5 = app.router.lifespan_context(app)

    _context_6 = httpx.AsyncClient(base_url="http://proxy", transport=httpx.ASGITransport(app=app))

    async with _context_5, _context_6 as client:
        prefix = await _run_initial(client, sid="rich_s0", maximum=48)
        await _post_bash_tool_call(client, sid="rich_s0", turn_idx=0, prefix=prefix, command="pytest -vv tests/")
        resp = await client.post("/v1/completions", json=_completion_body(prefix + [7002] * 40, 1, 40, sid="rich_s0"))

        assert resp.status_code == 200

    records = list(read_jsonl(log_path))
    preloads = [r for r in records if r.get("event") == "predictor_preload"]
    assert len(preloads) == 1
    assert preloads[0]["n_turns"] == 20
    assert preloads[0]["latency_scale"] == 0.5

    assert len(seen_predict) == 1
    assert len(seen_update) == 1
    for ctx in (seen_predict[0], seen_update[0]):
        assert ctx.session_id == "rich_s0"
        assert ctx.turn_idx == 0
        assert ctx.benchmark == "tracelab-claude"
        assert ctx.categories == ("bash",)
        assert ctx.prefix_tokens == len(prefix)

        assert ctx.assistant_tokens == 48
        assert ctx.tool_calls[0]["args"] == {"command": "pytest -vv tests/"}


async def test_create_app_rejects_invalid_predictor_and_checkpoint_errors(
    cfg_factory: ConfigFactory,
    tmp_path: Path,
) -> None:
    thresholds_path = _write_thresholds(tmp_path / "thresholds.yaml")

    bad_name_cfg = cfg_factory("pd", {"P": 8130, "D": 8230}, policy="predictive")
    bad_name_cfg["cost"]["thresholds_file"] = str(thresholds_path)
    bad_name_cfg["predictor"]["name"] = "nonexistent_predictor"
    with pytest.raises(ValueError, match="unknown predictor"):
        server.create_app(bad_name_cfg)

    missing_ckpt_cfg = cfg_factory("pd", {"P": 8130, "D": 8230}, policy="predictive")
    missing_ckpt_cfg["cost"]["thresholds_file"] = str(thresholds_path)
    missing_ckpt_cfg["predictor"]["name"] = "arg_hashed_linear"
    missing_ckpt_cfg["predictor"]["checkpoint_file"] = str(tmp_path / "does_not_exist.npz")
    with pytest.raises(ValueError, match="checkpoint not found"):
        server.create_app(missing_ckpt_cfg)

    wrong_ckpt = tmp_path / "markov.npz"
    markov = make_predictor("session_markov", min_history=0)
    markov.fit_offline(_make_training_turns(n_pairs=5))
    markov.save_checkpoint(wrong_ckpt)

    mismatch_cfg = cfg_factory("pd", {"P": 8130, "D": 8230}, policy="predictive")
    mismatch_cfg["cost"]["thresholds_file"] = str(thresholds_path)
    mismatch_cfg["predictor"]["name"] = "arg_hashed_linear"
    mismatch_cfg["predictor"]["checkpoint_file"] = str(wrong_ckpt)
    with pytest.raises(ValueError, match="expected checkpoint"):
        server.create_app(mismatch_cfg)


def test_deploy_run_id_input_digests_and_cli_predictor_flag(cfg_factory: ConfigFactory, tmp_path: Path) -> None:
    thresholds_path = _write_thresholds(tmp_path / "thresholds.yaml")
    ckpt_path = tmp_path / "arg_hashed_linear.npz"
    hist_path = tmp_path / "history.jsonl"
    hist_path.write_text(json.dumps({"benchmark": "b"}) + "\n", encoding="utf-8")

    model = make_predictor("arg_hashed_linear", min_history=0)
    model.fit_offline(_make_training_turns(n_pairs=5))
    model.save_checkpoint(ckpt_path)

    base_cfg = cfg_factory("pd", {"P": 8140, "D": 8240}, policy="predictive")
    base_cfg["cost"]["thresholds_file"] = str(thresholds_path)
    base_cfg["predictor"]["name"] = "baseline_empirical"
    base_id = deploy_run.make_run_id(base_cfg)
    assert "-predictive-ls" in base_id
    assert "baseline_empirical" not in base_id

    named_cfg = cfg_factory("pd", {"P": 8140, "D": 8240}, policy="predictive")
    named_cfg["cost"]["thresholds_file"] = str(thresholds_path)
    named_cfg["predictor"]["name"] = "hybrid_arg_session_linear"
    named_cfg["predictor"]["checkpoint_file"] = str(ckpt_path)
    named_cfg["predictor"]["history_file"] = str(hist_path)
    named_id = deploy_run.make_run_id(named_cfg)
    assert "-predictive-hybrid_arg_session_linear-ls" in named_id

    digests = deploy_run.input_digests(named_cfg, "deadbeef")
    assert digests["sessions"] == "deadbeef"
    assert digests["thresholds"] == sha256_file(thresholds_path)
    assert digests["checkpoint"] == sha256_file(ckpt_path)
    assert digests["history"] == sha256_file(hist_path)

    reactive_cfg = cfg_factory("pd", {"P": 8140, "D": 8240}, policy="reactive")
    reactive_cfg["cost"]["thresholds_file"] = str(thresholds_path)
    reactive_cfg["predictor"]["checkpoint_file"] = str(ckpt_path)
    reactive_digests = deploy_run.input_digests(reactive_cfg, "deadbeef")
    assert "checkpoint" not in reactive_digests
    assert "history" not in reactive_digests

    parser = deploy_run._parser()
    for name in ALL_PREDICTOR_NAMES:
        parsed = parser.parse_args(["--policy", "predictive", "--predictor", name])
        assert parsed.predictor == name
