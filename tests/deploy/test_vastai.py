from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest

from common.config import load_config
from deploy import capture_env, launch, vastai
from proxy.server import create_app

IMAGE = f"example/image@sha256:{'a' * 64}"


@pytest.mark.parametrize(
    ("selection", "offer_id", "gpu_count"),
    [([], 63424236, 4), (["--gpus", "2", "--offer-id", "60014979"], 60014979, 2)],
)
def test_rent_checks_quote_and_requests_only_ssh(
    selection: list[str], offer_id: int, gpu_count: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = Mock()
    client.search_offers.return_value = [{"id": offer_id, "dph_total": 1.5}]
    client.create_instance.return_value = {"success": True, "new_contract": 123}
    monkeypatch.setattr(vastai, "_client", lambda: client)
    args = ["rent", *selection, "--image", IMAGE]

    with pytest.raises(SystemExit, match="2"):
        vastai.main([*args, "--max-hourly", "2"])
    client.search_offers.assert_not_called()

    with pytest.raises(SystemExit, match="2"):
        vastai.main([*args, "--max-hourly", "1.25", "--yes"])
    client.create_instance.assert_not_called()

    assert vastai.main([*args, "--max-hourly", "2", "--yes"]) == 0
    query = client.search_offers.call_args.kwargs["query"]
    assert query["id"] == {"eq": offer_id} and query["num_gpus"] == {"eq": gpu_count}

    client.create_instance.assert_called_once_with(
        id=offer_id,
        image=IMAGE,
        disk=80,
        label=f"kv-routing-{offer_id}",
        env={"BENCH_IMAGE": IMAGE, "BENCH_VAST_OFFER_ID": str(offer_id)},
        ssh=True,
        direct=True,
        cancel_unavail=True,
    )


def test_inspect_does_not_rent_a_different_offer(monkeypatch: pytest.MonkeyPatch) -> None:
    client = Mock()
    client.search_offers.return_value = [{"id": 123, "dph_total": 2.00}]
    monkeypatch.setattr(vastai, "_client", lambda: client)

    with pytest.raises(SystemExit, match="2"):
        vastai.main(["inspect"])
    assert vastai.main(["inspect", "--offer-id", "123"]) == 0
    client.create_instance.assert_not_called()


@pytest.mark.parametrize(("extra", "offer_id"), [([], 63442037), (["--offer-id", "60014979"], 60014979)])
def test_inspect_two_gpu_offers(extra: list[str], offer_id: int, monkeypatch: pytest.MonkeyPatch) -> None:
    client = Mock()
    client.search_offers.return_value = [{"id": offer_id, "dph_total": 1.10}]
    monkeypatch.setattr(vastai, "_client", lambda: client)

    assert vastai.main(["inspect", "--gpus", "2", *extra]) == 0
    query = client.search_offers.call_args.kwargs["query"]
    assert query["id"] == {"eq": offer_id} and query["num_gpus"] == {"eq": 2}
    client.create_instance.assert_not_called()


@pytest.mark.parametrize(
    ("env", "offer_id", "workers"),
    [("vastai", "63424236", {"P": 0, "D": 1, "D2": 2, "D3": 3}), ("vastai-2gpu", "63442037", {"P": 0, "D": 1})],
)
def test_vastai_profile_records_provenance(
    env: str, offer_id: str, workers: dict[str, int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(capture_env, "_run", lambda cmd: None)
    monkeypatch.setenv("CONTAINER_ID", "123")
    monkeypatch.setenv("BENCH_VAST_OFFER_ID", offer_id)

    cfg = load_config(env=env)
    assert {name: inst["gpu"] for name, inst in cfg["deployments"]["pd"]["instances"].items()} == workers
    assert cfg["network"]["host"] == "127.0.0.1"
    info = capture_env.capture(tmp_path / "launch", env)
    assert (info["vastai_instance_id"], info["vastai_offer_id"]) == ("123", offer_id)
    assert "vastai_instance_id" not in capture_env.capture(env_name="runpod")


def test_launch_and_proxy_reject_a_second_prefill_server(tmp_path: Path) -> None:
    cfg = load_config(env="vastai", overrides=["deployments.pd.instances.D3.kv_role=kv_producer"])
    with pytest.raises(ValueError, match="exactly one kv_producer"):
        launch.up(cfg, tmp_path, dry_run=True)
    with pytest.raises(ValueError, match="exactly one kv_producer"):
        create_app(cfg)
