from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest

from common.config import load_config
from deploy import capture_env, launch, vastai
from proxy.server import create_app

IMAGE = f"example/image@sha256:{'a' * 64}"


def test_rent_checks_quote_and_requests_only_ssh(monkeypatch: pytest.MonkeyPatch) -> None:
    client = Mock()
    client.search_offers.return_value = [{"id": 63424236, "dph_total": 2.158}]
    client.create_instance.return_value = {"success": True, "new_contract": 123}
    monkeypatch.setattr(vastai, "_client", lambda: client)
    args = ["rent", "--image", IMAGE, "--max-hourly", "2.25"]

    with pytest.raises(SystemExit, match="2"):
        vastai.main(args)
    client.search_offers.assert_not_called()

    with pytest.raises(SystemExit, match="2"):
        vastai.main(["rent", "--image", IMAGE, "--max-hourly", "2.0", "--yes"])
    client.create_instance.assert_not_called()

    assert vastai.main([*args, "--yes"]) == 0
    query = client.search_offers.call_args.kwargs["query"]
    assert query["id"] == {"eq": 63424236} and query["num_gpus"] == {"eq": 4}
    client.create_instance.assert_called_once_with(
        id=63424236,
        image=IMAGE,
        disk=80,
        label="kv-routing-63424236",
        env={"BENCH_IMAGE": IMAGE, "BENCH_VAST_OFFER_ID": "63424236"},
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


def test_vastai_profile_records_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(capture_env, "_run", lambda cmd: None)
    monkeypatch.setenv("CONTAINER_ID", "123")
    monkeypatch.setenv("BENCH_VAST_OFFER_ID", "63424236")

    cfg = load_config(env="vastai")
    assert {name: inst["gpu"] for name, inst in cfg["deployments"]["pd"]["instances"].items()} == {
        "P": 0,
        "D": 1,
        "D2": 2,
        "D3": 3,
    }
    assert cfg["network"]["host"] == "127.0.0.1"
    info = capture_env.capture(tmp_path / "launch", "vastai")
    assert (info["vastai_instance_id"], info["vastai_offer_id"]) == ("123", "63424236")
    assert "vastai_instance_id" not in capture_env.capture(env_name="runpod")


def test_launch_and_proxy_reject_a_second_prefill_server(tmp_path: Path) -> None:
    cfg = load_config(env="vastai", overrides=["deployments.pd.instances.D3.kv_role=kv_producer"])
    with pytest.raises(ValueError, match="exactly one kv_producer"):
        launch.up(cfg, tmp_path, dry_run=True)
    with pytest.raises(ValueError, match="exactly one kv_producer"):
        create_app(cfg)
