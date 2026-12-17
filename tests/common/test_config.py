"""Check run directory resolution, environment overlays and per-instance serve args."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from common.config import REPO_ROOT, instance_serve_args, load_config, resolve_runs_dir


def test_resolve_runs_dir_defaults_to_the_repository() -> None:
    assert resolve_runs_dir({}) == REPO_ROOT / "runs"


def test_resolve_runs_dir_handles_relative_and_absolute_overrides(tmp_path: Path) -> None:
    assert resolve_runs_dir({"paths": {"runs_dir": "runs/smoke"}}) == REPO_ROOT / "runs" / "smoke"
    assert resolve_runs_dir({"paths": {"runs_dir": str(tmp_path)}}) == tmp_path


def test_resolve_runs_dir_rejects_explicit_null() -> None:
    with pytest.raises(ValueError, match=r"paths\.runs_dir must be a path"):
        resolve_runs_dir({"paths": {"runs_dir": None}})


def test_env_overlay_merges_before_overrides() -> None:
    cfg = load_config(overrides=["deployments.pd.instances.D.port=9200"], env="vastai")

    insts = cfg["deployments"]["pd"]["instances"]
    assert cfg["env"] == "vastai"
    assert [insts[name]["gpu"] for name in ("P", "D", "D2", "D3")] == [0, 1, 2, 3]
    assert insts["P"]["serve_args"]["gpu-memory-utilization"] == 0.90
    assert insts["D"]["port"] == 9200 and insts["D"]["kv_role"] == "kv_consumer"
    assert cfg["vllm"]["serve_args"]["block-size"] == 16


def test_runpod_overlay_puts_p_and_d_on_separate_gpus() -> None:
    cfg = load_config(env="runpod")

    insts = cfg["deployments"]["pd"]["instances"]
    assert (insts["P"]["gpu"], insts["D"]["gpu"]) == (0, 1)
    assert instance_serve_args(cfg, insts["D"])["gpu-memory-utilization"] == 0.90
    assert cfg["paths"]["hf_home"] == "/workspace/hf"


def test_unknown_env_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown environment"):
        load_config(env="nope")


def test_instance_serve_args_cannot_change_shared_settings() -> None:
    with pytest.raises(ValueError, match="shared settings"):
        load_config(overrides=["deployments.pd.instances.P.serve_args.block-size=32"])


def test_saved_config_reloads_without_the_overlay(tmp_path: Path) -> None:
    saved = tmp_path / "config.yaml"
    saved.write_text(yaml.safe_dump(load_config(env="vastai")))

    assert load_config(saved)["deployments"]["pd"]["instances"]["D3"]["gpu"] == 3
