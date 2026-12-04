from __future__ import annotations

import json

import pytest

from common.config import apply_overrides, load_config
from deploy import launch
from deploy.capture_env import capture, read_lock, read_model_pin


def _args_after(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def test_pd_serve_commands_map_gpus_ports_and_kv_roles():
    cfg = load_config(overrides=["deployment=pd"])
    insts = cfg["deployments"]["pd"]["instances"]
    gpus = ["3", "5"]  # what Slurm put in the job's CUDA_VISIBLE_DEVICES
    p_argv, p_env = launch.serve_command(cfg, "P", insts["P"], gpus)
    d_argv, d_env = launch.serve_command(cfg, "D", insts["D"], gpus)

    assert p_env["CUDA_VISIBLE_DEVICES"] == "3" and d_env["CUDA_VISIBLE_DEVICES"] == "5"
    assert (p_env["VLLM_NIXL_SIDE_CHANNEL_PORT"], d_env["VLLM_NIXL_SIDE_CHANNEL_PORT"]) == ("5600", "5601")
    name, revision = read_model_pin()
    for argv in (p_argv, d_argv):
        assert argv[argv.index("serve") + 1] == name
        assert _args_after(argv, "--revision") == _args_after(argv, "--tokenizer-revision") == revision
        assert "--max-model-len" not in argv
    p_kv = json.loads(_args_after(p_argv, "--kv-transfer-config"))
    d_kv = json.loads(_args_after(d_argv, "--kv-transfer-config"))
    assert (p_kv["kv_role"], d_kv["kv_role"]) == ("kv_producer", "kv_consumer")
    for kv in (p_kv, d_kv):
        assert kv["kv_connector"] == "NixlConnector"
        assert kv["kv_load_failure_policy"] == "fail"
        assert kv["kv_connector_extra_config"]["bidirectional_kv_xfer"] is True
    # Identical serving knobs on both instances.
    for flag in ("--max-num-batched-tokens", "--block-size", "--gpu-memory-utilization", "--generation-config"):
        assert _args_after(p_argv, flag) == _args_after(d_argv, flag)
    assert "--enable-prompt-tokens-details" in p_argv and "--enable-per-request-metrics" in d_argv


def test_colocated_servers_have_no_connector():
    cfg = load_config(overrides=["deployment=colocated"])
    for name, inst in cfg["deployments"]["colocated"]["instances"].items():
        argv, env = launch.serve_command(cfg, name, inst, ["0", "1"])
        assert "--kv-transfer-config" not in argv
        assert "VLLM_NIXL_SIDE_CHANNEL_PORT" not in env


def test_gpu_index_beyond_allocation_is_an_error():
    cfg = load_config(overrides=["deployment=pd"])
    with pytest.raises(ValueError, match="GPU index 1"):
        launch.serve_command(cfg, "D", cfg["deployments"]["pd"]["instances"]["D"], ["0"])


@pytest.mark.parametrize(
    "override", ["vllm.extra_args=['--tokenizer-revision=other']", "vllm.serve_args.revision=other"]
)
def test_worker_args_cannot_override_the_model_identity(override):
    cfg = load_config(overrides=[override])
    with pytest.raises(ValueError, match="conflicts with the configured model identity"):
        launch.serve_command(cfg, "P", cfg["deployments"]["pd"]["instances"]["P"], ["0", "1"])


def test_overrides_parse_yaml_scalars():
    cfg = apply_overrides({"replay": {"rate": None}}, ["replay.rate=0.25", "replay.mode=closed", "router.release_d_blocks=true"])
    assert cfg["replay"]["rate"] == 0.25 and cfg["replay"]["mode"] == "closed"
    assert cfg["router"]["release_d_blocks"] is True


def test_deployment_defaults_match_spec_model():
    from analysis.model.spec import load_spec

    cfg = load_config()
    spec, revision = load_spec()
    assert cfg["model"]["revision"] == revision
    assert cfg["model"]["max_model_len"] == spec.context_limit_tokens
    assert cfg["vllm"]["serve_args"]["max-num-batched-tokens"] == spec.budget_tokens
    assert cfg["vllm"]["serve_args"]["block-size"] == spec.block_tokens
    connector = cfg["vllm"]["kv_transfer"]["kv_connector_extra_config"]
    assert connector["kv_recompute_threshold"] == spec.recompute_threshold_tokens


def test_capture_env_never_needs_a_gpu(tmp_path):
    info = capture(tmp_path)
    assert (tmp_path / "env.json").exists()
    assert set(info["packages"]) == set(read_lock())


@pytest.mark.usefixtures("needs_tokenizer")
def test_run_dry_run_fails_fast_on_latency_placeholders(capsys):
    """The parallel fixture has no recorded latency; the shipped latency.yaml
    is all placeholders, so planning must fail before anything launches."""
    from deploy.run import main
    from replayer.latency import PlaceholderError
    from tests.conftest import FIXTURES

    with pytest.raises(PlaceholderError):
        main(["--deployment", "pd", "--policy", "baseline_disagg", "--sessions", str(FIXTURES),
              "--set", "replay.num_sessions=3", "--dry-run"])


def test_policy_deployment_mismatch_is_rejected():
    from deploy.run import check_policy_deployment

    with pytest.raises(SystemExit, match="needs the pd deployment"):
        check_policy_deployment(load_config(overrides=["deployment=colocated", "router.policy=always_offload"]))
    with pytest.raises(SystemExit, match="expects plain servers"):
        check_policy_deployment(load_config(overrides=["deployment=pd", "router.policy=colocated"]))


def test_replay_budget_override_survives_saved_config(tmp_path):
    import yaml

    cfg = load_config(overrides=["model.max_model_len=4096"])
    assert cfg["model"]["max_model_len"] == 4096
    # A run's saved config keeps the override when reloaded (router, analysis).
    saved = tmp_path / "config.yaml"
    saved.write_text(yaml.safe_dump(cfg))
    assert load_config(saved)["model"]["max_model_len"] == 4096


@pytest.mark.parametrize("key", ["name", "revision"])
def test_model_identity_must_match_lock(key):
    with pytest.raises(ValueError, match=rf"model\.{key} must match"):
        load_config(overrides=[f"model.{key}=different"])


def test_model_pin_is_read_with_trailing_comment(tmp_path):
    lock = tmp_path / "versions.lock"
    lock.write_text("vllm==0.34.0\nmodel: Qwen/Qwen3-1.7B@abc123  # pinned\n")
    assert read_model_pin(lock) == ("Qwen/Qwen3-1.7B", "abc123")


def test_model_pin_is_not_read_as_a_package(tmp_path):
    lock = tmp_path / "versions.lock"
    lock.write_text("vllm==0.34.0\nmodel: Qwen/Qwen3-1.7B@abc123\n")
    assert read_lock(lock) == {"vllm": "0.34.0"}


def test_model_pin_without_revision_is_an_error(tmp_path):
    lock = tmp_path / "versions.lock"
    lock.write_text("model: Qwen/Qwen3-1.7B\n")
    with pytest.raises(ValueError):
        read_model_pin(lock)


def test_repo_lock_pins_the_model():
    repo_id, revision = read_model_pin()
    assert repo_id == "Qwen/Qwen3-1.7B"
    assert len(revision) == 40
