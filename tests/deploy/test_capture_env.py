"""Verify environment capture."""

from __future__ import annotations

import importlib.machinery
from pathlib import Path

import pytest

from common.config import load_config
from deploy import capture_env
from deploy.capture_env import check_effective, parse_worker_log

LOG = """\
(APIServer pid=1) INFO 12-03 17:40:33 [startup.py:96] non-default args: {'model_tag': 'Qwen/Qwen3-1.7B', 'gpu_memory_utilization': 0.45, 'enable_extensible_kv_cache': False, 'enable_prefix_caching': True, 'block_size': 16, 'max_num_batched_tokens': 2048, 'kv_transfer_config': KVTransferConfig(kv_role='kv_producer')}
"""

LOG += """\
(EngineCore pid=2) INFO 12-03 17:40:43 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='Qwen/Qwen3-1.7B', dtype=torch.bfloat16, max_seq_len=40960, enable_prefix_caching=True
(EngineCore pid=2) INFO 12-03 17:41:26 [kv_cache_utils.py:1168] GPU KV cache size: 57,792 tokens, Maximum concurrency
"""

LOG += """\
[1.0] [host:2 :0]   | remote memory read by ucp_get* from cuda/dev[0] to cuda/dev[0] |
[1.0] [host:2 :0]   | 0..inf | zero-copy   | cuda_ipc/cuda                     |
[1.0] [host:2 :0]   | remote memory write by ucp_put* from host memory to host |
[1.0] [host:2 :0]   |     0..8176 | short                | tcp/eth0       |
"""


def test_worker_log_gives_effective_settings_and_transports() -> None:
    got = parse_worker_log(LOG)

    assert got["block_size"] == 16 and got["max_num_batched_tokens"] == 2048
    assert got["enable_prefix_caching"] is True and got["enable_extensible_kv_cache"] is False
    assert got["max_model_len"] == 40960 and got["kv_capacity_tokens"] == 57792
    assert got["vllm_version"] == "0.34.0" and got["dtype"] == "bfloat16"
    assert got["ucx_transports"] == ["cuda_ipc"] and got["ucx_all_transports"] == ["cuda_ipc", "tcp"]


def test_effective_check_flags_mismatched_and_missing_settings() -> None:
    cfg = load_config(env="4090")
    good = parse_worker_log(LOG)

    assert check_effective(cfg, {"P": good, "D": good}) == []
    problems = check_effective(cfg, {"P": {**good, "block_size": 32, "kv_capacity_tokens": 1000}, "D": {}})
    assert "P: block_size is 32, configured 16" in problems
    assert any(p.startswith("P: KV capacity 1000") for p in problems)
    assert "D: block_size not found in the startup log" in problems


def test_torch_cuda_version_comes_from_the_torch_version_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    package = tmp_path / "torch"
    package.mkdir()
    (package / "version.py").write_text("__version__ = '2.14.0+cu130'\ncuda: Optional[str] = '13.0'\n")
    spec = importlib.machinery.ModuleSpec("torch", None, is_package=True)
    spec.submodule_search_locations = [str(package)]
    monkeypatch.setattr(capture_env.importlib.util, "find_spec", lambda name: spec if name == "torch" else None)

    assert capture_env.torch_cuda_version() == "13.0"

    monkeypatch.setattr(capture_env.importlib.util, "find_spec", lambda name: None)
    assert capture_env.torch_cuda_version() is None
