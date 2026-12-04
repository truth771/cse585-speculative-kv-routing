from __future__ import annotations

import copy
import socket
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import uvicorn

from common.config import DEFAULT_CONFIG, REPO_ROOT, load_yaml, read_model_pin, resolve

if TYPE_CHECKING:
    from replayer.tokens import ChatTokenizer

FIXTURES = REPO_ROOT / "traces" / "fixtures" / "sample_sessions.jsonl"
TOKENIZER, TOKENIZER_REVISION = read_model_pin()
ConfigFactory = Callable[..., dict[str, Any]]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ServerThread:
    def __init__(self, app: Any, port: int):
        self.port = port
        self.url = f"http://127.0.0.1:{port}"
        self.server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="on")
        )
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self) -> ServerThread:
        self.thread.start()
        deadline = time.time() + 10
        while not self.server.started:
            if time.time() > deadline:
                raise RuntimeError("server did not start")
            time.sleep(0.02)
        return self

    def __exit__(self, *exc: Any) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=10)


@pytest.fixture(scope="session")
def tokenizer_available() -> bool:
    try:
        from replayer.tokens import ChatTokenizer

        ChatTokenizer(TOKENIZER, revision=TOKENIZER_REVISION)
        return True
    except Exception:  # noqa: BLE001
        return False


@pytest.fixture
def needs_tokenizer(tokenizer_available: bool) -> None:
    if not tokenizer_available:
        pytest.skip(f"tokenizer {TOKENIZER} not available (needs a one-time download from Hugging Face)")


def make_cfg(
    tmp_path: Path,
    deployment: str,
    ports: dict[str, int],
    policy: str | None = None,
    target: str = "proxy",
    proxy_port: int | None = None,
    **replay: Any,
) -> dict[str, Any]:
    """The real deploy/config.yaml, pointed at mock servers on free ports."""
    cfg = copy.deepcopy(load_yaml(DEFAULT_CONFIG))
    cfg["deployment"] = deployment
    for name, port in ports.items():
        cfg["deployments"][deployment]["instances"][name]["port"] = port
    cfg["proxy"]["port"] = proxy_port or free_port()
    if policy:
        cfg["proxy"]["policy"] = policy

    # Scale the recorded waits to keep replay tests fast.
    settings = dict(
        sessions_file=str(FIXTURES),
        target=target,
        mode="closed",
        concurrency=3,
        num_sessions=None,
        metrics_poll_s=0.2,
        latency_scale=0.05,
    )
    settings.update(replay)
    cfg["replay"].update(settings)
    cfg["paths"]["runs_dir"] = str(tmp_path / "runs")
    cfg["run_id"] = "test"
    return resolve(cfg)


@pytest.fixture
def cfg_factory(tmp_path: Path) -> ConfigFactory:
    def factory(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return make_cfg(tmp_path, *args, **kwargs)

    return factory


@pytest.fixture
def run_dir(tmp_path: Path) -> Iterator[Path]:
    d = tmp_path / "run"
    d.mkdir()
    yield d


@pytest.fixture(scope="module")
def qwen3_tokenizer() -> ChatTokenizer:
    """Load the real capture tokenizer; a missing pin or snapshot fails the tests."""
    from deploy.capture_env import read_model_pin
    from replayer.tokens import ChatTokenizer

    model, revision = read_model_pin()
    return ChatTokenizer(model, revision=revision, chat_template_kwargs={"enable_thinking": False})
