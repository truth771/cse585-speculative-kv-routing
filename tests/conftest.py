"""Register fixtures available to tests in every subsystem."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from tests.support.config import TOKENIZER, TOKENIZER_REVISION, ConfigFactory, make_cfg

if TYPE_CHECKING:
    from replayer.tokens import ChatTokenizer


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
