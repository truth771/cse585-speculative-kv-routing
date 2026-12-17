"""Test token construction and replay planning."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from common.config import load_config
from replayer import planning, replay
from replayer.options import ReplayOptions
from replayer.session import DroppedSession, plan_session
from replayer.tokens import ChatTokenizer
from tests.support.config import FIXTURES, TOKENIZER, TOKENIZER_REVISION
from traces.schema import Observation, Session, load_sessions, write_sessions

# SHA-256 of the pinned Qwen3 chat template that the replayed traces were rendered with.
QWEN3_CHAT_TEMPLATE_SHA256 = "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"


@pytest.fixture(scope="module")
def tok(tokenizer_available: bool) -> ChatTokenizer:
    if not tokenizer_available:
        pytest.skip(f"tokenizer {TOKENIZER} not available")
    return ChatTokenizer(TOKENIZER, revision=TOKENIZER_REVISION, chat_template_kwargs={"enable_thinking": False})


@pytest.fixture(scope="module")
def sessions() -> dict[str, Session]:
    return {s.session_id: s for s in load_sessions(FIXTURES)}


def test_initial_prompt_rejects_a_non_text_render(
    monkeypatch: pytest.MonkeyPatch, sessions: dict[str, Session]
) -> None:
    tokenizer = ChatTokenizer.__new__(ChatTokenizer)
    tokenizer.chat_template_kwargs = {}
    backend = SimpleNamespace(apply_chat_template=lambda *args, **kwargs: [1, 2])
    monkeypatch.setattr(tokenizer, "hf", backend, raising=False)

    with pytest.raises(TypeError, match="chat template must render one text prompt"):
        tokenizer.initial_prompt_ids(sessions["fixture:swe-like"])


def _render_append_only_reference(tok, messages, tools):
    rendered = tok.hf.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    header = "<|im_start|>assistant\n"
    preamble = "<think>\n\n</think>\n\n"
    before, *assistant_turns = rendered.split(header)
    assert assistant_turns[-1] == preamble
    # Full template rendering omits earlier generation-only preambles.

    return before + "".join(header + preamble + turn.removeprefix(preamble) for turn in assistant_turns)


def test_incremental_ids_preserve_generation_prompts(tok: ChatTokenizer, sessions: dict[str, Session]) -> None:
    s = sessions["fixture:swe-like"]
    ids = tok.initial_prompt_ids(s)
    messages = [{"role": "system", "content": s.system_prompt}, {"role": "user", "content": s.initial_user}]
    for turn in s.turns:
        # Use the recorded assistant text in place of generated tokens.
        assert turn.assistant_text is not None
        ids += tok.encode(turn.assistant_text)
        seg = tok.observation_segment_ids(turn.observations, (s.session_id, turn.turn_idx))

        ids += seg
        messages.append({"role": "assistant", "content": turn.assistant_text})
        messages += [{"role": "tool", "content": o.output_text} for o in turn.observations]
    assert ids == tok.encode(_render_append_only_reference(tok, messages, s.tools))


def test_parallel_and_user_observations_render_like_the_template(
    tok: ChatTokenizer, sessions: dict[str, Session]
) -> None:
    s = sessions["fixture:parallel"]
    ids = tok.initial_prompt_ids(s)
    messages = [{"role": "system", "content": s.system_prompt}, {"role": "user", "content": s.initial_user}]
    for turn in s.turns:
        ids += tok.encode("ok")
        ids += tok.observation_segment_ids(turn.observations, (s.session_id, turn.turn_idx))
        messages.append({"role": "assistant", "content": "ok"})

        messages += [
            {"role": "tool" if o.kind == "tool" else "user", "content": o.output_text} for o in turn.observations
        ]

    assert ids == tok.encode(_render_append_only_reference(tok, messages, s.tools))


def test_textless_session_uses_recorded_lengths_and_no_special_tokens(
    tok: ChatTokenizer, sessions: dict[str, Session]
) -> None:
    s = sessions["fixture:textless"]
    initial = tok.initial_prompt_ids(s)
    assert len(initial) == s.initial_len_tokens

    specials = tok.special_ids()
    seg = tok.observation_segment_ids(s.turns[1].observations, (s.session_id, 1))
    pieces = tok.segment_pieces(s.turns[1].observations)
    wrapper = sum(len(tok.encode(p)) for p in pieces)
    assert len(seg) == 2000 + wrapper

    filler = [t for t in seg if t not in specials]
    assert len(filler) == len(seg) - sum(1 for t in seg if t in specials)
    # Filler itself never contains special tokens: only the wrapper's do.
    n_special_in_wrapper = sum(1 for p in pieces for t in tok.encode(p) if t in specials)
    assert sum(1 for t in seg if t in specials) == n_special_in_wrapper
    # Deterministic per key.
    assert tok.observation_segment_ids(s.turns[1].observations, (s.session_id, 1)) == seg


def test_count_assistant_tokens_excludes_end_of_turn(tok: ChatTokenizer) -> None:
    body = tok.count_assistant_tokens("Hello there.")
    assert body == len(tok.encode("Hello there."))


def test_plan_truncates_to_budget_and_drops_impossible(tok: ChatTokenizer, sessions: dict[str, Session]) -> None:
    s = sessions["fixture:swe-like"]
    full = plan_session(s, tok, max_model_len=40960, margin=512)
    assert not full.truncated and len(full.turns) == len(s.turns)
    assert (
        full.total_tokens
        == len(full.initial_ids) + sum(t.max_tokens + len(t.segment_ids) for t in full.turns) + full.final_max_tokens
    )

    # Budget that fits the first two turns only.
    two = len(full.initial_ids) + sum(t.max_tokens + len(t.segment_ids) for t in full.turns[:2]) + full.final_max_tokens
    cut = plan_session(s, tok, max_model_len=two + 100, margin=100)
    assert cut.truncated and len(cut.turns) == 2 and cut.total_tokens <= two
    with pytest.raises(DroppedSession):
        plan_session(s, tok, max_model_len=len(full.initial_ids), margin=0)


@pytest.fixture
def qwen3_session(sessions: dict[str, Session]) -> Session:
    return sessions["fixture:swe-like"].model_copy(deep=True, update={"tools": None})


def _qwen3_messages(session: Session) -> list[dict[str, str]]:
    assert session.system_prompt is not None
    assert session.initial_user is not None
    return [
        {"role": "system", "content": session.system_prompt},
        {"role": "user", "content": session.initial_user},
    ]


def _qwen3_render(tok: ChatTokenizer, messages: list[dict[str, str]]) -> list[int]:
    rendered = tok.hf.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    assert isinstance(rendered, str)
    return tok.encode(rendered)


@pytest.mark.tokenizer
def test_qwen3_template_hash_pinned(qwen3_tokenizer: ChatTokenizer) -> None:
    template = qwen3_tokenizer.hf.chat_template
    assert isinstance(template, str)
    assert sha256(template.encode()).hexdigest() == QWEN3_CHAT_TEMPLATE_SHA256


@pytest.mark.tokenizer
def test_qwen3_initial_prompt_nonthinking(qwen3_tokenizer: ChatTokenizer, qwen3_session: Session) -> None:
    tok = qwen3_tokenizer
    ids = tok.initial_prompt_ids(qwen3_session)
    assert ids == _qwen3_render(tok, _qwen3_messages(qwen3_session))
    tail = tok.encode("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert ids[-len(tail) :] == tail


@pytest.mark.tokenizer
def test_qwen3_user_role_segment_matches_live_suffix(qwen3_tokenizer: ChatTokenizer, qwen3_session: Session) -> None:
    tok = qwen3_tokenizer
    messages = _qwen3_messages(qwen3_session)
    output = "<output>\nfile\n</output>"
    observation = Observation(role="user", name="ls", output_text=output, output_len_tokens=10)
    for _ in range(3):
        messages += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": output}]
        segment = tok.observation_segment_ids([observation], ("s",))
        assert _qwen3_render(tok, messages)[-len(segment) :] == segment


@pytest.mark.tokenizer
def test_qwen3_drift_is_think_blocks(qwen3_tokenizer: ChatTokenizer, qwen3_session: Session) -> None:
    tok = qwen3_tokenizer
    messages = _qwen3_messages(qwen3_session)
    incremental = _qwen3_render(tok, messages)
    observation = Observation(role="user", name="ls", output_text="file", output_len_tokens=1)
    for n in range(1, 4):
        messages += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "file"}]
        segment = tok.observation_segment_ids([observation], ("s",))
        incremental += tok.encode("ok") + segment

        assert len(incremental) - len(_qwen3_render(tok, messages)) == 4 * n


@pytest.mark.tokenizer
def test_qwen3_format_error_drift(qwen3_tokenizer: ChatTokenizer, qwen3_session: Session) -> None:
    tok = qwen3_tokenizer
    messages = _qwen3_messages(qwen3_session)
    malformed = "No action."
    output = "Format error"
    observation = Observation(kind="scaffold", output_text=output, output_len_tokens=2)

    segment = tok.observation_segment_ids([observation], ("s",))
    replayed_ids = _qwen3_render(tok, messages) + tok.encode(malformed) + segment
    live = _qwen3_render(tok, [*messages, {"role": "user", "content": output}])
    wrapper = tok.encode("<|im_start|>assistant\n<think>\n\n</think>\n\n" + malformed + "<|im_end|>\n")

    assert len(replayed_ids) - len(live) == len(wrapper)
    assert live[-len(segment) :] == segment


@pytest.mark.tokenizer
def test_qwen3_count_assistant_tokens_excludes_end_of_turn(qwen3_tokenizer: ChatTokenizer) -> None:
    tok = qwen3_tokenizer
    assert tok.count_assistant_tokens("Hello there.") == len(tok.encode("Hello there."))


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"chat_template_kwargs": {"tokenize": True}}, "cannot override replay options"),
        ({"chat_template_kwargs": {"enable_thinking": "false"}}, "enable_thinking must be a boolean"),
        ({"meta": {"tokenizer_revision": ["invalid"]}}, "tokenizer_revision must be a nonempty string"),
    ],
)
def test_schema_rejects_unusable_replay_metadata(
    sessions: dict[str, Session], update: dict[str, object], message: str
) -> None:
    session = sessions["fixture:swe-like"]
    with pytest.raises(ValueError, match=message):
        Session.model_validate(session.model_dump() | update)


@pytest.mark.parametrize("pinned", [False, True])
def test_tokenizer_mismatch_only_fails_for_pinned_traces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, pinned: bool
) -> None:
    class SyntheticTokenizer:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            assert not pinned, "reject a pinned mismatch before loading the replay tokenizer"

        def initial_prompt_ids(self, _session: Session) -> list[int]:
            return [1]

    monkeypatch.setattr(planning, "ChatTokenizer", SyntheticTokenizer)
    path = tmp_path / "input.jsonl"

    session = Session(
        session_id="test",
        source="test",
        tokenizer="capture/model",
        initial_len_tokens=1,
        final_len_tokens=1,
        turns=[],
        meta={"tokenizer_revision": "revision"} if pinned else {},
    )

    write_sessions(path, [session])
    cfg = load_config(
        None, [f"replay.sessions_file={path}", "model.tokenizer=replay/model", "replay.num_sessions=null"]
    )
    opts = ReplayOptions.from_config(cfg, "test")

    if pinned:
        with pytest.raises(ValueError, match="pinned trace tokenizer.*does not match replay tokenizer"):
            planning.build_plans(opts)
    else:
        [plan], _ = planning.build_plans(opts)
        assert plan.session_id == session.session_id
        assert "lengths are used as given" in caplog.text


@pytest.mark.parametrize(
    ("excluded_update", "message"),
    [
        ({"chat_template_kwargs": {"enable_thinking": True}}, "mixes chat_template_kwargs"),
        ({"meta": {}}, "mixes revisions"),
    ],
)
def test_build_plans_checks_tokenizer_agreement_only_for_eligible_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, excluded_update: dict[str, object], message: str
) -> None:
    class PinnedTokenizer:
        def __init__(
            self,
            name: str,
            _corpus: Path | None,
            _seed: int,
            *,
            revision: str | None,
            chat_template_kwargs: dict[str, object],
        ) -> None:
            assert name == "capture/model"
            assert revision == "capture-revision"
            assert chat_template_kwargs == {"enable_thinking": False}

        def initial_prompt_ids(self, _session: Session) -> list[int]:
            return [1]

    monkeypatch.setattr(planning, "ChatTokenizer", PinnedTokenizer)

    eligible = Session(
        session_id="eligible",
        source="capture",
        tokenizer="capture/model",
        initial_len_tokens=1,
        final_len_tokens=1,
        turns=[],
        chat_template_kwargs={"enable_thinking": False},
        meta={"tokenizer_revision": "capture-revision"},
    )

    excluded = eligible.model_copy(update={"session_id": "excluded", **excluded_update})
    path = tmp_path / "input.jsonl"
    write_sessions(path, [excluded, eligible])
    cfg = load_config(
        None, [f"replay.sessions_file={path}", "model.tokenizer=capture/model", "replay.num_sessions=null"]
    )
    opts = ReplayOptions.from_config(cfg, "test")

    with pytest.raises(ValueError, match=message):
        planning.build_plans(opts)

    [plan], report = planning.build_plans(opts, session_ids={eligible.session_id})
    assert plan.session_id == eligible.session_id
    assert (report["n_in_file"], report["n_eligible"], report["n_planned"]) == (2, 1, 1)


def test_replay_preserves_deployment_planning_imports() -> None:
    assert replay.ReplayOptions is ReplayOptions
    assert replay.build_plans is planning.build_plans
