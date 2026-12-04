"""Token construction and planning. Needs the Qwen tokenizer files."""

from __future__ import annotations

import pytest

from replayer.latency import LatencyModel
from replayer.session import DroppedSession, plan_session
from replayer.tokens import ChatTokenizer
from tests.conftest import FIXTURES, TEST_LATENCY, TOKENIZER, TOKENIZER_REVISION
from traces.schema import load_sessions

pytestmark = pytest.mark.usefixtures("needs_tokenizer")
GENERATION_HEADER = "<|im_start|>assistant\n"
EMPTY_REASONING = "<think>\n\n</think>\n\n"


@pytest.fixture(scope="module")
def tok() -> ChatTokenizer:
    return ChatTokenizer(TOKENIZER, revision=TOKENIZER_REVISION)


@pytest.fixture(scope="module")
def sessions():
    return {s.session_id: s for s in load_sessions(FIXTURES)}


def _without_historical_reasoning(text: str) -> str:
    # Qwen3's full render drops the empty reasoning block for some past
    # assistants. Append-only replay must keep the bytes it already sent.
    history, header, tail = text.rpartition(GENERATION_HEADER)
    return history.replace(GENERATION_HEADER + EMPTY_REASONING, GENERATION_HEADER) + header + tail


def _assert_matches_template(tok, ids, messages, tools):
    template = tok.hf.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    incremental = tok.hf.decode(ids)
    assert incremental.endswith(GENERATION_HEADER + EMPTY_REASONING)
    assert _without_historical_reasoning(incremental) == _without_historical_reasoning(template)


def test_incremental_ids_preserve_generation_prefixes(tok, sessions):
    s = sessions["fixture:swe-like"]
    ids = tok.initial_prompt_ids(s)
    messages = [{"role": "system", "content": s.system_prompt}, {"role": "user", "content": s.initial_user}]
    for turn in s.turns:
        ids += tok.encode(turn.assistant_text)  # stands in for the generated tokens
        seg, _ = tok.observation_segment_ids(turn.observations, (s.session_id, turn.turn_idx))
        ids += seg
        messages.append({"role": "assistant", "content": turn.assistant_text})
        messages += [{"role": "tool", "content": o.output_text} for o in turn.observations]
    assert tok.hf.decode(ids).count(GENERATION_HEADER + EMPTY_REASONING) == len(s.turns) + 1
    _assert_matches_template(tok, ids, messages, s.tools)


def test_parallel_and_user_observations_render_like_the_template(tok, sessions):
    s = sessions["fixture:parallel"]
    ids = tok.initial_prompt_ids(s)
    messages = [{"role": "system", "content": s.system_prompt}, {"role": "user", "content": s.initial_user}]
    for turn in s.turns:
        ids += tok.encode("ok")
        ids += tok.observation_segment_ids(turn.observations, (s.session_id, turn.turn_idx))[0]
        messages.append({"role": "assistant", "content": "ok"})
        messages += [{"role": "tool" if o.kind == "tool" else "user", "content": o.output_text} for o in turn.observations]
    _assert_matches_template(tok, ids, messages, s.tools)


def test_textless_session_uses_recorded_lengths_and_no_special_tokens(tok, sessions):
    s = sessions["fixture:textless"]
    initial = tok.initial_prompt_ids(s)
    assert len(initial) == s.initial_len_tokens
    specials = tok.special_ids()
    seg, lens = tok.observation_segment_ids(s.turns[1].observations, (s.session_id, 1))
    assert lens == [2000]
    pieces = tok.segment_pieces(s.turns[1].observations)
    wrapper = sum(len(tok.encode(p)) for p in pieces)
    assert len(seg) == 2000 + wrapper
    filler = [t for t in seg if t not in specials]
    assert len(filler) == len(seg) - sum(1 for t in seg if t in specials)
    # Filler itself never contains special tokens: only the wrapper's do.
    n_special_in_wrapper = sum(1 for p in pieces for t in tok.encode(p) if t in specials)
    assert sum(1 for t in seg if t in specials) == n_special_in_wrapper
    # Deterministic per key.
    assert tok.observation_segment_ids(s.turns[1].observations, (s.session_id, 1))[0] == seg


def test_count_assistant_tokens_excludes_end_of_turn(tok):
    body = tok.count_assistant_tokens("Hello there.")
    assert body == len(tok.encode("Hello there."))


def test_plan_truncates_to_budget_and_drops_impossible(tok, sessions):
    lm = LatencyModel(TEST_LATENCY)
    s = sessions["fixture:swe-like"]
    full = plan_session(s, tok, lm, max_model_len=32768, margin=512)
    assert not full.truncated and len(full.turns) == len(s.turns)
    assert full.total_tokens == len(full.initial_ids) + sum(t.max_tokens + len(t.segment_ids) for t in full.turns) + full.final_max_tokens
    # Budget that fits the first two turns only.
    two = len(full.initial_ids) + sum(t.max_tokens + len(t.segment_ids) for t in full.turns[:2]) + full.final_max_tokens
    cut = plan_session(s, tok, lm, max_model_len=two + 100, margin=100)
    assert cut.truncated and len(cut.turns) == 2 and cut.total_tokens <= two
    with pytest.raises(DroppedSession):
        plan_session(s, tok, lm, max_model_len=len(full.initial_ids), margin=0)
