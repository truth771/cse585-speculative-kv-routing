"""Token-ID construction with the serving model's chat template.

The replayer works in token IDs end to end. A session's context grows only by
appending, so every request's prompt is an exact token prefix of the next one
(required by prefix caching and by NIXL bidirectional transfer):

    initial = template(system + tools + user) ending in the assistant header
    after each turn: + generated IDs (from vLLM) + observation segment
    observation segment = end-of-turn + wrapped observations + assistant header

The wrapper text is discovered by rendering the tokenizer's own chat template
with placeholder strings, so nothing here is specific to one model family.
For Qwen2.5 a tool result segment is:

    <|im_end|>\\n<|im_start|>user\\n<tool_response>\\n{output}\\n</tool_response><|im_end|>\\n<|im_start|>assistant\\n
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from common.util import stable_hash
from traces.schema import Observation, Session

_ASSISTANT_PH = "<<<__ASSISTANT__>>>"
_SYSTEM_PH = "<<<__SYSTEM__>>>"
_USER_PH = "<<<__USER__>>>"


def _obs_ph(i: int) -> str:
    return f"<<<__OBS_{i}__>>>"


# Observation kind -> chat role used to render it.
ROLE_FOR_KIND = {"tool": "tool", "user": "user", "scaffold": "user"}


class FillerSource:
    """Deterministic filler token IDs for observations without text.

    With a corpus file, filler is a window of the tokenized corpus. Without
    one, IDs are drawn from the regular vocabulary with special and added
    tokens excluded, so filler can never contain a control token.
    Attention cost does not depend on token values for a dense model, so
    either is fine for systems measurements.
    """

    def __init__(self, hf_tokenizer: Any, corpus_path: str | Path | None, seed: int, max_corpus_tokens: int = 2_000_000):
        self.seed = seed
        self._corpus: np.ndarray | None = None
        if corpus_path:
            text = Path(corpus_path).read_text(errors="ignore")
            ids = hf_tokenizer.encode(text, add_special_tokens=False)[:max_corpus_tokens]
            if len(ids) < 1024:
                raise ValueError(f"filler corpus {corpus_path} is too small ({len(ids)} tokens)")
            self._corpus = np.asarray(ids, dtype=np.int64)
        special = set(hf_tokenizer.all_special_ids)
        special |= set(getattr(hf_tokenizer, "added_tokens_decoder", {}).keys())
        base_vocab = int(hf_tokenizer.vocab_size)
        allowed = np.setdiff1d(np.arange(base_vocab, dtype=np.int64), np.fromiter(special, dtype=np.int64))
        self._allowed = allowed

    def ids(self, n: int, key: Sequence[Any]) -> list[int]:
        if n <= 0:
            return []
        rng = np.random.default_rng([self.seed, stable_hash(*key)])
        if self._corpus is not None:
            if n >= len(self._corpus):
                reps = n // len(self._corpus) + 1
                return np.tile(self._corpus, reps)[:n].tolist()
            start = int(rng.integers(0, len(self._corpus) - n))
            return self._corpus[start : start + n].tolist()
        return rng.choice(self._allowed, size=n).tolist()


class ChatTokenizer:
    """Render prompts and incremental segments with one tokenizer and template configuration.

    All renders use the same template variables, including those used to
    discover observation wrappers. Keep the options fixed after construction:
    cached wrappers are keyed only by their rendered roles.
    """

    def __init__(
        self,
        name_or_path: str,
        filler_corpus: str | Path | None = None,
        filler_seed: int = 0,
        *,
        revision: str | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Load a tokenizer and set the variables used for every template render.

        Args:
            name_or_path: Model repository or local tokenizer directory.
            filler_corpus: Corpus path for synthetic text, or None to sample tokenizer vocabulary IDs.
            filler_seed: Seed for deterministic filler selection.
            revision: Tokenizer repository revision, or None for the default revision.
            chat_template_kwargs: Render variables from the trace, or None for template defaults.
        """
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(name_or_path, revision=revision)
        if tokenizer is None or not getattr(tokenizer, "chat_template", None):
            raise ValueError(f"tokenizer {name_or_path} has no chat template")

        self.name = name_or_path
        self.revision = revision
        self.hf = tokenizer
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        self.filler = FillerSource(self.hf, filler_corpus, filler_seed)
        self._segment_pieces = lru_cache(maxsize=256)(self._segment_pieces_uncached)

    # ---- basic encoding -------------------------------------------------

    def encode(self, text: str) -> list[int]:
        return list(self.hf.encode(text, add_special_tokens=False))

    def count_text_tokens(self, text: str) -> int:
        return len(self.encode(text))

    def special_ids(self) -> set[int]:
        out = set(self.hf.all_special_ids)
        out |= set(getattr(self.hf, "added_tokens_decoder", {}).keys())
        return out

    def _render(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, add_generation_prompt: bool
    ) -> str:
        return self.hf.apply_chat_template(
            messages,
            tools=tools,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            **self.chat_template_kwargs,
        )

    # ---- initial prompt ---------------------------------------------------

    def initial_prompt_ids(self, session: Session) -> list[int]:
        """Rendered system + tools + user, ending with the assistant header."""
        if session.has_text:
            messages = []
            if session.system_prompt is not None:
                messages.append({"role": "system", "content": session.system_prompt})
            messages.append({"role": "user", "content": session.initial_user or ""})
            return self.encode(self._render(messages, session.tools, add_generation_prompt=True))
        # Text-less session: template skeleton with filler in the user slot.
        text = self._render(
            [{"role": "system", "content": _SYSTEM_PH}, {"role": "user", "content": _USER_PH}],
            session.tools,
            add_generation_prompt=True,
        )
        before_sys, rest = _split_once(text, _SYSTEM_PH)
        between, after_user = _split_once(rest, _USER_PH)
        skeleton = self.encode(before_sys) + self.encode(between)
        tail = self.encode(after_user)
        target = int(session.initial_len_tokens or 0)
        n_fill = max(1, target - len(skeleton) - len(tail))
        return skeleton + self.filler.ids(n_fill, (session.session_id, "initial")) + tail

    # ---- observation segments --------------------------------------------

    def _segment_pieces_uncached(self, roles: tuple[str, ...]) -> tuple[str, ...]:
        """Literal template text around each observation, starting right
        after the assistant message content. Returns len(roles)+1 pieces."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "U"},
            {"role": "assistant", "content": _ASSISTANT_PH},
        ]
        messages += [{"role": role, "content": _obs_ph(i)} for i, role in enumerate(roles)]
        text = self._render(messages, None, add_generation_prompt=True)
        _, seg = _split_once(text, _ASSISTANT_PH)
        pieces = []
        for i in range(len(roles)):
            head, seg = _split_once(seg, _obs_ph(i))
            pieces.append(head)
        pieces.append(seg)
        return tuple(pieces)

    def segment_pieces(self, observations: Sequence[Observation]) -> tuple[str, ...]:
        """Return wrappers for the roles seen by the model during capture.

        For example, mini-SWE-agent delivers command results as user messages;
        using the tool role would add tags the model did not see.
        """
        roles = tuple(o.role or ROLE_FOR_KIND[o.kind] for o in observations)
        return self._segment_pieces(roles)

    def observation_segment_ids(self, observations: Sequence[Observation], key: Sequence[Any]) -> tuple[list[int], list[int]]:
        """Token IDs appended after a turn's generated tokens.

        Returns (segment_ids, content_lens) where content_lens[i] is the
        number of tokens used for observation i's content.
        """
        pieces = self.segment_pieces(observations)
        if all(o.output_text is not None for o in observations):
            # Encode as one string so boundaries match a full template render.
            text = pieces[0]
            for obs, piece in zip(observations, pieces[1:]):
                text += obs.output_text + piece  # type: ignore[operator]
            ids = self.encode(text)
            content_lens = [self.count_text_tokens(o.output_text) for o in observations]  # type: ignore[arg-type]
            return ids, content_lens
        ids = self.encode(pieces[0])
        content_lens = []
        for i, (obs, piece) in enumerate(zip(observations, pieces[1:])):
            if obs.output_text is not None:
                content = self.encode(obs.output_text)
            else:
                content = self.filler.ids(obs.output_len_tokens, (*key, i))
            content_lens.append(len(content))
            ids += content + self.encode(piece)
        return ids, content_lens

    # ---- helpers for converters ---------------------------------------------

    def count_assistant_tokens(self, content: str | None, tool_calls: list[dict[str, Any]] | None = None) -> int:
        """Tokens of an assistant message (content + rendered tool calls),
        excluding the end-of-turn marker. ``tool_calls`` use the OpenAI
        format with ``arguments`` as a dict."""
        base = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
        prefix = self._render(base, None, add_generation_prompt=True)
        msg: dict[str, Any] = {"role": "assistant", "content": content or ""}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        full = self._render(base + [msg], None, add_generation_prompt=False)
        if not full.startswith(prefix):
            raise ValueError("chat template is not prefix-stable; cannot isolate the assistant message")
        body = full[len(prefix) :]
        # Strip the end-of-turn text: the longest suffix of the body that
        # starts an observation segment (e.g. "<|im_end|>\n" for ChatML).
        seg0 = self._segment_pieces(("tool",))[0]
        for k in range(len(body), 0, -1):
            if seg0.startswith(body[-k:]):
                body = body[:-k]
                break
        return max(1, self.count_text_tokens(body))


def _split_once(text: str, marker: str) -> tuple[str, str]:
    if text.count(marker) != 1:
        raise ValueError(f"chat template rendered placeholder {marker!r} {text.count(marker)} times; expected 1")
    head, tail = text.split(marker)
    return head, tail
