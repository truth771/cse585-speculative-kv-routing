r"""Token-ID construction with the serving model's chat template.

The replayer works in token IDs end to end. A session's context grows only by
appending, so every request's prompt is an exact token prefix of the next one
(required by prefix caching and by NIXL bidirectional transfer):

    initial = template(system + tools + user) ending in the assistant header
    after each turn: + generated IDs (from vLLM) + observation segment
    observation segment = end-of-turn + wrapped observations + assistant header

The wrapper text is discovered by rendering the tokenizer's own chat template
with placeholder strings, so nothing here is specific to one model family.
For Qwen2.5 a tool result segment is:

    <|im_end|>\n<|im_start|>user\n<tool_response>\n{output}\n</tool_response><|im_end|>\n<|im_start|>assistant\n
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from common.util import stable_hash
from traces.schema import Observation, Session

_ASSISTANT_PH = "<<<__ASSISTANT__>>>"
_SYSTEM_PH = "<<<__SYSTEM__>>>"
_USER_PH = "<<<__USER__>>>"


def _obs_ph(i: int) -> str:
    """Compute the obs ph.

    Args:
        i: I as a number.

    Returns:
        The formatted text.
    """
    return f"<<<__OBS_{i}__>>>"


ROLE_FOR_KIND = {"tool": "tool", "user": "user", "scaffold": "user"}


class FillerSource:
    """Deterministic filler token IDs for observations without text.

    With a corpus file, filler is a window of the tokenized corpus. Without
    one, IDs are drawn from the regular vocabulary with special and added
    tokens excluded, so filler can never contain a control token.
    Attention cost does not depend on token values for a dense model, so
    either is fine for systems measurements.

    Load a corpus if supplied and build the pool of regular token IDs.

    Args:
        hf_tokenizer: Hf tokenizer whose encode is read.
        corpus_path: Corpus path used by this function.
        seed: Seed as a number.
        max_corpus_tokens: Max corpus tokens as a number.

    Raises:
        ValueError: Filler corpus is too small ( tokens).
    """

    def __init__(
        self, hf_tokenizer: Any, corpus_path: str | Path | None, seed: int, max_corpus_tokens: int = 2_000_000
    ) -> None:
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
        """Return deterministic filler IDs for the given segment key.

        Args:
            n: Number of passed to choice.
            key: Key used by this function.

        Returns:
            The ids.
        """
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

    Load a tokenizer and set the variables used for every template render.

    Args:
        name_or_path: Model repository or local tokenizer directory.
        filler_corpus: Corpus path for synthetic text, or None to sample tokenizer vocabulary IDs.
        filler_seed: Seed for deterministic filler selection.
        revision: Tokenizer repository revision, or None for the default revision.
        chat_template_kwargs: Render variables from the trace, or None for template defaults.

    Raises:
        ValueError: Tokenizer has no chat template.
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

    def encode(self, text: str) -> list[int]:
        """Encode text without adding template or control tokens.

        Args:
            text: Text passed to encode.

        Returns:
            The encode.
        """
        return list(self.hf.encode(text, add_special_tokens=False))

    def count_text_tokens(self, text: str) -> int:
        """Count token IDs produced by encoding the supplied text.

        Args:
            text: Text passed to encode.

        Returns:
            The count text tokens.
        """
        return len(self.encode(text))

    def special_ids(self) -> set[int]:
        """Return the special and added IDs excluded from filler.

        Returns:
            The special ids.
        """
        out = set(self.hf.all_special_ids)
        out |= set(getattr(self.hf, "added_tokens_decoder", {}).keys())
        return out

    def _render(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, add_generation_prompt: bool
    ) -> str:
        """Render.

        Args:
            messages: Messages passed to apply chat template.
            tools: Tools used by this function.
            add_generation_prompt: Add generation prompt passed to apply chat template.

        Returns:
            The text.

        Raises:
            TypeError: Chat template must render one text prompt.
        """
        template_tools: list[dict[str, Any] | Callable[..., Any]] | None = None if tools is None else [*tools]
        text = self.hf.apply_chat_template(
            messages,
            tools=template_tools,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            **self.chat_template_kwargs,
        )

        if not isinstance(text, str):
            raise TypeError("chat template must render one text prompt")
        return text

    def initial_prompt_ids(self, session: Session) -> list[int]:
        """Return the rendered prompt through the first assistant header.

        Args:
            session: Session whose has text is read.

        Returns:
            The initial prompt ids.
        """
        if session.has_text:
            messages = []
            if session.system_prompt is not None:
                messages.append({"role": "system", "content": session.system_prompt})
            messages.append({"role": "user", "content": session.initial_user or ""})
            return self.encode(self._render(messages, session.tools, add_generation_prompt=True))

        # Put filler only in the user slot so the prompt keeps its template structure.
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

    def _segment_pieces_uncached(self, roles: tuple[str, ...]) -> tuple[str, ...]:
        """Extract the template text between generated content and observations.

        The final piece follows the last observation.

        Args:
            roles: Roles used by this function.

        Returns:
            The segment pieces uncached.
        """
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

        Args:
            observations: Observations used by this function.

        Returns:
            The segment pieces.
        """
        roles = tuple(o.role or ROLE_FOR_KIND[o.kind] for o in observations)
        return self._segment_pieces(roles)

    def observation_segment_ids(self, observations: Sequence[Observation], key: Sequence[Any]) -> list[int]:
        """Return the token IDs appended after a turn's generated tokens.

        Args:
            observations: Observations passed to segment pieces.
            key: Key used by this function.

        Returns:
            The observation segment ids.
        """
        pieces = self.segment_pieces(observations)
        if all(o.output_text is not None for o in observations):
            # Encode as one string so boundaries match a full template render.
            text = pieces[0]
            for obs, piece in zip(observations, pieces[1:], strict=True):
                text += (obs.output_text or "") + piece
            return self.encode(text)

        ids = self.encode(pieces[0])
        for i, (obs, piece) in enumerate(zip(observations, pieces[1:], strict=True)):
            if obs.output_text is not None:
                content = self.encode(obs.output_text)
            else:
                content = self.filler.ids(obs.output_len_tokens, (*key, i))
            ids += content + self.encode(piece)
        return ids

    def count_assistant_tokens(self, content: str | None, tool_calls: list[dict[str, Any]] | None = None) -> int:
        """Count the assistant message and tool calls before the end marker.

        Tool calls use OpenAI function objects with dictionary arguments.

        Args:
            content: Content text.
            tool_calls: Tool calls used by this function.

        Returns:
            The count assistant tokens.

        Raises:
            ValueError: Chat template is not prefix-stable; cannot isolate the assistant message.
        """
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
    """Split the once.

    Args:
        text: Text whose count is read.
        marker: Marker passed to count.

    Returns:
        The head and the tail.

    Raises:
        ValueError: Chat template rendered placeholder times; expected 1.
    """
    if text.count(marker) != 1:
        raise ValueError(f"chat template rendered placeholder {marker!r} {text.count(marker)} times; expected 1")
    head, tail = text.split(marker)
    return head, tail
