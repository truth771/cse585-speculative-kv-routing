"""Lab-only argument-aware and assistant-text predictors (Family B).

Each predictor isolates one clean signal from tool arguments or pre-call
assistant text: compound shell normalization, explicit output bounds, or
assistant-text linear classification. The shipped ``arg_subcommand_hierarchy``
and ``arg_hashed_linear`` designs are scored through
``analysis.predictors.shipped``.
"""

from __future__ import annotations

import bisect
import math
import re
import zlib
from collections import defaultdict, deque
from typing import Any

import numpy as np

from analysis.predictors.base import BasePredictor
from proxy.predictor import Estimate, Source, TurnContext
from proxy.predictors.base import NUM_LENGTH_BINS, bin_index, cdf_tail_prob
from proxy.predictors.features import bash_modifier, normalize_exe, primary_bash_tokens
from proxy.predictors.models import softmax

_SETUP_CMDS = frozenset(
    {"cd", "export", "unset", "source", ".", "mkdir", "touch", "rm", "mv", "cp", "chmod", "venv", "conda"}
)

_HEAD_TAIL_CAP = re.compile(r"\b(?:head|tail)\b[^\n|;]*(?:-n\s*(\d+)|-(\d+))")
_SED_RANGE = re.compile(r"\bsed\b[^\n|;]*-n\s*['\"]?(\d+)\s*,\s*(\d+)p")
_REDIRECT_OUT = re.compile(r"(?:^|\s)(?:1?>|>>)\s*(?!&)\S+")
_WORD_RE = re.compile(r"[a-z0-9_]+")
_WAIT_WINDOW = 512


def _valid_wait(wait_s: float | None) -> float | None:
    """Compute the valid wait.

    Args:
        wait_s: Wait s as a number.

    Returns:
        The valid wait, or nothing when it is absent.
    """
    if wait_s is None or not math.isfinite(wait_s) or wait_s < 0:
        return None
    return float(wait_s)


def _tail_count(lengths: list[int], threshold_tokens: float) -> int:
    """Compute the tail count.

    Args:
        lengths: Lengths passed to bisect left.
        threshold_tokens: Threshold tokens passed to isinf.

    Returns:
        The tail count.
    """
    if not lengths or (math.isinf(threshold_tokens) and threshold_tokens > 0):
        return 0
    if math.isinf(threshold_tokens):
        return len(lengths)
    return len(lengths) - bisect.bisect_left(lengths, threshold_tokens)


def _command_string(call: dict[str, Any]) -> str | None:
    """Compute the command string.

    Args:
        call: Call used by this function.

    Returns:
        The skel, or nothing when it is absent.
    """
    args = call.get("args")
    if isinstance(args, dict) and isinstance(args.get("command"), str) and args["command"]:
        return args["command"]
    skel = call.get("command_skeleton")
    if isinstance(skel, str) and skel:
        return skel
    return None


def improved_category_key(turn: TurnContext) -> str | None:
    """Compute a normalized tool key that resolves compound bash wrappers.

    Skips leading directory changes, environment setups, and setup commands,
    normalizes Python/pip/grep aliases, and appends output pipe modifiers.

    Args:
        turn: Pre-return features for one turn.

    Returns:
        Normalized category string, or ``None`` if the turn has no tool calls.
    """
    if not turn.tool_calls:
        cats = [c for c in turn.categories if c is not None]
        return cats[0] if cats else None

    call = turn.tool_calls[0]
    name = call.get("name") or (turn.categories[0] if turn.categories else None)
    if not name:
        return None

    cmd = _command_string(call)
    if cmd is not None and name in ("shell", "bash", "Bash", "execute_bash", "exec_command"):
        exe, _, _ = primary_bash_tokens(cmd)
        return f"{exe}{bash_modifier(cmd)}"

    exes = call.get("executables")
    if isinstance(exes, (list, tuple)) and exes:
        primary = normalize_exe(str(exes[-1] if str(exes[0]) in _SETUP_CMDS and len(exes) > 1 else exes[0]))
        return f"{primary}{bash_modifier(cmd or '')}"

    return str(name)


def _span_cap(span: int) -> str:
    """Map a line span to a named output cap.

    Args:
        span: Inclusive line or row count.

    Returns:
        ``cap_tiny``, ``cap_medium``, or ``cap_large``.
    """
    if span <= 25:
        return "cap_tiny"
    if span <= 120:
        return "cap_medium"
    return "cap_large"


def _cap_from_args(call: dict[str, Any], args: dict[str, Any]) -> str | None:
    """Read an explicit cap from structured tool arguments.

    Args:
        call: First tool call on the turn.
        args: Argument mapping from that call.

    Returns:
        A cap name, or None when the arguments do not bound the output.
    """
    sub_cmd = str(args.get("command") or "").lower()
    if call.get("name") == "str_replace_editor" and sub_cmd in {"str_replace", "create", "insert"}:
        return "suppressed"

    if "view_range" in args:
        nums = [int(piece) for piece in re.findall(r"\d+", str(args["view_range"]))]
        if len(nums) >= 2 and nums[1] >= nums[0]:
            return _span_cap(nums[1] - nums[0] + 1)

    for key in ("limit", "top_k", "max_results", "n"):
        val = args.get(key)

        if isinstance(val, (int, str)) and str(val).isdigit():
            k = int(val)

            if k <= 3:
                return "cap_tiny"

            if k <= 15:
                return "cap_medium"

            return "cap_large"

    return None


def _cap_from_command(lower: str) -> str | None:
    """Read an output cap from a shell command.

    Args:
        lower: Lowercased command text.

    Returns:
        A cap name, or None when the command does not bound its output.
    """
    if "<<" in lower or "/dev/null" in lower or _REDIRECT_OUT.search(lower):
        return "suppressed"
    if "| wc" in lower or "|wc" in lower:
        return "cap_tiny"

    if match := _HEAD_TAIL_CAP.search(lower):
        return _span_cap(int(match.group(1) or match.group(2)))
    if match := _SED_RANGE.search(lower):
        return _span_cap(max(1, int(match.group(2)) - int(match.group(1)) + 1))
    if "| head" in lower or "|head" in lower or "| tail" in lower or "|tail" in lower:
        return "cap_tiny"

    return None


def classify_output_cap(turn: TurnContext) -> str:
    """Classify a tool call by explicit output caps or stdout suppression.

    Args:
        turn: Pre-return features for one turn.

    Returns:
        One of ``suppressed``, ``cap_tiny``, ``cap_medium``, ``cap_large``,
        or ``unbounded``.
    """
    if not turn.tool_calls:
        return "unbounded"

    call = turn.tool_calls[0]
    args = call.get("args") if isinstance(call.get("args"), dict) else {}
    cmd = _command_string(call) or ""
    lower = cmd.lower()

    if isinstance(args, dict):
        capped = _cap_from_args(call, args)
        if capped is not None:
            return capped

    capped = _cap_from_command(lower)
    if capped is not None:
        return capped

    return "unbounded"


class CompoundKeyPredictor(BasePredictor):
    """Beta-shrunk predictor keyed by normalized compound bash commands.

    Initialize shrinkage strength and history containers.

    Args:
        prior_strength: Prior strength as a number.
    """

    name = "arg_compound_key"
    family = "argument"
    supports_args = True

    def __init__(self, prior_strength: float = 5.0) -> None:
        self.prior_strength = prior_strength
        self._global_lengths: list[int] = []
        self._global_waits: deque[float] = deque(maxlen=_WAIT_WINDOW)
        self._key_lengths: dict[str, list[int]] = defaultdict(list)
        self._key_waits: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=_WAIT_WINDOW))

    def predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Estimate tail probability using the compound-normalized command key.

        Args:
            turn: Turn passed to improved category key.
            threshold_tokens: Threshold tokens passed to tail count.

        Returns:
            The Estimate.
        """
        key = improved_category_key(turn)
        n_global = len(self._global_lengths)
        if n_global == 0 or key is None:
            return Estimate(0.0, (), "default", n_global)

        k_global = _tail_count(self._global_lengths, threshold_tokens)
        p_global = (k_global + 0.5) / (n_global + 1.0)
        lengths = self._key_lengths.get(key)
        n_key = len(lengths) if lengths is not None else 0
        k_key = _tail_count(lengths, threshold_tokens) if lengths else 0
        p_long = (k_key + self.prior_strength * p_global) / (n_key + self.prior_strength)

        waits = self._key_waits.get(key)
        selected_waits = waits if waits is not None and len(waits) >= 3 else self._global_waits
        source: Source = "category" if n_key > 0 else "global"
        return Estimate(p_long, tuple(selected_waits), source, n_key if n_key > 0 else n_global)

    def update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Record outcome under the normalized compound key.

        Args:
            turn: Turn passed to improved category key.
            append_tokens: Append tokens as a number.
            wait_s: Wait s passed to valid wait.
        """
        valid_wait = _valid_wait(wait_s)
        if valid_wait is not None:
            self._global_waits.append(valid_wait)

        key = improved_category_key(turn)
        if key is None:
            return
        bisect.insort(self._global_lengths, int(append_tokens))
        bisect.insort(self._key_lengths[key], int(append_tokens))
        if valid_wait is not None:
            self._key_waits[key].append(valid_wait)


class ArgumentCapPredictor(BasePredictor):
    """Predict output size using explicit line caps, view ranges, and redirections.

    Initialize shrinkage weights for cap classes and (tool, cap) pairs.

    Args:
        m_cap: M cap as a number.
        m_pair: M pair as a number.
    """

    name = "arg_caps_heuristic"
    family = "argument"
    supports_args = True

    def __init__(self, m_cap: float = 4.0, m_pair: float = 4.0) -> None:
        self.m_cap = m_cap
        self.m_pair = m_pair
        self._global_lengths: list[int] = []
        self._global_waits: deque[float] = deque(maxlen=_WAIT_WINDOW)
        self._cap_lengths: dict[str, list[int]] = defaultdict(list)
        self._pair_lengths: dict[tuple[str, str], list[int]] = defaultdict(list)
        self._cat_waits: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=_WAIT_WINDOW))

    def predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Back off from (category, cap_class) to cap_class to global rate.

        Args:
            turn: Turn whose categories is read.
            threshold_tokens: Threshold tokens passed to tail count.

        Returns:
            The Estimate.
        """
        cats = [c for c in turn.categories if c is not None]
        n_global = len(self._global_lengths)
        if n_global == 0 or not cats:
            return Estimate(0.0, (), "default", n_global)

        cat = cats[0]
        cap = classify_output_cap(turn)
        k_g = _tail_count(self._global_lengths, threshold_tokens)
        p_g = (k_g + 0.5) / (n_global + 1.0)

        cap_lens = self._cap_lengths.get(cap)
        n_cap = len(cap_lens) if cap_lens is not None else 0
        k_cap = _tail_count(cap_lens, threshold_tokens) if cap_lens else 0
        p_cap = (k_cap + self.m_cap * p_g) / (n_cap + self.m_cap)

        pair_lens = self._pair_lengths.get((cat, cap))
        n_pair = len(pair_lens) if pair_lens is not None else 0
        k_pair = _tail_count(pair_lens, threshold_tokens) if pair_lens else 0
        p_pair = (k_pair + self.m_pair * p_cap) / (n_pair + self.m_pair)

        if cap == "suppressed" and n_pair < 3 and n_cap < 3:
            p_pair *= 0.25

        c_waits = self._cat_waits.get(cat)
        waits = c_waits if c_waits is not None and len(c_waits) >= 3 else self._global_waits
        source: Source = "category" if (n_pair or n_cap) else "global"
        return Estimate(p_pair, tuple(waits), source, n_pair or n_cap or n_global)

    def update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Record observed length under global, cap_class, and (category, cap_class).

        Args:
            turn: Turn whose categories is read.
            append_tokens: Append tokens as a number.
            wait_s: Wait s passed to valid wait.
        """
        valid_wait = _valid_wait(wait_s)
        if valid_wait is not None:
            self._global_waits.append(valid_wait)

        cats = [c for c in turn.categories if c is not None]
        if not cats:
            return

        cat = cats[0]
        cap = classify_output_cap(turn)
        bisect.insort(self._global_lengths, int(append_tokens))
        bisect.insort(self._cap_lengths[cap], int(append_tokens))
        bisect.insort(self._pair_lengths[(cat, cap)], int(append_tokens))

        if valid_wait is not None:
            self._cat_waits[cat].append(valid_wait)


def hash_feature(token: str, dim: int) -> int:
    """Hash the feature.

    Args:
        token: Token whose encode is read.
        dim: Dim as a number.

    Returns:
        The hash feature.
    """
    return zlib.crc32(token.encode("utf-8")) % dim


class _OnlineHashedSoftmax:
    """Shared AdaGrad multi-bin softmax linear classifier over hashed string tokens.

    Args:
        dim: Dim as a number.
        lr: Lr as a number.
        l2: L2 as a number.
    """

    def __init__(self, dim: int = 2048, lr: float = 0.2, l2: float = 1e-4) -> None:
        self.dim = dim
        self.lr = lr
        self.l2 = l2

        self.weights = np.zeros((dim, NUM_LENGTH_BINS), dtype=np.float64)
        self.bias = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)
        self.acc_w = np.full((dim, NUM_LENGTH_BINS), 1e-2, dtype=np.float64)
        self.acc_b = np.full(NUM_LENGTH_BINS, 1e-2, dtype=np.float64)
        self.n_seen = 0

        self._global_waits: deque[float] = deque(maxlen=_WAIT_WINDOW)
        self._cat_waits: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=_WAIT_WINDOW))

    def predict_probs(self, indices: list[int]) -> np.ndarray:
        """Compute the 12-bin probability vector for a sparse active feature index list.

        Args:
            indices: Indices used by this function.

        Returns:
            The softmax.
        """
        logits = self.bias.copy()
        if indices:
            logits += self.weights[indices].sum(axis=0)
        return softmax(logits)

    def step(self, indices: list[int], append_tokens: int, wait_s: float | None, cat: str | None) -> None:
        """Perform one online AdaGrad softmax cross-entropy update.

        Args:
            indices: Indices passed to predict probs.
            append_tokens: Append tokens passed to bin index.
            wait_s: Wait s passed to valid wait.
            cat: Cat text.
        """
        valid_wait = _valid_wait(wait_s)
        if valid_wait is not None:
            self._global_waits.append(valid_wait)
            if cat is not None:
                self._cat_waits[cat].append(valid_wait)

        target_bin = bin_index(append_tokens)
        probs = self.predict_probs(indices)
        grad = probs
        grad[target_bin] -= 1.0

        self.acc_b += grad * grad
        self.bias -= (self.lr / np.sqrt(self.acc_b)) * grad

        if indices:
            uniq = np.array(sorted(set(indices)), dtype=np.int64)
            w_sub = self.weights[uniq]
            g_w = grad[None, :] + self.l2 * w_sub
            self.acc_w[uniq] += g_w * g_w
            self.weights[uniq] = w_sub - (self.lr / np.sqrt(self.acc_w[uniq])) * g_w

        self.n_seen += 1


class AssistantTextLinearPredictor(BasePredictor):
    """Online AdaGrad 12-bin softmax using only pre-call assistant text.

    Initialize the assistant-text linear classifier.

    Args:
        dim: Dim passed to Online Hashed Softmax.
        lr: Lr passed to Online Hashed Softmax.
        l2: L2 passed to Online Hashed Softmax.
    """

    name = "assistant_text_linear"
    family = "argument"
    supports_assistant_text = True

    def __init__(self, dim: int = 2048, lr: float = 0.2, l2: float = 1e-4) -> None:
        self.dim = dim
        self._model = _OnlineHashedSoftmax(dim=dim, lr=lr, l2=l2)

    def _indices(self, turn: TurnContext) -> list[int]:
        """Compute the indices.

        Args:
            turn: Turn whose assistant text is read.

        Returns:
            The indices.
        """
        text = (turn.assistant_text or "").strip().lower()[:500]
        if not text:
            return []
        words = _WORD_RE.findall(text)[:80]
        tokens = [f"u:{w}" for w in words]
        tokens.extend(f"b:{words[i]}_{words[i + 1]}" for i in range(len(words) - 1))
        tokens.append(f"tlen:{int(math.log1p(len(text)))}")
        return [hash_feature(t, self.dim) for t in tokens]

    def predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Predict tail probability solely from pre-call assistant reasoning text.

        Args:
            turn: Turn whose categories is read.
            threshold_tokens: Threshold tokens passed to cdf tail prob.

        Returns:
            The Estimate.
        """
        if self._model.n_seen == 0 or not any(c is not None for c in turn.categories):
            return Estimate(0.0, (), "default", self._model.n_seen)

        probs = self._model.predict_probs(self._indices(turn))
        p_long = cdf_tail_prob(probs, threshold_tokens)
        cats = [c for c in turn.categories if c is not None]
        cat_waits = self._model._cat_waits.get(cats[0]) if cats else None
        waits = cat_waits if cat_waits is not None and len(cat_waits) >= 3 else self._model._global_waits
        return Estimate(p_long, tuple(waits), "category" if turn.assistant_text else "global", self._model.n_seen)

    def update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Update assistant-text linear weights after observing append length.

        Args:
            turn: Turn whose categories is read.
            append_tokens: Append tokens passed to step.
            wait_s: Wait s passed to step.
        """
        cats = [c for c in turn.categories if c is not None]
        if not cats:
            return
        cat = cats[0] if len(cats) == 1 else None
        self._model.step(self._indices(turn), append_tokens, wait_s, cat)
