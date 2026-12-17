"""Argument-aware predictors and command feature extractors for live proxy routing."""

from __future__ import annotations

import hashlib
import math
import re
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from posixpath import basename
from typing import Any

import numpy as np

from proxy.predictor import Estimate, Source, TurnContext
from proxy.predictors.base import (
    NUM_LENGTH_BINS,
    LabeledTurn,
    ProxyPredictor,
    bin_index,
    cdf_tail_prob,
    extract_primary_raw_text,
    has_tool,
    pack_lru_table,
    record_lru_bin,
    state_array,
    unpack_lru_table,
)

_MAX_HIERARCHY_KEYS = 8192
_FIT_EPOCHS = 2
_BASH_TOOL_NAMES = frozenset({"shell", "bash", "Bash", "execute_bash", "exec_command"})
_SETUP_CMDS = frozenset(
    {"cd", "export", "unset", "source", ".", "mkdir", "touch", "rm", "mv", "cp", "chmod", "venv", "conda"}
)
_GIT_SUBCOMMANDS = frozenset({"diff", "log", "show", "status", "add", "commit", "checkout"})
_PIP_SUBCOMMANDS = frozenset({"install", "list", "show", "freeze", "uninstall"})

_SEGMENT_SPLIT = re.compile(r"(?:&&|\|\||;|\n)+")
_ENV_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_HEAD_TAIL_CAP = re.compile(r"\b(?:head|tail)\b[^\n|;]*(?:-n\s*(\d+)|-(\d+))")
_SED_RANGE = re.compile(r"\bsed\b[^\n|;]*-n\s*['\"]?(\d+)\s*,\s*(\d+)p")

_REDIRECT_OUT = re.compile(r"(?:^|\s)(?:1?>|>>)\s*(?!&)\S+")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+|[|><&;]+")
_WS_RE = re.compile(r"\s+")
_SIGNED_INT_RE = re.compile(r"-?\d+")


def normalize_exe(exe: str) -> str:
    """Collapse an executable path to a canonical lowercase name.

    The basename is lowercased and python, pip, and grep variants map to
    ``python``, ``pip``, and ``grep``.

    Args:
        exe: Executable token, possibly quoted or a path.

    Returns:
        Canonical executable name.
    """
    base = basename(exe.strip("'\"")).lower()
    if base.startswith("python3") or base in ("python2", "python"):
        return "python"
    if base in ("pip3", "pip"):
        return "pip"
    if base in ("egrep", "fgrep", "rg", "grep"):
        return "grep"
    return base


def _first_non_assign_word(segment: str) -> list[str]:
    """First non assign word.

    Args:
        segment: Segment.

    Returns:
        Result of first non assign word.
    """
    words = segment.strip().split()
    pos = 0
    while pos < len(words) and _ENV_ASSIGN.match(words[pos]):
        pos += 1
    return words[pos:]


def primary_bash_tokens(command: str) -> tuple[str, list[str], str]:
    """Pick the segment of a shell command that names its main executable.

    Setup commands such as ``cd`` and a leading ``echo`` are skipped when a later
    segment exists.

    Args:
        command: Shell command text.

    Returns:
        ``(executable, words, segment)``, or ``("shell", [], command)`` when no
        segment has a word.
    """
    segments = [seg.strip() for seg in _SEGMENT_SPLIT.split(command) if seg.strip()]
    chosen_words: list[str] = []
    chosen_seg = ""
    for seg in segments:
        words = _first_non_assign_word(seg)
        if not words:
            continue
        exe = normalize_exe(words[0])

        chosen_words = words
        chosen_seg = seg
        if exe not in _SETUP_CMDS and not (exe == "echo" and len(segments) > 1):
            break

    if not chosen_words:
        return "shell", [], command
    return normalize_exe(chosen_words[0]), chosen_words, chosen_seg


def bash_modifier(command: str) -> str:
    """Return the output-shaping suffix of a shell command.

    Args:
        command: Shell command text.

    Returns:
        One of ``|heredoc``, ``|wc``, ``|head``, ``|tail``, ``|grep``, ``>file``,
        or the empty string.
    """
    lower = command.lower()
    if "<<" in lower:
        return "|heredoc"
    if "| wc" in lower or "|wc" in lower:
        return "|wc"
    if "| head" in lower or "|head" in lower:
        return "|head"

    if "| tail" in lower or "|tail" in lower:
        return "|tail"
    if "| grep" in lower or "|grep" in lower:
        return "|grep"
    if _REDIRECT_OUT.search(lower):
        return ">file"
    return ""


def _command_string(call: Mapping[str, Any]) -> str | None:
    """Command string.

    Args:
        call: Call.

    Returns:
        Result of command string.
    """
    args = call.get("args")
    if isinstance(args, Mapping) and isinstance(args.get("command"), str) and args["command"]:
        return args["command"]
    skel = call.get("command_skeleton")
    if isinstance(skel, str) and skel:
        return skel
    return None


def _first_tool_name(turn: TurnContext, call: Mapping[str, Any]) -> str | None:
    """First tool name.

    Args:
        turn: Turn being updated, if any.
        call: Call.

    Returns:
        Result of first tool name.
    """
    name = call.get("name")
    if isinstance(name, str) and name:
        return name
    if turn.categories and turn.categories[0]:
        return turn.categories[0]
    return next((cat for cat in turn.categories if cat is not None), None)


def improved_category_key(turn: TurnContext) -> str | None:
    """Compute a normalized tool key resolving compound shell wrappers and aliases.

    Args:
        turn: Pre-return turn context.

    Returns:
        Normalized category string, or ``None`` if the turn has no tool calls.
    """
    if not turn.tool_calls:
        return next((cat for cat in turn.categories if cat is not None), None)

    call = turn.tool_calls[0]
    name = _first_tool_name(turn, call)
    if not name:
        return None

    cmd = _command_string(call)
    if cmd is not None and name in _BASH_TOOL_NAMES:
        exe, _, _ = primary_bash_tokens(cmd)
        return f"{exe}{bash_modifier(cmd)}"

    exes = call.get("executables")
    if isinstance(exes, (list, tuple)) and exes:
        primary = normalize_exe(str(exes[-1] if str(exes[0]) in _SETUP_CMDS and len(exes) > 1 else exes[0]))
        return f"{primary}{bash_modifier(cmd or '')}"

    return name


def _shell_subcommand(exe: str, words: list[str], seg: str, cmd: str) -> str:
    """Shell subcommand.

    Args:
        exe: Exe.
        words: Words.
        seg: Seg.
        cmd: Cmd.

    Returns:
        Result of shell subcommand.
    """
    sub = words[1].lower() if len(words) > 1 else ""
    lower_seg = seg.lower()
    if exe == "git":
        return sub if sub in _GIT_SUBCOMMANDS else "other"
    if exe == "grep":
        return "recursive" if any(flag in words[1:4] for flag in ("-r", "-R", "-rn", "-nr")) else "local"

    if exe == "cat":
        return "heredoc" if "<<" in lower_seg else "redirect" if _REDIRECT_OUT.search(lower_seg) else "read"
    if exe == "python":
        if any(marker in lower_seg for marker in ("pytest", "unittest", "manage.py", "setup.py")):
            return "test"
        return "inline" if "-c" in words[1:3] else "script"

    if exe == "ls":
        return "long" if any(word.startswith("-") and ("l" in word or "R" in word) for word in words[1:4]) else "plain"
    if exe == "pip":
        return sub if sub in _PIP_SUBCOMMANDS else "other"
    if exe == "sed":
        return "inplace" if "-i" in words[1:4] else "range" if "-n" in words[1:4] else "stream"
    if exe == "find":
        return "exec" if "-exec" in lower_seg else "list"

    return bash_modifier(cmd).lstrip("|>") or "plain"


def subcommand_hierarchy(turn: TurnContext) -> tuple[str | None, str | None, str | None]:
    """Extract ``(coarse, subcommand, cap)`` keys for hierarchical smoothing.

    Args:
        turn: Pre-return turn context.

    Returns:
        Three-tuple ``(coarse, subcommand, cap)`` with ``None`` elements when
        no tool observation is present.
    """
    if not turn.tool_calls:
        cat = next((c for c in turn.categories if c is not None), None)
        return (cat, None, classify_output_cap(turn)) if cat is not None else (None, None, None)

    call = turn.tool_calls[0]
    name = _first_tool_name(turn, call)
    if not name:
        return None, None, None

    cap = classify_output_cap(turn)
    cmd = _command_string(call)
    if cmd is not None and name in _BASH_TOOL_NAMES:
        exe, words, seg = primary_bash_tokens(cmd)
        return exe, _shell_subcommand(exe, words, seg, cmd), cap

    args = call.get("args")
    if isinstance(args, Mapping):
        for param_key in ("command", "action", "mode", "operation"):
            val = args.get(param_key)
            if isinstance(val, str) and val:
                return name, val, cap
        if args:
            keys_sig = ",".join(sorted(str(key) for key in args)[:3])

            return name, keys_sig, cap
    return name, None, cap


def _span_cap_label(span: int, *, small_max: int, medium_max: int) -> str:
    """Span cap label.

    Args:
        span: Span.
        small_max: Small max.
        medium_max: Medium max.

    Returns:
        Result of span cap label.
    """
    if span <= small_max:
        return "cap_tiny"
    if span <= medium_max:
        return "cap_medium"
    return "cap_large"


def _editor_or_view_cap(call: Mapping[str, Any], args: Mapping[str, Any]) -> str | None:
    """Return a cap from an editor command or an explicit view range.

    Args:
        call: Tool call mapping.
        args: Argument mapping from that call.

    Returns:
        A cap label, or None when these fields do not decide one.
    """
    sub_cmd = str(args.get("command") or "").lower()
    if call.get("name") == "str_replace_editor" and sub_cmd in {"str_replace", "create", "insert"}:
        return "suppressed"
    if "view_range" not in args:
        return None

    nums = [int(x) for x in _SIGNED_INT_RE.findall(str(args["view_range"]))]
    if len(nums) >= 2 and nums[0] >= 0 and nums[1] >= nums[0]:
        return _span_cap_label(nums[1] - nums[0] + 1, small_max=25, medium_max=120)
    return None


def _numeric_limit_cap(args: Mapping[str, Any]) -> str | None:
    """Return a cap from the first explicit numeric result limit.

    Args:
        args: Argument mapping from the tool call.

    Returns:
        A cap label, or None when no supported limit is set.
    """
    for key in ("limit", "top_k", "max_results", "n"):
        val = args.get(key)
        if isinstance(val, (int, str)) and not isinstance(val, bool) and str(val).isdigit():
            return _span_cap_label(int(val), small_max=3, medium_max=15)
    return None


def _shell_output_is_suppressed(lower: str) -> bool:
    """Return whether a shell command discards or redirects stdout.

    Args:
        lower: Lowercased command text.

    Returns:
        True when stdout is suppressed.
    """
    return "<<" in lower or "/dev/null" in lower or _REDIRECT_OUT.search(lower) is not None


def _shell_pipe_is_tiny(lower: str) -> bool:
    """Return whether a shell pipeline keeps only a tiny text summary.

    Args:
        lower: Lowercased command text.

    Returns:
        True for word-count, head, or tail pipelines.
    """
    return (
        "| wc" in lower
        or "|wc" in lower
        or "| head" in lower
        or "|head" in lower
        or "| tail" in lower
        or "|tail" in lower
    )


def _shell_span_cap(lower: str) -> str | None:
    """Return a cap from a numeric head, tail, or sed range.

    Args:
        lower: Lowercased command text.

    Returns:
        A cap label, or None when no numeric span is present.
    """
    if match := _HEAD_TAIL_CAP.search(lower):
        return _span_cap_label(int(match.group(1) or match.group(2)), small_max=25, medium_max=120)
    if match := _SED_RANGE.search(lower):
        span = max(1, int(match.group(2)) - int(match.group(1)) + 1)
        return _span_cap_label(span, small_max=25, medium_max=120)
    return None


def classify_output_cap(turn: TurnContext) -> str:
    """Classify a tool call by explicit output bounds or stdout suppression.

    Args:
        turn: Pre-return turn context.

    Returns:
        One of ``suppressed``, ``cap_tiny``, ``cap_medium``, ``cap_large``,
        or ``unbounded``.
    """
    if not turn.tool_calls:
        return "unbounded"

    call = turn.tool_calls[0]
    args = call.get("args")
    lower = (_command_string(call) or "").lower()
    if isinstance(args, Mapping):
        if (label := _editor_or_view_cap(call, args)) is not None:
            return label
        if (label := _numeric_limit_cap(args)) is not None:
            return label

    if _shell_output_is_suppressed(lower):
        return "suppressed"
    if "| wc" in lower or "|wc" in lower:
        return "cap_tiny"
    if (label := _shell_span_cap(lower)) is not None:
        return label
    if _shell_pipe_is_tiny(lower):
        return "cap_tiny"

    return "unbounded"


def extract_command_tokens(turn: TurnContext) -> list[str]:
    """Extract hashed string features from categories, command tokens, and caps.

    Args:
        turn: Pre-return turn context.

    Returns:
        Deterministic list of prefixed feature tokens suitable for hashing.
    """
    tokens: list[str] = [f"cat:{cat}" for cat in turn.categories if cat is not None]
    imp = improved_category_key(turn)
    if imp is not None:
        tokens.append(f"imp:{imp}")
        if imp not in turn.categories:
            tokens.append(f"cat:{imp}")
    tokens.append(f"cap:{classify_output_cap(turn)}")

    raw = extract_primary_raw_text(turn)[:300].lower()

    for tok in _TOKEN_RE.findall(raw):
        tokens.append(f"tok:{tok}")

        if tok.startswith("-"):
            tokens.append(f"flag:{tok}")

        if "." in tok and len(tok) < 32:
            ext = tok.rsplit(".", 1)[-1]

            if ext.isalnum():
                tokens.append(f"ext:{ext}")

    compact = _WS_RE.sub(" ", raw)[:160]
    tokens.extend(f"c4:{compact[idx : idx + 4]}" for idx in range(max(0, len(compact) - 3)))

    in_chars = sum(
        max(0, int(val))
        for call in turn.tool_calls
        if isinstance((val := call.get("input_chars")), (int, float)) and not isinstance(val, bool)
    )
    tokens.append(f"lenb:{int(math.log1p(in_chars))}")
    return tokens


def _hash_feature(token: str, dim: int) -> int:
    """Hash a feature token deterministically into ``0..dim - 1`` using BLAKE2b.

    Args:
        token: Token.
        dim: Dim.

    Returns:
        Result of hash feature.
    """
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % dim


def softmax(logits: np.ndarray) -> np.ndarray:
    """Return the numerically stable softmax of a logit vector.

    Args:
        logits: One-dimensional logits.

    Returns:
        Probability vector that sums to one.
    """
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


class SubcommandHierarchyPredictor(ProxyPredictor):
    """Smooth 12-bin length histograms through three levels: global, executable, and subcommand.

    Each level is a Dirichlet posterior whose prior is the level above.

    Args:
        min_history: Tool turns required before leaving the cold-start default.
        default_p_long: Tail probability returned during cold start.
        m_coarse: Prior weight pulling an executable toward the global counts.
        m_fine: Prior weight pulling an executable, subcommand, and output cap toward the executable.
        online_adapt: Whether live updates change the model.
    """

    name = "arg_subcommand_hierarchy"
    family = "argument"
    supports_args = True

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        m_coarse: float = 5.0,
        m_fine: float = 4.0,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.m_coarse = m_coarse
        self.m_fine = m_fine
        self._max_keys = _MAX_HIERARCHY_KEYS
        self._reset()

    def _reset(self) -> None:
        self._global_bins = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)
        self._coarse_bins: OrderedDict[str, np.ndarray] = OrderedDict()
        self._fine_bins: OrderedDict[str, np.ndarray] = OrderedDict()

    @staticmethod
    def _hierarchy_keys(turn: TurnContext) -> tuple[str, str]:
        """Return the executable key and the executable, subcommand, and cap key of a tool turn."""
        coarse, subcommand, cap = subcommand_hierarchy(turn)
        if coarse is None:
            raise ValueError("turn has no tool call")
        return coarse, f"{coarse}::{subcommand or 'plain'}::{cap or 'unbounded'}"

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        coarse, fine = self._hierarchy_keys(turn)
        uniform = np.full(NUM_LENGTH_BINS, 1.0 / NUM_LENGTH_BINS, dtype=np.float64)
        n_g = float(self._global_bins.sum())
        p_g = (self._global_bins + uniform) / (n_g + 1.0)

        c_cnt = self._coarse_bins.get(coarse)
        n_c = float(c_cnt.sum()) if c_cnt is not None else 0.0
        p_c = (c_cnt + self.m_coarse * p_g) / (n_c + self.m_coarse) if (c_cnt is not None and n_c > 0.0) else p_g

        f_cnt = self._fine_bins.get(fine)
        n_f = float(f_cnt.sum()) if f_cnt is not None else 0.0
        p_f = (f_cnt + self.m_fine * p_c) / (n_f + self.m_fine) if (f_cnt is not None and n_f > 0.0) else p_c

        waits, _ = self._waits.waits_for(turn.categories)
        source: Source = "category" if (n_f > 0.0 or n_c > 0.0) else "global"
        history_n = int(round(n_f)) if n_f > 0.0 else (int(round(n_c)) if n_c > 0.0 else int(round(n_g)))
        return Estimate(cdf_tail_prob(p_f, threshold_tokens), waits, source, history_n)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        coarse, fine = self._hierarchy_keys(turn)
        target_bin = bin_index(append_tokens)
        self._global_bins[target_bin] += 1.0
        record_lru_bin(self._coarse_bins, coarse, target_bin, self._max_keys)
        record_lru_bin(self._fine_bins, fine, target_bin, self._max_keys)

    def _state(self) -> dict[str, Any]:
        coarse_keys, coarse_counts = pack_lru_table(self._coarse_bins)
        fine_keys, fine_counts = pack_lru_table(self._fine_bins)
        return {
            "global_bins": self._global_bins.copy(),
            "coarse_keys": coarse_keys,
            "coarse_counts": coarse_counts,
            "fine_keys": fine_keys,
            "fine_counts": fine_counts,
        }

    def _load_state(self, state: Mapping[str, Any]) -> None:
        self._global_bins = state_array(state, "global_bins", (NUM_LENGTH_BINS,))
        self._coarse_bins = unpack_lru_table(state["coarse_keys"], state["coarse_counts"], self._max_keys)
        self._fine_bins = unpack_lru_table(state["fine_keys"], state["fine_counts"], self._max_keys)


class HashedLinearArgPredictor(ProxyPredictor):
    """Fit an AdaGrad softmax regression over hashed argument tokens to the 12 length bins.

    Offline training runs two shuffled epochs with seed 17. Checkpoints keep the weights and
    bias and restart the AdaGrad accumulators, larger when the loaded model keeps adapting.

    Args:
        min_history: Tool turns required before leaving the cold-start default.
        default_p_long: Tail probability returned during cold start.
        dim: Number of hash buckets.
        lr: AdaGrad learning rate.
        l2: L2 penalty on the weights of active features.
        online_adapt: Whether live updates change the model.
    """

    name = "arg_hashed_linear"
    family = "argument"
    supports_args = True

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        dim: int = 2048,
        lr: float = 0.2,
        l2: float = 1e-4,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.dim = dim
        self.lr = lr
        self.l2 = l2
        self._reset()

    def _reset(self) -> None:
        self._set_parameters(np.zeros((self.dim, NUM_LENGTH_BINS)), np.zeros(NUM_LENGTH_BINS), acc_w=1e-2, acc_b=1e-2)

    def _set_parameters(self, weights: np.ndarray, bias: np.ndarray, *, acc_w: float, acc_b: float) -> None:
        self.weights = weights
        self.bias = bias
        self.acc_w = np.full((self.dim, NUM_LENGTH_BINS), acc_w, dtype=np.float64)
        self.acc_b = np.full(NUM_LENGTH_BINS, acc_b, dtype=np.float64)

    def indices_for(self, turn: TurnContext) -> list[int]:
        """Compute hashed feature indices in ``0..dim - 1`` for ``turn``.

        Args:
            turn: Pre-return turn context.

        Returns:
            List of hashed feature bucket indices.
        """
        return [_hash_feature(token, self.dim) for token in extract_command_tokens(turn)]

    def _predict_probs_from_indices(self, indices: Sequence[int]) -> np.ndarray:
        logits = self.bias.copy()
        if indices:
            logits += self.weights[list(indices)].sum(axis=0)
        return softmax(logits)

    def predict_bin_probs(self, turn: TurnContext) -> np.ndarray:
        """Return the 12-bin softmax probability vector for ``turn`` without mutation.

        Args:
            turn: Pre-return turn context.

        Returns:
            Normalized 12-bin probability vector aligned with ``LENGTH_BINS``.
        """
        return self._predict_probs_from_indices(self.indices_for(turn))

    def _step_indices(self, indices: Sequence[int], target_bin: int) -> None:
        grad = self._predict_probs_from_indices(indices)
        grad[target_bin] -= 1.0

        self.acc_b += grad * grad
        self.bias -= (self.lr / np.sqrt(self.acc_b)) * grad

        if indices:
            uniq = np.array(sorted(set(indices)), dtype=np.int64)
            w_sub = self.weights[uniq]
            g_w = grad[None, :] + self.l2 * w_sub
            self.acc_w[uniq] += g_w * g_w
            self.weights[uniq] = w_sub - (self.lr / np.sqrt(self.acc_w[uniq])) * g_w

    def _fit(self, turns: Sequence[LabeledTurn]) -> None:
        samples = [
            (self.indices_for(labeled.features), bin_index(labeled.append_tokens))
            for labeled in turns
            if has_tool(labeled.features)
        ]
        rng = np.random.default_rng(17)
        for _ in range(_FIT_EPOCHS):
            for idx in rng.permutation(len(samples)):
                feature_indices, target_bin = samples[int(idx)]
                self._step_indices(feature_indices, target_bin)

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        p_long = cdf_tail_prob(self.predict_bin_probs(turn), threshold_tokens)
        waits, _ = self._waits.waits_for(turn.categories)
        return Estimate(p_long, waits, "category", self._n_seen)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        self._step_indices(self.indices_for(turn), bin_index(append_tokens))

    def _state(self) -> dict[str, Any]:
        return {"weights": self.weights.copy(), "bias": self.bias.copy()}

    def _load_state(self, state: Mapping[str, Any]) -> None:
        acc_w, acc_b = (0.25, 0.05) if self.online_adapt else (1e-2, 1e-2)
        self._set_parameters(
            state_array(state, "weights", (self.dim, NUM_LENGTH_BINS)),
            state_array(state, "bias", (NUM_LENGTH_BINS,)),
            acc_w=acc_w,
            acc_b=acc_b,
        )
