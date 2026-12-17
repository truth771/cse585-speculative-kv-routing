"""Argument-aware predictors and command feature extractors for live proxy routing."""

from __future__ import annotations

import hashlib
import math
import re
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from posixpath import basename
from typing import Any

import numpy as np

from proxy.predictor import Estimate, Source, TurnContext, validate_wait
from proxy.predictors.base import (
    NUM_LENGTH_BINS,
    LabeledTurn,
    ProxyPredictor,
    WaitStore,
    bin_index,
    cdf_tail_prob,
    extract_primary_raw_text,
    load_npz_checkpoint,
    save_npz_checkpoint,
    validate_offline_turn,
)

_MAX_HIERARCHY_KEYS = 8192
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


def _validate_nonneg_float(value: float, name: str) -> float:
    """Validate nonneg float.

    Args:
        value: Value to validate.
        name: Object name.

    Returns:
        Result of validate nonneg float.

    Raises:
        ValueError: If the operation fails.
    """
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return float(value)


def _validate_positive_float(value: float, name: str) -> float:
    """Validate positive float.

    Args:
        value: Value to validate.
        name: Object name.

    Returns:
        Result of validate positive float.

    Raises:
        ValueError: If the operation fails.
    """
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _validate_positive_int(value: int, name: str) -> int:
    """Validate positive int.

    Args:
        value: Value to validate.
        name: Object name.

    Returns:
        Result of validate positive int.

    Raises:
        ValueError: If the operation fails.
    """
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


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


def _record_lru_bin(
    buckets: OrderedDict[str, np.ndarray],
    key: str,
    target_bin: int,
    max_keys: int,
) -> None:
    """Record lru bin.

    Args:
        buckets: Buckets.
        key: Lookup key.
        target_bin: Target bin.
        max_keys: Max keys.
    """
    counts = buckets.get(key)
    if counts is None:
        counts = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)
        buckets[key] = counts
        while len(buckets) > max_keys:
            buckets.popitem(last=False)
    else:
        buckets.move_to_end(key)

    counts[target_bin] += 1.0


def _pack_lru_bins(prefix: str, buckets: OrderedDict[str, np.ndarray]) -> tuple[list[str], np.ndarray]:
    """Pack lru bins.

    Args:
        prefix: Prefix.
        buckets: Buckets.

    Returns:
        Result of pack lru bins.
    """
    keys = list(buckets.keys())
    if keys:
        matrix = np.stack([buckets[k] for k in keys], axis=0).astype(np.float64)
    else:
        matrix = np.zeros((0, NUM_LENGTH_BINS), dtype=np.float64)
    return keys, matrix


def _unpack_lru_bins(
    meta: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
    keys_field: str,
    matrix_field: str,
    max_keys: int,
) -> OrderedDict[str, np.ndarray]:
    """Unpack lru bins.

    Args:
        meta: Agentic metadata, if present.
        arrays: Arrays.
        keys_field: Keys field.
        matrix_field: Matrix field.
        max_keys: Max keys.

    Returns:
        Result of unpack lru bins.

    Raises:
        ValueError: If the operation fails.
    """
    keys = meta.get(keys_field) or []
    if not isinstance(keys, list) or any(not isinstance(key, str) for key in keys):
        raise ValueError(f"checkpoint has invalid {keys_field} metadata")
    if matrix_field not in arrays:
        raise ValueError(f"checkpoint missing {matrix_field}")

    matrix = np.array(arrays[matrix_field], dtype=np.float64, copy=True)
    if matrix.shape != (len(keys), NUM_LENGTH_BINS) or not np.all(np.isfinite(matrix)) or np.any(matrix < 0):
        raise ValueError(f"checkpoint has invalid {matrix_field} shape or values")

    out: OrderedDict[str, np.ndarray] = OrderedDict()
    for idx, key in enumerate(keys):
        out[key] = matrix[idx].copy()
        while len(out) > max_keys:
            out.popitem(last=False)
    return out


class SubcommandHierarchyPredictor(ProxyPredictor):
    """Three-level hierarchical Bayesian Dirichlet smoothing over 12 length bins.

    Initialize coarse and fine Dirichlet shrinkage strengths.

    Args:
        min_history: Minimum tool turns before non-pretrained predictions activate.
        default_p_long: Default probability returned during cold start.
        m_coarse: Prior weight pulling coarse executables toward global counts.
        m_fine: Prior weight pulling fine subcommand-cap keys toward coarse counts.
        online_adapt: Whether ``update_turn`` mutates state.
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
        self.m_coarse = _validate_nonneg_float(m_coarse, "m_coarse")
        self.m_fine = _validate_nonneg_float(m_fine, "m_fine")
        self._max_keys = _MAX_HIERARCHY_KEYS
        self._global_bins = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)
        self._coarse_bins: OrderedDict[str, np.ndarray] = OrderedDict()

        self._fine_bins: OrderedDict[str, np.ndarray] = OrderedDict()

    @staticmethod
    def _hierarchy_keys(turn: TurnContext) -> tuple[str, str] | None:
        """Hierarchy keys.

        Args:
            turn: Turn being updated, if any.

        Returns:
            Result of hierarchy keys.
        """
        coarse, subcommand, cap = subcommand_hierarchy(turn)
        if coarse is None:
            return None
        fine = f"{coarse}::{subcommand or 'plain'}::{cap or 'unbounded'}"
        return coarse, fine

    def _record_turn(
        self,
        turn: TurnContext,
        categories: Sequence[str | None],
        append_tokens: int,
        wait_s: float | None,
    ) -> None:
        """Record turn.

        Args:
            turn: Turn being updated, if any.
            categories: Tool categories.
            append_tokens: Append tokens.
            wait_s: Observed tool wait in seconds.
        """
        self._waits.record(categories, wait_s)
        if not any(cat is not None for cat in categories):
            return

        keys = self._hierarchy_keys(turn)
        if keys is None:
            return
        coarse, fine = keys
        target_bin = bin_index(append_tokens)

        self._global_bins[target_bin] += 1.0
        self._n_seen += 1
        _record_lru_bin(self._coarse_bins, coarse, target_bin, self._max_keys)
        _record_lru_bin(self._fine_bins, fine, target_bin, self._max_keys)

    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Reset bin tables and train on validated offline labeled turns.

        Args:
            turns: Ordered offline training turns.
        """
        validated = [validate_offline_turn(labeled) for labeled in turns]
        self._global_bins.fill(0.0)
        self._coarse_bins.clear()
        self._fine_bins.clear()
        self._waits.clear()
        self._n_seen = 0

        for labeled, (cats, append_tokens, wait_s) in zip(turns, validated, strict=True):
            self._record_turn(labeled.features, cats, append_tokens, wait_s)

    def predict_turn(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Estimate tail probability via 3-level Dirichlet smoothing without mutation.

        Args:
            turn: Pre-return turn context.
            threshold_tokens: Inclusive append-length threshold ``L*_0``.

        Returns:
            Non-mutating ``Estimate`` for ``turn``.
        """
        if (cold := self._cold_start_estimate(turn)) is not None:
            return cold

        keys = self._hierarchy_keys(turn)
        if keys is None:
            return Estimate(self._default_p_long, (), "default", self._n_seen)

        coarse, fine = keys
        uniform = np.full(NUM_LENGTH_BINS, 1.0 / NUM_LENGTH_BINS, dtype=np.float64)
        n_g = float(self._global_bins.sum())
        p_g = (self._global_bins + uniform) / (n_g + 1.0)

        c_cnt = self._coarse_bins.get(coarse)
        n_c = float(c_cnt.sum()) if c_cnt is not None else 0.0
        p_c = (c_cnt + self.m_coarse * p_g) / (n_c + self.m_coarse) if (c_cnt is not None and n_c > 0.0) else p_g

        f_cnt = self._fine_bins.get(fine)
        n_f = float(f_cnt.sum()) if f_cnt is not None else 0.0
        p_f = (f_cnt + self.m_fine * p_c) / (n_f + self.m_fine) if (f_cnt is not None and n_f > 0.0) else p_c

        p_long = cdf_tail_prob(p_f, threshold_tokens)
        waits, _ = self._waits.waits_for(turn.categories)
        source: Source = "category" if (n_f > 0.0 or n_c > 0.0) else "global"
        history_n = int(round(n_f)) if n_f > 0.0 else (int(round(n_c)) if n_c > 0.0 else int(round(n_g)))
        return Estimate(p_long, waits, source, history_n)

    def update_turn(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Validate turn outcome and update hierarchical bin counts unless frozen.

        Args:
            turn: Pre-return turn context.
            append_tokens: Observed resume append length in tokens.
            wait_s: Elapsed tool wait in seconds, or ``None``.
        """
        cats, tokens, valid_wait = validate_offline_turn(LabeledTurn(turn, append_tokens, wait_s))
        if not self.online_adapt:
            return
        self._record_turn(turn, cats, tokens, valid_wait)

    def save_checkpoint(self, path: str | Path) -> None:
        """Persist global, coarse, and fine bin counts and waits into ``.npz``.

        Args:
            path: Destination checkpoint path.
        """
        meta, wait_arrays = self._base_checkpoint_state()
        coarse_keys, coarse_matrix = _pack_lru_bins("coarse", self._coarse_bins)
        fine_keys, fine_matrix = _pack_lru_bins("fine", self._fine_bins)

        meta.update(
            {
                "m_coarse": float(self.m_coarse),
                "m_fine": float(self.m_fine),
                "coarse_keys": coarse_keys,
                "fine_keys": fine_keys,
            }
        )

        arrays = {
            **wait_arrays,
            "global_bins": np.asarray(self._global_bins, dtype=np.float64),
            "coarse_bins": coarse_matrix,
            "fine_bins": fine_matrix,
        }
        save_npz_checkpoint(path, meta, arrays)

    def load_checkpoint(
        self, path: str | Path, *, online_adapt: bool | None = None, latency_scale: float = 1.0
    ) -> None:
        """Restore hierarchical bin counts and scaled wait histories from ``.npz``.

        Args:
            path: Checkpoint path created by ``save_checkpoint``.
            online_adapt: Optional override for live adaptation after loading.
            latency_scale: Finite, nonnegative multiplier applied to restored waits.

        Raises:
            ValueError: If the checkpoint or parameters are invalid.
        """
        scale = validate_wait(latency_scale)
        meta, arrays = load_npz_checkpoint(path, self.name)
        if "global_bins" not in arrays:
            raise ValueError("checkpoint missing global_bins")

        global_bins = np.array(arrays["global_bins"], dtype=np.float64, copy=True)
        if global_bins.shape != (NUM_LENGTH_BINS,) or not np.all(np.isfinite(global_bins)) or np.any(global_bins < 0):
            raise ValueError("checkpoint has invalid global_bins shape or values")

        coarse_bins = _unpack_lru_bins(meta, arrays, "coarse_keys", "coarse_bins", self._max_keys)
        fine_bins = _unpack_lru_bins(meta, arrays, "fine_keys", "fine_bins", self._max_keys)
        m_coarse = _validate_nonneg_float(float(meta.get("m_coarse", self.m_coarse)), "m_coarse")
        m_fine = _validate_nonneg_float(float(meta.get("m_fine", self.m_fine)), "m_fine")

        temp_waits = WaitStore(max_waits=self._waits.max_waits, max_categories=self._waits.max_categories)
        temp_waits.load_npz_arrays(meta, arrays, scale)

        self._global_bins = global_bins
        self._coarse_bins = coarse_bins
        self._fine_bins = fine_bins
        self.m_coarse = m_coarse
        self.m_fine = m_fine
        self._restore_base_checkpoint(meta, arrays, online_adapt=online_adapt, latency_scale=scale)


class HashedLinearArgPredictor(ProxyPredictor):
    """Online AdaGrad 12-bin softmax regression over hashed argument tokens.

    Initialize hashed softmax weights and AdaGrad accumulators.

    Args:
        min_history: Minimum tool turns before non-pretrained predictions activate.
        default_p_long: Default probability returned during cold start.
        dim: Hash bucket dimension for feature indices.
        lr: AdaGrad learning rate.
        l2: L2 regularization strength applied to active feature weights.
        online_adapt: Whether ``update_turn`` mutates weights and waits.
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
        self.dim = _validate_positive_int(dim, "dim")
        self.lr = _validate_positive_float(lr, "lr")
        self.l2 = _validate_nonneg_float(l2, "l2")

        self.weights = np.zeros((self.dim, NUM_LENGTH_BINS), dtype=np.float64)
        self.bias = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)
        self.acc_w = np.full((self.dim, NUM_LENGTH_BINS), 1e-2, dtype=np.float64)
        self.acc_b = np.full(NUM_LENGTH_BINS, 1e-2, dtype=np.float64)

    def indices_for(self, turn: TurnContext) -> list[int]:
        """Compute hashed feature indices in ``0..dim - 1`` for ``turn``.

        Args:
            turn: Pre-return turn context.

        Returns:
            List of hashed feature bucket indices.
        """
        return [_hash_feature(token, self.dim) for token in extract_command_tokens(turn)]

    def _predict_probs_from_indices(self, indices: Sequence[int]) -> np.ndarray:
        """Predict probs from indices.

        Args:
            indices: Selected positions.

        Returns:
            Result of predict probs from indices.
        """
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
        """Step indices.

        Args:
            indices: Selected positions.
            target_bin: Target bin.
        """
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

    def fit_epochs(self, turns: Sequence[LabeledTurn], epochs: int = 2) -> None:
        """Run shuffled AdaGrad epochs over tool turns using deterministic seed 17.

        Args:
            turns: Training sequence of labeled turns.
            epochs: Number of passes over the training samples.
        """
        n_epochs = _validate_positive_int(epochs, "epochs")
        samples: list[tuple[list[int], int]] = []
        for labeled in turns:
            cats, append_tokens, _ = validate_offline_turn(labeled)
            if any(cat is not None for cat in cats):
                samples.append((self.indices_for(labeled.features), bin_index(append_tokens)))

        if not samples:
            return

        rng = np.random.default_rng(17)
        for _ in range(n_epochs):
            perm = rng.permutation(len(samples))
            for idx in perm:
                feat_idx, target_bin = samples[int(idx)]
                self._step_indices(feat_idx, target_bin)

    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Reset parameters, populate waits and counts, and run 2 AdaGrad epochs.

        Args:
            turns: Ordered offline training turns.
        """
        validated = [validate_offline_turn(labeled) for labeled in turns]
        self.weights.fill(0.0)
        self.bias.fill(0.0)
        self.acc_w.fill(1e-2)
        self.acc_b.fill(1e-2)
        self._waits.clear()
        self._n_seen = 0

        for cats, _, wait_s in validated:
            self._waits.record(cats, wait_s)
            if any(cat is not None for cat in cats):
                self._n_seen += 1

        self.fit_epochs(turns, epochs=2)

    def predict_turn(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Predict tail probability from hashed argument logits without mutation.

        Args:
            turn: Pre-return turn context.
            threshold_tokens: Inclusive append-length threshold ``L*_0``.

        Returns:
            Non-mutating ``Estimate`` for ``turn``.
        """
        if (cold := self._cold_start_estimate(turn)) is not None:
            return cold

        probs = self.predict_bin_probs(turn)
        p_long = cdf_tail_prob(probs, threshold_tokens)
        waits, _ = self._waits.waits_for(turn.categories)
        cats = [cat for cat in turn.categories if cat is not None]
        source: Source = "category" if cats else "global"
        return Estimate(p_long, waits, source, self._n_seen)

    def update_turn(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Validate turn outcome and perform one AdaGrad step unless frozen.

        Args:
            turn: Pre-return turn context.
            append_tokens: Observed resume append length in tokens.
            wait_s: Elapsed tool wait in seconds, or ``None``.
        """
        cats, tokens, valid_wait = validate_offline_turn(LabeledTurn(turn, append_tokens, wait_s))
        if not self.online_adapt:
            return

        self._waits.record(cats, valid_wait)
        if not any(cat is not None for cat in cats):
            return

        self._step_indices(self.indices_for(turn), bin_index(tokens))
        self._n_seen += 1

    def save_checkpoint(self, path: str | Path) -> None:
        """Persist weights, bias, hyperparameters, and wait histories into ``.npz``.

        Args:
            path: Destination checkpoint path.
        """
        meta, wait_arrays = self._base_checkpoint_state()
        meta.update(
            {
                "dim": int(self.dim),
                "lr": float(self.lr),
                "l2": float(self.l2),
            }
        )

        arrays = {
            **wait_arrays,
            "weights": np.asarray(self.weights, dtype=np.float64),
            "bias": np.asarray(self.bias, dtype=np.float64),
        }
        save_npz_checkpoint(path, meta, arrays)

    def load_checkpoint(
        self, path: str | Path, *, online_adapt: bool | None = None, latency_scale: float = 1.0
    ) -> None:
        """Restore weights, bias, hyperparameters, and scaled waits from ``.npz``.

        Resets AdaGrad accumulators for clean online adaptation when ``online_adapt``
        is enabled after loading.

        Args:
            path: Checkpoint path created by ``save_checkpoint``.
            online_adapt: Optional override for live adaptation after loading.
            latency_scale: Finite, nonnegative multiplier applied to restored waits.

        Raises:
            ValueError: If the checkpoint or parameters are invalid.
        """
        scale = validate_wait(latency_scale)
        meta, arrays = load_npz_checkpoint(path, self.name)
        if "weights" not in arrays or "bias" not in arrays:
            raise ValueError("checkpoint missing weights or bias")

        weights = np.array(arrays["weights"], dtype=np.float64, copy=True)

        bias = np.array(arrays["bias"], dtype=np.float64, copy=True)

        dim = _validate_positive_int(int(meta.get("dim", weights.shape[0])), "dim")

        if weights.shape != (dim, NUM_LENGTH_BINS) or not np.all(np.isfinite(weights)):
            raise ValueError("checkpoint has invalid weights shape or values")

        if bias.shape != (NUM_LENGTH_BINS,) or not np.all(np.isfinite(bias)):
            raise ValueError("checkpoint has invalid bias shape or values")

        lr = _validate_positive_float(float(meta.get("lr", self.lr)), "lr")
        l2 = _validate_nonneg_float(float(meta.get("l2", self.l2)), "l2")
        temp_waits = WaitStore(max_waits=self._waits.max_waits, max_categories=self._waits.max_categories)
        temp_waits.load_npz_arrays(meta, arrays, scale)

        effective_adapt = self.online_adapt if online_adapt is None else bool(online_adapt)
        acc_w_init = 0.25 if effective_adapt else 1e-2
        acc_b_init = 0.05 if effective_adapt else 1e-2

        self.dim = dim
        self.lr = lr
        self.l2 = l2

        self.weights = weights
        self.bias = bias
        self.acc_w = np.full((dim, NUM_LENGTH_BINS), acc_w_init, dtype=np.float64)
        self.acc_b = np.full(NUM_LENGTH_BINS, acc_b_init, dtype=np.float64)
        self._restore_base_checkpoint(meta, arrays, online_adapt=online_adapt, latency_scale=scale)
