"""Turn features: tool-call keys, output caps, hashed tokens, dense vectors, and causal session statistics.

Every design reads a ``TurnContext`` through this module. ``classic_gbdt`` depends on the exact
output of ``hash_idx``, ``improved_category_key``, ``subcommand_key``, ``classify_output_cap``,
``extract_dense_features`` and ``PrequentialFeatureTracker``, so changing any of them changes its
predictions.
"""

from __future__ import annotations

import math
import re
import zlib
from collections.abc import Mapping
from posixpath import basename
from typing import Any

import numpy as np

from proxy.predictor import TurnContext
from proxy.predictors.base import extract_primary_raw_text, has_tool, state_array
from proxy.predictors.models import LruCache

DENSE_FEATURE_DIM = 48
NUM_TRACKER_FEATURES = 54
TEXT_VOCAB = 4096
TEXT_MAX_LEN = 48
CHAR_VOCAB = 96
CHAR_MAX_LEN = 128
SESSION_TOOL_BUCKETS = 64
SESSION_NUM_DIM = 6

_BASH_TOOL_NAMES = frozenset({"shell", "bash", "Bash", "execute_bash", "exec_command"})
_SETUP_COMMANDS = frozenset(
    {"cd", "export", "unset", "source", ".", "mkdir", "touch", "rm", "mv", "cp", "chmod", "venv", "conda"}
)
_GIT_SUBCOMMANDS = frozenset({"diff", "log", "show", "status", "add", "commit", "checkout"})
_PIP_SUBCOMMANDS = frozenset({"install", "list", "show", "freeze", "uninstall"})
_EDITOR_WRITE_COMMANDS = frozenset({"str_replace", "create", "insert"})

_SEGMENT_SPLIT = re.compile(r"(?:&&|\|\||;|\n)+")
_ENV_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_HEAD_TAIL_CAP = re.compile(r"\b(?:head|tail)\b[^\n|;]*(?:-n\s*(\d+)|-(\d+))")
_SED_RANGE = re.compile(r"\bsed\b[^\n|;]*-n\s*['\"]?(\d+)\s*,\s*(\d+)p")
_REDIRECT_OUT = re.compile(r"(?:^|\s)(?:1?>|>>)\s*(?!&)\S+")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+|[|><&;]+")
_SUBWORD_RE = re.compile(r"[a-z0-9]+")
_WORD_RE = re.compile(r"[a-z0-9_]+")
_WS_RE = re.compile(r"\s+")
_INT_RE = re.compile(r"\d+")


def hash_idx(text: str, mod: int) -> int:
    """Hash text deterministically into ``0..mod - 1`` using CRC32.

    Args:
        text: Text to hash.
        mod: Number of buckets.

    Returns:
        Bucket index.
    """
    return zlib.crc32(text.encode("utf-8")) % mod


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


def _words_after_assignments(segment: str) -> list[str]:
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
        words = _words_after_assignments(seg)
        if not words:
            continue

        exe = normalize_exe(words[0])
        chosen_words = words
        chosen_seg = seg
        if exe not in _SETUP_COMMANDS and not (exe == "echo" and len(segments) > 1):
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
    args = call.get("args")
    if isinstance(args, Mapping) and isinstance(args.get("command"), str) and args["command"]:
        return args["command"]
    skel = call.get("command_skeleton")
    if isinstance(skel, str) and skel:
        return skel
    return None


def first_tool_category(turn: TurnContext) -> str | None:
    """Return the first tool category of ``turn``, or ``None`` when no observation is a tool."""
    return next((cat for cat in turn.categories if cat is not None), None)


def improved_category_key(turn: TurnContext) -> str | None:
    """Compute a normalized tool key that resolves compound shell commands and aliases.

    Args:
        turn: Pre-return turn context.

    Returns:
        The executable plus its output modifier for shell calls, the tool name for
        other calls, the first tool category when there is no call, or ``None``.
    """
    if not turn.tool_calls:
        return first_tool_category(turn)

    call = turn.tool_calls[0]
    name = call.get("name") or (turn.categories[0] if turn.categories else None)
    if not name:
        return None

    cmd = _command_string(call)
    if cmd is not None and name in _BASH_TOOL_NAMES:
        exe, _, _ = primary_bash_tokens(cmd)
        return f"{exe}{bash_modifier(cmd)}"

    exes = call.get("executables")
    if isinstance(exes, (list, tuple)) and exes:
        first_exe = str(exes[0])
        chosen = exes[-1] if first_exe in _SETUP_COMMANDS and len(exes) > 1 else first_exe
        return f"{normalize_exe(str(chosen))}{bash_modifier(cmd or '')}"

    return str(name)


def category_key(turn: TurnContext) -> str | None:
    """Return ``improved_category_key``, falling back to the first tool category.

    Args:
        turn: Pre-return turn context.

    Returns:
        The key, or ``None`` when the turn has no tool category.
    """
    key = improved_category_key(turn)
    return key if key is not None else first_tool_category(turn)


def _bash_mode(exe: str, words: list[str], seg: str, cmd: str) -> str:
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
    return bash_modifier(cmd) or "plain"


def subcommand_parts(turn: TurnContext) -> tuple[str | None, str | None]:
    """Split the primary tool call into an executable or tool name and a finer mode.

    Args:
        turn: Pre-return turn context.

    Returns:
        ``(coarse, mode)``. ``coarse`` is the executable of a shell call and the tool name
        otherwise. ``mode`` is a subcommand label, the first of the arguments ``command``,
        ``action``, ``mode`` and ``operation``, a signature of the argument names, or
        ``None``. Both are ``None`` without a tool category, and ``mode`` is ``None``
        when there is no call.
    """
    if not turn.tool_calls:
        return first_tool_category(turn), None

    call = turn.tool_calls[0]
    name = str(call.get("name") or (turn.categories[0] if turn.categories else "tool"))
    cmd = _command_string(call)
    if cmd is not None and name in _BASH_TOOL_NAMES:
        exe, words, seg = primary_bash_tokens(cmd)
        return exe, _bash_mode(exe, words, seg, cmd)

    args = call.get("args")
    if isinstance(args, Mapping):
        for param_key in ("command", "action", "mode", "operation"):
            val = args.get(param_key)
            if isinstance(val, str) and val:
                return name, val
        if args:
            return name, ",".join(sorted(str(key) for key in args)[:3])
    return name, None


def subcommand_key(turn: TurnContext) -> str | None:
    """Join the parts of ``subcommand_parts`` as ``coarse:mode``.

    Args:
        turn: Pre-return turn context.

    Returns:
        The key, the bare ``coarse`` when there is no mode, or ``None``.
    """
    coarse, mode = subcommand_parts(turn)
    return coarse if mode is None or coarse is None else f"{coarse}:{mode}"


def _cap_label(count: int, *, small: int, medium: int) -> str:
    if count <= small:
        return "cap_tiny"
    if count <= medium:
        return "cap_medium"
    return "cap_large"


def _editor_or_view_cap(call: Mapping[str, Any], args: Mapping[str, Any]) -> str | None:
    sub_cmd = str(args.get("command") or "").lower()
    if call.get("name") == "str_replace_editor" and sub_cmd in _EDITOR_WRITE_COMMANDS:
        return "suppressed"
    if "view_range" not in args:
        return None

    nums = [int(x) for x in _INT_RE.findall(str(args["view_range"]))]
    if len(nums) >= 2 and nums[1] >= nums[0]:
        return _cap_label(nums[1] - nums[0] + 1, small=25, medium=120)
    return None


def _numeric_limit_cap(args: Mapping[str, Any]) -> str | None:
    for key in ("limit", "top_k", "max_results", "n"):
        val = args.get(key)
        if isinstance(val, (int, str)) and str(val).isdigit():
            return _cap_label(int(val), small=3, medium=15)
    return None


def _shell_output_is_suppressed(lower: str) -> bool:
    return "<<" in lower or "/dev/null" in lower or _REDIRECT_OUT.search(lower) is not None


def _shell_span_cap(lower: str) -> str | None:
    if m := _HEAD_TAIL_CAP.search(lower):
        return _cap_label(int(m.group(1) or m.group(2)), small=25, medium=120)
    if m := _SED_RANGE.search(lower):
        span = max(1, int(m.group(2)) - int(m.group(1)) + 1)
        return _cap_label(span, small=25, medium=120)
    return None


def classify_output_cap(turn: TurnContext) -> str:
    """Classify a tool call by explicit output bounds or stdout suppression.

    Args:
        turn: Pre-return turn context.

    Returns:
        One of ``suppressed``, ``cap_tiny``, ``cap_medium``, ``cap_large``, or ``unbounded``.
    """
    if not turn.tool_calls:
        return "unbounded"

    call = turn.tool_calls[0]
    raw_args = call.get("args")
    args: Mapping[str, Any] = raw_args if isinstance(raw_args, Mapping) else {}
    lower = (_command_string(call) or "").lower()

    if args:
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
    if "| head" in lower or "|head" in lower or "| tail" in lower or "|tail" in lower:
        return "cap_tiny"
    return "unbounded"


def _input_chars(turn: TurnContext) -> int:
    return sum(max(0, int(call.get("input_chars") or 0)) for call in turn.tool_calls)


def command_tokens(turn: TurnContext, *, char4: bool = True, bigrams: bool = False) -> list[str]:
    """Extract prefixed string features from categories, command text, and the output cap.

    Args:
        turn: Pre-return turn context.
        char4: Add character 4-grams of the whitespace-normalized command.
        bigrams: Add adjacent word pairs and the parts of path or snake_case words.

    Returns:
        Deterministic list of tokens to hash.
    """
    tokens = [f"cat:{cat}" for cat in turn.categories if cat is not None]
    imp = improved_category_key(turn)
    if imp is not None:
        tokens.append(f"imp:{imp}")
    tokens.append(f"cap:{classify_output_cap(turn)}")

    raw = extract_primary_raw_text(turn)[:300].lower()
    words = _TOKEN_RE.findall(raw)
    for word in words:
        tokens.append(f"tok:{word}")
        if word.startswith("-"):
            tokens.append(f"flag:{word}")
        if "." in word and len(word) < 32:
            ext = word.rsplit(".", 1)[-1]
            if ext.isalnum():
                tokens.append(f"ext:{ext}")
        if bigrams and ("/" in word or "_" in word):
            tokens.extend(f"sub:{part}" for part in _SUBWORD_RE.findall(word) if len(part) >= 2)

    if bigrams:
        tokens.extend(f"bg:{words[idx]}_{words[idx + 1]}" for idx in range(len(words) - 1))

    if char4:
        compact = _WS_RE.sub(" ", raw)[:160]
        tokens.extend(f"c4:{compact[idx : idx + 4]}" for idx in range(max(0, len(compact) - 3)))

    tokens.append(f"lenb:{int(math.log1p(_input_chars(turn)))}")
    return tokens


def assistant_text_tokens(turn: TurnContext) -> list[str]:
    """Extract word, word-pair, and length tokens from the assistant text before the tool call.

    Args:
        turn: Pre-return turn context.

    Returns:
        Tokens prefixed ``u:``, ``b:`` and ``tlen:``, or an empty list without text.
    """
    text = (turn.assistant_text or "").strip().lower()[:500]
    if not text:
        return []

    words = _WORD_RE.findall(text)[:80]
    tokens = [f"u:{word}" for word in words]
    tokens.extend(f"b:{words[idx]}_{words[idx + 1]}" for idx in range(len(words) - 1))
    tokens.append(f"tlen:{int(math.log1p(len(text)))}")
    return tokens


def extract_dense_features(turn: TurnContext) -> np.ndarray:
    """Extract a fixed 48-dimensional dense feature vector for ``turn``.

    Args:
        turn: Pre-return turn context available before tool execution completes.

    Returns:
        Float64 array of shape ``(48,)`` containing hashed command/cap indicators,
        token-length logs, structural command flags, and character-class features.
    """
    vec = np.zeros(DENSE_FEATURE_DIM, dtype=np.float64)
    for cat in turn.categories:
        if cat is not None:
            vec[hash_idx(cat, 32)] += 1.0

    imp_key = improved_category_key(turn)
    if imp_key is not None:
        vec[hash_idx(imp_key, 32)] += 0.5

    sub_key = subcommand_key(turn)
    if sub_key is not None and sub_key != imp_key:
        vec[hash_idx(f"sub:{sub_key}", 32)] += 0.5

    raw = extract_primary_raw_text(turn)
    lower = raw.lower()
    cap = classify_output_cap(turn)
    vec[hash_idx(f"cap:{cap}", 32)] += 0.5

    ext_count = 0
    for tok in _TOKEN_RE.findall(lower[:240]):
        if "." in tok and len(tok) < 32:
            ext = tok.rsplit(".", 1)[-1]
            if ext.isalnum():
                vec[hash_idx(f"ext:{ext}", 32)] += 0.25
                ext_count += 1

    in_chars = _input_chars(turn) or len(raw)
    vec[32] = math.log1p(max(0, in_chars)) / 8.0
    vec[33] = float("|" in lower)
    vec[34] = float(cap in ("cap_tiny", "cap_medium"))
    vec[35] = float(cap == "suppressed")
    vec[36] = float("<<" in lower)

    vec[37] = float(any(flag in lower for flag in (" -r", " -rn", " -nr", " -la", " -l ")))
    vec[38] = float(any(kw in lower for kw in ("test", "pytest", "unittest")))
    vec[39] = float(any(kw in lower for kw in ("cat ", "read", "view", "get_document", "search")))
    vec[40] = float(any(kw in lower for kw in ("sed -i", "edit", "write", "str_replace", "create", "commit")))

    vec[41] = math.log1p(len(lower.split()) + ext_count) / 5.0
    vec[42] = math.log1p(lower.count("&&") + lower.count(";")) / 3.0
    vec[43] = min(2.0, max(0, turn.turn_idx) / 50.0)

    vec[44] = math.log1p(max(0, turn.prefix_tokens or 0)) / 12.0
    vec[45] = math.log1p(max(0, turn.assistant_tokens or 0)) / 8.0
    vec[46] = float(len(turn.tool_calls)) / 4.0
    vec[47] = float(bool(raw))
    return vec


def text_token_ids(turn: TurnContext) -> np.ndarray:
    """Hash tool names, argument words, flags and character 4-grams into fixed-length embedding ids.

    Args:
        turn: Pre-return turn context.

    Returns:
        Int64 array of shape ``(TEXT_MAX_LEN,)`` with ids in ``1..TEXT_VOCAB - 1``. Zero pads.
    """
    tokens = [f"c:{cat}" for cat in turn.categories if cat is not None]

    raw = extract_primary_raw_text(turn).lower()[:240]
    for word in _TOKEN_RE.findall(raw):
        tokens.append(f"w:{word}")
        if word.startswith("-"):
            tokens.append(f"f:{word}")

    compact = _WS_RE.sub(" ", raw)[:100]
    tokens.extend(f"g:{compact[idx : idx + 4]}" for idx in range(max(0, len(compact) - 3)))

    ids = np.zeros(TEXT_MAX_LEN, dtype=np.int64)
    for pos, token in enumerate(tokens[:TEXT_MAX_LEN]):
        ids[pos] = 1 + hash_idx(token, TEXT_VOCAB - 1)
    return ids


def char_ids(turn: TurnContext) -> np.ndarray:
    """Encode the leading characters of the tool call as ids.

    Args:
        turn: Pre-return turn context.

    Returns:
        Int64 array of shape ``(CHAR_MAX_LEN,)``. Printable ASCII maps to ``1..95``, other
        characters to 95, and padding to 0.
    """
    ids = np.zeros(CHAR_MAX_LEN, dtype=np.int64)
    for pos, char in enumerate(extract_primary_raw_text(turn)[:CHAR_MAX_LEN]):
        code = ord(char)
        ids[pos] = code - 31 if 32 <= code <= 126 else 95
    return ids


def session_step_inputs(turn: TurnContext, prev_append: int, prev_wait: float) -> tuple[int, np.ndarray]:
    """Build the inputs of one step of a per-session sequence model.

    Args:
        turn: Pre-return turn context.
        prev_append: Append tokens of the session's previous turn.
        prev_wait: Tool wait in seconds of the session's previous turn.

    Returns:
        The hashed id of the first tool category (0 without one) and ``SESSION_NUM_DIM`` scaled
        numbers.
    """
    tools = [cat for cat in turn.categories if cat is not None]
    tool_id = hash_idx(tools[0], SESSION_TOOL_BUCKETS) if tools else 0

    numbers = np.array(
        [
            math.log1p(max(0, prev_append)) / 10.0,
            float(prev_append >= 1024),
            math.log1p(max(0.0, prev_wait)) / 4.0,
            math.log1p(max(0, turn.prefix_tokens or 0)) / 12.0,
            math.log1p(max(0, turn.assistant_tokens or 0)) / 8.0,
            min(2.0, turn.turn_idx / 50.0),
        ],
        dtype=np.float64,
    )
    return tool_id, numbers


def _new_stats() -> list[float]:
    return [0.0, 0.0, 0.0, 0.0]


def _decay_stats(stats: list[float], decay: float, y_log: float, is_long: float) -> None:
    stats[1] = decay * stats[1] + 1.0
    stats[2] = decay * stats[2] + y_log
    stats[3] = decay * stats[3] + is_long


class PrequentialFeatureTracker:
    """Extract 54 causal features combining dense turn features and session/category priors.

    A statistics row is ``[last or count, weight sum, log-length sum, long-turn sum]``. Weighted
    sums decay on each update, and the first slot holds the previous log length for a session
    and the update count for a category. Rows live in LRU caches, so ``extract`` never mutates.

    Args:
        max_sessions: Maximum number of sessions retained in LRU order.
        session_decay: Exponential decay factor for within-session statistics.
        cat_decay: Exponential decay factor for per-category statistics.
        max_categories: Maximum number of tracked category entries.
    """

    def __init__(
        self,
        max_sessions: int = 2048,
        session_decay: float = 0.65,
        cat_decay: float = 0.90,
        max_categories: int = 4096,
    ) -> None:
        self.session_decay = session_decay
        self.cat_decay = cat_decay
        self._sessions: LruCache[list[float]] = LruCache(max_sessions)
        self._categories: LruCache[list[float]] = LruCache(max_categories)
        self.clear()

    def clear(self) -> None:
        """Reset all global, category, and session statistics."""
        self._global_count = 0
        self._global_log_sum = 0.0
        self._global_long_count = 0
        self._sessions.clear()
        self._categories.clear()

    def extract(self, turn: TurnContext) -> np.ndarray:
        """Build the 54-dimensional feature vector without mutating internal state.

        Args:
            turn: Pre-return turn context.

        Returns:
            Float64 array of shape ``(54,)``.
        """
        vec = np.empty(NUM_TRACKER_FEATURES, dtype=np.float64)
        vec[:DENSE_FEATURE_DIM] = extract_dense_features(turn)

        if self._global_count > 0:
            global_mean = self._global_log_sum / float(self._global_count)
            global_long = (self._global_long_count + 0.5) / (self._global_count + 1.0)
        else:
            global_mean = 0.0
            global_long = 0.0

        cat_key = category_key(turn)
        cat_stats = self._categories.get(cat_key) if cat_key is not None else None
        if cat_stats is not None:
            c_count, c_wsum, c_ysum, c_lsum = cat_stats
            cat_ewma = (c_ysum + 2.0 * global_mean) / (c_wsum + 2.0)
            cat_long = (c_lsum + 2.0 * global_long) / (c_wsum + 2.0)
        else:
            c_count = 0.0
            cat_ewma = global_mean
            cat_long = global_long

        sess_stats = self._sessions.get(turn.session_id)
        if sess_stats is not None:
            s_prev, s_wsum, s_ysum, s_lsum = sess_stats
            sess_prev = (s_prev + 0.5 * cat_ewma) / 1.5
            sess_ewma = (s_ysum + cat_ewma) / (s_wsum + 1.0)
            sess_long = (s_lsum + cat_long) / (s_wsum + 1.0)
        else:
            sess_prev = cat_ewma
            sess_ewma = cat_ewma
            sess_long = cat_long

        vec[48] = sess_prev / 10.0
        vec[49] = sess_ewma / 10.0
        vec[50] = sess_long
        vec[51] = cat_ewma / 10.0
        vec[52] = cat_long
        vec[53] = math.log1p(c_count) / 10.0
        return vec

    def update(self, turn: TurnContext, append_tokens: int) -> None:
        """Update causal session and category statistics after observing ``append_tokens``.

        Args:
            turn: Pre-return context for the completed turn.
            append_tokens: Observed resume append length in tokens.
        """
        if not has_tool(turn):
            return

        y_log = math.log1p(max(0, int(append_tokens)))
        is_long = 1.0 if append_tokens > 1024 else 0.0
        self._global_count += 1
        self._global_log_sum += y_log
        self._global_long_count += int(is_long)

        cat_key = category_key(turn)
        if cat_key is not None:
            c_stats = self._categories.touch(cat_key, _new_stats)
            c_stats[0] += 1.0
            _decay_stats(c_stats, self.cat_decay, y_log, is_long)

        s_stats = self._sessions.touch(turn.session_id, _new_stats)
        s_stats[0] = y_log
        _decay_stats(s_stats, self.session_decay, y_log, is_long)

    def state(self) -> dict[str, Any]:
        """Return the global and category statistics as a flat dict of arrays and JSON-able values."""
        keys = list(self._categories)
        cat_stats = np.asarray([self._categories[key] for key in keys], dtype=np.float64).reshape(len(keys), 4)
        return {
            "global_stats": [int(self._global_count), float(self._global_log_sum), int(self._global_long_count)],
            "cat_keys": keys,
            "cat_stats": cat_stats,
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        """Replace the statistics with a dict produced by ``state`` and drop all sessions.

        Args:
            state: Dict with the keys of ``state()``.

        Raises:
            ValueError: If the global statistics or the category statistics are malformed.
        """
        count, log_sum, long_count = state["global_stats"]
        if count < 0 or long_count < 0:
            raise ValueError("tracker global counts must be nonnegative")

        keys = state["cat_keys"]
        cat_stats = state_array(state, "cat_stats", (len(keys), 4))

        self.clear()
        self._global_count = int(count)
        self._global_log_sum = float(log_sum)
        self._global_long_count = int(long_count)
        for key, row in zip(keys, cat_stats, strict=True):
            self._categories[key] = row.tolist()
