"""Pure-NumPy neural feature extractor and MLP predictor for the proxy."""

from __future__ import annotations

import math
import re
import zlib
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
    nest_state,
    pack_lru_table,
    record_lru_bin,
    state_array,
    unnest_state,
    unpack_lru_table,
)

__all__ = [
    "DENSE_FEATURE_DIM",
    "FeatureMlpPredictor",
    "extract_dense_features",
]

DENSE_FEATURE_DIM = 48
_MAX_TRAIN_ROWS = 25_000
_COLD_MILESTONES = (256, 1024)

_SETUP_CMDS = frozenset(
    {"cd", "export", "unset", "source", ".", "mkdir", "touch", "rm", "mv", "cp", "chmod", "venv", "conda"}
)
_BASH_NAMES = frozenset({"shell", "bash", "Bash", "execute_bash", "exec_command"})
_SEGMENT_SPLIT = re.compile(r"(?:&&|\|\||;|\n)+")
_ENV_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")

_HEAD_TAIL_CAP = re.compile(r"\b(?:head|tail)\b[^\n|;]*(?:-n\s*(\d+)|-(\d+))")
_SED_RANGE = re.compile(r"\bsed\b[^\n|;]*-n\s*['\"]?(\d+)\s*,\s*(\d+)p")
_REDIRECT_OUT = re.compile(r"(?:^|\s)(?:1?>|>>)\s*(?!&)\S+")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+|[|><&;]+")


def hash_idx(text: str, mod: int) -> int:
    """Hash text deterministically into ``0..mod - 1`` using CRC32.

    Args:
        text: Text to hash.
        mod: Number of buckets.

    Returns:
        Bucket index.
    """
    return zlib.crc32(text.encode("utf-8")) % mod


def _normalize_exe(exe: str) -> str:
    """Normalize exe.

    Args:
        exe: Exe.

    Returns:
        Result of normalize exe.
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


def _primary_bash_tokens(command: str) -> tuple[str, list[str], str]:
    """Primary bash tokens.

    Args:
        command: Shell command text.

    Returns:
        Result of primary bash tokens.
    """
    segments = [seg.strip() for seg in _SEGMENT_SPLIT.split(command) if seg.strip()]
    chosen_words: list[str] = []
    chosen_seg = ""

    for seg in segments:
        words = _first_non_assign_word(seg)

        if not words:
            continue

        exe = _normalize_exe(words[0])

        chosen_words = words

        chosen_seg = seg

        if exe not in _SETUP_CMDS and not (exe == "echo" and len(segments) > 1):
            break

    if not chosen_words:
        return "shell", [], command
    return _normalize_exe(chosen_words[0]), chosen_words, chosen_seg


def _bash_modifier(command: str) -> str:
    """Bash modifier.

    Args:
        command: Shell command text.

    Returns:
        Result of bash modifier.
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


def _improved_category_key(turn: TurnContext) -> str | None:
    """Compute a normalized tool key resolving compound bash wrappers.

    Args:
        turn: Turn being updated, if any.

    Returns:
        Result of improved category key.
    """
    if not turn.tool_calls:
        cats = [c for c in turn.categories if c is not None]
        return cats[0] if cats else None

    call = turn.tool_calls[0]
    name = call.get("name") or (turn.categories[0] if turn.categories else None)
    if not name:
        return None

    cmd = _command_string(call)
    if cmd is not None and name in _BASH_NAMES:
        exe, _, _ = _primary_bash_tokens(cmd)
        return f"{exe}{_bash_modifier(cmd)}"

    exes = call.get("executables")
    if isinstance(exes, (list, tuple)) and exes:
        first_exe = str(exes[0])
        chosen = exes[-1] if first_exe in _SETUP_CMDS and len(exes) > 1 else first_exe
        return f"{_normalize_exe(str(chosen))}{_bash_modifier(cmd or '')}"

    return str(name)


def _subcommand_key(turn: TurnContext) -> str | None:
    """Extract a fine-grained subcommand key for the primary tool call.

    Args:
        turn: Turn being updated, if any.

    Returns:
        Result of subcommand key.
    """
    if not turn.tool_calls:
        cats = [c for c in turn.categories if c is not None]
        return cats[0] if cats else None

    call = turn.tool_calls[0]
    name = str(call.get("name") or (turn.categories[0] if turn.categories else "tool"))
    cmd = _command_string(call)
    if cmd is not None and name in _BASH_NAMES:
        exe, words, seg = _primary_bash_tokens(cmd)
        sub = words[1].lower() if len(words) > 1 else ""
        lower_seg = seg.lower()
        return _bash_subcommand_key(exe, sub, words, lower_seg, cmd)

    args = call.get("args")
    if isinstance(args, Mapping):
        for param_key in ("command", "action", "mode", "operation"):
            val = args.get(param_key)
            if isinstance(val, str) and val:
                return f"{name}:{val}"
        if args:
            keys_sig = ",".join(sorted(str(k) for k in args)[:3])

            return f"{name}:{keys_sig}"
    return name


def _bash_subcommand_key(exe: str, sub: str, words: list[str], lower_seg: str, cmd: str) -> str:
    """Bash subcommand key.

    Args:
        exe: Exe.
        sub: Sub.
        words: Words.
        lower_seg: Lower seg.
        cmd: Cmd.

    Returns:
        Result of bash subcommand key.
    """
    if exe == "git":
        mode = sub if sub in {"diff", "log", "show", "status", "add", "commit", "checkout"} else "other"
        return f"{exe}:{mode}"
    if exe == "grep":
        mode = "recursive" if any(f in words[1:4] for f in ("-r", "-R", "-rn", "-nr")) else "local"
        return f"{exe}:{mode}"
    if exe == "cat":
        mode = "heredoc" if "<<" in lower_seg else "redirect" if _REDIRECT_OUT.search(lower_seg) else "read"

        return f"{exe}:{mode}"

    if exe == "python":
        if any(k in lower_seg for k in ("pytest", "unittest", "manage.py", "setup.py")):
            return "python:test"

        return "python:inline" if "-c" in words[1:3] else "python:script"

    if exe == "ls":
        mode = "long" if any(w.startswith("-") and ("l" in w or "R" in w) for w in words[1:4]) else "plain"

        return f"{exe}:{mode}"

    if exe == "pip":
        mode = sub if sub in {"install", "list", "show", "freeze", "uninstall"} else "other"

        return f"{exe}:{mode}"

    if exe == "sed":
        mode = "inplace" if "-i" in words[1:4] else "range" if "-n" in words[1:4] else "stream"
        return f"{exe}:{mode}"
    if exe == "find":
        mode = "exec" if "-exec" in lower_seg else "list"
        return f"{exe}:{mode}"
    return f"{exe}:{_bash_modifier(cmd) or 'plain'}"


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

    nums = [int(x) for x in re.findall(r"\d+", str(args["view_range"]))]
    if len(nums) >= 2 and nums[1] >= nums[0]:
        return _cap_bucket(nums[1] - nums[0] + 1, small=25, medium=120)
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
        if isinstance(val, (int, str)) and str(val).isdigit():
            return _cap_bucket(int(val), small=3, medium=15)
    return None


def _shell_output_is_suppressed(lower: str) -> bool:
    """Return whether a shell command discards or redirects stdout.

    Args:
        lower: Lowercased command text.

    Returns:
        True when stdout is suppressed.
    """
    return "<<" in lower or "/dev/null" in lower or _REDIRECT_OUT.search(lower) is not None


def _shell_span_cap(lower: str) -> str | None:
    """Return a cap from a numeric head, tail, or sed range.

    Args:
        lower: Lowercased command text.

    Returns:
        A cap label, or None when no numeric span is present.
    """
    if m := _HEAD_TAIL_CAP.search(lower):
        return _cap_bucket(int(m.group(1) or m.group(2)), small=25, medium=120)
    if m := _SED_RANGE.search(lower):
        span = max(1, int(m.group(2)) - int(m.group(1)) + 1)
        return _cap_bucket(span, small=25, medium=120)
    return None


def _shell_pipe_is_tiny(lower: str) -> bool:
    """Return whether a shell pipeline keeps only a tiny text summary.

    Args:
        lower: Lowercased command text.

    Returns:
        True for head or tail pipelines without an explicit count.
    """
    return "| head" in lower or "|head" in lower or "| tail" in lower or "|tail" in lower


def _classify_output_cap(turn: TurnContext) -> str:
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
    if _shell_pipe_is_tiny(lower):
        return "cap_tiny"

    return "unbounded"


def _cap_bucket(count: int, *, small: int, medium: int) -> str:
    """Cap bucket.

    Args:
        count: Item count.
        small: Small.
        medium: Medium.

    Returns:
        Result of cap bucket.
    """
    if count <= small:
        return "cap_tiny"
    if count <= medium:
        return "cap_medium"
    return "cap_large"


class _EmpiricalBinPrior:
    """Bounded global and per-category 12-bin Dirichlet empirical fallback.

    Args:
        prior_strength: Prior strength.
        max_categories: Max categories.
    """

    def __init__(self, prior_strength: float = 5.0, max_categories: int = 4096) -> None:
        self.prior_strength = prior_strength
        self.max_categories = max_categories
        self.global_bins = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)
        self.cat_bins: OrderedDict[str, np.ndarray] = OrderedDict()

    def update(self, categories: Sequence[str | None], append_tokens: int) -> None:
        """Update.

        Args:
            categories: Tool categories.
            append_tokens: Append tokens.
        """
        tool_cats = [c for c in categories if c is not None]
        if not tool_cats:
            return

        target_bin = bin_index(append_tokens)
        self.global_bins[target_bin] += 1.0
        if len(tool_cats) == 1:
            record_lru_bin(self.cat_bins, tool_cats[0], target_bin, self.max_categories)

    def predict_p_long(self, categories: Sequence[str | None], threshold_tokens: float) -> tuple[float, Source]:
        """Predict p long.

        Args:
            categories: Tool categories.
            threshold_tokens: Threshold tokens.

        Returns:
            Result of predict p long.
        """
        n_global = float(self.global_bins.sum())
        if n_global <= 0.0:
            return (1.0 if threshold_tokens <= 0.0 else 0.0), "default"

        uniform = np.full(NUM_LENGTH_BINS, 1.0 / NUM_LENGTH_BINS, dtype=np.float64)
        p_global = (self.global_bins + uniform) / (n_global + 1.0)
        best_p = -1.0
        best_source: Source = "global"

        for cat in dict.fromkeys(categories):
            if cat is None:
                continue
            counts = self.cat_bins.get(cat)
            if counts is not None:
                n_cat = float(counts.sum())
                dist = (counts + self.prior_strength * p_global) / (n_cat + self.prior_strength)

                src: Source = "category"
            else:
                dist = p_global
                src = "global"

            p_cat = cdf_tail_prob(dist, threshold_tokens)
            if p_cat > best_p:
                best_p = p_cat
                best_source = src

        if best_p < 0.0:
            return cdf_tail_prob(p_global, threshold_tokens), "global"
        return best_p, best_source

    def state(self) -> dict[str, Any]:
        """Return the counts as a flat dict of arrays and JSON-able values."""
        keys, cat_matrix = pack_lru_table(self.cat_bins)
        return {"global_bins": self.global_bins.copy(), "cat_keys": keys, "cat_bins": cat_matrix}

    def load_state(self, state: Mapping[str, Any]) -> None:
        """Replace the counts with a dict produced by ``state``.

        Args:
            state: Dict with the keys of ``state()``.

        Raises:
            ValueError: If the counts are misshapen or the category counts are negative.
        """
        self.global_bins = state_array(state, "global_bins", (NUM_LENGTH_BINS,))
        self.cat_bins = unpack_lru_table(state["cat_keys"], state["cat_bins"], self.max_categories)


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

    imp_key = _improved_category_key(turn)
    if imp_key is not None:
        vec[hash_idx(imp_key, 32)] += 0.5

    sub_key = _subcommand_key(turn)
    if sub_key is not None and sub_key != imp_key:
        vec[hash_idx(f"sub:{sub_key}", 32)] += 0.5

    raw = extract_primary_raw_text(turn)
    lower = raw.lower()
    cap = _classify_output_cap(turn)
    vec[hash_idx(f"cap:{cap}", 32)] += 0.5

    ext_count = 0
    for tok in _TOKEN_RE.findall(lower[:240]):
        if "." in tok and len(tok) < 32:
            ext = tok.rsplit(".", 1)[-1]
            if ext.isalnum():
                vec[hash_idx(f"ext:{ext}", 32)] += 0.25
                ext_count += 1

    in_chars = sum(max(0, int(c.get("input_chars") or 0)) for c in turn.tool_calls) or len(raw)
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


def softmax_batch(logits: np.ndarray) -> np.ndarray:
    """Return the row-wise numerically stable softmax of a logit matrix.

    Args:
        logits: Matrix of shape ``(rows, classes)``.

    Returns:
        Row-normalized probabilities of the same shape.
    """
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def cross_entropy_and_grad(logits: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute mean cross-entropy and its gradient with respect to the logits.

    Args:
        logits: Matrix of shape ``(rows, classes)``.
        targets: Integer class index per row.

    Returns:
        ``(loss, grad)`` where ``grad`` has the shape of ``logits``.
    """
    probs = softmax_batch(logits)
    n = logits.shape[0]
    chosen = np.clip(probs[np.arange(n), targets], 1e-12, 1.0)
    loss = float(-np.mean(np.log(chosen)))

    grad = probs.copy()
    grad[np.arange(n), targets] -= 1.0
    grad /= float(n)
    return loss, grad


def clip_grads(grads: dict[str, np.ndarray], max_norm: float = 5.0) -> None:
    """Scale all gradients in place so their global L2 norm is at most ``max_norm``.

    Args:
        grads: Gradient arrays keyed by parameter name, modified in place.
        max_norm: Largest allowed global L2 norm.
    """
    total_sq = sum(float(np.sum(g * g)) for g in grads.values())
    norm = math.sqrt(total_sq)
    if norm > max_norm:
        scale = max_norm / norm
        for key in grads:
            grads[key] *= scale


def _train_val_session_indices(session_ids: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Train val session indices.

    Args:
        session_ids: Session ids.

    Returns:
        Result of train val session indices.
    """
    if len(session_ids) < 512:
        return np.arange(len(session_ids), dtype=np.int64), np.empty(0, dtype=np.int64)

    session_order = list(dict.fromkeys(session_ids))
    if len(session_order) < 7:
        return np.arange(len(session_ids), dtype=np.int64), np.empty(0, dtype=np.int64)

    val_sids = {sid for i, sid in enumerate(session_order) if i % 7 == 0}
    train_idx = [i for i, sid in enumerate(session_ids) if sid not in val_sids]
    val_idx = [i for i, sid in enumerate(session_ids) if sid in val_sids]

    if len(val_idx) < 64 or len(train_idx) < 64:
        return np.arange(len(session_ids), dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.asarray(train_idx, dtype=np.int64), np.asarray(val_idx, dtype=np.int64)


class _Adam:
    """Minimal Adam optimizer over named NumPy parameter arrays.

    Args:
        params: KV transfer parameters.
        lr: Learning rate.
    """

    def __init__(self, params: dict[str, np.ndarray], lr: float = 3e-3) -> None:
        self.lr = lr
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        """Step.

        Args:
            params: KV transfer parameters.
            grads: Gradients.
        """
        clip_grads(grads)
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        b1_corr = 1.0 - b1**self.t
        b2_corr = 1.0 - b2**self.t

        for key, param in params.items():
            grad = grads[key]
            self.m[key] = b1 * self.m[key] + (1.0 - b1) * grad
            self.v[key] = b2 * self.v[key] + (1.0 - b2) * (grad * grad)
            m_hat = self.m[key] / b1_corr
            v_hat = self.v[key] / b2_corr
            param -= self.lr * m_hat / (np.sqrt(v_hat) + eps)


class FeatureMlpPredictor(ProxyPredictor):
    """Pure-NumPy 3-layer MLP over 48 dense features with empirical cold-start fallback.

    Args:
        min_history: Minimum tool turns before non-pretrained predictions activate.
        default_p_long: Default probability returned during initial cold start.
        hidden1: Width of the first hidden ReLU layer.
        hidden2: Width of the second hidden ReLU layer.
        lr: Adam learning rate for offline and cold-start batch training.
        online_lr: SGD step size for online adaptation updates.
        epochs: Maximum number of offline Adam training epochs.
        l2: L2 weight regularization coefficient on weight matrices.
        seed: Random seed for initialization and deterministic batching.
        online_adapt: Whether ``update_turn`` adapts model weights.
    """

    name = "nn_feature_mlp"
    family = "neural"
    supports_args = True

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        hidden1: int = 48,
        hidden2: int = 24,
        lr: float = 3e-3,
        online_lr: float = 5e-3,
        epochs: int = 25,
        l2: float = 1e-4,
        seed: int = 17,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.lr = lr
        self.online_lr = online_lr
        self.epochs = epochs
        self.l2 = l2
        self.seed = seed
        self._reset()

    def _reset(self) -> None:
        self._feat_mean = np.zeros(DENSE_FEATURE_DIM, dtype=np.float64)
        self._feat_std = np.ones(DENSE_FEATURE_DIM, dtype=np.float64)
        self._params = self._init_params()
        self._trained = False
        self._from_offline = False
        self._fallback = _EmpiricalBinPrior(prior_strength=5.0)
        self._cold_x: list[np.ndarray] = []
        self._cold_y: list[int] = []
        self._cold_sids: list[str] = []

    def _init_params(self) -> dict[str, np.ndarray]:
        """Init params.

        Returns:
            Result of init params.
        """
        rng = np.random.default_rng(self.seed)

        return {
            "w1": rng.normal(0.0, math.sqrt(2.0 / DENSE_FEATURE_DIM), (DENSE_FEATURE_DIM, self.hidden1)),
            "b1": np.zeros(self.hidden1, dtype=np.float64),
            "w2": rng.normal(0.0, math.sqrt(2.0 / self.hidden1), (self.hidden1, self.hidden2)),
            "b2": np.zeros(self.hidden2, dtype=np.float64),
            "w3": rng.normal(0.0, math.sqrt(2.0 / self.hidden2), (self.hidden2, NUM_LENGTH_BINS)),
            "b3": np.zeros(NUM_LENGTH_BINS, dtype=np.float64),
        }

    def _standardize_batch(self, x_raw: np.ndarray) -> np.ndarray:
        """Standardize batch.

        Args:
            x_raw: X raw.

        Returns:
            Result of standardize batch.
        """
        return np.clip((x_raw - self._feat_mean) / self._feat_std, -10.0, 10.0)

    def _forward_cache(self, x_norm: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Forward cache.

        Args:
            x_norm: X norm.

        Returns:
            Result of forward cache.
        """
        p = self._params
        z1 = x_norm @ p["w1"] + p["b1"]
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ p["w2"] + p["b2"]
        a2 = np.maximum(0.0, z2)
        logits = a2 @ p["w3"] + p["b3"]
        return logits, {"x": x_norm, "z1": z1, "a1": a1, "z2": z2, "a2": a2}

    def _loss_and_grads(self, x_norm: np.ndarray, y_bins: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
        """Loss and grads.

        Args:
            x_norm: X norm.
            y_bins: Y bins.

        Returns:
            Result of loss and grads.
        """
        logits, cache = self._forward_cache(x_norm)
        ce_loss, grad_logits = cross_entropy_and_grad(logits, y_bins)
        p = self._params

        dw3 = cache["a2"].T @ grad_logits + self.l2 * p["w3"]
        db3 = grad_logits.sum(axis=0)
        da2 = grad_logits @ p["w3"].T
        dz2 = da2 * (cache["z2"] > 0.0)

        dw2 = cache["a1"].T @ dz2 + self.l2 * p["w2"]
        db2 = dz2.sum(axis=0)
        da1 = dz2 @ p["w2"].T
        dz1 = da1 * (cache["z1"] > 0.0)

        dw1 = cache["x"].T @ dz1 + self.l2 * p["w1"]
        db1 = dz1.sum(axis=0)
        reg = 0.5 * self.l2 * sum(float(np.sum(p[k] * p[k])) for k in ("w1", "w2", "w3"))
        return ce_loss + reg, {"w1": dw1, "b1": db1, "w2": dw2, "b2": db2, "w3": dw3, "b3": db3}

    def _fit_mlp_arrays(self, x_raw: np.ndarray, y_bins: np.ndarray, session_ids: Sequence[str]) -> None:
        """Fit mlp arrays.

        Args:
            x_raw: X raw.
            y_bins: Y bins.
            session_ids: Session ids.
        """
        if len(y_bins) == 0:
            return

        self._feat_mean = x_raw.mean(axis=0)
        std = x_raw.std(axis=0)
        self._feat_std = np.where(std >= 1e-3, std, 1.0)
        self._params = self._init_params()

        x_norm = self._standardize_batch(x_raw)
        train_idx, val_idx = _train_val_session_indices(session_ids)
        batch_size = 128 if len(train_idx) > 256 else min(32, max(8, len(train_idx) // 4))

        opt = _Adam(self._params, lr=self.lr)
        rng = np.random.default_rng(self.seed)
        best_val = float("inf")
        best_state = {k: v.copy() for k, v in self._params.items()}
        patience = 0
        use_early_stop = len(val_idx) > 0

        for _ in range(self.epochs):
            perm = rng.permutation(train_idx)
            for start in range(0, len(perm), batch_size):
                batch = perm[start : start + batch_size]
                _, grads = self._loss_and_grads(x_norm[batch], y_bins[batch])
                opt.step(self._params, grads)

            if not use_early_stop:
                best_state = {k: v.copy() for k, v in self._params.items()}
                continue

            val_logits, _ = self._forward_cache(x_norm[val_idx])
            val_loss, _ = cross_entropy_and_grad(val_logits, y_bins[val_idx])
            if val_loss < best_val - 1e-4:
                best_val = val_loss
                best_state = {k: v.copy() for k, v in self._params.items()}
                patience = 0
            else:
                patience += 1

                if patience >= 4:
                    break

        self._params = {k: v.copy() for k, v in best_state.items()}
        self._trained = True

    def _fit(self, turns: Sequence[LabeledTurn]) -> None:
        tool_records: list[tuple[TurnContext, int]] = []
        for labeled in turns:
            if has_tool(labeled.features):
                self._fallback.update(labeled.features.categories, labeled.append_tokens)
                tool_records.append((labeled.features, labeled.append_tokens))

        if not tool_records:
            return
        if len(tool_records) > _MAX_TRAIN_ROWS:
            step = len(tool_records) / float(_MAX_TRAIN_ROWS)
            tool_records = [tool_records[int(i * step)] for i in range(_MAX_TRAIN_ROWS)]

        x_raw = np.stack([extract_dense_features(feat) for feat, _ in tool_records])
        y_bins = np.array([bin_index(tok) for _, tok in tool_records], dtype=np.int64)
        sids = [feat.session_id for feat, _ in tool_records]

        self._fit_mlp_arrays(x_raw, y_bins, sids)
        self._from_offline = True

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        waits, wait_source = self._waits.waits_for(turn.categories)
        if not self._trained:
            p_fb, fb_source = self._fallback.predict_p_long(turn.categories, threshold_tokens)
            if fb_source == "default":
                return Estimate(self._default_p_long, waits, "default", self._n_seen)
            return Estimate(p_fb, waits, wait_source, self._n_seen)

        x_norm = self._standardize_batch(extract_dense_features(turn)[None, :])
        logits, _ = self._forward_cache(x_norm)
        p_long = cdf_tail_prob(softmax_batch(logits)[0], threshold_tokens)
        return Estimate(p_long, waits, wait_source, self._n_seen)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        self._fallback.update(turn.categories, append_tokens)
        x_raw = extract_dense_features(turn)
        target_bin = bin_index(append_tokens)

        if self._trained and self.online_lr > 0.0:
            x_norm = self._standardize_batch(x_raw[None, :])
            y_arr = np.array([target_bin], dtype=np.int64)
            _, grads = self._loss_and_grads(x_norm, y_arr)
            clip_grads(grads)
            for key, param in self._params.items():
                param -= self.online_lr * grads[key]

        if not self._from_offline and not self._pretrained_loaded and self._n_seen <= _COLD_MILESTONES[-1]:
            self._cold_x.append(x_raw)
            self._cold_y.append(target_bin)
            self._cold_sids.append(turn.session_id)
            if self._n_seen in _COLD_MILESTONES:
                self._fit_mlp_arrays(np.stack(self._cold_x), np.array(self._cold_y, dtype=np.int64), self._cold_sids)
            if self._n_seen >= _COLD_MILESTONES[-1]:
                self._cold_x.clear()
                self._cold_y.clear()
                self._cold_sids.clear()

    def _state(self) -> dict[str, Any]:
        return {
            "trained": self._trained,
            "from_offline": self._from_offline,
            "feat_mean": self._feat_mean.copy(),
            "feat_std": self._feat_std.copy(),
            **{key: value.copy() for key, value in self._params.items()},
            **nest_state("fallback.", self._fallback.state()),
        }

    def _load_state(self, state: Mapping[str, Any]) -> None:
        shapes = {
            "w1": (DENSE_FEATURE_DIM, self.hidden1),
            "b1": (self.hidden1,),
            "w2": (self.hidden1, self.hidden2),
            "b2": (self.hidden2,),
            "w3": (self.hidden2, NUM_LENGTH_BINS),
            "b3": (NUM_LENGTH_BINS,),
        }
        feat_std = state_array(state, "feat_std", (DENSE_FEATURE_DIM,))
        if np.any(feat_std <= 0.0):
            raise ValueError("feat_std must be strictly positive")

        self._params = {key: state_array(state, key, shape) for key, shape in shapes.items()}
        self._feat_mean = state_array(state, "feat_mean", (DENSE_FEATURE_DIM,))
        self._feat_std = feat_std
        self._trained = bool(state["trained"])
        self._from_offline = bool(state["from_offline"])
        self._fallback.load_state(unnest_state("fallback.", state))
        self._cold_x.clear()
        self._cold_y.clear()
        self._cold_sids.clear()
