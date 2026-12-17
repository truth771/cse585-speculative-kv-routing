"""Lab-only hybrid predictors (Family F).

Implements a consistency-gated blend of a hashed linear prior with session
history, and a fast hashed-linear pretrained transfer predictor. The shipped
hybrid designs are scored through ``analysis.predictors.shipped``.
"""

from __future__ import annotations

import math
import re
from collections import OrderedDict, defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from analysis.predictors.argument import classify_output_cap, hash_feature, improved_category_key
from analysis.predictors.base import BasePredictor
from proxy.predictor import Estimate, Source, TurnContext
from proxy.predictors.argument import HashedLinearArgPredictor
from proxy.predictors.base import NUM_LENGTH_BINS, LabeledTurn, bin_index, cdf_tail_prob, extract_primary_raw_text
from proxy.predictors.models import softmax

_WAIT_WINDOW = 512
_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+|[|><&;]+")
_WORD_RE = re.compile(r"[a-z0-9_]+")

__all__ = [
    "LinearSessionBayesPredictor",
    "PretrainedHashedLinearPredictor",
]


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


class _WaitTracker:
    """Bounded global and per-category wait history buffer."""

    def __init__(self) -> None:
        self.global_waits: deque[float] = deque(maxlen=_WAIT_WINDOW)
        self.cat_waits: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=_WAIT_WINDOW))

    def record(self, turn: TurnContext, wait_s: float | None) -> None:
        """Record.

        Args:
            turn: Turn whose categories is read.
            wait_s: Wait s passed to valid wait.
        """
        valid = _valid_wait(wait_s)
        if valid is None:
            return
        self.global_waits.append(valid)

        cats = [c for c in turn.categories if c is not None]
        if len(cats) == 1:
            self.cat_waits[cats[0]].append(valid)

    def waits_for(self, turn: TurnContext) -> tuple[float, ...]:
        """Compute the waits for.

        Args:
            turn: Turn whose categories is read.

        Returns:
            The waits for.
        """
        cats = [c for c in turn.categories if c is not None]
        if cats:
            c_waits = self.cat_waits.get(cats[0])
            if c_waits is not None and len(c_waits) >= 3:
                return tuple(c_waits)
        return tuple(self.global_waits)


class _HashedAdaGradSoftmax:
    """Shared AdaGrad 12-bin softmax linear classifier over hashed tokens.

    Args:
        dim: Dim as a number.
        lr: Lr as a number.
        l2: L2 as a number.
    """

    def __init__(self, dim: int = 4096, lr: float = 0.2, l2: float = 1e-4) -> None:
        self.dim = dim
        self.lr = lr
        self.l2 = l2

        self.weights = np.zeros((dim, NUM_LENGTH_BINS), dtype=np.float64)
        self.bias = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)
        self.acc_w = np.full((dim, NUM_LENGTH_BINS), 1e-2, dtype=np.float64)
        self.acc_b = np.full(NUM_LENGTH_BINS, 1e-2, dtype=np.float64)
        self.n_seen = 0

    def predict_probs(self, indices: list[int]) -> np.ndarray:
        """Compute the 12-bin softmax probability vector for hashed indices.

        Args:
            indices: Indices used by this function.

        Returns:
            The softmax.
        """
        logits = self.bias.copy()
        if indices:
            logits += self.weights[indices].sum(axis=0)
        return softmax(logits)

    def step_indices(self, indices: list[int], target_bin: int) -> None:
        """Apply one AdaGrad cross-entropy update step.

        Args:
            indices: Indices passed to predict probs.
            target_bin: Target bin as a number.
        """
        grad = self.predict_probs(indices)
        grad[target_bin] -= 1.0

        self.acc_b += grad * grad
        self.bias -= (self.lr / np.sqrt(self.acc_b)) * grad

        if indices:
            uniq = np.fromiter(set(indices), dtype=np.int64)
            w_sub = self.weights[uniq]
            g_w = grad[None, :] + self.l2 * w_sub
            self.acc_w[uniq] += g_w * g_w
            self.weights[uniq] = w_sub - (self.lr / np.sqrt(self.acc_w[uniq])) * g_w

        self.n_seen += 1


def _extract_arg_and_asst_tokens(turn: TurnContext) -> list[str]:
    """Extract hashed string tokens from tool arguments and assistant text.

    Args:
        turn: Turn whose categories is read.

    Returns:
        The tokens.
    """
    tokens: list[str] = []
    for cat in turn.categories:
        if cat is not None:
            tokens.append(f"arg:cat:{cat}")

    imp_key = improved_category_key(turn)
    if imp_key is not None:
        tokens.append(f"arg:imp:{imp_key}")
    tokens.append(f"arg:cap:{classify_output_cap(turn)}")

    raw_lower = extract_primary_raw_text(turn)[:300].lower()

    for tok in _TOKEN_RE.findall(raw_lower):
        tokens.append(f"arg:tok:{tok}")

        if tok.startswith("-"):
            tokens.append(f"arg:flag:{tok}")

        if "." in tok and len(tok) < 32:
            ext = tok.rsplit(".", 1)[-1]

            if ext.isalnum():
                tokens.append(f"arg:ext:{ext}")

    compact = re.sub(r"\s+", " ", raw_lower)[:160]
    for i in range(max(0, len(compact) - 3)):
        tokens.append(f"arg:c4:{compact[i : i + 4]}")

    in_chars = sum(int(c.get("input_chars") or 0) for c in turn.tool_calls)
    tokens.append(f"arg:lenb:{int(math.log1p(max(0, in_chars)))}")

    text = (turn.assistant_text or "").strip().lower()[:500]
    if text:
        words = _WORD_RE.findall(text)[:80]
        tokens.extend(f"asst:u:{w}" for w in words)
        tokens.extend(f"asst:b:{words[i]}_{words[i + 1]}" for i in range(len(words) - 1))
        tokens.append(f"asst:tlen:{int(math.log1p(len(text)))}")

    return tokens


@dataclass
class _SessionBayesState:
    """Bounded per-session bin history and repetition agreement counters."""

    history: deque[tuple[str | None, int]] = field(default_factory=lambda: deque(maxlen=64))
    agree: float = 0.0
    total: float = 0.0


class LinearSessionBayesPredictor(BasePredictor):
    """Consistency-gated Bayesian posterior over linear arg prior and session counts.

    The 12-bin prior comes from the proxy ``HashedLinearArgPredictor``, used
    only through ``predict_bin_probs`` and ``update_turn``. This class counts
    the tool turns it has fed to the prior and stays on the default estimate
    until the first one.

    Args:
        dim: Hash width for the ``HashedLinearArgPredictor`` prior.
        lr: AdaGrad learning rate for the linear prior.
        l2: L2 regularization for the linear prior.
        decay: Recency decay per step within a session.
        same_cat_boost: Weight multiplier for same-category predecessor turns.
        max_sessions: Maximum number of active sessions tracked in LRU order.
    """

    name = "hybrid_linear_plus_session_bayes"
    family = "hybrid"
    supports_args = True

    def __init__(
        self,
        dim: int = 2048,
        lr: float = 0.2,
        l2: float = 1e-4,
        decay: float = 0.7,
        same_cat_boost: float = 2.0,
        max_sessions: int = 2048,
    ) -> None:
        self._linear = HashedLinearArgPredictor(min_history=0, dim=dim, lr=lr, l2=l2)
        self._n_seen = 0
        self.decay = decay
        self.same_cat_boost = same_cat_boost
        self.max_sessions = max_sessions

        self._sessions: OrderedDict[str, _SessionBayesState] = OrderedDict()
        self._repeat_agree = 0.0
        self._repeat_total = 0.0
        self._waits = _WaitTracker()

    def _session_distribution(self, turn: TurnContext, state: _SessionBayesState) -> tuple[np.ndarray, float]:
        """Compute the session distribution.

        Args:
            turn: Turn whose categories is read.
            state: State whose history is read.

        Returns:
            The scaled value and the den.
        """
        current_cats = {c for c in turn.categories if c is not None}
        counts = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)
        den = 0.0
        weight = 1.0

        for prev_cat, prev_bin in reversed(state.history):
            mult = self.same_cat_boost if (prev_cat is not None and prev_cat in current_cats) else 1.0
            eff_w = weight * mult
            counts[prev_bin] += eff_w
            den += eff_w
            weight *= self.decay

        return counts / den, den

    def predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Blend 12-bin linear prior and consistency-gated session distribution.

        Args:
            turn: Pre-return features for the pending turn.
            threshold_tokens: Inclusive append-length threshold.

        Returns:
            Non-mutating ``Estimate`` for ``turn``.
        """
        n_seen = self._n_seen
        cats = [c for c in turn.categories if c is not None]
        if n_seen == 0 or not cats:
            return Estimate(0.0, (), "default", n_seen)

        linear_probs = self._linear.predict_bin_probs(turn)
        state = self._sessions.get(turn.session_id)
        if state is None or not state.history:
            p_long = cdf_tail_prob(linear_probs, threshold_tokens)
            return Estimate(p_long, self._waits.waits_for(turn), "category", n_seen)

        sess_probs, den = self._session_distribution(turn, state)
        global_consistency = (self._repeat_agree + 1.0) / (self._repeat_total + 2.0)
        if state.total > 0.0:
            consistency = (state.agree + 4.0 * global_consistency) / (state.total + 4.0)
        else:
            consistency = global_consistency

        consistency_scale = 0.3 + (2.5 - 0.3) * consistency
        sess_weight = consistency_scale * min(den, 4.0)
        prior_strength = 3.0
        combined = (prior_strength * linear_probs + sess_weight * sess_probs) / (prior_strength + sess_weight)

        p_long = cdf_tail_prob(combined, threshold_tokens)
        return Estimate(p_long, self._waits.waits_for(turn), "category", n_seen)

    def update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Update linear prior, repetition consistency statistics, and session buffer.

        Args:
            turn: Pre-return features for the completed turn.
            append_tokens: Observed resume append length in tokens.
            wait_s: Observed tool wait in seconds, or ``None``.
        """
        self._waits.record(turn, wait_s)
        cats = [c for c in turn.categories if c is not None]
        if not cats:
            return

        # The proxy predictor raises on invalid waits, so pass only a valid wait or None.
        self._linear.update_turn(turn, append_tokens, _valid_wait(wait_s))
        self._n_seen += 1
        target_bin = bin_index(append_tokens)
        cat = cats[0] if len(cats) == 1 else None
        if self.max_sessions <= 0:
            return

        state = self._sessions.get(turn.session_id)
        if state is None:
            state = _SessionBayesState()
            self._sessions[turn.session_id] = state
        else:
            if state.history:
                _, prev_bin = state.history[-1]
                # Index 7 corresponds to 1024 tokens in LENGTH_BINS.

                agree = 1.0 if (target_bin >= 7) == (prev_bin >= 7) else 0.0
                self._repeat_agree += agree
                self._repeat_total += 1.0
                state.agree += agree
                state.total += 1.0
            self._sessions.move_to_end(turn.session_id)

        state.history.append((cat, target_bin))
        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)


class PretrainedHashedLinearPredictor(BasePredictor):
    """Pretrainable hashed linear 12-bin model supporting zero-shot or online adaptation.

    Initialize hashed linear transfer predictor and optional checkpoint.

    Args:
        dim: Hash table width for feature indices.
        lr: AdaGrad learning rate.
        l2: L2 weight decay applied to active rows.
        online_adapt: Whether ``update`` and ``fit_offline`` adapt weights.
        checkpoint_path: Optional ``.npz`` checkpoint path to preload.
    """

    name = "hybrid_pretrained_hashed_linear"
    family = "pretrain"
    supports_args = True
    supports_assistant_text = True

    def __init__(
        self,
        dim: int = 4096,
        lr: float = 0.2,
        l2: float = 1e-4,
        online_adapt: bool = True,
        checkpoint_path: Path | None = None,
    ) -> None:
        self.dim = dim
        self.lr = lr
        self.l2 = l2
        self.online_adapt = online_adapt
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None

        self._model = _HashedAdaGradSoftmax(dim=dim, lr=lr, l2=l2)
        self._pretrained_weights: np.ndarray | None = None
        self._pretrained_bias: np.ndarray | None = None
        self._pretrained_n_seen = 0
        self._waits = _WaitTracker()

        if self.checkpoint_path is not None and self.checkpoint_path.exists():
            self.load(self.checkpoint_path)

    def _indices(self, turn: TurnContext) -> list[int]:
        """Compute the indices.

        Args:
            turn: Turn passed to extract arg and asst tokens.

        Returns:
            The indices.
        """
        return [hash_feature(tok, self.dim) for tok in _extract_arg_and_asst_tokens(turn)]

    def fit_pretrain(self, turns: Sequence[LabeledTurn], epochs: int = 2) -> None:
        """Pretrain hashed linear weights on an external turn corpus.

        Args:
            turns: Pretraining turns.
            epochs: Number of shuffled AdaGrad epochs over tool turns.
        """
        tool_turns = [t for t in turns if any(c is not None for c in t.features.categories)]
        self._model = _HashedAdaGradSoftmax(dim=self.dim, lr=self.lr, l2=self.l2)
        if not tool_turns:
            return

        samples = [(self._indices(t.features), bin_index(t.append_tokens)) for t in tool_turns]
        rng = np.random.default_rng(17)
        for _ in range(max(1, epochs)):
            perm = rng.permutation(len(samples))
            for idx in perm:
                feat_idx, target_bin = samples[int(idx)]
                self._model.step_indices(feat_idx, target_bin)

        self._pretrained_weights = self._model.weights.copy()
        self._pretrained_bias = self._model.bias.copy()
        self._pretrained_n_seen = max(1, self._model.n_seen)
        self.reset_to_pretrained()

    def save(self, path: str | Path) -> None:
        """Save pretrained weights and hyperparameters to a compressed ``.npz`` file.

        Args:
            path: Destination archive path.
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        weights = self._pretrained_weights if self._pretrained_weights is not None else self._model.weights
        bias = self._pretrained_bias if self._pretrained_bias is not None else self._model.bias

        np.savez_compressed(
            target,
            weights=weights,
            bias=bias,
            dim=np.array(self.dim, dtype=np.int64),
            lr=np.array(self.lr, dtype=np.float64),
            l2=np.array(self.l2, dtype=np.float64),
            n_seen=np.array(max(1, self._pretrained_n_seen or self._model.n_seen), dtype=np.int64),
        )

    def load(self, path: str | Path) -> None:
        """Load pretrained weights from a ``.npz`` checkpoint archive.

        Args:
            path: Checkpoint path written by ``save``.
        """
        with np.load(Path(path), allow_pickle=False) as archive:
            self.dim = int(archive["dim"])
            self.lr = float(archive["lr"])
            self.l2 = float(archive["l2"])
            weights = np.asarray(archive["weights"], dtype=np.float64).copy()
            bias = np.asarray(archive["bias"], dtype=np.float64).copy()
            n_seen = int(archive["n_seen"]) if "n_seen" in archive.files else 1

        self._pretrained_weights = weights
        self._pretrained_bias = bias
        self._pretrained_n_seen = max(1, n_seen)
        self._model = _HashedAdaGradSoftmax(dim=self.dim, lr=self.lr, l2=self.l2)
        self.reset_to_pretrained()

    def reset_to_pretrained(self, *, online_adapt: bool | None = None) -> None:
        """Restore pretrained weights and reset AdaGrad accumulators and wait history.

        Args:
            online_adapt: Optional override for the instance adaptation flag.
        """
        if online_adapt is not None:
            self.online_adapt = online_adapt
        self._waits = _WaitTracker()

        if self._pretrained_weights is None or self._pretrained_bias is None:
            self._model = _HashedAdaGradSoftmax(dim=self.dim, lr=self.lr, l2=self.l2)
            return

        self._model.weights = self._pretrained_weights.copy()
        self._model.bias = self._pretrained_bias.copy()
        self._model.n_seen = max(1, self._pretrained_n_seen)

        if self.online_adapt:
            self._model.acc_w = np.full((self.dim, NUM_LENGTH_BINS), 0.25, dtype=np.float64)
            self._model.acc_b = np.full(NUM_LENGTH_BINS, 0.05, dtype=np.float64)
        else:
            self._model.acc_w = np.full((self.dim, NUM_LENGTH_BINS), 1e-2, dtype=np.float64)
            self._model.acc_b = np.full(NUM_LENGTH_BINS, 1e-2, dtype=np.float64)

    def clone_fresh(self, *, online_adapt: bool | None = None) -> PretrainedHashedLinearPredictor:
        """Create a fresh predictor copy sharing only the pretrained snapshot.

        Args:
            online_adapt: Optional override for the clone's adaptation flag.

        Returns:
            Independent ``PretrainedHashedLinearPredictor`` reset to pretrained weights.
        """
        adapt = self.online_adapt if online_adapt is None else online_adapt
        clone = PretrainedHashedLinearPredictor(
            dim=self.dim,
            lr=self.lr,
            l2=self.l2,
            online_adapt=adapt,
            checkpoint_path=None,
        )

        clone.checkpoint_path = self.checkpoint_path
        if self._pretrained_weights is not None and self._pretrained_bias is not None:
            clone._pretrained_weights = self._pretrained_weights.copy()
            clone._pretrained_bias = self._pretrained_bias.copy()
            clone._pretrained_n_seen = self._pretrained_n_seen
            clone.reset_to_pretrained()
        return clone

    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Adapt from pretrained weights when available, or train from scratch.

        Args:
            turns: Target domain training turns.
        """
        if self._pretrained_weights is None and self.checkpoint_path is not None and self.checkpoint_path.exists():
            self.load(self.checkpoint_path)

        if self._pretrained_weights is not None:
            self.reset_to_pretrained()
            if not self.online_adapt:
                return
            for labeled in turns:
                self.update(labeled.features, labeled.append_tokens, labeled.wait_s)
            return

        self._model = _HashedAdaGradSoftmax(dim=self.dim, lr=self.lr, l2=self.l2)
        self._waits = _WaitTracker()
        samples: list[tuple[list[int], int]] = []
        for labeled in turns:
            self._waits.record(labeled.features, labeled.wait_s)
            if any(c is not None for c in labeled.features.categories):
                samples.append((self._indices(labeled.features), bin_index(labeled.append_tokens)))

        if not samples:
            return
        rng = np.random.default_rng(17)
        for _ in range(2):
            perm = rng.permutation(len(samples))
            for idx in perm:
                feat_idx, target_bin = samples[int(idx)]
                self._model.step_indices(feat_idx, target_bin)

    def predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Predict tail probability without modifying weights or wait buffers.

        Args:
            turn: Pre-return features for the pending turn.
            threshold_tokens: Inclusive append-length threshold.

        Returns:
            Non-mutating ``Estimate`` for ``turn``.
        """
        if self._model.n_seen == 0 or not any(c is not None for c in turn.categories):
            return Estimate(0.0, (), "default", self._model.n_seen)

        probs = self._model.predict_probs(self._indices(turn))
        p_long = cdf_tail_prob(probs, threshold_tokens)
        cats = [c for c in turn.categories if c is not None]
        source: Source = "category" if cats else "global"
        return Estimate(p_long, self._waits.waits_for(turn), source, self._model.n_seen)

    def update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Record wait duration and adapt weights when ``online_adapt`` is enabled.

        Args:
            turn: Pre-return features for the completed turn.
            append_tokens: Observed resume append length in tokens.
            wait_s: Observed tool wait in seconds, or ``None``.
        """
        self._waits.record(turn, wait_s)
        if not self.online_adapt or not any(c is not None for c in turn.categories):
            return
        self._model.step_indices(self._indices(turn), bin_index(append_tokens))
