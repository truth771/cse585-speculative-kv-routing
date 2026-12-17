"""Hybrid argument, session-state, stacking, and ensemble predictors (Family F).

Implements four hybrid predictors that combine tool arguments, assistant text,
session history, prequential GBDT stacking, and multiplicative-weights ensembling,
plus a fast hashed-linear pretrained transfer predictor.
"""

from __future__ import annotations

import math
import re
import zlib
from collections import OrderedDict, defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from analysis.predictors.argument import (
    HashedLinearArgPredictor,
    SubcommandHierarchyPredictor,
    classify_output_cap,
    improved_category_key,
)
from analysis.predictors.base import (
    NUM_LENGTH_BINS,
    BasePredictor,
    LabeledTurn,
    TurnFeatures,
    bin_index,
    cdf_tail_prob,
    extract_primary_raw_text,
)
from analysis.predictors.classical import (
    GbdtResidualPredictor,
    NaiveBayesArgPredictor,
    PrequentialFeatureTracker,
)
from analysis.predictors.statistical import SessionMarkovPredictor
from proxy.predictor import Estimate, Source

_WAIT_WINDOW = 512
_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+|[|><&;]+")
_WORD_RE = re.compile(r"[a-z0-9_]+")
_REF_THRESHOLDS: tuple[float, float, float] = (512.0, 1024.0, 2048.0)

__all__ = [
    "ArgSessionLinearPredictor",
    "GbdtTextStackPredictor",
    "LinearSessionBayesPredictor",
    "OnlineHedgeEnsemblePredictor",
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


def _hash_feature(token: str, dim: int) -> int:
    """Hash the feature.

    Args:
        token: Token whose encode is read.
        dim: Dim as a number.

    Returns:
        The hash feature.
    """
    return zlib.crc32(token.encode("utf-8")) % dim


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Compute the softmax.

    Args:
        logits: Numeric logits.

    Returns:
        The scaled value.
    """
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _tail_probs_at_refs(bin_probs: np.ndarray) -> tuple[float, float, float]:
    """Compute the tail probs at refs.

    Args:
        bin_probs: Bin probs whose tolist is read.

    Returns:
        Zero, zero, and zero.
    """
    vals = bin_probs.tolist()
    total = float(sum(vals))
    if total <= 0.0 or not math.isfinite(total):
        return 0.0, 0.0, 0.0

    # Reference thresholds 512, 1024, and 2048 align with LENGTH_BINS indices 5, 7, and 9.
    inv_total = 1.0 / total
    p512 = float(sum(vals[5:])) * inv_total
    p1024 = float(sum(vals[7:])) * inv_total
    p2048 = float(sum(vals[9:])) * inv_total

    return (
        min(1.0, max(0.0, p512)),
        min(1.0, max(0.0, p1024)),
        min(1.0, max(0.0, p2048)),
    )


class _WaitTracker:
    """Bounded global and per-category wait history buffer."""

    def __init__(self) -> None:
        self.global_waits: deque[float] = deque(maxlen=_WAIT_WINDOW)
        self.cat_waits: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=_WAIT_WINDOW))

    def record(self, turn: TurnFeatures, wait_s: float | None) -> None:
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

    def waits_for(self, turn: TurnFeatures) -> tuple[float, ...]:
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
        return _softmax(logits)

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


def _extract_arg_and_asst_tokens(turn: TurnFeatures) -> list[str]:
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
class _SessionLinearState:
    """Compact causal per-session state for ``ArgSessionLinearPredictor``."""

    last_bin: int | None = None
    prev2_bin: int | None = None
    last_cat: str | None = None
    cat_last_bin: dict[str, int] = field(default_factory=dict)


class ArgSessionLinearPredictor(BasePredictor):
    """Unified AdaGrad 12-bin softmax over arguments, assistant text, and session state.

    Initialize unified hashed linear and bounded session state parameters.

    Args:
        dim: Hash table width for feature indices.
        lr: AdaGrad learning rate.
        l2: L2 weight decay applied to active rows.
        max_sessions: Maximum number of active sessions tracked in LRU order.
    """

    name = "hybrid_arg_session_linear"
    family = "hybrid"
    supports_args = True
    supports_assistant_text = True

    def __init__(self, dim: int = 4096, lr: float = 0.18, l2: float = 1e-4, max_sessions: int = 2048) -> None:
        self.dim = dim
        self.lr = lr
        self.l2 = l2
        self.max_sessions = max_sessions

        self._model = _HashedAdaGradSoftmax(dim=dim, lr=lr, l2=l2)
        self._sessions: OrderedDict[str, _SessionLinearState] = OrderedDict()
        self._waits = _WaitTracker()

    def _indices(self, turn: TurnFeatures) -> list[int]:
        """Compute the indices.

        Args:
            turn: Turn whose categories is read.

        Returns:
            The indices.
        """
        tokens = _extract_arg_and_asst_tokens(turn)
        cats = [c for c in turn.categories if c is not None]
        primary_cat = cats[0] if cats else None

        tidx_bucket = min(15, int(math.log1p(max(0, turn.turn_idx)) * 2.0))
        tokens.append(f"sess:tidx:{tidx_bucket}")
        if turn.prefix_tokens is not None:
            tokens.append(f"sess:pref:{min(20, int(math.log1p(max(0, turn.prefix_tokens))))}")
        else:
            tokens.append("sess:pref:none")

        state = self._sessions.get(turn.session_id)
        if state is None or state.last_bin is None:
            tokens.append("sess:prev:none")
            return [_hash_feature(tok, self.dim) for tok in tokens]

        tokens.append(f"sess:prev:{state.last_bin}")
        tokens.append(f"sess:prev_long:{int(state.last_bin >= 7)}")
        if state.prev2_bin is not None:
            tokens.append(f"sess:trans:{state.prev2_bin}->{state.last_bin}")

        if primary_cat is not None:
            cat_prev = state.cat_last_bin.get(primary_cat)

            if cat_prev is not None:
                tokens.append(f"sess:cat_prev:{cat_prev}")

                tokens.append(f"sess:cat_pair:{primary_cat}:{cat_prev}")
            else:
                tokens.append("sess:cat_prev:none")

            if state.last_cat is not None:
                tokens.append(f"sess:cat_trans:{state.last_cat}->{primary_cat}:{state.last_bin}")

        return [_hash_feature(tok, self.dim) for tok in tokens]

    def _advance_session(self, turn: TurnFeatures, target_bin: int) -> None:
        """Compute the advance session.

        Args:
            turn: Turn whose categories is read.
            target_bin: Target bin as a number.
        """
        if self.max_sessions <= 0:
            return
        cats = [c for c in turn.categories if c is not None]
        primary_cat = cats[0] if cats else None

        state = self._sessions.get(turn.session_id)
        if state is None:
            state = _SessionLinearState()
            self._sessions[turn.session_id] = state
        else:
            self._sessions.move_to_end(turn.session_id)

        state.prev2_bin = state.last_bin
        state.last_bin = target_bin
        state.last_cat = primary_cat
        if primary_cat is not None:
            state.cat_last_bin[primary_cat] = target_bin

        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)

    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Pre-extract causal session features once, then run two shuffled epochs.

        Args:
            turns: Training turns in chronological session order.
        """
        samples: list[tuple[list[int], int]] = []
        for labeled in turns:
            self._waits.record(labeled.features, labeled.wait_s)
            if not any(c is not None for c in labeled.features.categories):
                continue
            target_bin = bin_index(labeled.append_tokens)
            indices = self._indices(labeled.features)
            samples.append((indices, target_bin))

            self._advance_session(labeled.features, target_bin)

        if not samples:
            return

        rng = np.random.default_rng(17)
        for _ in range(2):
            perm = rng.permutation(len(samples))
            for idx in perm:
                feat_idx, target_bin = samples[int(idx)]
                self._model.step_indices(feat_idx, target_bin)

    def predict(self, turn: TurnFeatures, threshold_tokens: float) -> Estimate:
        """Predict tail probability without mutating weights or session state.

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

    def update(self, turn: TurnFeatures, append_tokens: int, wait_s: float | None) -> None:
        """Update AdaGrad weights, session history, and wait buffers causally.

        Args:
            turn: Pre-return features for the completed turn.
            append_tokens: Observed resume append length in tokens.
            wait_s: Observed tool wait in seconds, or ``None``.
        """
        self._waits.record(turn, wait_s)
        if not any(c is not None for c in turn.categories):
            return

        indices = self._indices(turn)
        target_bin = bin_index(append_tokens)
        self._model.step_indices(indices, target_bin)
        self._advance_session(turn, target_bin)


@dataclass
class _SessionBayesState:
    """Bounded per-session bin history and repetition agreement counters."""

    history: deque[tuple[str | None, int]] = field(default_factory=lambda: deque(maxlen=64))
    agree: float = 0.0
    total: float = 0.0


class LinearSessionBayesPredictor(BasePredictor):
    """Consistency-gated Bayesian posterior over linear arg prior and session counts.

    Initialize hashed linear prior and session-consistency Bayes state.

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
        self._linear = HashedLinearArgPredictor(dim=dim, lr=lr, l2=l2)
        self.decay = decay
        self.same_cat_boost = same_cat_boost
        self.max_sessions = max_sessions

        self._sessions: OrderedDict[str, _SessionBayesState] = OrderedDict()
        self._repeat_agree = 0.0
        self._repeat_total = 0.0
        self._waits = _WaitTracker()

    def _session_distribution(self, turn: TurnFeatures, state: _SessionBayesState) -> tuple[np.ndarray, float]:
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

    def predict(self, turn: TurnFeatures, threshold_tokens: float) -> Estimate:
        """Blend 12-bin linear prior and consistency-gated session distribution.

        Args:
            turn: Pre-return features for the pending turn.
            threshold_tokens: Inclusive append-length threshold.

        Returns:
            Non-mutating ``Estimate`` for ``turn``.
        """
        n_seen = self._linear._model.n_seen
        cats = [c for c in turn.categories if c is not None]
        if n_seen == 0 or not cats:
            return Estimate(0.0, (), "default", n_seen)

        linear_probs = self._linear._model.predict_probs(self._linear._indices(turn))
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

    def update(self, turn: TurnFeatures, append_tokens: int, wait_s: float | None) -> None:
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

        self._linear.update(turn, append_tokens, wait_s)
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


class GbdtTextStackPredictor(BasePredictor):
    """Leak-free two-stage prequential stack feeding Stage-1 tails into GBDT.

    Initialize Stage-1 online models, feature tracker, and Stage-2 GBDT.

    Args:
        n_trees: Number of boosting rounds for Stage-2 GBDT.
        max_depth: Maximum depth of each Stage-2 regression tree.
        lr: Shrinkage learning rate for Stage-2 GBDT.
        seed: Random seed for Stage-2 GBDT subsampling.
    """

    name = "hybrid_gbdt_with_text_oof"
    family = "hybrid"
    supports_args = True
    supports_assistant_text = True

    def __init__(self, n_trees: int = 35, max_depth: int = 3, lr: float = 0.12, seed: int = 17) -> None:
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.lr = lr
        self.seed = seed

        self._stage1_linear = HashedLinearArgPredictor()
        self._stage1_nb = NaiveBayesArgPredictor()
        self._tracker = PrequentialFeatureTracker()
        self._stage2 = GbdtResidualPredictor(n_trees=n_trees, max_depth=max_depth, lr=lr, seed=seed)

        self._stage2_ready = False
        self._n_seen = 0
        self._ewma_bias = 0.0
        self._cold_x: deque[np.ndarray] = deque(maxlen=25_000)
        self._cold_y: deque[float] = deque(maxlen=25_000)
        self._waits = _WaitTracker()

    def _extract_x60(self, turn: TurnFeatures) -> np.ndarray:
        """Compute the extract x60.

        Args:
            turn: Turn whose categories is read.

        Returns:
            The x60.
        """
        x60 = np.empty(60, dtype=np.float64)
        x60[:54] = self._tracker.extract(turn)
        has_cat = any(c is not None for c in turn.categories)

        if self._stage1_linear._model.n_seen == 0 or not has_cat:
            x60[54] = x60[55] = x60[56] = 0.0
        else:
            lin_probs = self._stage1_linear._model.predict_probs(self._stage1_linear._indices(turn))
            x60[54], x60[55], x60[56] = _tail_probs_at_refs(lin_probs)

        if self._n_seen == 0 or not has_cat:
            x60[57] = x60[58] = x60[59] = 0.0
        else:
            nb_probs = self._stage1_nb.predict_bin_probs(turn)
            x60[57], x60[58], x60[59] = _tail_probs_at_refs(nb_probs)

        return x60

    def _fit_stage2(self, x_mat: np.ndarray, y_vec: np.ndarray) -> None:
        """Store stage2 ready and ewma bias.

        Args:
            x_mat: X mat passed to fit matrix.
            y_vec: Y vec passed to fit matrix.
        """
        n = len(y_vec)
        val_mask: np.ndarray | None = None
        if n >= 100:
            val_mask = np.zeros(n, dtype=bool)
            val_mask[int(n * 0.85) :] = True

        self._stage2.fit_matrix(x_mat, y_vec, val_mask=val_mask)
        self._stage2_ready = True
        self._ewma_bias = 0.0

    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Build leak-free causal Stage-1 features before fitting Stage-2 GBDT.

        Args:
            turns: Training turns in chronological session order.
        """
        for labeled in turns:
            self._waits.record(labeled.features, labeled.wait_s)

        tool_turns = [t for t in turns if any(c is not None for c in t.features.categories)]
        if not tool_turns:
            return

        n = len(tool_turns)
        x_all = np.empty((n, 60), dtype=np.float64)
        y_log = np.empty(n, dtype=np.float64)

        for idx, labeled in enumerate(tool_turns):
            turn = labeled.features
            append_tokens = max(0, int(labeled.append_tokens))
            x60 = self._extract_x60(turn)
            y_val = math.log1p(append_tokens)

            x_all[idx] = x60
            y_log[idx] = y_val
            self._cold_x.append(x60)
            self._cold_y.append(y_val)

            self._stage1_linear.update(turn, append_tokens, labeled.wait_s)
            self._stage1_nb.update(turn, append_tokens, labeled.wait_s)
            self._tracker.update(turn, append_tokens)
            self._n_seen += 1

        self._fit_stage2(x_all, y_log)

    def predict(self, turn: TurnFeatures, threshold_tokens: float) -> Estimate:
        """Predict tail probability using Stage-2 GBDT or cold-start Stage-1 blend.

        Args:
            turn: Pre-return features for the pending turn.
            threshold_tokens: Inclusive append-length threshold.

        Returns:
            Non-mutating ``Estimate`` for ``turn``.
        """
        if self._n_seen == 0 or not any(c is not None for c in turn.categories):
            return Estimate(0.0, (), "default", self._n_seen)

        if self._stage2_ready:
            x60 = self._extract_x60(turn)
            if threshold_tokens <= 0.0:
                p_long = 1.0
            elif math.isinf(threshold_tokens):
                p_long = 0.0
            elif self._ewma_bias != 0.0:
                adj_threshold = math.expm1(max(0.0, math.log1p(threshold_tokens) - self._ewma_bias))

                p_long = self._stage2.tail_prob_from_x(x60, adj_threshold)
            else:
                p_long = self._stage2.tail_prob_from_x(x60, threshold_tokens)
            clamped = float(min(1.0, max(0.0, p_long)))
            return Estimate(clamped, self._waits.waits_for(turn), "category", self._n_seen)

        p_lin = self._stage1_linear.predict(turn, threshold_tokens).p_long
        p_nb = self._stage1_nb.predict(turn, threshold_tokens).p_long
        p_blend = float(min(1.0, max(0.0, 0.5 * (p_lin + p_nb))))
        return Estimate(p_blend, self._waits.waits_for(turn), "category", self._n_seen)

    def update(self, turn: TurnFeatures, append_tokens: int, wait_s: float | None) -> None:
        """Update Stage-1 predictors, feature tracker, EWMA bias, and Stage-2 GBDT.

        Args:
            turn: Pre-return features for the completed turn.
            append_tokens: Observed resume append length in tokens.
            wait_s: Observed tool wait in seconds, or ``None``.
        """
        self._waits.record(turn, wait_s)
        if not any(c is not None for c in turn.categories):
            return

        x60 = self._extract_x60(turn)
        append_val = max(0, int(append_tokens))
        y_val = math.log1p(append_val)
        self._cold_x.append(x60)
        self._cold_y.append(y_val)

        self._stage1_linear.update(turn, append_val, wait_s)
        self._stage1_nb.update(turn, append_val, wait_s)
        self._tracker.update(turn, append_val)
        self._n_seen += 1

        if self._stage2_ready:
            pred_log = self._stage2.predict_log_mean(x60)
            self._ewma_bias = 0.98 * self._ewma_bias + 0.02 * (y_val - pred_log)

        if self._n_seen in (256, 1024) and len(self._cold_x) >= 40:
            x_mat = np.stack(self._cold_x)
            y_vec = np.asarray(self._cold_y, dtype=np.float64)
            self._fit_stage2(x_mat, y_vec)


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

    def _indices(self, turn: TurnFeatures) -> list[int]:
        """Compute the indices.

        Args:
            turn: Turn passed to extract arg and asst tokens.

        Returns:
            The indices.
        """
        return [_hash_feature(tok, self.dim) for tok in _extract_arg_and_asst_tokens(turn)]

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

    def predict(self, turn: TurnFeatures, threshold_tokens: float) -> Estimate:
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

    def update(self, turn: TurnFeatures, append_tokens: int, wait_s: float | None) -> None:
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


class OnlineHedgeEnsemblePredictor(BasePredictor):
    """Multiplicative-weights Hedge meta-ensemble combining five diverse experts.

    Initialize the Hedge learning rate, weight floor, and reference threshold.

    Args:
        eta: Multiplicative-weights exponentiation learning rate.
        min_weight: Minimum weight floor applied before renormalization.
        ref_threshold: Reference token threshold used for log-loss scoring.
    """

    name = "hybrid_online_hedge_ensemble"
    family = "hybrid"
    supports_args = True
    supports_assistant_text = True

    def __init__(self, eta: float = 0.15, min_weight: float = 0.02, ref_threshold: float = 1024.0) -> None:
        self.eta = eta
        self.min_weight = min_weight
        self.ref_threshold = ref_threshold

        self._experts = self._make_experts()
        self._weights = np.full(len(self._experts), 1.0 / len(self._experts), dtype=np.float64)
        self._weights_tuple: tuple[float, ...] = tuple(self._weights.tolist())
        self._n_seen = 0
        self._waits = _WaitTracker()

    @staticmethod
    def _make_experts() -> tuple[BasePredictor, ...]:
        """Build the experts.

        Returns:
            Hashed-linear, hierarchy, Markov, naive-Bayes, and gradient-boosting experts.
        """
        return (
            HashedLinearArgPredictor(),
            SubcommandHierarchyPredictor(),
            SessionMarkovPredictor(),
            NaiveBayesArgPredictor(),
            GbdtResidualPredictor(),
        )

    @property
    def expert_weights(self) -> dict[str, float]:
        """Return normalized Hedge weights keyed by expert predictor name."""
        return {expert.name: float(w) for expert, w in zip(self._experts, self._weights, strict=True)}

    def _hedge_step(self, turn: TurnFeatures, append_tokens: int) -> None:
        """Store weights and weights tuple.

        Args:
            turn: Turn passed to predict.
            append_tokens: Append tokens as a number.
        """
        y = 1.0 if append_tokens >= self.ref_threshold else 0.0
        losses = np.empty(len(self._experts), dtype=np.float64)
        for idx, expert in enumerate(self._experts):
            raw_p = expert.predict(turn, self.ref_threshold).p_long
            p_i = min(1.0 - 1e-4, max(1e-4, raw_p))
            losses[idx] = -(y * math.log(p_i) + (1.0 - y) * math.log(1.0 - p_i))

        scaled = -self.eta * (losses - float(np.min(losses)))
        weights = self._weights * np.exp(scaled)
        total = float(np.sum(weights))
        if total > 0.0 and math.isfinite(total):
            weights /= total
        else:
            weights = np.full(len(self._experts), 1.0 / len(self._experts), dtype=np.float64)

        weights = np.maximum(weights, self.min_weight)
        weights /= float(np.sum(weights))
        self._weights = weights
        self._weights_tuple = tuple(weights.tolist())

    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Calibrate Hedge weights on a 20% holdout split, then refit all experts.

        Args:
            turns: Training turns in chronological session order.
        """
        self._waits = _WaitTracker()
        for labeled in turns:
            self._waits.record(labeled.features, labeled.wait_s)

        n = len(turns)
        if n >= 120:
            split_idx = int(n * 0.8)
            self._experts = self._make_experts()
            self._weights = np.full(len(self._experts), 1.0 / len(self._experts), dtype=np.float64)

            for expert in self._experts:
                expert.fit_offline(turns[:split_idx])
            for labeled in turns[split_idx:]:
                if any(c is not None for c in labeled.features.categories):
                    self._hedge_step(labeled.features, labeled.append_tokens)
                for expert in self._experts:
                    expert.update(labeled.features, labeled.append_tokens, labeled.wait_s)

            calibrated_weights = self._weights.copy()
            self._experts = self._make_experts()
            for expert in self._experts:
                expert.fit_offline(turns)
            self._weights = calibrated_weights
            self._weights_tuple = tuple(calibrated_weights.tolist())
        else:
            self._experts = self._make_experts()

            self._weights = np.full(len(self._experts), 1.0 / len(self._experts), dtype=np.float64)
            self._weights_tuple = tuple(self._weights.tolist())
            for expert in self._experts:
                expert.fit_offline(turns)

        self._n_seen = sum(1 for labeled in turns if any(c is not None for c in labeled.features.categories))

    def predict(self, turn: TurnFeatures, threshold_tokens: float) -> Estimate:
        """Return convex mixture of expert predictions without mutating state.

        Args:
            turn: Pre-return features for the pending turn.
            threshold_tokens: Inclusive append-length threshold.

        Returns:
            Non-mutating ``Estimate`` combining all experts.
        """
        if self._n_seen == 0 or not any(c is not None for c in turn.categories):
            return Estimate(0.0, (), "default", self._n_seen)

        mix = 0.0
        for weight, expert in zip(self._weights_tuple, self._experts, strict=True):
            mix += weight * expert.predict(turn, threshold_tokens).p_long

        p_long = float(min(1.0, max(0.0, mix)))
        cats = [c for c in turn.categories if c is not None]
        source: Source = "category" if cats else "global"
        return Estimate(p_long, self._waits.waits_for(turn), source, self._n_seen)

    def update(self, turn: TurnFeatures, append_tokens: int, wait_s: float | None) -> None:
        """Score experts causally before updating weights, experts, and wait history.

        Args:
            turn: Pre-return features for the completed turn.
            append_tokens: Observed resume append length in tokens.
            wait_s: Observed tool wait in seconds, or ``None``.
        """
        self._waits.record(turn, wait_s)
        is_tool = any(c is not None for c in turn.categories)
        if is_tool:
            self._hedge_step(turn, append_tokens)
            self._n_seen += 1

        for expert in self._experts:
            expert.update(turn, append_tokens, wait_s)
