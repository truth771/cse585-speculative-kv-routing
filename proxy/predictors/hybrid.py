"""Hybrid argument, session-state, stacking, and ensemble predictors for the proxy."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from proxy.predictor import Estimate, Source, TurnContext
from proxy.predictors.argument import HashedLinearArgPredictor, SubcommandHierarchyPredictor
from proxy.predictors.base import (
    LabeledTurn,
    ProxyPredictor,
    bin_index,
    cdf_tail_prob,
    has_tool,
    nest_state,
    sole_tool_category,
    state_array,
    unnest_state,
)
from proxy.predictors.classical import GbdtResidualPredictor, NaiveBayesArgPredictor
from proxy.predictors.features import PrequentialFeatureTracker, assistant_text_tokens, command_tokens, hash_idx
from proxy.predictors.models import COLD_FIT_MILESTONES, HashedSoftmax, LruCache
from proxy.predictors.statistical import SESSION_HISTORY_MAXLEN, SessionMarkovPredictor, recency_bin_counts

__all__ = [
    "ArgSessionLinearPredictor",
    "GbdtTextStackPredictor",
    "LinearSessionBayesPredictor",
    "OnlineHedgeEnsemblePredictor",
]

_LONG_BIN = bin_index(1024)  # length bins at or above this count as long turns
_COLD_BUFFER_MAXLEN = 25_000
_NUM_HEDGE_EXPERTS = 5


def _tail_probs_at_refs(bin_probs: np.ndarray) -> tuple[float, float, float]:
    """Return ``P(length >= t)`` for ``t`` of 512, 1024, and 2048 tokens."""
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


@dataclass
class _SessionLinearState:
    """Compact causal per-session state for ``ArgSessionLinearPredictor``."""

    last_bin: int | None = None
    prev2_bin: int | None = None
    last_cat: str | None = None
    cat_last_bin: dict[str, int] = field(default_factory=dict)


class ArgSessionLinearPredictor(ProxyPredictor):
    """Fit one AdaGrad softmax over the 12 length bins from arguments, assistant text and session state.

    Offline training runs two shuffled epochs with seed 17. Checkpoints keep the weights
    and bias, restart the AdaGrad accumulators (larger when the loaded model keeps
    adapting), and drop the session state.

    Args:
        min_history: Tool turns required before leaving the cold-start default.
        default_p_long: Tail probability returned during cold start.
        dim: Number of hash buckets.
        lr: AdaGrad learning rate.
        l2: L2 penalty on the weights of active features.
        max_sessions: Sessions kept in the recency-ordered session cache.
        online_adapt: Whether live updates change the model.
    """

    name = "hybrid_arg_session_linear"
    family = "hybrid"
    supports_args = True
    supports_assistant_text = True

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        dim: int = 4096,
        lr: float = 0.18,
        l2: float = 1e-4,
        max_sessions: int = 2048,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.dim = dim
        self.lr = lr
        self.l2 = l2
        self.max_sessions = max_sessions
        self._reset()

    def _reset(self) -> None:
        self._model = HashedSoftmax(self.dim, self.lr, self.l2)
        self._sessions: LruCache[_SessionLinearState] = LruCache(self.max_sessions)

    def _feature_tokens(self, turn: TurnContext) -> list[str]:
        """Return the argument tokens, assistant text tokens, and tokens of the session state so far."""
        tokens = [f"arg:{tok}" for tok in command_tokens(turn)]

        tokens.extend(f"asst:{tok}" for tok in assistant_text_tokens(turn))

        if turn.assistant_tokens is not None:
            tokens.append(f"asst:alen:{min(20, int(math.log1p(max(0, turn.assistant_tokens))))}")
        else:
            tokens.append("asst:alen:none")

        tidx_bucket = min(15, int(math.log1p(max(0, turn.turn_idx)) * 2.0))
        tokens.append(f"sess:tidx:{tidx_bucket}")
        if turn.prefix_tokens is not None:
            tokens.append(f"sess:pref:{min(20, int(math.log1p(max(0, turn.prefix_tokens))))}")
        else:
            tokens.append("sess:pref:none")

        state = self._sessions.get(turn.session_id) if turn.session_id else None
        if state is None or state.last_bin is None:
            tokens.append("sess:prev:none")
            return tokens

        tokens.append(f"sess:prev:{state.last_bin}")
        tokens.append(f"sess:prev_long:{int(state.last_bin >= 7)}")
        if state.prev2_bin is not None:
            tokens.append(f"sess:trans:{state.prev2_bin}->{state.last_bin}")

        cats = [c for c in turn.categories if c is not None]

        primary_cat = cats[0] if cats else None

        if primary_cat is not None:
            cat_prev = state.cat_last_bin.get(primary_cat)

            if cat_prev is not None:
                tokens.append(f"sess:cat_prev:{cat_prev}")

                tokens.append(f"sess:cat_pair:{primary_cat}:{cat_prev}")
            else:
                tokens.append("sess:cat_prev:none")

            if state.last_cat is not None:
                tokens.append(f"sess:cat_trans:{state.last_cat}->{primary_cat}:{state.last_bin}")

        return tokens

    def indices_for(self, turn: TurnContext) -> list[int]:
        """Compute hashed feature indices in ``0..dim - 1`` for ``turn``.

        Args:
            turn: Pre-return turn context.

        Returns:
            List of hashed feature bucket indices without mutating state.
        """
        return [hash_idx(tok, self.dim) for tok in self._feature_tokens(turn)]

    def _advance_session(self, turn: TurnContext, target_bin: int) -> None:
        if self.max_sessions <= 0 or not turn.session_id:
            return

        cats = [c for c in turn.categories if c is not None]
        primary_cat = cats[0] if cats else None
        state = self._sessions.touch(turn.session_id, _SessionLinearState)

        state.prev2_bin = state.last_bin
        state.last_bin = target_bin
        state.last_cat = primary_cat
        if primary_cat is not None:
            state.cat_last_bin[primary_cat] = target_bin

    def _fit(self, turns: Sequence[LabeledTurn]) -> None:
        samples: list[tuple[list[int], int]] = []
        for labeled in turns:
            if not has_tool(labeled.features):
                continue

            target_bin = bin_index(labeled.append_tokens)
            samples.append((self.indices_for(labeled.features), target_bin))
            self._advance_session(labeled.features, target_bin)

        self._model.fit(samples)

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        if self._n_seen == 0:
            return Estimate(self._default_p_long, (), "default", 0)

        p_long = cdf_tail_prob(self._model.probs(self.indices_for(turn)), threshold_tokens)
        waits, _ = self._waits.waits_for(turn.categories)
        source: Source = "category" if any(cat is not None for cat in turn.categories) else "global"
        return Estimate(p_long, waits, source, self._n_seen)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        target_bin = bin_index(append_tokens)
        self._model.step(self.indices_for(turn), target_bin)
        self._advance_session(turn, target_bin)

    def _state(self) -> dict[str, Any]:
        return self._model.state()

    def _load_state(self, state: Mapping[str, Any]) -> None:
        self._model.load_state(state, online_adapt=self.online_adapt)
        self._sessions.clear()


@dataclass
class _SessionBayesState:
    """Recent ``(category, length bin)`` of a session and how often it repeated its previous length class."""

    history: deque[tuple[str | None, int]] = field(default_factory=lambda: deque(maxlen=SESSION_HISTORY_MAXLEN))
    agree: float = 0.0
    total: float = 0.0


class LinearSessionBayesPredictor(ProxyPredictor):
    """Blend the hashed linear prior with a recency-weighted session histogram, gated by session consistency.

    The prior is ``arg_hashed_linear``. The session histogram counts the earlier turns of
    the session, with recent turns and turns of the same category weighted more. Its weight
    in the blend is ``0.3 + 2.2 * consistency`` times the total session weight, capped at 4,
    against a prior weight of 3. Consistency is the share of turns that matched the length
    class (below or at least 1024 tokens) of the previous turn in the session. It is
    shrunk toward the same share over all sessions. Session state is not part of the checkpoint.

    Args:
        min_history: Tool turns required before leaving the cold-start default.
        default_p_long: Tail probability returned during cold start.
        dim: Number of hash buckets of the linear prior.
        lr: AdaGrad learning rate of the linear prior.
        l2: L2 penalty of the linear prior.
        decay: Weight multiplier for each step back in a session.
        same_cat_boost: Weight multiplier for earlier turns of a category in the pending turn.
        max_sessions: Sessions kept in the recency-ordered cache.
        online_adapt: Whether live updates change the model.
    """

    name = "hybrid_linear_plus_session_bayes"
    family = "hybrid"
    supports_args = True

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        dim: int = 2048,
        lr: float = 0.2,
        l2: float = 1e-4,
        decay: float = 0.7,
        same_cat_boost: float = 2.0,
        max_sessions: int = 2048,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.dim = dim
        self.lr = lr
        self.l2 = l2
        self.decay = decay
        self.same_cat_boost = same_cat_boost
        self.max_sessions = max_sessions
        self._reset()

    def _reset(self) -> None:
        self._linear = HashedLinearArgPredictor(min_history=0, dim=self.dim, lr=self.lr, l2=self.l2)
        self._sessions: LruCache[_SessionBayesState] = LruCache(self.max_sessions)
        self._repeat_agree = 0.0
        self._repeat_total = 0.0

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        linear_probs = self._linear.predict_bin_probs(turn)
        waits, _ = self._waits.waits_for(turn.categories)

        state = self._sessions.get(turn.session_id)
        if state is None or not state.history:
            return Estimate(cdf_tail_prob(linear_probs, threshold_tokens), waits, "category", self._n_seen)

        current_categories = {category for category in turn.categories if category is not None}
        counts, total = recency_bin_counts(state.history, current_categories, self.decay, self.same_cat_boost)

        global_consistency = (self._repeat_agree + 1.0) / (self._repeat_total + 2.0)
        if state.total > 0.0:
            consistency = (state.agree + 4.0 * global_consistency) / (state.total + 4.0)
        else:
            consistency = global_consistency

        session_weight = (0.3 + (2.5 - 0.3) * consistency) * min(total, 4.0)
        prior_weight = 3.0
        combined = (prior_weight * linear_probs + session_weight * (counts / total)) / (prior_weight + session_weight)
        return Estimate(cdf_tail_prob(combined, threshold_tokens), waits, "category", self._n_seen)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        self._linear.update_turn(turn, append_tokens, wait_s)

        target_bin = bin_index(append_tokens)
        state = self._sessions.get(turn.session_id)
        if state is not None and state.history:
            agree = float((target_bin >= _LONG_BIN) == (state.history[-1][1] >= _LONG_BIN))
            self._repeat_agree += agree
            self._repeat_total += 1.0
            state.agree += agree
            state.total += 1.0

        state = self._sessions.touch(turn.session_id, _SessionBayesState)
        state.history.append((sole_tool_category(turn.categories), target_bin))

    def _state(self) -> dict[str, Any]:
        return {
            "repeat_stats": np.array([self._repeat_agree, self._repeat_total]),
            **nest_state("linear.", self._linear._state()),
        }

    def _load_state(self, state: Mapping[str, Any]) -> None:
        self._repeat_agree, self._repeat_total = state_array(state, "repeat_stats", (2,)).tolist()
        self._load_child(self._linear, "linear.", state)
        self._sessions.clear()


class GbdtTextStackPredictor(ProxyPredictor):
    """Stack two Stage-1 length models and 54 causal features into a Stage-2 GBDT.

    Stage 1 is a hashed linear model and a naive Bayes model. Their tail
    probabilities at 512, 1024 and 2048 tokens join the tracker features. Offline
    fitting scores each turn with the Stage-1 models before they learn from it, so
    Stage 2 never sees leaked labels. Until Stage 2 exists, the two Stage-1 models
    answer with their mean. Online, Stage 2 is fit at 256 and 1024 turns.

    Args:
        min_history: Tool turns required before leaving the cold-start default.
        default_p_long: Tail probability returned during cold start.
        n_trees: Number of Stage-2 boosting rounds.
        max_depth: Maximum depth of each Stage-2 tree.
        lr: Stage-2 shrinkage per tree.
        seed: Seed of the Stage-2 row subsampling.
        online_adapt: Whether live updates change the model.
    """

    name = "hybrid_gbdt_with_text_oof"
    family = "hybrid"
    supports_args = True
    supports_assistant_text = True

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        n_trees: int = 35,
        max_depth: int = 3,
        lr: float = 0.12,
        seed: int = 17,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.lr = lr
        self.seed = seed
        self._reset()

    def _reset(self) -> None:
        self._stage1_linear = HashedLinearArgPredictor(min_history=0, default_p_long=self._default_p_long)
        self._stage1_nb = NaiveBayesArgPredictor(min_history=0, default_p_long=self._default_p_long)
        self._tracker = PrequentialFeatureTracker()
        self._stage2 = GbdtResidualPredictor(
            min_history=0,
            default_p_long=self._default_p_long,
            n_trees=self.n_trees,
            max_depth=self.max_depth,
            lr=self.lr,
            seed=self.seed,
        )
        self._stage2_ready = False
        self._ewma_bias = 0.0
        self._cold_x: deque[np.ndarray] = deque(maxlen=_COLD_BUFFER_MAXLEN)
        self._cold_y: deque[float] = deque(maxlen=_COLD_BUFFER_MAXLEN)

    def _extract_x60(self, turn: TurnContext) -> np.ndarray:
        """Return the 54 tracker features followed by the Stage-1 tail probabilities."""
        x60 = np.empty(60, dtype=np.float64)
        x60[:54] = self._tracker.extract(turn)
        has_cat = any(c is not None for c in turn.categories)

        if self._stage1_linear._n_seen == 0 or not has_cat:
            x60[54] = x60[55] = x60[56] = 0.0
        else:
            lin_probs = self._stage1_linear.predict_bin_probs(turn)
            x60[54], x60[55], x60[56] = _tail_probs_at_refs(lin_probs)

        if self._stage1_nb._n_seen == 0 or not has_cat:
            x60[57] = x60[58] = x60[59] = 0.0
        else:
            nb_probs = self._stage1_nb.predict_bin_probs(turn)
            x60[57], x60[58], x60[59] = _tail_probs_at_refs(nb_probs)

        return x60

    def _fit_stage2(self, x_mat: np.ndarray, y_vec: np.ndarray) -> None:
        """Fit Stage 2 on the feature rows with the last 15 percent held out when there are 100 or more."""
        n = len(y_vec)
        val_mask: np.ndarray | None = None
        if n >= 100:
            val_mask = np.zeros(n, dtype=bool)
            val_mask[int(n * 0.85) :] = True

        self._stage2.fit_matrix(x_mat, y_vec, val_mask=val_mask)
        self._stage2_ready = True
        self._ewma_bias = 0.0

    def _fit(self, turns: Sequence[LabeledTurn]) -> None:
        x_rows: list[np.ndarray] = []
        y_rows: list[float] = []

        for labeled in turns:
            if not has_tool(labeled.features):
                continue

            turn = labeled.features
            x60 = self._extract_x60(turn)
            y_val = math.log1p(labeled.append_tokens)
            x_rows.append(x60)
            y_rows.append(y_val)
            self._cold_x.append(x60)
            self._cold_y.append(y_val)

            self._stage1_linear.update_turn(turn, labeled.append_tokens, labeled.wait_s)
            self._stage1_nb.update_turn(turn, labeled.append_tokens, labeled.wait_s)
            self._tracker.update(turn, labeled.append_tokens)

        if x_rows:
            self._fit_stage2(np.stack(x_rows), np.asarray(y_rows, dtype=np.float64))

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        if self._n_seen == 0:
            return Estimate(self._default_p_long, (), "default", 0)

        waits, _ = self._waits.waits_for(turn.categories)
        source: Source = "category" if any(cat is not None for cat in turn.categories) else "global"

        if self._stage2_ready:
            x60 = self._extract_x60(turn)
            if math.isnan(threshold_tokens):
                p_long = 0.0
            elif threshold_tokens <= 0.0:
                p_long = 1.0
            elif math.isinf(threshold_tokens):
                p_long = 0.0

            elif self._ewma_bias != 0.0:
                adj_threshold = math.expm1(max(0.0, math.log1p(threshold_tokens) - self._ewma_bias))
                p_long = self._stage2.tail_prob_from_x(x60, adj_threshold)
            else:
                p_long = self._stage2.tail_prob_from_x(x60, threshold_tokens)
            clamped = float(min(1.0, max(0.0, p_long)))
            return Estimate(clamped, waits, source, self._n_seen)

        p_lin = self._stage1_linear.predict_turn(turn, threshold_tokens).p_long
        p_nb = self._stage1_nb.predict_turn(turn, threshold_tokens).p_long
        p_blend = float(min(1.0, max(0.0, 0.5 * (p_lin + p_nb))))
        return Estimate(p_blend, waits, source, self._n_seen)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        x60 = self._extract_x60(turn)
        y_val = math.log1p(append_tokens)
        self._cold_x.append(x60)
        self._cold_y.append(y_val)

        self._stage1_linear.update_turn(turn, append_tokens, wait_s)
        self._stage1_nb.update_turn(turn, append_tokens, wait_s)
        self._tracker.update(turn, append_tokens)

        if self._stage2_ready:
            pred_log = self._stage2.predict_log_mean(x60)
            self._ewma_bias = 0.98 * self._ewma_bias + 0.02 * (y_val - pred_log)

        if (
            (not self._pretrained_loaded or not self._stage2_ready)
            and self._n_seen in COLD_FIT_MILESTONES
            and len(self._cold_x) >= 40
        ):
            self._fit_stage2(np.stack(self._cold_x), np.asarray(self._cold_y, dtype=np.float64))

    def _state(self) -> dict[str, Any]:
        return {
            "stage2_ready": self._stage2_ready,
            "ewma_bias": self._ewma_bias,
            **nest_state("linear.", self._stage1_linear._state()),
            **nest_state("nb.", self._stage1_nb._state()),
            **nest_state("stage2.", self._stage2._state()),
            **nest_state("tracker.", self._tracker.state()),
        }

    def _load_state(self, state: Mapping[str, Any]) -> None:
        self._stage2_ready = bool(state["stage2_ready"])
        self._ewma_bias = float(state["ewma_bias"])
        self._load_child(self._stage1_linear, "linear.", state)
        self._load_child(self._stage1_nb, "nb.", state)
        self._load_child(self._stage2, "stage2.", state)
        self._tracker.load_state(unnest_state("tracker.", state))
        self._cold_x.clear()
        self._cold_y.clear()


class OnlineHedgeEnsemblePredictor(ProxyPredictor):
    """Mix five expert predictors with multiplicative Hedge weights.

    The experts are the hashed linear, subcommand hierarchy, session Markov, naive
    Bayes and GBDT predictors. Each completed turn scores every expert by the log loss
    of its tail probability at ``ref_threshold`` and reweights the mix. Offline fitting
    first fits the experts on the first 80 percent of 120 or more turns and learns the
    weights on the rest, then refits the experts on all turns. A checkpoint keeps the
    weights only when the loaded predictor is frozen, and otherwise restarts them at
    uniform.

    Args:
        min_history: Tool turns required before leaving the cold-start default.
        default_p_long: Tail probability returned during cold start.
        eta: Learning rate of the multiplicative update.
        min_weight: Floor applied to each weight before renormalizing.
        ref_threshold: Token threshold at which experts are scored.
        online_adapt: Whether live updates change the model.
    """

    name = "hybrid_online_hedge_ensemble"
    family = "hybrid"
    supports_args = True
    supports_assistant_text = True

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        eta: float = 0.15,
        min_weight: float = 0.02,
        ref_threshold: float = 1024.0,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.eta = eta
        self.min_weight = min_weight
        self.ref_threshold = ref_threshold
        self._reset()

    def _reset(self) -> None:
        kwargs = {"min_history": 0, "default_p_long": self._default_p_long}
        self._experts: tuple[ProxyPredictor, ...] = (
            HashedLinearArgPredictor(**kwargs),
            SubcommandHierarchyPredictor(**kwargs),
            SessionMarkovPredictor(**kwargs),
            NaiveBayesArgPredictor(**kwargs),
            GbdtResidualPredictor(**kwargs),
        )
        self._set_weights(np.full(_NUM_HEDGE_EXPERTS, 1.0 / float(_NUM_HEDGE_EXPERTS), dtype=np.float64))

    def _set_weights(self, weights: np.ndarray) -> None:
        self._weights = weights
        self._weights_tuple = tuple(weights.tolist())

    @property
    def expert_weights(self) -> dict[str, float]:
        """Normalized Hedge weights keyed by expert predictor name."""
        return {expert.name: float(w) for expert, w in zip(self._experts, self._weights, strict=True)}

    def _hedge_step(self, turn: TurnContext, append_tokens: int) -> None:
        y = 1.0 if append_tokens >= self.ref_threshold else 0.0
        losses = np.empty(_NUM_HEDGE_EXPERTS, dtype=np.float64)
        for idx, expert in enumerate(self._experts):
            raw_p = expert.predict_turn(turn, self.ref_threshold).p_long
            p_i = min(1.0 - 1e-4, max(1e-4, raw_p))
            losses[idx] = -(y * math.log(p_i) + (1.0 - y) * math.log(1.0 - p_i))

        scaled = -self.eta * (losses - float(np.min(losses)))
        weights = self._weights * np.exp(scaled)
        total = float(np.sum(weights))
        if total > 0.0 and math.isfinite(total):
            weights /= total
        else:
            weights = np.full(_NUM_HEDGE_EXPERTS, 1.0 / float(_NUM_HEDGE_EXPERTS), dtype=np.float64)

        weights = np.maximum(weights, self.min_weight)
        weights /= float(np.sum(weights))
        self._set_weights(weights)

    def _fit(self, turns: Sequence[LabeledTurn]) -> None:
        if len(turns) < 120:
            for expert in self._experts:
                expert.fit_offline(turns)
            return

        split_idx = int(len(turns) * 0.8)
        for expert in self._experts:
            expert.fit_offline(turns[:split_idx])

        for labeled in turns[split_idx:]:
            if has_tool(labeled.features):
                self._hedge_step(labeled.features, labeled.append_tokens)
            for expert in self._experts:
                expert.update_turn(labeled.features, labeled.append_tokens, labeled.wait_s)

        calibrated = self._weights
        for expert in self._experts:
            expert.fit_offline(turns)
        self._set_weights(calibrated)

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        if self._n_seen == 0:
            return Estimate(self._default_p_long, (), "default", 0)

        waits, _ = self._waits.waits_for(turn.categories)
        source: Source = "category" if any(cat is not None for cat in turn.categories) else "global"
        if math.isnan(threshold_tokens):
            return Estimate(0.0, waits, source, self._n_seen)

        mix = 0.0
        for weight, expert in zip(self._weights_tuple, self._experts, strict=True):
            mix += weight * expert.predict_turn(turn, threshold_tokens).p_long
        return Estimate(float(min(1.0, max(0.0, mix))), waits, source, self._n_seen)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        self._hedge_step(turn, append_tokens)
        for expert in self._experts:
            expert.update_turn(turn, append_tokens, wait_s)

    def _state(self) -> dict[str, Any]:
        state: dict[str, Any] = {"hedge_weights": self._weights.copy()}
        for expert in self._experts:
            state.update(nest_state(f"{expert.name}.", expert._state()))
        return state

    def _load_state(self, state: Mapping[str, Any]) -> None:
        loaded = state_array(state, "hedge_weights", (_NUM_HEDGE_EXPERTS,))
        if np.any(loaded < 0.0) or float(loaded.sum()) <= 0.0:
            raise ValueError("hedge_weights must be nonnegative with a positive sum")

        for expert in self._experts:
            self._load_child(expert, f"{expert.name}.", state)
        if self.online_adapt:
            self._set_weights(np.full(_NUM_HEDGE_EXPERTS, 1.0 / float(_NUM_HEDGE_EXPERTS), dtype=np.float64))
        else:
            self._set_weights(loaded / float(loaded.sum()))
