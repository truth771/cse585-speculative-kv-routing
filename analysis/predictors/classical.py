"""Lab-only classical machine learning predictors (Family E) in pure NumPy.

Implements a shared causal prequential feature tracker and three pure-NumPy
predictors: Naive Bayes, L2 Ridge regression, and a histogram Gini Random
Forest. The shipped ``classic_gbdt`` and ``classic_knn_tfidf`` designs are
scored through ``analysis.predictors.shipped``.
"""

from __future__ import annotations

import math
import re
from collections import OrderedDict, defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from analysis.predictors.argument import classify_output_cap, improved_category_key
from analysis.predictors.base import BasePredictor
from analysis.predictors.neural import extract_dense_features
from analysis.predictors.statistical import BetaShrinkagePredictor
from proxy.predictor import Estimate, TurnContext
from proxy.predictors.base import (
    NUM_LENGTH_BINS,
    LabeledTurn,
    bin_index,
    cdf_tail_prob,
    extract_primary_raw_text,
    has_tool,
)
from proxy.predictors.classical import bin_matrix, compute_bin_edges, subsample_rows
from proxy.predictors.features import hash_idx

NUM_CLASSICAL_FEATURES = 54

_DENSE_DIM = 48
_WAIT_WINDOW = 512
_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+|[|><&;]+")
_SUBWORD_RE = re.compile(r"[a-z0-9]+")
_WS_RE = re.compile(r"\s+")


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


def _category_key(turn: TurnContext) -> str | None:
    """Compute the category key.

    Args:
        turn: Turn whose categories is read.

    Returns:
        The key.
    """
    key = improved_category_key(turn)
    if key is not None:
        return key
    return next((cat for cat in turn.categories if cat is not None), None)


def _surface_tokens(word: str) -> list[str]:
    """Return the word token plus flag and extension tokens when present.

    Args:
        word: Lowercased command word.

    Returns:
        Feature tokens derived from this word alone.
    """
    tokens = [f"tok:{word}"]
    if word.startswith("-"):
        tokens.append(f"flag:{word}")

    if "." in word and len(word) < 32:
        ext = word.rsplit(".", 1)[-1]
        if ext.isalnum():
            tokens.append(f"ext:{ext}")

    return tokens


def _subword_tokens(word: str) -> list[str]:
    """Return subword tokens for a path or snake-case word.

    Args:
        word: Lowercased command word.

    Returns:
        Subword feature tokens, or an empty list when the word does not split.
    """
    if "/" not in word and "_" not in word:
        return []

    return [f"sub:{part}" for part in _SUBWORD_RE.findall(word) if len(part) >= 2]


def _char4_tokens(raw: str) -> list[str]:
    """Return character four-grams from the compacted command text.

    Args:
        raw: Lowercased command text, already truncated.

    Returns:
        Four-character feature tokens.
    """
    compact = _WS_RE.sub(" ", raw)[:160]
    return [f"c4:{compact[idx : idx + 4]}" for idx in range(max(0, len(compact) - 3))]


def _arg_tokens(turn: TurnContext, *, include_char4: bool, include_bigrams: bool) -> list[str]:
    """Build category, token, and length features for one tool turn.

    Args:
        turn: Tool turn whose command text and categories are featurized.
        include_char4: Include character four-grams from the compacted command.
        include_bigrams: Include subword pieces and adjacent word pairs.

    Returns:
        Feature tokens in a stable order.
    """
    tokens: list[str] = []
    for cat in turn.categories:
        if cat is not None:
            tokens.append(f"cat:{cat}")

    imp = improved_category_key(turn)
    if imp is not None:
        tokens.append(f"imp:{imp}")
    tokens.append(f"cap:{classify_output_cap(turn)}")

    raw = extract_primary_raw_text(turn)[:300].lower()
    words = _TOKEN_RE.findall(raw)
    for word in words:
        tokens.extend(_surface_tokens(word))
        if include_bigrams:
            tokens.extend(_subword_tokens(word))

    if include_bigrams:
        for idx in range(len(words) - 1):
            tokens.append(f"bg:{words[idx]}_{words[idx + 1]}")

    if include_char4:
        tokens.extend(_char4_tokens(raw))

    in_chars = sum(int(call.get("input_chars") or 0) for call in turn.tool_calls)
    tokens.append(f"lenb:{int(math.log1p(max(0, in_chars)))}")
    return tokens


class _WaitTracker:
    """Bounded global and per-category empirical wait tracker."""

    def __init__(self) -> None:
        self.global_waits: deque[float] = deque(maxlen=_WAIT_WINDOW)
        self.cat_waits: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=_WAIT_WINDOW))

    def record(self, turn: TurnContext, wait_s: float | None) -> None:
        """Record one valid wait observation into global and single-tool buffers.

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
        """Return empirical waits for the turn's tool category or global fallback.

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


class PrequentialFeatureTracker:
    """Extract 54 causal features combining dense turn features and session/category priors.

    Initialize bounded session and category prequential statistics.

    Args:
        max_sessions: Maximum number of sessions retained in LRU order.
        session_decay: Exponential decay factor for within-session statistics.
        cat_decay: Exponential decay factor for per-category statistics.
    """

    def __init__(
        self,
        max_sessions: int = 2048,
        session_decay: float = 0.65,
        cat_decay: float = 0.90,
    ) -> None:
        self.max_sessions = max_sessions
        self.session_decay = session_decay
        self.cat_decay = cat_decay

        self._global_count = 0
        self._global_log_sum = 0.0
        self._global_long_count = 0
        self._sessions: OrderedDict[str, list[float]] = OrderedDict()
        self._categories: dict[str, list[float]] = {}

    def extract(self, turn: TurnContext) -> np.ndarray:
        """Build the 54-dimensional feature vector without mutating internal state.

        Args:
            turn: Pre-return turn features.

        Returns:
            Float64 array of shape ``(54,)``.
        """
        vec = np.empty(NUM_CLASSICAL_FEATURES, dtype=np.float64)
        vec[:_DENSE_DIM] = extract_dense_features(turn)

        if self._global_count > 0:
            global_mean = self._global_log_sum / float(self._global_count)
            global_long = (self._global_long_count + 0.5) / (self._global_count + 1.0)
        else:
            global_mean = 0.0
            global_long = 0.0

        cat_key = _category_key(turn)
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
            turn: Pre-return features for the completed turn.
            append_tokens: Observed resume append length in tokens.
        """
        if not has_tool(turn):
            return

        y_log = math.log1p(max(0, int(append_tokens)))
        is_long = 1.0 if append_tokens > 1024 else 0.0
        self._global_count += 1
        self._global_log_sum += y_log
        self._global_long_count += int(is_long)

        cat_key = _category_key(turn)
        if cat_key is not None:
            c_stats = self._categories.get(cat_key)
            if c_stats is None:
                self._categories[cat_key] = [1.0, 1.0, y_log, is_long]
            else:
                c_stats[0] += 1.0
                c_stats[1] = self.cat_decay * c_stats[1] + 1.0

                c_stats[2] = self.cat_decay * c_stats[2] + y_log
                c_stats[3] = self.cat_decay * c_stats[3] + is_long

        s_stats = self._sessions.get(turn.session_id)
        if s_stats is None:
            self._sessions[turn.session_id] = [y_log, 1.0, y_log, is_long]
        else:
            s_stats[0] = y_log
            s_stats[1] = self.session_decay * s_stats[1] + 1.0
            s_stats[2] = self.session_decay * s_stats[2] + y_log
            s_stats[3] = self.session_decay * s_stats[3] + is_long

            self._sessions.move_to_end(turn.session_id)

        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)


@dataclass(frozen=True)
class _FlatTree:
    """Compact flat node arrays for fast scalar and batch tree inference."""

    feat: tuple[int, ...]
    thresh: tuple[float, ...]
    left: tuple[int, ...]
    right: tuple[int, ...]
    values: np.ndarray


def _traverse_flat_tree(tree: _FlatTree, xv: list[float]) -> int:
    """Compute the traverse flat tree.

    Args:
        tree: Tree whose feat is read.
        xv: Xv used by this function.

    Returns:
        The node.
    """
    node = 0
    feat = tree.feat
    thresh = tree.thresh
    left = tree.left
    right = tree.right
    f = feat[0]

    while f >= 0:
        node = left[node] if xv[f] <= thresh[node] else right[node]
        f = feat[node]
    return node


class NaiveBayesArgPredictor(BasePredictor):
    """Multinomial Naive Bayes over hashed argument tokens with temperature damping.

    Initialize token count tables and smoothing hyperparameters.

    Args:
        dim: Hash bucket count for deduplicated argument features.
        alpha: Additive Laplace smoothing pseudocount per bucket.
        temp: Temperature multiplier applied to log-likelihood sums.
    """

    name = "classic_naive_bayes"
    family = "classical"
    supports_args = True

    def __init__(self, dim: int = 2048, alpha: float = 0.5, temp: float = 0.35) -> None:
        self.dim = dim
        self.alpha = alpha
        self.temp = temp

        self._class_counts = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)
        self._token_counts = np.zeros((NUM_LENGTH_BINS, dim), dtype=np.float64)
        self._total_tokens = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)
        self._n_seen = 0
        self._waits = _WaitTracker()

    def _indices(self, turn: TurnContext) -> np.ndarray:
        """Compute the indices.

        Args:
            turn: Turn passed to arg tokens.

        Returns:
            The fromiter.
        """
        raw_tokens = _arg_tokens(turn, include_char4=True, include_bigrams=False)
        hashed = {hash_idx(tok, self.dim) for tok in raw_tokens}
        return np.fromiter(sorted(hashed), dtype=np.int64)

    def predict_bin_probs(self, turn: TurnContext) -> np.ndarray:
        """Compute normalized 12-bin probabilities without mutating state.

        Args:
            turn: Pre-return features for the pending turn.

        Returns:
            Float64 array of shape ``(12,)`` summing to ``1.0``.
        """
        if self._n_seen == 0:
            return np.full(NUM_LENGTH_BINS, 1.0 / NUM_LENGTH_BINS, dtype=np.float64)

        log_prior = np.log((self._class_counts + 0.5) / (float(self._n_seen) + 0.5 * NUM_LENGTH_BINS))
        idx = self._indices(turn)
        if len(idx) == 0:
            logits = log_prior
        else:
            denom = (self._total_tokens + self.alpha * self.dim)[:, None]
            sub = self._token_counts[:, idx]
            log_lik = np.log((sub + self.alpha) / denom).sum(axis=1)

            logits = log_prior + self.temp * log_lik

        shifted = logits - float(np.max(logits))
        probs = np.exp(shifted)
        return probs / float(np.sum(probs))

    def predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Estimate tail probability from temperature-damped Naive Bayes bin probs.

        Args:
            turn: Pre-return features for the pending turn.
            threshold_tokens: Inclusive append-length threshold ``L*_0``.

        Returns:
            Prediction ``Estimate`` using empirical category or global waits.
        """
        if self._n_seen == 0 or not has_tool(turn):
            return Estimate(0.0, (), "default", self._n_seen)

        probs = self.predict_bin_probs(turn)
        p_long = cdf_tail_prob(probs, threshold_tokens)
        return Estimate(p_long, self._waits.waits_for(turn), "category", self._n_seen)

    def update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Update Naive Bayes token counts and wait histories after turn completion.

        Args:
            turn: Pre-return features for the completed turn.
            append_tokens: Observed resume append length in tokens.
            wait_s: Observed tool wait in seconds, or ``None``.
        """
        self._waits.record(turn, wait_s)
        if not has_tool(turn):
            return

        target_bin = bin_index(append_tokens)
        idx = self._indices(turn)
        self._class_counts[target_bin] += 1.0
        if len(idx) > 0:
            self._token_counts[target_bin, idx] += 1.0
            self._total_tokens[target_bin] += float(len(idx))
        self._n_seen += 1


class RidgeLogLengthPredictor(BasePredictor):
    """Closed-form L2 Ridge regression predicting log1p append length with Gaussian tail.

    Initialize Ridge normal-equation buffers and fallback prior.

    Args:
        l2: L2 penalty applied to the 54 feature weights (intercept unpenalized).
        online_refit_every: Number of online updates between closed-form solves.
    """

    name = "classic_ridge_loglen"
    family = "classical"
    supports_args = True

    def __init__(self, l2: float = 10.0, online_refit_every: int = 128) -> None:
        self.l2 = l2
        self.online_refit_every = max(1, int(online_refit_every))
        self._dim = NUM_CLASSICAL_FEATURES + 1

        self.XtX = np.zeros((self._dim, self._dim), dtype=np.float64)
        self.Xty = np.zeros(self._dim, dtype=np.float64)
        self._yty = 0.0
        self.n_seen = 0
        self.resid_var = 0.25
        self.beta: np.ndarray | None = None

        self._reg = np.zeros((self._dim, self._dim), dtype=np.float64)
        diag = np.arange(NUM_CLASSICAL_FEATURES)
        self._reg[diag, diag] = max(1e-6, float(l2))
        self._reg[NUM_CLASSICAL_FEATURES, NUM_CLASSICAL_FEATURES] = 1e-8

        self._tracker = PrequentialFeatureTracker()
        self._waits = _WaitTracker()
        self._fallback = BetaShrinkagePredictor(prior_strength=5.0)

    def _solve(self, x_aug: np.ndarray | None = None, y_log: np.ndarray | None = None) -> None:
        """Store beta and resid var.

        Args:
            x_aug: Numeric x aug.
            y_log: Numeric y log.
        """
        system = self.XtX + self._reg
        beta = np.linalg.solve(system, self.Xty)
        self.beta = beta

        if x_aug is not None and y_log is not None and len(y_log) > 0:
            res = y_log - x_aug @ beta
            mse = float(np.mean(res * res))
        else:
            rss = self._yty - 2.0 * float(beta @ self.Xty) + float(beta @ (self.XtX @ beta))
            mse = max(0.0, rss) / float(max(1, self.n_seen))
        self.resid_var = max(0.25, mse)

    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Extract causal features and solve closed-form Ridge regression once.

        Args:
            turns: Offline training turns in session and turn order.
        """
        rows: list[np.ndarray] = []
        targets: list[float] = []

        for turn in turns:
            self._waits.record(turn.features, turn.wait_s)
            self._fallback.update(turn.features, turn.append_tokens, turn.wait_s)
            if not has_tool(turn.features):
                continue

            x_aug = np.empty(self._dim, dtype=np.float64)
            x_aug[:NUM_CLASSICAL_FEATURES] = self._tracker.extract(turn.features)
            x_aug[NUM_CLASSICAL_FEATURES] = 1.0
            rows.append(x_aug)

            y_val = math.log1p(max(0, int(turn.append_tokens)))
            targets.append(y_val)
            self._tracker.update(turn.features, turn.append_tokens)

        if not rows:
            return

        x_mat = np.stack(rows)
        y_arr = np.array(targets, dtype=np.float64)
        self.XtX += x_mat.T @ x_mat
        self.Xty += x_mat.T @ y_arr
        self._yty += float(y_arr @ y_arr)
        self.n_seen += len(targets)
        self._solve(x_mat, y_arr)

    def predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Predict tail probability from Gaussian survival around Ridge log-mean.

        Args:
            turn: Pre-return features for the pending turn.
            threshold_tokens: Inclusive append-length threshold ``L*_0``.

        Returns:
            Prediction ``Estimate`` delegating to Beta shrinkage before initial fit.
        """
        if self.beta is None:
            return self._fallback.predict(turn, threshold_tokens)
        if not has_tool(turn):
            return Estimate(0.0, (), "default", self.n_seen)

        if threshold_tokens <= 0.0:
            return Estimate(1.0, self._waits.waits_for(turn), "category", self.n_seen)
        if math.isinf(threshold_tokens):
            return Estimate(0.0, self._waits.waits_for(turn), "category", self.n_seen)

        x = self._tracker.extract(turn)
        mu = float(x @ self.beta[:NUM_CLASSICAL_FEATURES] + self.beta[NUM_CLASSICAL_FEATURES])
        sigma = max(0.5, math.sqrt(self.resid_var))
        z = (math.log1p(max(0.0, threshold_tokens)) - mu) / (math.sqrt(2.0) * sigma)
        p_long = float(min(1.0, max(0.0, 0.5 * math.erfc(z))))
        return Estimate(p_long, self._waits.waits_for(turn), "category", self.n_seen)

    def update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Accumulate normal equations and periodically re-solve Ridge weights.

        Args:
            turn: Pre-return features for the completed turn.
            append_tokens: Observed resume append length in tokens.
            wait_s: Observed tool wait in seconds, or ``None``.
        """
        self._waits.record(turn, wait_s)
        self._fallback.update(turn, append_tokens, wait_s)
        if not has_tool(turn):
            return

        x_aug = np.empty(self._dim, dtype=np.float64)
        x_aug[:NUM_CLASSICAL_FEATURES] = self._tracker.extract(turn)
        x_aug[NUM_CLASSICAL_FEATURES] = 1.0
        y_val = math.log1p(max(0, int(append_tokens)))
        self._tracker.update(turn, append_tokens)

        self.XtX += np.outer(x_aug, x_aug)
        self.Xty += x_aug * y_val
        self._yty += y_val * y_val
        self.n_seen += 1

        if self.n_seen >= 32 and (self.beta is None or self.n_seen % self.online_refit_every == 0):
            self._solve()


class RandomForestBinsPredictor(BasePredictor):
    """Histogram Gini random forest outputting Laplace-smoothed 12-bin distributions.

    Initialize Random Forest hyperparameters and fallback prior.

    Args:
        n_trees: Number of bootstrap trees in the forest.
        max_depth: Maximum depth of each classification tree.
        min_leaf: Minimum training rows per leaf node.
        seed: Seed controlling bootstrap sampling and feature selection.
    """

    name = "classic_random_forest"
    family = "classical"
    supports_args = True

    def __init__(
        self,
        n_trees: int = 20,
        max_depth: int = 5,
        min_leaf: int = 15,
        seed: int = 17,
    ) -> None:
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.seed = seed

        self._trees: list[_FlatTree] = []
        self._fitted = False
        self._from_offline = False

        self._tracker = PrequentialFeatureTracker()
        self._waits = _WaitTracker()
        self._fallback = BetaShrinkagePredictor(prior_strength=5.0)
        self._n_seen = 0
        self._online_x: list[np.ndarray] = []
        self._online_y: list[int] = []

    def _fit_one_tree(
        self,
        xb: np.ndarray,
        edges: np.ndarray,
        y_bins: np.ndarray,
        boot_rows: np.ndarray,
        eff_min_leaf: int,
        rng: np.random.Generator,
    ) -> _FlatTree:
        """Fit the one tree.

        Args:
            xb: Xb whose shape is read.
            edges: Numeric edges.
            y_bins: Numeric y bins.
            boot_rows: Boot rows passed to build.
            eff_min_leaf: Eff min leaf as a number.
            rng: Rng used by this function.

        Returns:
            The Flat Tree.
        """
        n_features = xb.shape[1]
        n_bins = 16
        m_try = max(1, min(n_features, math.isqrt(n_features)))
        offsets = (np.arange(m_try, dtype=np.int32) * n_bins)[None, :]

        feat_list: list[int] = []
        thresh_list: list[float] = []
        left_list: list[int] = []
        right_list: list[int] = []
        vals_list: list[np.ndarray] = []

        def build(rows: np.ndarray, depth: int) -> int:
            """Append one node, split it when the residual still varies, and return its index.

            Args:
                rows: Training-row indexes that reach this node.
                depth: Depth of this node, starting at zero for the root.

            Returns:
                Index of the node in the flat tree arrays.
            """
            node_id = len(feat_list)
            feat_list.append(-1)
            thresh_list.append(0.0)
            left_list.append(-1)
            right_list.append(-1)

            y_sub = y_bins[rows]
            n_node = len(rows)
            node_counts = np.bincount(y_sub, minlength=NUM_LENGTH_BINS).astype(np.float64)
            leaf_dist = (node_counts + 0.5) / (float(n_node) + 0.5 * NUM_LENGTH_BINS)
            vals_list.append(leaf_dist)

            if depth >= self.max_depth or n_node < 2 * eff_min_leaf or int(np.count_nonzero(node_counts)) <= 1:
                return node_id

            cand_feats = rng.choice(n_features, size=m_try, replace=False)
            xb_cand = xb[rows][:, cand_feats].astype(np.int32)
            flat_idx = ((xb_cand + offsets) * NUM_LENGTH_BINS + y_sub[:, None]).ravel()
            hist = np.bincount(flat_idx, minlength=m_try * n_bins * NUM_LENGTH_BINS).reshape(
                m_try, n_bins, NUM_LENGTH_BINS
            )

            c_left = np.cumsum(hist[:, :-1, :], axis=1).astype(np.float64)
            c_right = node_counts[None, None, :] - c_left
            n_left = c_left.sum(axis=2)
            n_right = float(n_node) - n_left
            valid = (n_left >= eff_min_leaf) & (n_right >= eff_min_leaf)

            parent_score = float(np.sum(node_counts * node_counts)) / float(n_node)
            scores = np.where(
                valid,
                np.sum(c_left * c_left, axis=2) / np.maximum(n_left, 1.0)
                + np.sum(c_right * c_right, axis=2) / np.maximum(n_right, 1.0),
                -np.inf,
            )

            best_flat = int(np.argmax(scores))
            cand_pos, best_bin = divmod(best_flat, n_bins - 1)
            if not math.isfinite(float(scores[cand_pos, best_bin])) or float(scores[cand_pos, best_bin]) <= (
                parent_score + 1e-9
            ):
                return node_id

            best_feat = int(cand_feats[cand_pos])
            threshold = float(edges[best_feat, best_bin])
            if not math.isfinite(threshold):
                return node_id

            go_left = xb_cand[:, cand_pos] <= best_bin
            feat_list[node_id] = best_feat
            thresh_list[node_id] = threshold
            left_list[node_id] = build(rows[go_left], depth + 1)
            right_list[node_id] = build(rows[~go_left], depth + 1)
            return node_id

        build(boot_rows, 0)
        return _FlatTree(
            feat=tuple(feat_list),
            thresh=tuple(thresh_list),
            left=tuple(left_list),
            right=tuple(right_list),
            values=np.stack(vals_list),
        )

    def _fit_forest(self, x_all: np.ndarray, y_bins: np.ndarray) -> None:
        """Store trees and fitted.

        Args:
            x_all: Numeric x all.
            y_bins: Numeric y bins.
        """
        rng = np.random.default_rng(self.seed)
        sub_idx = subsample_rows(len(y_bins), 20_000, rng)
        x_train = x_all[sub_idx]
        y_train = y_bins[sub_idx]

        edges = compute_bin_edges(x_train, n_bins=16)
        xb_train = bin_matrix(x_train, edges)
        n_train = len(y_train)
        eff_min_leaf = min(self.min_leaf, max(1, n_train // 8))

        trees: list[_FlatTree] = []
        for _ in range(self.n_trees):
            boot = rng.integers(0, n_train, size=n_train, dtype=np.int64)
            trees.append(self._fit_one_tree(xb_train, edges, y_train, boot, eff_min_leaf, rng))

        self._trees = trees
        self._fitted = True

    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Extract causal 54-dim features and fit the Gini histogram random forest.

        Args:
            turns: Offline training turns in session and turn order.
        """
        xs: list[np.ndarray] = []
        ys: list[int] = []

        for turn in turns:
            self._waits.record(turn.features, turn.wait_s)
            self._fallback.update(turn.features, turn.append_tokens, turn.wait_s)
            if not has_tool(turn.features):
                continue

            xs.append(self._tracker.extract(turn.features))
            ys.append(bin_index(turn.append_tokens))
            self._tracker.update(turn.features, turn.append_tokens)
            self._n_seen += 1

        if not xs:
            return

        self._fit_forest(np.stack(xs), np.array(ys, dtype=np.int64))
        self._from_offline = True

    def predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Average 12-bin leaf distributions across trees or use cold-start fallback.

        Args:
            turn: Pre-return features for the pending turn.
            threshold_tokens: Inclusive append-length threshold ``L*_0``.

        Returns:
            Prediction ``Estimate`` without mutating model state.
        """
        if not self._fitted:
            return self._fallback.predict(turn, threshold_tokens)
        if not has_tool(turn):
            return Estimate(0.0, (), "default", self._n_seen)

        xv = self._tracker.extract(turn).tolist()
        probs = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)
        for tree in self._trees:
            node = _traverse_flat_tree(tree, xv)
            probs += tree.values[node]
        probs /= float(max(1, len(self._trees)))

        p_long = cdf_tail_prob(probs, threshold_tokens)
        return Estimate(p_long, self._waits.waits_for(turn), "category", self._n_seen)

    def update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Update feature tracker and trigger cold-start forest training at 256/1024 turns.

        Args:
            turn: Pre-return features for the completed turn.
            append_tokens: Observed resume append length in tokens.
            wait_s: Observed tool wait in seconds, or ``None``.
        """
        self._waits.record(turn, wait_s)
        self._fallback.update(turn, append_tokens, wait_s)
        if not has_tool(turn):
            return

        x = self._tracker.extract(turn)
        y_bin = bin_index(append_tokens)
        self._tracker.update(turn, append_tokens)
        self._n_seen += 1

        if not self._from_offline and len(self._online_y) < 20_000 and self._n_seen <= 1024:
            self._online_x.append(x)
            self._online_y.append(y_bin)
            if self._n_seen in (256, 1024):
                self._fit_forest(np.stack(self._online_x), np.array(self._online_y, dtype=np.int64))
