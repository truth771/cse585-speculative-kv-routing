"""Classical machine learning predictors (Family E) in pure NumPy.

Implements a shared causal prequential feature tracker and five pure-NumPy
predictors. Models cover Naive Bayes, L2 Ridge regression, histogram MSE GBDT,
histogram Gini Random Forest, and IDF-weighted cosine k-NN.
"""

from __future__ import annotations

import bisect
import math
import re
import zlib
from collections import OrderedDict, defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from analysis.predictors.argument import classify_output_cap, improved_category_key
from analysis.predictors.base import (
    NUM_LENGTH_BINS,
    BasePredictor,
    LabeledTurn,
    TurnFeatures,
    bin_index,
    cdf_tail_prob,
    extract_primary_raw_text,
)
from analysis.predictors.neural import extract_dense_features
from analysis.predictors.statistical import BetaShrinkagePredictor
from proxy.predictor import Estimate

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


def _has_tool(turn: TurnFeatures) -> bool:
    """Return whether this has a tool.

    Args:
        turn: Turn whose categories is read.

    Returns:
        The has tool.
    """
    return any(cat is not None for cat in turn.categories)


def _hash_idx(token: str, mod: int) -> int:
    """Hash the idx.

    Args:
        token: Token whose encode is read.
        mod: Mod as a number.

    Returns:
        The hash index.
    """
    return zlib.crc32(token.encode("utf-8")) % mod


def _category_key(turn: TurnFeatures) -> str | None:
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


def _arg_tokens(turn: TurnFeatures, *, include_char4: bool, include_bigrams: bool) -> list[str]:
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

    def record(self, turn: TurnFeatures, wait_s: float | None) -> None:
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

    def waits_for(self, turn: TurnFeatures) -> tuple[float, ...]:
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

    def extract(self, turn: TurnFeatures) -> np.ndarray:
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

    def update(self, turn: TurnFeatures, append_tokens: int) -> None:
        """Update causal session and category statistics after observing ``append_tokens``.

        Args:
            turn: Pre-return features for the completed turn.
            append_tokens: Observed resume append length in tokens.
        """
        if not _has_tool(turn):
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


def _eval_tree_batch(tree: _FlatTree, x_mat: np.ndarray) -> np.ndarray:
    """Compute the eval tree batch.

    Args:
        tree: Tree whose values is read.
        x_mat: X mat whose shape is read.

    Returns:
        The eval tree batch.
    """
    n_rows = x_mat.shape[0]
    if tree.values.ndim == 1:
        out = np.empty(n_rows, dtype=tree.values.dtype)
    else:
        out = np.empty((n_rows, tree.values.shape[1]), dtype=tree.values.dtype)

    stack: list[tuple[int, np.ndarray]] = [(0, np.arange(n_rows, dtype=np.int64))]
    while stack:
        node, rows = stack.pop()
        f = tree.feat[node]
        if f < 0:
            out[rows] = tree.values[node]
            continue

        go_left = x_mat[rows, f] <= tree.thresh[node]
        if np.any(go_left):
            stack.append((tree.left[node], rows[go_left]))
        if not np.all(go_left):
            stack.append((tree.right[node], rows[~go_left]))
    return out


def _compute_bin_edges(x: np.ndarray, n_bins: int = 16) -> np.ndarray:
    """Compute the bin edges.

    Args:
        x: X whose shape is read.
        n_bins: Number of bins.

    Returns:
        The edges.
    """
    n_features = x.shape[1]
    n_edges = n_bins - 1
    edges = np.full((n_features, n_edges), np.inf, dtype=np.float64)
    qs = np.linspace(1.0 / n_bins, 1.0 - 1.0 / n_bins, n_edges)

    for f in range(n_features):
        col = x[:, f]
        uniq = np.unique(col)
        if len(uniq) <= 1:
            continue
        if len(uniq) <= n_bins:
            mids = 0.5 * (uniq[:-1] + uniq[1:])

            edges[f, : len(mids)] = mids
        else:
            cand = np.unique(np.quantile(col, qs))

            cand = cand[cand < float(uniq[-1])]

            if len(cand) == 0:
                edges[f, 0] = 0.5 * (float(uniq[0]) + float(uniq[-1]))
            else:
                edges[f, : len(cand)] = cand

    return edges


def _bin_matrix(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Compute the bin matrix.

    Args:
        x: X whose shape is read.
        edges: Numeric edges.

    Returns:
        The binned.
    """
    n_rows, n_features = x.shape
    binned = np.empty((n_rows, n_features), dtype=np.uint8)
    for f in range(n_features):
        binned[:, f] = np.searchsorted(edges[f], x[:, f], side="left")
    return binned


def _subsample_rows(n_rows: int, max_rows: int, rng: np.random.Generator) -> np.ndarray:
    """Compute the subsample rows.

    Args:
        n_rows: Number of rows passed to arange.
        max_rows: Max rows passed to choice.
        rng: Rng whose choice is read.

    Returns:
        The arange.
    """
    if n_rows <= max_rows:
        return np.arange(n_rows, dtype=np.int64)
    chosen = rng.choice(n_rows, size=max_rows, replace=False)
    return np.sort(chosen).astype(np.int64)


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

    def _indices(self, turn: TurnFeatures) -> np.ndarray:
        """Compute the indices.

        Args:
            turn: Turn passed to arg tokens.

        Returns:
            The fromiter.
        """
        raw_tokens = _arg_tokens(turn, include_char4=True, include_bigrams=False)
        hashed = {_hash_idx(tok, self.dim) for tok in raw_tokens}
        return np.fromiter(sorted(hashed), dtype=np.int64)

    def predict_bin_probs(self, turn: TurnFeatures) -> np.ndarray:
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

    def predict(self, turn: TurnFeatures, threshold_tokens: float) -> Estimate:
        """Estimate tail probability from temperature-damped Naive Bayes bin probs.

        Args:
            turn: Pre-return features for the pending turn.
            threshold_tokens: Inclusive append-length threshold ``L*_0``.

        Returns:
            Prediction ``Estimate`` using empirical category or global waits.
        """
        if self._n_seen == 0 or not _has_tool(turn):
            return Estimate(0.0, (), "default", self._n_seen)

        probs = self.predict_bin_probs(turn)
        p_long = cdf_tail_prob(probs, threshold_tokens)
        return Estimate(p_long, self._waits.waits_for(turn), "category", self._n_seen)

    def update(self, turn: TurnFeatures, append_tokens: int, wait_s: float | None) -> None:
        """Update Naive Bayes token counts and wait histories after turn completion.

        Args:
            turn: Pre-return features for the completed turn.
            append_tokens: Observed resume append length in tokens.
            wait_s: Observed tool wait in seconds, or ``None``.
        """
        self._waits.record(turn, wait_s)
        if not _has_tool(turn):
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
            if not _has_tool(turn.features):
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

    def predict(self, turn: TurnFeatures, threshold_tokens: float) -> Estimate:
        """Predict tail probability from Gaussian survival around Ridge log-mean.

        Args:
            turn: Pre-return features for the pending turn.
            threshold_tokens: Inclusive append-length threshold ``L*_0``.

        Returns:
            Prediction ``Estimate`` delegating to Beta shrinkage before initial fit.
        """
        if self.beta is None:
            return self._fallback.predict(turn, threshold_tokens)
        if not _has_tool(turn):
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

    def update(self, turn: TurnFeatures, append_tokens: int, wait_s: float | None) -> None:
        """Accumulate normal equations and periodically re-solve Ridge weights.

        Args:
            turn: Pre-return features for the completed turn.
            append_tokens: Observed resume append length in tokens.
            wait_s: Observed tool wait in seconds, or ``None``.
        """
        self._waits.record(turn, wait_s)
        self._fallback.update(turn, append_tokens, wait_s)
        if not _has_tool(turn):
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


def _best_histogram_split(
    xb_sub: np.ndarray,
    r_sub: np.ndarray,
    offsets: np.ndarray,
    n_node: int,
    n_features: int,
    n_bins: int,
    sum_r: float,
    eff_min_leaf: int,
) -> tuple[int, int, float, float, np.ndarray]:
    """Return the best feature, bin, score, parent score, and valid split mask.

    Args:
        xb_sub: Binned features for the rows in this node.
        r_sub: Residuals for those rows.
        offsets: Flat-bin offsets for each feature.
        n_node: Number of rows in the node.
        n_features: Number of feature columns.
        n_bins: Histogram bins per feature.
        sum_r: Sum of residuals in the node.
        eff_min_leaf: Minimum rows required on each side of a split.

    Returns:
        Best feature index, best bin, best score, parent score, and the valid-split mask.
    """
    flat_bins = (xb_sub + offsets).ravel()
    repeated = np.broadcast_to(r_sub[:, None], (n_node, n_features)).ravel()
    counts = np.bincount(flat_bins, minlength=n_features * n_bins).reshape(n_features, n_bins)
    sums = np.bincount(flat_bins, weights=repeated, minlength=n_features * n_bins).reshape(n_features, n_bins)

    count_left = np.cumsum(counts[:, :-1], axis=1)
    sum_left = np.cumsum(sums[:, :-1], axis=1)

    count_right = n_node - count_left
    sum_right = sum_r - sum_left

    valid = (count_left >= eff_min_leaf) & (count_right >= eff_min_leaf)
    parent_score = (sum_r * sum_r) / float(n_node)

    scores = np.where(
        valid,
        (sum_left * sum_left) / np.maximum(count_left, 1) + (sum_right * sum_right) / np.maximum(count_right, 1),
        -np.inf,
    )

    best_flat = int(np.argmax(scores))
    best_feat, best_bin = divmod(best_flat, n_bins - 1)
    return best_feat, best_bin, float(scores[best_feat, best_bin]), parent_score, valid


class GbdtResidualPredictor(BasePredictor):
    """Histogram MSE gradient-boosted trees with non-parametric empirical residual tails.

    Initialize GBDT hyperparameters and empirical residual calibration state.

    Args:
        n_trees: Number of boosting rounds.
        max_depth: Maximum depth of each regression tree.
        lr: Shrinkage learning rate per tree.
        min_leaf: Minimum training rows per leaf node.
        seed: Seed controlling deterministic row subsampling.
    """

    name = "classic_gbdt"
    family = "classical"
    supports_args = True

    def __init__(
        self,
        n_trees: int = 35,
        max_depth: int = 3,
        lr: float = 0.12,
        min_leaf: int = 20,
        seed: int = 17,
    ) -> None:
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.lr = lr
        self.min_leaf = min_leaf
        self.seed = seed

        self._trees: list[_FlatTree] = []
        self._base_pred = 0.0
        self._ewma_bias = 0.0
        self._residuals: list[float] = []
        self._resid_std = 1.0
        self._fitted = False
        self._from_offline = False

        self._tracker = PrequentialFeatureTracker()
        self._waits = _WaitTracker()
        self._fallback = BetaShrinkagePredictor(prior_strength=5.0)
        self._n_seen = 0
        self._online_x: list[np.ndarray] = []
        self._online_y: list[float] = []

    def _fit_one_tree(
        self,
        xb: np.ndarray,
        edges: np.ndarray,
        resid: np.ndarray,
        pred_train: np.ndarray,
        eff_min_leaf: int,
        tree_idx: int,
    ) -> _FlatTree:
        """Fit one gradient-boosting tree on the current residuals.

        Args:
            xb: Binned training features, one row per example.
            edges: Bin edges used to place the split threshold.
            resid: Current residual for each training row.
            pred_train: Training predictions updated when a leaf is added.
            eff_min_leaf: Minimum rows required on each side of a split.
            tree_idx: Index of this tree, used to break a root-level tie.

        Returns:
            The fitted flat tree.
        """
        n_rows, n_features, n_bins = xb.shape[0], xb.shape[1], 16
        offsets = (np.arange(n_features, dtype=np.int32) * n_bins)[None, :]

        feat_list: list[int] = []
        thresh_list: list[float] = []
        left_list: list[int] = []
        right_list: list[int] = []
        vals_list: list[float] = []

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
            vals_list.append(0.0)

            n_node = len(rows)
            r_sub = resid[rows]
            sum_r = float(np.sum(r_sub))
            mean_r = sum_r / float(max(1, n_node))
            node_sse = float(np.sum(r_sub * r_sub)) - (sum_r * sum_r) / float(max(1, n_node))

            if depth >= self.max_depth or n_node < 2 * eff_min_leaf or node_sse <= 1e-9:
                leaf_val = self.lr * mean_r
                vals_list[node_id] = leaf_val
                pred_train[rows] += leaf_val
                return node_id

            xb_sub = xb[rows].astype(np.int32)
            best_feat, best_bin, best_score, parent_score, valid = _best_histogram_split(
                xb_sub, r_sub, offsets, n_node, n_features, n_bins, sum_r, eff_min_leaf
            )

            # Break exact XOR saddle symmetry at the root on impure nodes.
            if not math.isfinite(best_score) or best_score <= parent_score + 1e-9:
                if depth == 0 and depth + 1 < self.max_depth and np.any(valid):
                    fallback_feat = tree_idx % n_features
                    row_valid = np.flatnonzero(valid[fallback_feat])
                    if len(row_valid) > 0:
                        best_feat = fallback_feat
                        best_bin = int(row_valid[len(row_valid) // 2])

                        best_score = parent_score + 1.0
                if not math.isfinite(best_score) or best_score <= parent_score + 1e-9:
                    leaf_val = self.lr * mean_r
                    vals_list[node_id] = leaf_val
                    pred_train[rows] += leaf_val
                    return node_id

            threshold = float(edges[best_feat, best_bin])
            if not math.isfinite(threshold):
                leaf_val = self.lr * mean_r
                vals_list[node_id] = leaf_val
                pred_train[rows] += leaf_val
                return node_id

            go_left = xb_sub[:, best_feat] <= best_bin
            feat_list[node_id] = best_feat
            thresh_list[node_id] = threshold
            left_list[node_id] = build(rows[go_left], depth + 1)
            right_list[node_id] = build(rows[~go_left], depth + 1)
            return node_id

        build(np.arange(n_rows, dtype=np.int64), 0)
        return _FlatTree(
            feat=tuple(feat_list),
            thresh=tuple(thresh_list),
            left=tuple(left_list),
            right=tuple(right_list),
            values=np.array(vals_list, dtype=np.float64),
        )

    def fit_matrix(self, x_all: np.ndarray, y_log: np.ndarray, val_mask: np.ndarray | None = None) -> None:
        """Fit histogram MSE GBDT and calibrate empirical residuals on a feature matrix.

        Args:
            x_all: 2D array of input features of shape ``(N, F)``.
            y_log: 1D array of ``log1p(append_tokens)`` targets of shape ``(N,)``.
            val_mask: Optional boolean mask selecting held-out calibration rows.
        """
        x_mat = np.nan_to_num(np.asarray(x_all, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        y_vec = np.asarray(y_log, dtype=np.float64)
        n_total = x_mat.shape[0]
        if n_total == 0:
            return

        if val_mask is not None:
            mask = np.asarray(val_mask, dtype=bool)

            train_idx = np.flatnonzero(~mask)

            val_idx = np.flatnonzero(mask)

            if len(train_idx) == 0:
                train_idx = np.arange(n_total, dtype=np.int64)

                val_idx = np.empty(0, dtype=np.int64)
        else:
            train_idx = np.arange(n_total, dtype=np.int64)

            val_idx = np.empty(0, dtype=np.int64)

        rng = np.random.default_rng(self.seed)
        sub_pos = _subsample_rows(len(train_idx), 25_000, rng)
        train_idx = train_idx[sub_pos]

        x_train = x_mat[train_idx]
        y_train = y_vec[train_idx]
        edges = _compute_bin_edges(x_train, n_bins=16)
        xb_train = _bin_matrix(x_train, edges)

        base_pred = float(np.mean(y_train))
        pred_train = np.full(len(y_train), base_pred, dtype=np.float64)
        eff_min_leaf = min(self.min_leaf, max(1, len(y_train) // 8))

        trees: list[_FlatTree] = []
        for tree_idx in range(self.n_trees):
            resid = y_train - pred_train
            tree = self._fit_one_tree(xb_train, edges, resid, pred_train, eff_min_leaf, tree_idx)
            trees.append(tree)

        if len(val_idx) >= 20:
            val_sub = val_idx[_subsample_rows(len(val_idx), 2048, rng)]
            x_cal = x_mat[val_sub]
            y_cal = y_vec[val_sub]
            pred_cal = np.full(len(y_cal), base_pred, dtype=np.float64)
            for tree in trees:
                pred_cal += _eval_tree_batch(tree, x_cal)

            cal_res = y_cal - pred_cal
        else:
            cal_sub = _subsample_rows(len(y_train), 2048, rng)
            cal_res = y_train[cal_sub] - pred_train[cal_sub]

        self._trees = trees
        self._base_pred = base_pred
        self._ewma_bias = 0.0
        self._residuals = sorted(float(v) for v in cal_res)
        self._resid_std = max(0.5, float(np.std(cal_res))) if len(cal_res) > 0 else 1.0
        self._fitted = True

    def predict_log_mean(self, x: np.ndarray) -> float:
        """Predict log1p append length for one feature vector.

        Args:
            x: 1D feature vector matching the fitted feature width.

        Returns:
            Predicted log1p mean including intercept and online EWMA bias.
        """
        x_arr = np.asarray(x, dtype=np.float64)
        xv = x_arr.tolist() if x_arr.ndim == 1 else x_arr.ravel().tolist()
        total = self._base_pred + self._ewma_bias
        for tree in self._trees:
            node = _traverse_flat_tree(tree, xv)
            total += float(tree.values[node])
        return total

    def tail_prob_from_x(self, x: np.ndarray, threshold_tokens: float) -> float:
        """Compute tail probability ``P(length >= threshold_tokens)`` from a feature vector.

        Args:
            x: 1D feature vector matching the fitted feature width.
            threshold_tokens: Inclusive append-length threshold ``L*_0``.

        Returns:
            Monotonic tail probability clamped to ``[0.0, 1.0]``.
        """
        if threshold_tokens <= 0.0:
            return 1.0
        if math.isinf(threshold_tokens):
            return 0.0

        mu = self.predict_log_mean(x)
        thresh_log = math.log1p(max(0.0, threshold_tokens))
        resid = self._residuals
        if not resid:
            sigma = max(0.5, self._resid_std)
            z = (thresh_log - mu) / (math.sqrt(2.0) * sigma)
            return float(min(1.0, max(0.0, 0.5 * math.erfc(z))))

        pos = bisect.bisect_left(resid, thresh_log - mu)
        n_gt = len(resid) - pos
        p_long = (n_gt + 0.5) / (len(resid) + 1.0)
        return float(min(1.0, max(0.0, p_long)))

    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Extract causal 54-dim features and train GBDT with validation residual calibration.

        Args:
            turns: Offline training turns in session and turn order.
        """
        xs: list[np.ndarray] = []
        ys: list[float] = []

        for turn in turns:
            self._waits.record(turn.features, turn.wait_s)
            self._fallback.update(turn.features, turn.append_tokens, turn.wait_s)
            if not _has_tool(turn.features):
                continue

            xs.append(self._tracker.extract(turn.features))
            ys.append(math.log1p(max(0, int(turn.append_tokens))))
            self._tracker.update(turn.features, turn.append_tokens)
            self._n_seen += 1

        if not xs:
            return

        x_all = np.stack(xs)
        y_log = np.array(ys, dtype=np.float64)
        n_rows = len(ys)
        val_mask = np.zeros(n_rows, dtype=bool)
        if n_rows >= 100:
            val_mask[int(0.85 * n_rows) :] = True

        self.fit_matrix(x_all, y_log, val_mask=val_mask)
        self._from_offline = True

    def predict(self, turn: TurnFeatures, threshold_tokens: float) -> Estimate:
        """Estimate tail probability using calibrated GBDT residuals or cold-start fallback.

        Args:
            turn: Pre-return features for the pending turn.
            threshold_tokens: Inclusive append-length threshold ``L*_0``.

        Returns:
            Prediction ``Estimate`` without mutating model state.
        """
        if not self._fitted:
            return self._fallback.predict(turn, threshold_tokens)
        if not _has_tool(turn):
            return Estimate(0.0, (), "default", self._n_seen)

        x = self._tracker.extract(turn)
        p_long = self.tail_prob_from_x(x, threshold_tokens)
        return Estimate(p_long, self._waits.waits_for(turn), "category", self._n_seen)

    def update(self, turn: TurnFeatures, append_tokens: int, wait_s: float | None) -> None:
        """Update tracker, refit in cold start at 256/1024 turns, and track EWMA bias.

        Args:
            turn: Pre-return features for the completed turn.
            append_tokens: Observed resume append length in tokens.
            wait_s: Observed tool wait in seconds, or ``None``.
        """
        self._waits.record(turn, wait_s)
        self._fallback.update(turn, append_tokens, wait_s)
        if not _has_tool(turn):
            return

        x = self._tracker.extract(turn)
        y_log = math.log1p(max(0, int(append_tokens)))
        self._tracker.update(turn, append_tokens)
        self._n_seen += 1

        if self._fitted:
            err = y_log - self.predict_log_mean(x)
            self._ewma_bias += 0.05 * err

        if not self._from_offline and len(self._online_y) < 25_000 and self._n_seen <= 1024:
            self._online_x.append(x)
            self._online_y.append(y_log)
            if self._n_seen in (256, 1024):
                n_buf = len(self._online_y)
                val_mask = np.zeros(n_buf, dtype=bool)
                val_mask[int(0.85 * n_buf) :] = True
                self.fit_matrix(np.stack(self._online_x), np.array(self._online_y, dtype=np.float64), val_mask=val_mask)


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
        sub_idx = _subsample_rows(len(y_bins), 20_000, rng)
        x_train = x_all[sub_idx]
        y_train = y_bins[sub_idx]

        edges = _compute_bin_edges(x_train, n_bins=16)
        xb_train = _bin_matrix(x_train, edges)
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
            if not _has_tool(turn.features):
                continue

            xs.append(self._tracker.extract(turn.features))
            ys.append(bin_index(turn.append_tokens))
            self._tracker.update(turn.features, turn.append_tokens)
            self._n_seen += 1

        if not xs:
            return

        self._fit_forest(np.stack(xs), np.array(ys, dtype=np.int64))
        self._from_offline = True

    def predict(self, turn: TurnFeatures, threshold_tokens: float) -> Estimate:
        """Average 12-bin leaf distributions across trees or use cold-start fallback.

        Args:
            turn: Pre-return features for the pending turn.
            threshold_tokens: Inclusive append-length threshold ``L*_0``.

        Returns:
            Prediction ``Estimate`` without mutating model state.
        """
        if not self._fitted:
            return self._fallback.predict(turn, threshold_tokens)
        if not _has_tool(turn):
            return Estimate(0.0, (), "default", self._n_seen)

        xv = self._tracker.extract(turn).tolist()
        probs = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)
        for tree in self._trees:
            node = _traverse_flat_tree(tree, xv)
            probs += tree.values[node]
        probs /= float(max(1, len(self._trees)))

        p_long = cdf_tail_prob(probs, threshold_tokens)
        return Estimate(p_long, self._waits.waits_for(turn), "category", self._n_seen)

    def update(self, turn: TurnFeatures, append_tokens: int, wait_s: float | None) -> None:
        """Update feature tracker and trigger cold-start forest training at 256/1024 turns.

        Args:
            turn: Pre-return features for the completed turn.
            append_tokens: Observed resume append length in tokens.
            wait_s: Observed tool wait in seconds, or ``None``.
        """
        self._waits.record(turn, wait_s)
        self._fallback.update(turn, append_tokens, wait_s)
        if not _has_tool(turn):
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


class KnnTfidfPredictor(BasePredictor):
    """IDF-weighted signed random projection cosine k-NN blended with Beta shrinkage.

    Initialize projection matrix, circular item buffer, and statistical prior.

    Args:
        proj_dim: Random projection dimensionality.
        max_items: Circular buffer capacity of stored historical turns.
        k: Number of nearest neighbors averaged per query.
        seed: Seed generating the fixed signed random projection matrix.
    """

    name = "classic_knn_tfidf"
    family = "classical"
    supports_args = True

    def __init__(
        self,
        proj_dim: int = 128,
        max_items: int = 2048,
        k: int = 15,
        seed: int = 17,
    ) -> None:
        self.proj_dim = proj_dim
        self.max_items = max_items
        self.k = k
        self.seed = seed
        self._vocab_dim = 4096

        rng = np.random.default_rng(seed)
        self._proj = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(self._vocab_dim, proj_dim))
        self._df = np.zeros(self._vocab_dim, dtype=np.int32)
        self._n_docs = 0

        self._vecs = np.zeros((max_items, proj_dim), dtype=np.float32)
        self._lengths = np.zeros(max_items, dtype=np.int64)
        self._wait_arr = np.full(max_items, -1.0, dtype=np.float64)
        self._size = 0
        self._cursor = 0

        self._waits = _WaitTracker()
        self._fallback = BetaShrinkagePredictor(prior_strength=5.0)
        self._prior_weight = 0.5

    def _token_indices(self, turn: TurnFeatures) -> np.ndarray:
        """Compute the token indices.

        Args:
            turn: Turn passed to arg tokens.

        Returns:
            The fromiter.
        """
        raw_tokens = _arg_tokens(turn, include_char4=False, include_bigrams=True)
        hashed = {_hash_idx(tok, self._vocab_dim) for tok in raw_tokens}
        return np.fromiter(sorted(hashed), dtype=np.int64)

    def _embed(self, idx: np.ndarray) -> np.ndarray | None:
        """Compute the embed.

        Args:
            idx: Numeric index.

        Returns:
            The scaled value, or nothing when it is absent.
        """
        if len(idx) == 0:
            return None
        idf = np.log((1.0 + float(self._n_docs)) / (1.0 + self._df[idx].astype(np.float32))) + 1.0
        vec = np.sum(idf[:, None] * self._proj[idx], axis=0)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-8:
            return None
        return vec / norm

    def _store_item(self, vec: np.ndarray | None, append_tokens: int, wait_s: float | None) -> None:
        """Compute the store item.

        Args:
            vec: Numeric vec.
            append_tokens: Append tokens as a number.
            wait_s: Wait s passed to valid wait.
        """
        if vec is None:
            return
        pos = self._cursor
        self._vecs[pos] = vec
        self._lengths[pos] = int(append_tokens)
        valid_w = _valid_wait(wait_s)
        self._wait_arr[pos] = -1.0 if valid_w is None else valid_w

        self._cursor = (pos + 1) % self.max_items
        if self._size < self.max_items:
            self._size += 1

    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Compute corpus IDF weights and populate the circular buffer offline.

        Args:
            turns: Offline training turns in session and turn order.
        """
        tool_turns: list[tuple[np.ndarray, int, float | None]] = []
        for turn in turns:
            self._waits.record(turn.features, turn.wait_s)
            self._fallback.update(turn.features, turn.append_tokens, turn.wait_s)
            if not _has_tool(turn.features):
                continue

            idx = self._token_indices(turn.features)
            if len(idx) > 0:
                self._df[idx] += 1
            self._n_docs += 1
            tool_turns.append((idx, int(turn.append_tokens), turn.wait_s))

        if not tool_turns:
            return

        if len(tool_turns) > self.max_items:
            step = len(tool_turns) / float(self.max_items)
            selected = [tool_turns[int(i * step)] for i in range(self.max_items)]
        else:
            selected = tool_turns

        for idx, length, wait_s in selected:
            self._store_item(self._embed(idx), length, wait_s)

    def predict(self, turn: TurnFeatures, threshold_tokens: float) -> Estimate:
        """Blend top-k cosine similarity tail probability with Beta shrinkage prior.

        Args:
            turn: Pre-return features for the pending turn.
            threshold_tokens: Inclusive append-length threshold ``L*_0``.

        Returns:
            Prediction ``Estimate`` without mutating model state.
        """
        prior = self._fallback.predict(turn, threshold_tokens)
        if self._size == 0 or not _has_tool(turn):
            return prior

        if threshold_tokens <= 0.0:
            return Estimate(1.0, self._waits.waits_for(turn), "category", self._n_docs)
        if math.isinf(threshold_tokens):
            return Estimate(0.0, self._waits.waits_for(turn), "category", self._n_docs)

        q = self._embed(self._token_indices(turn))
        if q is None:
            return prior

        sims = self._vecs[: self._size] @ q
        k_eff = min(self.k, self._size)
        if self._size <= k_eff:
            top_idx = np.arange(self._size, dtype=np.int64)
        else:
            top_idx = np.argpartition(sims, -k_eff)[-k_eff:]

        top_sims = sims[top_idx]
        weights = np.square(np.maximum(0.0, top_sims.astype(np.float64)))
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-8:
            return prior

        hits = (self._lengths[top_idx] >= threshold_tokens).astype(np.float64)
        w_hits = float(np.sum(weights * hits))
        p_long = (w_hits + self._prior_weight * prior.p_long) / (w_sum + self._prior_weight)
        p_long = float(min(1.0, max(0.0, p_long)))

        sim_waits = [
            float(self._wait_arr[i])
            for i, sim in zip(top_idx, top_sims, strict=True)
            if sim >= 0.3 and self._wait_arr[i] >= 0.0
        ]
        waits = tuple(sim_waits[:_WAIT_WINDOW]) if len(sim_waits) >= 3 else self._waits.waits_for(turn)
        return Estimate(p_long, waits, "category", self._n_docs)

    def update(self, turn: TurnFeatures, append_tokens: int, wait_s: float | None) -> None:
        """Update document frequencies, circular vector buffer, and statistical prior.

        Args:
            turn: Pre-return features for the completed turn.
            append_tokens: Observed resume append length in tokens.
            wait_s: Observed tool wait in seconds, or ``None``.
        """
        self._waits.record(turn, wait_s)
        self._fallback.update(turn, append_tokens, wait_s)
        if not _has_tool(turn):
            return

        idx = self._token_indices(turn)
        if len(idx) > 0:
            self._df[idx] += 1
        self._n_docs += 1
        self._store_item(self._embed(idx), append_tokens, wait_s)
