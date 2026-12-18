"""Load routing thresholds and estimate the cost of staging.

Live policies and offline evaluation consume the same validated table.
The table starts at b = 0 and encodes unreachable thresholds as infinity.
Interpolation clamps inputs to the published grid and preserves unreachable
thresholds.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any, Literal

import yaml

from proxy.records import Reason


def effective_stage_mode(requested: str, m_h: int, cutoff: int) -> Literal["pull", "recompute"]:
    """Return pull only when enough nonzero missing coverage can be read.

    Args:
        requested: Requested.
        m_h: M h.
        cutoff: Cutoff.

    Returns:
        Result of effective stage mode.
    """
    return "pull" if requested == "pull" and m_h > 0 and m_h >= cutoff else "recompute"


def warmup_admission_reason(inflight: int, cap: int, m_h: int, m_r: int, *, reserved: int = 0) -> Reason | None:
    """Return why a warm-up cannot start.

    ``inflight + reserved`` is compared with ``cap``. The live proxy passes
    warm-ups that have been admitted but not sent as ``reserved``. The simulator
    counts a warm-up in ``inflight`` before the next decision and leaves
    ``reserved`` at zero.

    Args:
        inflight: Prefill requests already sent.
        cap: Maximum outstanding prefill requests.
        m_h: Missing tokens covered by the handle.
        m_r: Missing tokens not covered by the handle.
        reserved: Warm-ups admitted but not yet sent.

    Returns:
        ``Reason.P_INFLIGHT_CAP``, ``Reason.M_ZERO``, or None when the warm-up may start.
    """
    if inflight + reserved >= cap:
        return Reason.P_INFLIGHT_CAP
    if m_h + m_r == 0:
        return Reason.M_ZERO
    return None


@dataclass(frozen=True)
class StageInputs:
    """Inputs to one staging decision.

    Attributes:
        b: Decode batch size.
        m_h: Missing tokens covered by the handle.
        m_r: Missing tokens not covered by the handle.
        p_long: Predicted probability of an append at or above the staged threshold.
        waits_s: Equally weighted empirical tool waits, empty when unavailable.
        mode: Warm-up method, either ``pull`` or ``recompute``.
        t_pred_s: Delay from the tool call until staging can start.
    """

    b: float
    m_h: int
    m_r: int
    p_long: float
    waits_s: tuple[float, ...]
    mode: str = "pull"
    t_pred_s: float = 0.0


@dataclass(frozen=True)
class _BatchRow:
    """Store the threshold grid and waste weights for one decode batch size.

    Attributes:
        b: Active D requests past their first token.
        l_star_tokens: Append thresholds in missing-prefix time order.
        c_w_x: Waste cost per second of transfer.
        c_w_rc: Waste cost per second of recomputation.
    """

    b: int
    l_star_tokens: tuple[float, ...]
    c_w_x: float
    c_w_rc: float


def _number(value: Any, key: str, *, allow_inf: bool = False) -> float:
    # PyYAML can read scientific notation without an exponent sign as a string.
    """Number.

    Args:
        value: Value to validate.
        key: Lookup key.
        allow_inf: Allow inf.

    Returns:
        Result of number.

    Raises:
        TypeError: If the operation fails.
        ValueError: If the operation fails.
    """
    try:
        if isinstance(value, bool):
            raise TypeError
        n = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{key} must be a nonnegative number") from exc
    if not n >= 0 or (not allow_inf and not math.isfinite(n)):
        raise ValueError(f"{key} must be nonnegative and {'not NaN' if allow_inf else 'finite'}")

    return n


def _count(value: Any, key: str) -> int:
    """Count.

    Args:
        value: Value to validate.
        key: Lookup key.

    Returns:
        Result of count.

    Raises:
        ValueError: If the operation fails.
    """
    n = _number(value, key)
    count = int(n)
    if count != n:
        raise ValueError(f"{key} must be an integer")
    return count


def _ordered(values: tuple[int, ...] | tuple[float, ...], key: str) -> None:
    """Ordered.

    Args:
        values: Values.
        key: Lookup key.

    Raises:
        ValueError: If the operation fails.
    """
    if not values or any(lo >= hi for lo, hi in zip(values, values[1:], strict=False)):
        raise ValueError(f"{key} must be nonempty and strictly increasing")


def _bracket(grid: tuple[int, ...] | tuple[float, ...], x: float) -> tuple[int, int, float]:
    """Bracket.

    Args:
        grid: Grid.
        x: Feature matrix.

    Returns:
        Result of bracket.
    """
    hi = bisect_left(grid, x)
    if hi == len(grid):
        return hi - 1, hi - 1, 0.0
    if hi == 0 or grid[hi] == x:
        return hi, hi, 0.0
    lo = hi - 1
    return lo, hi, (x - grid[lo]) / (grid[hi] - grid[lo])


def _lerp(lo: float, hi: float, fraction: float) -> float:
    """Lerp.

    Args:
        lo: Lo.
        hi: Hi.
        fraction: Fraction.

    Returns:
        Result of lerp.
    """
    if fraction == 0 or lo == hi:
        return lo
    # An interior interpolation with an unreachable endpoint is unreachable.
    if math.isinf(lo) or math.isinf(hi):
        return math.inf
    return lo + fraction * (hi - lo)


def _read_threshold_document(path: str | Path) -> dict[str, Any]:
    """Read a completion-time thresholds document.

    Args:
        path: Path to the published YAML table.

    Returns:
        Parsed YAML mapping.

    Raises:
        ValueError: If the file is not YAML or the objective is not completion time.
    """
    with Path(path).open(encoding="utf-8") as file:
        try:
            data = yaml.safe_load(file)
        except yaml.YAMLError as exc:
            raise ValueError(f"invalid thresholds YAML: {path}") from exc

    if not isinstance(data, dict) or data.get("objective") != "completion_time":
        raise ValueError("thresholds objective must be completion_time")
    return data


def _threshold_lists(data: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], list[Any], list[Any]]:
    """Return the transfer, recompute, grid, and batch sections.

    Args:
        data: Parsed thresholds document.

    Returns:
        Transfer mapping, recompute mapping, miss-time grid, and batch rows.

    Raises:
        ValueError: If a section is missing or has the wrong shape.
    """
    transfer = data["transfer"]
    recompute = data["recompute"]
    if not isinstance(transfer, dict) or not isinstance(recompute, dict):
        raise ValueError("transfer and recompute must be mappings")

    grid_values = data["t_miss_grid_s"]
    batch_rows = data["by_b"]
    if not isinstance(grid_values, list):
        raise ValueError("t_miss_grid_s must be a sequence")
    if not isinstance(batch_rows, list) or any(not isinstance(row, dict) for row in batch_rows):
        raise ValueError("by_b must be a sequence of mappings")
    if any(not isinstance(row["l_star_tokens"], list) for row in batch_rows):
        raise ValueError("l_star_tokens must be a sequence")

    return transfer, recompute, grid_values, batch_rows


def _build_threshold_rows(
    data: dict[str, Any],
    transfer: dict[str, Any],
    recompute: dict[str, Any],
    grid_values: list[Any],
    batch_rows: list[Any],
) -> tuple[int, float, float, int, float, float, tuple[float, ...], tuple[_BatchRow, ...]]:
    """Build numeric fields and batch rows from validated sections.

    Args:
        data: Parsed thresholds document.
        transfer: Transfer-cost section.
        recompute: Recompute-cost section.
        grid_values: Published miss-time grid.
        batch_rows: Published rows keyed by decode batch size.

    Returns:
        Token cutoff, transfer constants, recompute rates, grid, and batch rows.

    Raises:
        ValueError: If a numeric field is invalid or bandwidth is zero.
    """
    theta_r_tokens = _count(transfer["theta_r_tokens"], "theta_r_tokens")
    tau_x_s = _number(transfer["tau_x_s"], "tau_x_s")
    bandwidth = _number(transfer["b_x_bytes_per_s"], "b_x_bytes_per_s")
    if bandwidth == 0:
        raise ValueError("b_x_bytes_per_s must be positive")
    kappa = _number(transfer["kappa_bytes_per_token"], "kappa_bytes_per_token")

    x_eval_tokens = _count(data["x_eval_tokens"], "x_eval_tokens")
    t_rc0 = _number(recompute["t_rc0_s_per_token"], "t_rc0_s_per_token")
    t_rc1 = _number(recompute["t_rc1_s_per_token_per_context_token"], "t_rc1_s_per_token_per_context_token")
    grid = tuple(_number(t, "t_miss_grid_s") for t in grid_values)

    rows = tuple(
        _BatchRow(
            b=_count(row["b"], "b"),
            l_star_tokens=tuple(_number(n, "l_star_tokens", allow_inf=True) for n in row["l_star_tokens"]),
            c_w_x=_number(row["c_w_x"], "c_w_x"),
            c_w_rc=_number(row["c_w_rc"], "c_w_rc"),
        )
        for row in batch_rows
    )

    t_x_s_per_token = _number(kappa / bandwidth, "transfer seconds per token")
    return theta_r_tokens, tau_x_s, t_x_s_per_token, x_eval_tokens, t_rc0, t_rc1, grid, rows


def _validate_threshold_grid(
    batch_sizes: tuple[int, ...], grid: tuple[float, ...], rows: tuple[_BatchRow, ...]
) -> None:
    """Check that batch sizes and threshold rows follow the published grid.

    Args:
        batch_sizes: Decode batch sizes in row order.
        grid: Miss-time grid in seconds.
        rows: Batch rows aligned with ``grid``.

    Raises:
        ValueError: If an axis does not start at zero or a row is misaligned.
    """
    _ordered(batch_sizes, "by_b batch sizes")
    if batch_sizes[0] != 0:
        raise ValueError("by_b must start at b=0 so the table defines idle routing")
    _ordered(grid, "t_miss_grid_s")
    if grid[0] != 0:
        raise ValueError("t_miss_grid_s must start at zero")

    for row in rows:
        if len(row.l_star_tokens) != len(grid):
            raise ValueError(f"l_star_tokens at b={row.b} must match t_miss_grid_s")
        if any(lo > hi for lo, hi in zip(row.l_star_tokens, row.l_star_tokens[1:], strict=False)):
            raise ValueError(f"l_star_tokens at b={row.b} must be nondecreasing")


@dataclass(frozen=True)
class CostModel:
    """Evaluate the completion-time model using an immutable published table.

    Attributes:
        batch_sizes: Decode batch sizes in increasing order.
        theta_r_tokens: Minimum number of covered tokens needed for a pull.
    """

    batch_sizes: tuple[int, ...]
    theta_r_tokens: int

    _tau_x_s: float
    _t_x_s_per_token: float
    _x_eval_tokens: int
    _t_rc0_s_per_token: float
    _t_rc1_s_per_token_per_context_token: float
    _t_miss_grid_s: tuple[float, ...]
    _rows: tuple[_BatchRow, ...]

    @classmethod
    def load(cls, path: str | Path) -> CostModel:
        """Load and validate a completion-time thresholds file.

        Args:
            path: Path to the published YAML table.

        Returns:
            Model with ordered grids and one threshold per time point in each batch row.

        Raises:
            ValueError: If the objective is not ``completion_time``, the rows do
                        not start at b = 0, or the table is otherwise invalid.
        """
        data = _read_threshold_document(path)
        try:
            transfer, recompute, grid_values, batch_rows = _threshold_lists(data)
            theta_r_tokens, tau_x_s, t_x_s_per_token, x_eval_tokens, t_rc0, t_rc1, grid, rows = _build_threshold_rows(
                data, transfer, recompute, grid_values, batch_rows
            )
        except (KeyError, TypeError) as exc:
            raise ValueError(f"invalid thresholds table in {path}: {exc}") from exc

        batch_sizes = tuple(row.b for row in rows)
        _validate_threshold_grid(batch_sizes, grid, rows)
        return cls(batch_sizes, theta_r_tokens, tau_x_s, t_x_s_per_token, x_eval_tokens, t_rc0, t_rc1, grid, rows)

    def _recompute_s(self, recompute_tokens: int, prefix_tokens: int) -> float:
        # Integrate the per-token fit over the recomputed suffix, which ends
        # at the prefix and starts recompute_tokens before it.
        """Recompute s.

        Args:
            recompute_tokens: Recompute tokens.
            prefix_tokens: Prefix tokens.

        Returns:
            Result of recompute s.
        """
        context_tokens = prefix_tokens - recompute_tokens / 2
        return recompute_tokens * (self._t_rc0_s_per_token + self._t_rc1_s_per_token_per_context_token * context_tokens)

    def _prefix_times(self, m_h: int, m_r: int, mode: str = "pull") -> tuple[float, float]:
        """Prefix times.

        Args:
            m_h: M h.
            m_r: M r.
            mode: Warm-up mode.

        Returns:
            Result of prefix times.

        Raises:
            ValueError: If the operation fails.
        """
        if type(m_h) is not int or type(m_r) is not int or m_h < 0 or m_r < 0:
            raise ValueError("missing token counts must be nonnegative integers")
        if mode not in ("pull", "recompute"):
            raise ValueError("mode must be pull or recompute")

        # The table assumes the reference prefix; a longer missing span implies a longer prefix.
        prefix_tokens = max(self._x_eval_tokens, m_h + m_r)

        # A pull pays a fixed transfer cost; below the worker cutoff, all missing tokens are recomputed.
        if effective_stage_mode(mode, m_h, self.theta_r_tokens) == "recompute":
            return 0.0, self._recompute_s(m_h + m_r, prefix_tokens)
        return self._tau_x_s + m_h * self._t_x_s_per_token, self._recompute_s(m_r, prefix_tokens)

    def final_thresholds(self, b: float, m_h: int, m_r: int) -> tuple[int | float, int | float]:
        """Return the staged and critical-path thresholds in tokens.

        Args:
            b: Decode batch size, clamped to the published range.
            m_h: Nonnegative count of missing tokens covered by the handle.
            m_r: Nonnegative count of missing tokens not covered by the handle.

        Returns:
            ``(L*_0, L*)`` rounded up to whole tokens, or infinity if offload never pays.
            Missing-prefix times past the table use its final column.
        """
        t_miss_s = sum(self._prefix_times(m_h, m_r))

        b_lo, b_hi, b_fraction = _bracket(self.batch_sizes, _number(b, "b"))
        t_lo, t_hi, t_fraction = _bracket(self._t_miss_grid_s, t_miss_s)
        left, right = self._rows[b_lo].l_star_tokens, self._rows[b_hi].l_star_tokens

        staged = _lerp(left[0], right[0], b_fraction)
        exposed = _lerp(
            _lerp(left[t_lo], left[t_hi], t_fraction),
            _lerp(right[t_lo], right[t_hi], t_fraction),
            b_fraction,
        )

        return (
            staged if math.isinf(staged) else math.ceil(staged),
            exposed if math.isinf(exposed) else math.ceil(exposed),
        )

    def staging_cost(self, b: float, m_h: int, m_r: int, mode: str = "pull") -> tuple[float, float]:
        """Return the warm-up time and waste cost in seconds.

        Args:
            b: Decode batch size, clamped to the published range.
            m_h: Nonnegative count of missing tokens covered by the handle.
            m_r: Nonnegative count of missing tokens not covered by the handle.
            mode: Warm-up method, either ``pull`` or ``recompute``.

        Returns:
            ``(t_stage_s, c_waste_s)`` using the table's interpolated waste coefficients.
        """
        t_x_s, t_rc_s = self._prefix_times(m_h, m_r, mode)
        lo, hi, fraction = _bracket(self.batch_sizes, _number(b, "b"))
        left, right = self._rows[lo], self._rows[hi]

        c_w_x = _lerp(left.c_w_x, right.c_w_x, fraction)
        c_w_rc = _lerp(left.c_w_rc, right.c_w_rc, fraction)
        return t_x_s + t_rc_s, c_w_x * t_x_s + c_w_rc * t_rc_s

    def full_wait_bound(self, m_h: int, m_r: int, c_waste_s: float) -> tuple[float, float]:
        """Return the maximum possible gain and its break-even probability.

        If the wait hides the entire warm-up, the gain is the reactive
        missing-prefix time, even when staging uses a different mode.
        With no gain, staging cannot pay at any probability.

        Args:
            m_h: Missing tokens covered by the handle.
            m_r: Missing tokens not covered by the handle.
            c_waste_s: Waste cost from ``staging_cost`` for the chosen warm-up.

        Returns:
            ``(t_miss_s, p_threshold)``; staging needs ``p_long > p_threshold``.
        """
        t_miss_s = sum(self._prefix_times(m_h, m_r))
        p_threshold = c_waste_s / (c_waste_s + t_miss_s) if t_miss_s > 0 else 1.0
        return t_miss_s, p_threshold

    def should_stage(self, inputs: StageInputs) -> tuple[bool, Reason]:
        """Decide whether expected savings during the wait exceed staging waste.

        Args:
            inputs: Batch, missing counts, long probability and empirical waits.

        Returns:
            The decision and its policy reason code.

        Raises:
            ValueError: If any input is outside its supported range.
        """
        t_stage_s, c_waste_s = self.staging_cost(inputs.b, inputs.m_h, inputs.m_r, inputs.mode)
        p_long = _number(inputs.p_long, "p_long")
        if p_long > 1:
            raise ValueError("p_long must be at most one")
        t_pred_s = _number(inputs.t_pred_s, "t_pred_s")
        waits_s = tuple(_number(wait_s, "waits_s") for wait_s in inputs.waits_s)

        if inputs.m_h + inputs.m_r == 0:
            return False, Reason.M_ZERO
        if not waits_s:
            return False, Reason.COLD_START
        if math.isinf(self.final_thresholds(inputs.b, 0, 0)[0]):
            return False, Reason.BELOW_THRESHOLD

        # The append length is not known yet. Estimate gain against an
        # unstaged offload, counting only warm-up time hidden by the tool wait.
        t_miss_s, p_threshold = self.full_wait_bound(inputs.m_h, inputs.m_r, c_waste_s)
        hidden_s = fmean(min(t_stage_s, max(0.0, wait_s - t_pred_s)) for wait_s in waits_s)
        gain_s = hidden_s - (t_stage_s - t_miss_s)

        # Staging pays when p_long * gain exceeds (1 - p_long) * waste.
        if p_long <= p_threshold:
            return False, Reason.BELOW_THRESHOLD
        if gain_s <= 0 or p_long <= c_waste_s / (c_waste_s + gain_s):
            return False, Reason.WAIT_TOO_SHORT
        return True, Reason.STAGED
