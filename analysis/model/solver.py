"""Own the exact sustained-crossing search for offload routing.

The cost model supplies an advantage for each legal positive append. The
solver uses that curve without assuming it is monotone. It performs no I/O
and leaves the representation of unreachable crossings to callers.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from itertools import accumulate
from math import isfinite
from numbers import Real

from analysis.model import cost


def exact_thresholds(
    p: cost.Parameters, b: int, prefix_tokens: int, victim_context_tokens: float, exposures_s: Sequence[float]
) -> list[int | None]:
    """Return the first sustained offload crossing for each exposure.

    The search is exact on the accumulated floating-point cost curve. Scalar
    pricing sums terms in a different order and can differ by roundoff at a tie.

    Args:
        p: Serving point that sets the context and iteration limits.
        b: Nonnegative count of other D decodes, below the iteration budget
            if there is context room for an append.
        prefix_tokens: Nonnegative prefix length in tokens, within the serving context limit.
        victim_context_tokens: Finite nonnegative mean context of the victims in tokens,
            within the serving context limit.
        exposures_s: One-dimensional sequence of finite nonnegative additions
            to ready-offload cost, in objective seconds. Include exposed prefix
            refresh time and any victim delay due to its transfer.

    Returns:
        For each exposure, the smallest positive append length in tokens at
        which offload is no more expensive than inline for all remaining legal
        appends, or ``None`` if there is no such crossing.

    Raises:
        ValueError: If an exposure, context or decode count is outside its
            stated range, or positive inline work cannot fit the iteration budget.
    """
    for exposure_s in exposures_s:
        if (
            not isinstance(exposure_s, Real)
            or isinstance(exposure_s, bool)
            or not isfinite(exposure_s)
            or exposure_s < 0
        ):
            raise ValueError("exposures must be a sequence of finite nonnegative objective seconds")

    advantages = cost.offload_advantages(p, prefix_tokens, b, victim_context_tokens)

    # A threshold must also work past any later chunk boundary.
    suffix_min = list(accumulate(reversed(advantages), min))
    suffix_min.reverse()

    indices = [bisect_left(suffix_min, exposure_s) for exposure_s in exposures_s]
    return [index + 1 if index < len(suffix_min) else None for index in indices]
