"""Resume routing and staging cutoffs under ``preserve_reactive_routing``."""

from __future__ import annotations

import pytest

from common.config import REPO_ROOT
from proxy.cost import CostModel
from proxy.policies.base import OracleTruth, ToolEvent, ValidatedRequest, final_route
from proxy.policies.oracle import Oracle
from proxy.records import Reason, StageState
from proxy.session import SessionState, Turn

# L*_0 = 8 tokens; L* = 9 at a 100-token miss and 18 at a 1000-token miss.
COST = CostModel.load(REPO_ROOT / "tests/fixtures/staging_thresholds.yaml")


def _resume(n: int, state: StageState | None, unstaged_miss: tuple[int, int] | None) -> ValidatedRequest:
    # Warm-ups left the whole prefix on P, so the actual miss is zero.
    return ValidatedRequest("resume", n, 0, 0, 0, staging_state=state, unstaged_miss=unstaged_miss)


@pytest.mark.parametrize(("n", "route"), [(17, "D"), (18, "Pstaged>D")])
def test_staged_cutoff_uses_the_miss_without_warm_ups(n: int, route: str) -> None:
    plan = final_route(COST, _resume(n, StageState.READY, (0, 1000)), preserve_reactive_routing=True)
    assert plan.label == route


@pytest.mark.parametrize(("n", "route"), [(17, "D"), (18, "P>D")])
def test_unstaged_cutoff_ignores_coverage_from_earlier_warm_ups(n: int, route: str) -> None:
    plan = final_route(COST, _resume(n, StageState.SKIPPED, (0, 1000)), preserve_reactive_routing=True)
    assert plan.label == route


def test_preserved_routes_match_reactive_and_log_the_applied_cutoff() -> None:
    reactive = final_route(COST, ValidatedRequest("resume", 17, 0, 1000, 0), staging=False)
    staged = final_route(COST, _resume(17, StageState.READY, (0, 1000)), preserve_reactive_routing=True)
    assert reactive.label == staged.label == "D"
    assert staged.thresholds == (8, 18)


def test_without_preserving_the_actual_miss_sets_every_cutoff() -> None:
    assert final_route(COST, _resume(8, StageState.READY, (0, 1000))).label == "Pstaged>D"
    assert final_route(COST, _resume(8, StageState.SKIPPED, (0, 1000))).label == "P>D"


def test_staging_decision_uses_the_miss_without_warm_ups() -> None:
    event = ToolEvent(("bash",), 0, 0, 0, "recompute", OracleTruth(17, 60.0), unstaged_miss=(0, 1000))
    decision = Oracle(COST, preserve_reactive_routing=True).decide_staging(event)
    assert decision.reason == Reason.BELOW_THRESHOLD and decision.l_star_0 == 18


def test_session_separates_warm_up_coverage_from_prefill_coverage() -> None:
    prefix = list(range(1000))
    session = SessionState("s", "qwen", None, Turn(0), decode_worker="D", prefix=prefix)
    session.record_warmed_prefix(prefix, session.cache_epoch)

    assert session.missing(0.0, 60.0) == (0, 0)
    assert session.missing(0.0, 60.0, warmups=False) == (0, 1000)
