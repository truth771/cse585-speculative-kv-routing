"""Colocated baseline: N independent servers (no P/D split), each session
sticks to one server so its prefix cache is reused. Equal-GPU comparison for
the disaggregated policies."""

from __future__ import annotations

from router.policies.base import Phase, Policy, PolicyContext, RoutedRequest, RoutePlan
from router.state import SessionState


class ColocatedPolicy(Policy):
    name = "colocated"
    needs_pd = False

    def _pick(self, ctx: PolicyContext) -> str:
        # Fewest active sessions; ties go to the first server in config order.
        names = ctx.instance_names
        counts = {n: 0 for n in names}
        for s in ctx.sessions:
            if s.affinity in counts:
                counts[s.affinity] += 1
        return min(names, key=lambda n: (counts[n], names.index(n)))

    def route(self, session: SessionState | None, req: RoutedRequest, ctx: PolicyContext) -> RoutePlan:
        if session is None:
            target = self._pick(ctx)
            return RoutePlan([Phase(target, "generate")], label=target, info={"anonymous": True})
        if session.affinity is None:
            session.affinity = self._pick(ctx)
        return RoutePlan([Phase(session.affinity, "generate")], label=session.affinity)
