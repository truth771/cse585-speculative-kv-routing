"""Per-session router state."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator

from common.util import now


@dataclass
class SessionState:
    session_id: str
    created_at: float = field(default_factory=now)
    # Number of completed requests for this session.
    turn_count: int = 0
    # Colocated: the server this session sticks to.
    affinity: str | None = None
    # Latest kv_transfer_params returned by D (its blocks for the session's
    # full context). P passes them back to pull the prefix from D.
    d_kv_params: dict[str, Any] | None = None
    d_kv_params_at: float | None = None
    # Instance holding the newest full KV for this session ("D", "P", a server name).
    kv_holder: str | None = None
    last_route: str | None = None
    last_tool_event: dict[str, Any] | None = None
    # Free-form per-policy state (Step 4-5: staging status, predictions, ...).
    extra: dict[str, Any] = field(default_factory=dict)

    def snapshot(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "turn_count": self.turn_count,
            "affinity": self.affinity,
            "has_d_kv_params": self.d_kv_params is not None,
            "kv_holder": self.kv_holder,
            "last_route": self.last_route,
            "extra": self.extra,
        }


class SessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}

    def get(self, session_id: str) -> SessionState | None:
        return self._sessions.get(session_id)

    def get_or_create(self, session_id: str) -> SessionState:
        s = self._sessions.get(session_id)
        if s is None:
            s = SessionState(session_id)
            self._sessions[session_id] = s
        return s

    def pop(self, session_id: str) -> SessionState | None:
        return self._sessions.pop(session_id, None)

    def __len__(self) -> int:
        return len(self._sessions)

    def __iter__(self) -> Iterator[SessionState]:
        return iter(list(self._sessions.values()))
