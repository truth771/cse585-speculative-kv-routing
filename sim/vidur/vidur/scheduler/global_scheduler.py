"""Define the controller that places requests on workers and reacts to them.

Upstream Vidur's global scheduler assigns pre-generated requests to replicas.
Here the controller decides when each request exists, which may depend on
earlier outputs, and receives a callback for every engine milestone. Each
callback returns follow-up events, such as the next phase of a disaggregated
request or a client action after a delay.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from vidur.entities.request import Request

if TYPE_CHECKING:
    from vidur.events.base_event import BaseEvent


class BaseGlobalScheduler(ABC):
    """Receive engine milestones for the requests a controller submitted."""

    @abstractmethod
    def on_first_token(self, request: Request, time: float) -> list[BaseEvent]:
        """React to a request's first output token.

        Args:
            request: Request used by this function.
            time: Time as a number.

        Returns:
            Nothing.
        """

    @abstractmethod
    def on_request_finished(self, request: Request, time: float) -> list[BaseEvent]:
        """React to a request's last output token; called after ``on_first_token`` for one-token requests.

        Args:
            request: Request used by this function.
            time: Time as a number.

        Returns:
            Nothing.
        """
