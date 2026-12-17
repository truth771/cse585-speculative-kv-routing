"""Define the iteration-time interface used by replica schedulers."""

from __future__ import annotations

from abc import ABC, abstractmethod

from vidur.entities.batch import Batch


class BaseExecutionTimePredictor(ABC):
    """Map a scheduled batch to its iteration time."""

    @abstractmethod
    def batch_time_s(self, batch: Batch) -> float:
        """Return the iteration time of a batch in seconds, including fixed per-iteration costs.

        Args:
            batch: Batch used by this function.

        Returns:
            Nothing.
        """
