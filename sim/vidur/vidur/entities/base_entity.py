"""Give each simulated entity a process-wide sequential ID."""

from __future__ import annotations

from itertools import count
from typing import ClassVar


class BaseEntity:
    """Assign IDs from a counter owned by each entity class."""

    _ids: ClassVar[count]

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Give every subclass its own counter.

        Args:
            **kwargs: Extra keyword arguments accepted by this function.
        """
        super().__init_subclass__(**kwargs)
        cls._ids = count()

    @classmethod
    def generate_id(cls) -> int:
        """Return the next ID for this entity class.

        Returns:
            The generate identifier.
        """
        return next(cls._ids)
