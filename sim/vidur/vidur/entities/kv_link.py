"""Time KV transfers on one directed link."""

from __future__ import annotations

from vidur.config import LinkConfig


class KvLink:
    """Serve transfers one at a time in arrival order.

    A transfer starts when the link is free, then takes a fixed overhead plus
    its bytes at the configured rate. Durations are known at start, so the link
    tracks only when it next becomes free.

    Bind the link's cost parameters and the model's KV size.

    Args:
        config: Configuration used by this function.
        kv_bytes_per_token: Kv bytes per token as a number.
    """

    def __init__(self, config: LinkConfig, kv_bytes_per_token: int) -> None:
        self.config = config
        self._kv_bytes_per_token = kv_bytes_per_token
        self._free_at = 0.0
        self.bytes_transferred = 0

    def duration_s(self, num_tokens: int) -> float:
        """Return the unqueued time to move ``num_tokens`` tokens of KV.

        Args:
            num_tokens: Number tokens as a number.

        Returns:
            The sum.
        """
        return self.config.overhead_s + num_tokens * self._kv_bytes_per_token / self.config.bytes_per_s

    def start(self, time: float, num_tokens: int) -> float:
        """Queue a transfer and return its end time.

        Args:
            time: Time the consumer requests the transfer.
            num_tokens: Tokens to move; zero still pays the fixed overhead for the notification.

        Returns:
            The time the transfer completes.
        """
        end = max(time, self._free_at) + self.duration_s(num_tokens)
        self._free_at = end
        self.bytes_transferred += num_tokens * self._kv_bytes_per_token
        return end
