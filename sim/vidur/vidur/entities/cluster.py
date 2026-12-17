"""Hold the workers and links of a simulated deployment."""

from __future__ import annotations

from vidur.config import ClusterConfig
from vidur.entities.kv_link import KvLink
from vidur.execution_time_predictor import RooflineExecutionTimePredictor
from vidur.scheduler.replica_scheduler import ReplicaScheduler


class Cluster:
    """Build one scheduler per worker and one queue per link.

    Create idle workers with empty caches and free links.

    Attributes:
        config: Validated cluster description.
        replicas: Worker schedulers by name, in configuration order.
        links: Links by ``(src, dst)``.

    Args:
        config: Configuration whose model is read.
    """

    def __init__(self, config: ClusterConfig) -> None:
        self.config = config
        self.replicas = {
            replica.name: ReplicaScheduler(replica, RooflineExecutionTimePredictor(config.model, replica.timing))
            for replica in config.replicas
        }
        self.links = {(link.src, link.dst): KvLink(link, config.model.kv_bytes_per_token) for link in config.links}

    def link(self, src: str, dst: str) -> KvLink:
        """Return the link from ``src`` to ``dst``.

        Args:
            src: Source text.
            dst: Dst text.

        Returns:
            The link.

        Raises:
            KeyError: If the configuration has no such link.
        """
        try:
            return self.links[src, dst]
        except KeyError:
            raise KeyError(f"no KV link from {src} to {dst}") from None
