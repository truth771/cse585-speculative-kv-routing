"""Account for one worker's KV blocks with prefix caching.

This follows vLLM v1's block pool at the granularity the simulator needs.
Every block is in one of three states:

- held by a running, waiting-for-import or exporting request;
- cached: a full block of a released session prefix, reusable by the next
  request with the same cache key until evicted;
- empty.

Cached prefixes are kept per cache key in release order. Allocation uses
empty blocks first, then evicts cached blocks from the least recently
released prefix, last block first. vLLM frees a request's blocks tail first
into an LRU queue, so it evicts in the same order.

A request that reuses a cached prefix takes ownership of those blocks until
it is released. Sessions are sequential, so a cache key normally has at most
one holder per worker. A second concurrent holder of the same key finds no
cached prefix and computes its prompt from scratch.
"""

from __future__ import annotations

from collections import OrderedDict


def _ceil_div(a: int, b: int) -> int:
    """Compute the ceil div.

    Args:
        a: A as a number.
        b: B as a number.

    Returns:
        The ceil div.
    """
    return -(-a // b)


class KvCacheManager:
    """Allocate, reuse, release and evict a fixed pool of KV blocks.

    Create an empty pool.

    Args:
        num_blocks: Blocks on the worker.
        block_size: Tokens per block.
    """

    def __init__(self, num_blocks: int, block_size: int) -> None:
        self.num_blocks = num_blocks
        self.block_size = block_size

        self._held: dict[int, int] = {}
        self._cached: OrderedDict[str, int] = OrderedDict()
        self._num_held = 0
        self._num_cached = 0
        self.num_evicted_blocks = 0

    @property
    def num_held_blocks(self) -> int:
        """Return blocks held by requests."""
        return self._num_held

    @property
    def num_cached_blocks(self) -> int:
        """Return reusable blocks not held by any request."""
        return self._num_cached

    @property
    def num_empty_blocks(self) -> int:
        """Return blocks with no reusable content."""
        return self.num_blocks - self._num_held - self._num_cached

    @property
    def usage(self) -> float:
        """Return the share of blocks held by requests, as vLLM's ``kv_cache_usage_perc`` reports."""
        return self._num_held / self.num_blocks

    def cached_tokens(self, cache_key: str) -> int:
        """Return the tokens of the cached prefix for a key.

        Args:
            cache_key: Cache key text.

        Returns:
            The scaled value.
        """
        return self._cached.get(cache_key, 0) * self.block_size

    def holds(self, request_id: int) -> bool:
        """Return whether a request owns an allocation, possibly of zero blocks.

        Args:
            request_id: Request identifier as a number.

        Returns:
            Whether request id is in held.
        """
        return request_id in self._held

    def held_blocks(self, request_id: int) -> int:
        """Return the blocks a request holds.

        Args:
            request_id: Request identifier as a number.

        Returns:
            The held blocks.
        """
        return self._held.get(request_id, 0)

    def prefix_hit_tokens(self, cache_key: str, prompt_tokens: int) -> int:
        """Return the reusable prefix of a prompt.

        A hit covers whole cached blocks and leaves at least the last prompt
        token to compute, so the request can sample.

        Args:
            cache_key: Cache key text.
            prompt_tokens: Prompt tokens as a number.

        Returns:
            The scaled value.
        """
        usable_blocks = (prompt_tokens - 1) // self.block_size
        return min(self._cached.get(cache_key, 0), usable_blocks) * self.block_size

    def acquire_prefix(self, request_id: int, cache_key: str, hit_tokens: int) -> None:
        """Move a cached prefix into a request's ownership.

        Cached blocks past the hit can no longer extend this key's prefix and
        become empty.

        Args:
            request_id: Request that will hold the blocks; it must hold none yet.
            cache_key: Prefix-cache namespace.
            hit_tokens: Result of ``prefix_hit_tokens`` for this request.

        Raises:
            ValueError: Request already holds blocks.
        """
        if request_id in self._held:
            raise ValueError(f"request {request_id} already holds blocks")
        cached = self._cached.pop(cache_key, 0)
        hit_blocks = hit_tokens // self.block_size
        if hit_tokens % self.block_size or hit_blocks > cached:
            raise ValueError("hit_tokens must be whole cached blocks")

        self._num_cached -= cached
        self._held[request_id] = hit_blocks
        self._num_held += hit_blocks

    def allocate(self, request_id: int, total_tokens: int) -> bool:
        """Grow a request's blocks to cover ``total_tokens``, evicting cached blocks if needed.

        Args:
            request_id: Request that holds or will hold the blocks.
            total_tokens: Tokens that must have KV slots after this call.

        Returns:
            Whether the blocks were available. On failure nothing changes.
        """
        needed = _ceil_div(total_tokens, self.block_size) - self._held.get(request_id, 0)
        if needed <= 0:
            return True
        if needed > self.num_empty_blocks + self._num_cached:
            return False

        self._evict(needed - self.num_empty_blocks)
        self._held[request_id] = self._held.get(request_id, 0) + needed
        self._num_held += needed
        return True

    def release(self, request_id: int, cache_key: str, computed_tokens: int) -> None:
        """Return a request's blocks, caching the full blocks of its computed prefix.

        A released prefix becomes the most recently used. If the key already
        has a cached prefix, the longer one is kept.

        Args:
            request_id: Request whose blocks are returned; a request without an allocation is ignored.
            cache_key: Prefix-cache namespace.
            computed_tokens: Tokens whose KV the request computed or imported.
        """
        held = self._held.pop(request_id, None)
        if held is None:
            return
        self._num_held -= held

        full_blocks = min(held, computed_tokens // self.block_size)
        if not full_blocks:
            return
        previous = self._cached.pop(cache_key, 0)
        kept = max(previous, full_blocks)
        self._num_cached += kept - previous
        if kept:
            self._cached[cache_key] = kept

    def _evict(self, num_blocks: int) -> None:
        """Drop cached blocks until the requested number are free.

        Args:
            num_blocks: Number blocks as a number.
        """
        while num_blocks > 0:
            key, cached = next(iter(self._cached.items()))
            evicted = min(cached, num_blocks)
            if evicted == cached:
                del self._cached[key]
            else:
                self._cached[key] = cached - evicted

            self._num_cached -= evicted
            self.num_evicted_blocks += evicted
            num_blocks -= evicted
