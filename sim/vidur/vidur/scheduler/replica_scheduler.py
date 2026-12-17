"""Schedule one worker's iterations as vLLM v1 does with chunked prefill.

Each iteration has a token budget. The scheduler first gives running requests
their next tokens in admission order: one for decode, up to the remaining
budget for a prompt. If a running request cannot get KV blocks, the scheduler
preempts a running request and frees its blocks into the prefix cache. When no
preemption happened, it then admits waiting requests in policy order until the
budget, the sequence limit or the blocks run out. A running request keeps its
place even when a waiting request has a higher priority.

Requests that import KV are admitted without using the budget: they reserve
blocks for the part of the prompt not cached locally and wait for the
transfer. Once it ends they recompute the last prompt token, which samples
their first output token. Requests that export KV keep their blocks after
finishing until the consumer's transfer ends.

Upstream Vidur's Sarathi scheduler is the starting point. The vLLM v1 rules
replace its preemption, admission and memory accounting.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from vidur.config import ReplicaConfig, SchedulingPolicy
from vidur.entities.batch import Batch, BatchItem
from vidur.entities.request import Request, RequestState
from vidur.execution_time_predictor import BaseExecutionTimePredictor
from vidur.scheduler.kv_cache_manager import KvCacheManager


@dataclass
class StepPlan:
    """Hold the result of one scheduling pass.

    Attributes:
        batch: Iteration to run, if any request has tokens to compute.
        duration_s: Predicted iteration time; zero without a batch.
        imports: Requests that reserved blocks and now wait for a KV transfer, with the tokens to move.
    """

    batch: Batch | None = None
    duration_s: float = 0.0
    imports: list[tuple[Request, int]] = field(default_factory=list)


@dataclass
class StepOutcome:
    """Report what an iteration produced.

    Attributes:
        first_tokens: Requests that sampled their first output token.
        finished: Requests that sampled their last output token.
    """

    first_tokens: list[Request] = field(default_factory=list)
    finished: list[Request] = field(default_factory=list)


class ReplicaScheduler:
    """Own one worker's queues, KV blocks and iteration timing.

    Create an idle worker with an empty cache.

    Args:
        config: Configuration whose number blocks is read.
        predictor: Predictor used by this function.
    """

    def __init__(self, config: ReplicaConfig, predictor: BaseExecutionTimePredictor) -> None:
        self.config = config
        self.kv = KvCacheManager(config.num_blocks, config.block_size)
        self._predictor = predictor

        self._waiting: list[Request] = []
        self._running: list[Request] = []
        self._importing: set[int] = set()
        self._exporting: dict[int, Request] = {}
        self._current: Batch | None = None
        self.num_preemptions = 0

    @property
    def name(self) -> str:
        """Return the worker name."""
        return self.config.name

    @property
    def is_busy(self) -> bool:
        """Return whether an iteration is in progress."""
        return self._current is not None

    @property
    def num_running(self) -> int:
        """Return running requests, as ``vllm:num_requests_running`` counts them."""
        return len(self._running)

    @property
    def num_waiting(self) -> int:
        """Return waiting requests, including those waiting for KV, as ``vllm:num_requests_waiting`` counts them."""
        return len(self._waiting) + len(self._importing)

    def submit(self, request: Request, time: float) -> None:
        """Queue a new request on this worker; a request aborted before it arrived is dropped.

        Args:
            request: Request whose state is read.
            time: Time as a number.

        Raises:
            ValueError: Was already submitted.
        """
        if request.state == RequestState.ABORTED and request.replica is None:
            return
        if request.replica is not None:
            raise ValueError(f"{request!r} was already submitted")
        if request.kv_import is not None and request.kv_import.state != RequestState.FINISHED:
            raise ValueError("the import source must have finished its prefill")

        request.replica = self.name
        request.arrived_at = time
        self._enqueue(request)

    def abort(self, request: Request, time: float) -> None:
        """Stop a request and return its blocks; KV computed so far stays cached.

        A request in the running iteration is released when the iteration ends. A request
        not yet submitted, such as one still in flight to the worker, is dropped on arrival.

        Args:
            request: Request whose is done is read.
            time: Time as a number.

        Raises:
            ValueError: Aborting a request during its KV import is not supported.
        """
        if request.is_done:
            return
        if request.replica is None:
            request.state = RequestState.ABORTED
            request.finished_at = time
            return
        if request.replica != self.name:
            return

        if request.state == RequestState.WAITING_FOR_REMOTE_KV:
            raise ValueError("aborting a request during its KV import is not supported")

        if request in self._waiting:
            self._waiting.remove(request)
        if request in self._running:
            self._running.remove(request)

        request.state = RequestState.ABORTED
        request.finished_at = time
        if not self._in_current_batch(request):
            self._release(request)

    def schedule(self, time: float) -> StepPlan:
        """Form the next iteration if the worker is idle.

        Args:
            time: Current time, which becomes the iteration start.

        Returns:
            The iteration and the KV imports started by this pass.
        """
        plan = StepPlan()
        if self._current is not None:
            return plan

        budget = self.config.max_num_batched_tokens
        items: list[BatchItem] = []
        preempted = self._schedule_running(items, budget)
        budget -= sum(item.num_tokens for item in items)
        if not preempted:
            self._admit_waiting(items, budget, plan.imports)

        if items:
            plan.batch = Batch(self.name, items, time)
            plan.duration_s = self._predictor.batch_time_s(plan.batch)
            self._current = plan.batch
        return plan

    def on_batch_end(self, batch: Batch, time: float) -> StepOutcome:
        """Apply an iteration's results and release requests that finished or were aborted.

        Args:
            batch: Batch used by this function.
            time: Time passed to on computed.

        Returns:
            The outcome.

        Raises:
            ValueError: Batch is not the running iteration.
        """
        if batch is not self._current:
            raise ValueError("batch is not the running iteration")
        self._current = None

        outcome = StepOutcome()
        for item in batch.items:
            request = item.request
            if request.state == RequestState.ABORTED:
                request.num_computed_tokens += item.num_tokens
                self._release(request)
                continue

            if not request.on_computed(item.num_tokens, time):
                continue
            if request.num_output_tokens == 1:
                outcome.first_tokens.append(request)
            if not request.wants_more_tokens:
                self._finish(request, time)
                outcome.finished.append(request)
        return outcome

    def on_kv_received(self, request: Request) -> None:
        """Make an importing request runnable once its KV has arrived.

        Args:
            request: Request whose identifier is read.

        Raises:
            ValueError: The value is not waiting for KV on.
        """
        if request.id not in self._importing:
            raise ValueError(f"{request!r} is not waiting for KV on {self.name}")
        self._importing.remove(request.id)

        request.kv_received = True
        request.num_computed_tokens = request.prompt_tokens - 1
        request.state = RequestState.WAITING
        self._enqueue(request)

    def release_export(self, request: Request) -> None:
        """Return the blocks of a finished request once its KV has been read.

        Args:
            request: Request whose identifier is read.

        Raises:
            ValueError: The value is not exporting KV on.
        """
        if self._exporting.pop(request.id, None) is None:
            raise ValueError(f"{request!r} is not exporting KV on {self.name}")
        self.kv.release(request.id, request.cache_key, request.num_computed_tokens)

    def _schedule_running(self, items: list[BatchItem], budget: int) -> bool:
        """Schedule the running.

        Args:
            items: Items walked one item at a time.
            budget: Budget as a number.

        Returns:
            The preempted.
        """
        preempted = False
        index = 0
        while index < len(self._running) and budget > 0:
            request = self._running[index]
            num_tokens = min(request.num_remaining_tokens, budget)

            scheduled = True
            while not self.kv.allocate(request.id, request.num_computed_tokens + num_tokens):
                victim = self._preemption_victim()
                victim_index = self._running.index(victim)
                self._preempt(victim)
                preempted = True
                if victim is request:
                    scheduled = False

                    break

                # A victim scheduled earlier in this pass gives back its tokens.
                for item in items:
                    if item.request is victim:
                        items.remove(item)
                        budget += item.num_tokens
                        break
                if victim_index < index:
                    index -= 1

            if scheduled:
                items.append(BatchItem(request, num_tokens, request.num_computed_tokens))
                budget -= num_tokens
                index += 1
        return preempted

    def _admit_waiting(self, items: list[BatchItem], budget: int, imports: list[tuple[Request, int]]) -> None:
        """Compute the admit waiting.

        Args:
            items: Items whose append is read.
            budget: Budget as a number.
            imports: Imports whose append is read.
        """
        while self._waiting and budget > 0 and len(self._running) < self.config.max_num_seqs:
            request = self._waiting[0]
            pending_import = request.kv_import is not None and not request.kv_received

            # A request that holds no blocks starts from its cached prefix.
            acquired = not self.kv.holds(request.id)
            if acquired:
                hit = self.kv.prefix_hit_tokens(request.cache_key, request.prompt_tokens)
                self.kv.acquire_prefix(request.id, request.cache_key, hit)
                request.num_computed_tokens = hit

            if pending_import:
                target = request.prompt_tokens
            else:
                target = request.num_computed_tokens + min(request.num_remaining_tokens, budget)

            if not self.kv.allocate(request.id, target):
                if acquired:
                    self._release(request)
                    request.num_computed_tokens = 0
                return

            self._waiting.pop(0)
            if request.num_cached_tokens is None:
                request.num_cached_tokens = request.num_computed_tokens

            if pending_import:
                request.state = RequestState.WAITING_FOR_REMOTE_KV
                self._importing.add(request.id)
                imports.append((request, request.prompt_tokens - request.num_computed_tokens))
                continue

            num_tokens = target - request.num_computed_tokens
            request.state = RequestState.RUNNING
            self._running.append(request)
            items.append(BatchItem(request, num_tokens, request.num_computed_tokens))
            budget -= num_tokens

    def _preemption_victim(self) -> Request:
        """Compute the preemption victim.

        Returns:
            The preemption victim.
        """
        if self.config.scheduling_policy == SchedulingPolicy.PRIORITY:
            return max(self._running, key=lambda r: (r.priority, r.arrived_at, r.id))
        return self._running[-1]

    def _preempt(self, request: Request) -> None:
        """Stop a running request and return it to the waiting queue.

        Args:
            request: Request whose identifier is read.
        """
        self._running.remove(request)
        self.kv.release(request.id, request.cache_key, request.num_computed_tokens)
        request.num_computed_tokens = 0
        request.state = RequestState.WAITING
        request.num_preemptions += 1
        self.num_preemptions += 1
        self._enqueue(request)

    def _finish(self, request: Request, time: float) -> None:
        """Mark a request finished and release its cache unless an export is pending.

        Args:
            request: Request whose state is read.
            time: Time as a number.
        """
        self._running.remove(request)
        request.state = RequestState.FINISHED
        request.finished_at = time
        if request.kv_export:
            self._exporting[request.id] = request
        else:
            self.kv.release(request.id, request.cache_key, request.num_computed_tokens)

    def _release(self, request: Request) -> None:
        """Release the KV blocks held by a request.

        Args:
            request: Request whose identifier is read.
        """
        self.kv.release(request.id, request.cache_key, request.num_computed_tokens)

    def _in_current_batch(self, request: Request) -> bool:
        """Return whether the request is already in the batch being built.

        Args:
            request: Request to look for in the current batch.

        Returns:
            Whether the current batch contains the request.
        """
        return self._current is not None and any(item.request is request for item in self._current.items)

    def _enqueue(self, request: Request) -> None:
        """Insert a request into the waiting queue in scheduler order.

        FCFS keeps arrival order, and a preempted request returns to the front.
        Priority order uses priority, then arrival.

        Args:
            request: Request to place in the waiting queue.
        """

        def key(r: Request) -> tuple[int, float, int]:
            """Compute the key.

            Args:
                r: R whose priority is read.

            Returns:
                The priority, the r arrived at, and the r id.
            """
            priority = r.priority if self.config.scheduling_policy == SchedulingPolicy.PRIORITY else 0
            return priority, r.arrived_at, r.id

        index = len(self._waiting)
        while index > 0 and key(self._waiting[index - 1]) > key(request):
            index -= 1
        self._waiting.insert(index, request)
