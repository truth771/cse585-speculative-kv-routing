"""Tests for the vendored Vidur engine and prefill-decode handoff."""

import math

import pytest
from vidur import (
    BaseEvent,
    BaseGlobalScheduler,
    Cluster,
    ClusterConfig,
    LinkConfig,
    ModelConfig,
    ReplicaConfig,
    Request,
    RequestArrivalEvent,
    RequestState,
    RooflineConfig,
    SchedulingPolicy,
    Simulator,
)
from vidur.entities import Batch, BatchItem
from vidur.execution_time_predictor import RooflineExecutionTimePredictor
from vidur.scheduler import KvCacheManager

from analysis.model import cost

MODEL = ModelConfig(parameters=1_000_000, layers=2, query_heads=4, kv_heads=2, head_dim=8)
# A fixed 10 ms step makes event times easy to predict.
FLAT = RooflineConfig(peak_flops_per_s=1e30, memory_bytes_per_s=1e30, eta=1.0, overhead_s=0.01)


def replica(name="W", blocks=64, budget=64, policy=SchedulingPolicy.FCFS) -> ReplicaConfig:
    return ReplicaConfig(name, blocks, 16, budget, FLAT, scheduling_policy=policy)


class Recorder(BaseGlobalScheduler):
    """Record first-token and completion times without scheduling work."""

    def __init__(self) -> None:
        self.first: list[tuple[int, float]] = []
        self.finished: list[tuple[int, float]] = []

    def on_first_token(self, request: Request, time: float) -> list[BaseEvent]:
        """Store the first-token time and schedule nothing."""
        self.first.append((request.id, time))
        return []

    def on_request_finished(self, request: Request, time: float) -> list[BaseEvent]:
        """Store the completion time and schedule nothing."""
        self.finished.append((request.id, time))
        return []


def simulate(config: ClusterConfig, *arrivals: tuple[float, str, Request]) -> tuple[Simulator, Recorder]:
    recorder = Recorder()
    sim = Simulator(Cluster(config), recorder)
    sim.add_events(RequestArrivalEvent(t, name, request) for t, name, request in arrivals)
    sim.run()
    return sim, recorder


# KV cache manager


def test_prefix_hit_leaves_the_last_prompt_token_to_compute():
    kv = KvCacheManager(8, 16)
    assert kv.allocate(1, 48)
    kv.release(1, "s", 48)

    assert kv.cached_tokens("s") == 48
    assert kv.prefix_hit_tokens("s", 48) == 32
    assert kv.prefix_hit_tokens("s", 49) == 48
    assert kv.prefix_hit_tokens("other", 100) == 0


def test_release_caches_only_full_computed_blocks_and_usage_counts_held_blocks():
    kv = KvCacheManager(10, 16)
    assert kv.allocate(1, 40)
    assert kv.usage == pytest.approx(0.3)

    kv.release(1, "s", 40)
    assert kv.num_cached_blocks == 2
    assert kv.num_empty_blocks == 8
    assert kv.usage == 0


def test_allocation_evicts_the_least_recently_released_prefix_first():
    kv = KvCacheManager(6, 16)
    for request_id, key in ((1, "old"), (2, "new")):
        assert kv.allocate(request_id, 48)
        kv.release(request_id, key, 48)

    assert kv.allocate(3, 32)
    assert kv.cached_tokens("old") == 16
    assert kv.cached_tokens("new") == 48
    assert kv.num_evicted_blocks == 2


def test_failed_allocation_changes_nothing():
    kv = KvCacheManager(4, 16)
    assert kv.allocate(1, 32)
    kv.release(1, "s", 32)

    assert not kv.allocate(2, 80)
    assert kv.cached_tokens("s") == 32
    assert not kv.holds(2)


def test_acquired_prefix_is_held_until_release():
    kv = KvCacheManager(8, 16)
    assert kv.allocate(1, 64)
    kv.release(1, "s", 64)

    kv.acquire_prefix(2, "s", 48)
    assert kv.held_blocks(2) == 3
    assert kv.num_cached_blocks == 0
    assert kv.allocate(2, 70)
    assert kv.held_blocks(2) == 5


# Scheduling


def test_prompt_is_chunked_by_the_token_budget_and_then_decodes():
    request = Request(cache_key="s", prompt_tokens=100, max_tokens=3)
    _, rec = simulate(ClusterConfig(MODEL, (replica(budget=64),)), (0.0, "W", request))

    # Two prefill chunks (64 + 36), then two decode steps.
    assert request.token_times == pytest.approx([0.02, 0.03, 0.04])
    assert rec.first == [(request.id, pytest.approx(0.02))]
    assert request.state == RequestState.FINISHED


def test_running_decodes_are_scheduled_before_a_new_prompt():
    decode = Request(cache_key="a", prompt_tokens=10, max_tokens=4)
    prompt = Request(cache_key="b", prompt_tokens=200, max_tokens=1)
    simulate(ClusterConfig(MODEL, (replica(budget=64),)), (0.0, "W", decode), (0.005, "W", prompt))

    # The decode keeps one token per step while the prompt takes the rest of the budget.
    assert decode.token_times == pytest.approx([0.01, 0.02, 0.03, 0.04])
    assert prompt.token_times == pytest.approx([0.05])


def test_second_turn_reuses_the_cached_prefix():
    first = Request(cache_key="s", prompt_tokens=100, max_tokens=4)
    second = Request(cache_key="s", prompt_tokens=150, max_tokens=1)
    simulate(ClusterConfig(MODEL, (replica(budget=512),)), (0.0, "W", first), (1.0, "W", second))

    # The first request computed 103 tokens; six full blocks are reused.
    assert second.num_cached_tokens == 96
    assert second.token_times == pytest.approx([1.01])


def test_priority_orders_waiting_requests_but_does_not_displace_a_running_one():
    config = ClusterConfig(MODEL, (replica(budget=64, policy=SchedulingPolicy.PRIORITY),))
    warmup = Request(cache_key="w", prompt_tokens=256, max_tokens=1, priority=1)
    low = Request(cache_key="l", prompt_tokens=32, max_tokens=1, priority=1)
    high = Request(cache_key="h", prompt_tokens=32, max_tokens=1, priority=0)
    simulate(config, (0.0, "W", warmup), (0.001, "W", low), (0.001, "W", high))

    # The warm-up keeps the whole budget until its prompt is done.
    assert warmup.token_times == pytest.approx([0.04])
    assert high.token_times == pytest.approx([0.05])
    assert low.token_times == pytest.approx([0.05])
    assert high.num_preemptions == low.num_preemptions == 0


def test_memory_pressure_preempts_the_last_admitted_request_which_resumes_from_its_cache():
    config = ClusterConfig(MODEL, (replica(blocks=6, budget=512),))
    a = Request(cache_key="a", prompt_tokens=47, max_tokens=20)
    b = Request(cache_key="b", prompt_tokens=47, max_tokens=20)
    sim, _ = simulate(config, (0.0, "W", a), (0.0, "W", b))

    assert sim.cluster.replicas["W"].num_preemptions >= 1
    assert b.num_preemptions >= 1 and a.num_preemptions == 0
    assert a.num_output_tokens == b.num_output_tokens == 20
    assert sim.cluster.replicas["W"].kv.num_held_blocks == 0


def test_priority_policy_preempts_the_lowest_priority_request():
    config = ClusterConfig(MODEL, (replica(blocks=6, budget=512, policy=SchedulingPolicy.PRIORITY),))
    low = Request(cache_key="l", prompt_tokens=47, max_tokens=20, priority=1)
    high = Request(cache_key="h", prompt_tokens=47, max_tokens=20, priority=0)
    simulate(config, (0.0, "W", low), (0.0, "W", high))

    assert low.num_preemptions >= 1 and high.num_preemptions == 0


def test_abort_mid_iteration_keeps_the_computed_prefix_cached():
    config = ClusterConfig(MODEL, (replica(budget=64),))
    request = Request(cache_key="s", prompt_tokens=200, max_tokens=1)
    sim = Simulator(Cluster(config), Recorder(), time_limit=0.015)
    sim.add_events([RequestArrivalEvent(0.0, "W", request)])
    sim.run()

    scheduler = sim.cluster.replicas["W"]
    scheduler.abort(request, sim.time)
    assert request.state == RequestState.ABORTED
    assert scheduler.kv.holds(request.id)

    # The second chunk is still running; its blocks are cached when it ends.
    sim.time_limit = math.inf
    sim.run()
    assert scheduler.kv.cached_tokens("s") == 128
    assert not scheduler.kv.holds(request.id)
    assert request.token_times == []


def test_abort_before_arrival_drops_the_request():
    config = ClusterConfig(MODEL, (replica(budget=64),))
    request = Request(cache_key="s", prompt_tokens=200, max_tokens=1)
    sim = Simulator(Cluster(config), Recorder(), time_limit=math.inf)
    sim.add_events([RequestArrivalEvent(1.0, "W", request)])

    scheduler = sim.cluster.replicas["W"]
    scheduler.abort(request, 0.5)
    sim.run()

    assert request.state == RequestState.ABORTED
    assert request.num_computed_tokens == 0
    assert scheduler.kv.cached_tokens("s") == 0


# Disaggregated prefill


def pd_config(overhead_s=0.1, bytes_per_s=None) -> ClusterConfig:
    rate = bytes_per_s or MODEL.kv_bytes_per_token * 1000.0
    return ClusterConfig(
        MODEL,
        (replica("P", budget=512), replica("D", budget=512)),
        (LinkConfig("P", "D", overhead_s, rate),),
    )


class PdController(Recorder):
    """Forward each finished prefill to D as an import."""

    def __init__(self) -> None:
        super().__init__()
        self.decodes: list[Request] = []

    def on_request_finished(self, request: Request, time: float) -> list[BaseEvent]:
        """Record completion and enqueue the decode import after prefill."""
        super().on_request_finished(request, time)
        if request.replica != "P":
            return []
        decode = Request(
            cache_key=request.cache_key, prompt_tokens=request.prompt_tokens, max_tokens=3, kv_import=request
        )
        self.decodes.append(decode)
        return [RequestArrivalEvent(time, "D", decode)]


def run_pd(config: ClusterConfig, *prefills: tuple[float, Request]) -> tuple[Simulator, PdController]:
    controller = PdController()
    sim = Simulator(Cluster(config), controller)
    sim.add_events(RequestArrivalEvent(t, "P", r) for t, r in prefills)
    sim.run()
    return sim, controller


def test_exported_kv_is_held_until_the_transfer_ends_then_decode_recomputes_one_token():
    prefill = Request(cache_key="s", prompt_tokens=100, max_tokens=1, kv_export=True)
    sim, controller = run_pd(pd_config(), (0.0, prefill))
    (decode,) = controller.decodes

    # Prefill ends at 0.01; 100 tokens take 0.1 + 0.1 s on the link; D then runs three steps.
    assert decode.token_times == pytest.approx([0.22, 0.23, 0.24])
    assert decode.num_cached_tokens == 0
    assert sim.cluster.replicas["P"].kv.num_held_blocks == 0
    assert sim.cluster.replicas["P"].kv.cached_tokens("s") == 96
    assert sim.cluster.links["P", "D"].bytes_transferred == 100 * MODEL.kv_bytes_per_token


def test_import_moves_only_tokens_missing_on_the_decoder():
    first = Request(cache_key="s", prompt_tokens=100, max_tokens=1, kv_export=True)
    second = Request(cache_key="s", prompt_tokens=180, max_tokens=1, kv_export=True)
    sim, controller = run_pd(pd_config(), (0.0, first), (1.0, second))

    # D cached 96 tokens of the first decode's 102 computed tokens.
    assert sim.cluster.links["P", "D"].bytes_transferred == (100 + 180 - 96) * MODEL.kv_bytes_per_token
    assert controller.decodes[1].num_cached_tokens == 96


def test_transfers_on_one_link_queue_in_order():
    a = Request(cache_key="a", prompt_tokens=10, max_tokens=1, kv_export=True)
    b = Request(cache_key="b", prompt_tokens=10, max_tokens=1, kv_export=True)
    _, controller = run_pd(pd_config(overhead_s=0.5), (0.0, a), (0.0, b))

    # Both prefills share one 0.01 s step. Each transfer takes 0.5 + 0.01 s and the
    # second waits for the first; D then needs one 0.01 s step for each first token.
    first_tokens = sorted(d.token_times[0] for d in controller.decodes)
    assert first_tokens == pytest.approx([0.53, 1.04])


# Timing


def test_roofline_matches_the_project_cost_model_iteration():
    shape = cost.Model(parameters=1_720_000_000, layers=28, query_heads=16, kv_heads=8, head_dim=128)

    params = cost.Parameters(
        model=shape,
        peak_flops_per_s=312e12,
        memory_bytes_per_s=1.9e12,
        link_bytes_per_s=50e9,
        overhead_s=0.002,
        round_trip_s=0.0,
        budget_tokens=2048,
        context_limit_tokens=40960,
        block_tokens=16,
        recompute_threshold_tokens=64,
        p_capacity_tokens=100_000,
        eta_p=0.6,
    )

    model = ModelConfig(shape.parameters, shape.layers, shape.query_heads, shape.kv_heads, shape.head_dim)
    predictor = RooflineExecutionTimePredictor(model, RooflineConfig(312e12, 1.9e12, 0.6, 0.002))

    request = Request(cache_key="s", prompt_tokens=10_000, max_tokens=1)
    batch = Batch("P", [BatchItem(request, 2048, 6000)], 0.0)
    assert predictor.batch_time_s(batch) == pytest.approx(
        cost.iteration_s(params, cost.Resume(2048, 6000, 0, 0.0), on_prefill=True)
    )


def test_tensor_parallel_group_splits_work_and_adds_two_allreduces_per_layer():
    model = ModelConfig(parameters=8_000_000_000, layers=32, query_heads=32, kv_heads=8, head_dim=128)
    single = RooflineConfig(312e12, 2e12, 0.6, 0.002)
    group = RooflineConfig(
        312e12, 2e12, 0.6, 0.002, tensor_parallel=4, allreduce_bytes_per_s=1e11, allreduce_latency_s=1e-5
    )
    request = Request(cache_key="s", prompt_tokens=10_000, max_tokens=1)
    batch = Batch("P", [BatchItem(request, 2048, 6000)], 0.0)

    work_s = RooflineExecutionTimePredictor(model, single).batch_time_s(batch) - 0.002
    allreduce_s = 2 * 32 * (1e-5 + 2 * 3 / 4 * 2048 * 4096 * 2 / 1e11)
    assert RooflineExecutionTimePredictor(model, group).batch_time_s(batch) == pytest.approx(
        0.002 + work_s / 4 + allreduce_s
    )


def test_experts_count_active_flops_and_touched_weights():
    moe = ModelConfig(
        parameters=30_000,
        layers=2,
        query_heads=4,
        kv_heads=2,
        head_dim=8,
        expert_parameters=24_000,
        experts=8,
        active_experts=2,
    )

    assert moe.active_parameters == 6_000 + 24_000 * 2 / 8
    assert moe.weight_bytes_read(1) == pytest.approx(2 * (6_000 + 24_000 * 2 / 8))
    assert moe.weight_bytes_read(1000) == pytest.approx(2 * 30_000)


def test_fp8_weights_halve_weight_reads_but_not_kv():
    bf16 = ModelConfig(parameters=1_000, layers=2, query_heads=4, kv_heads=2, head_dim=8)
    fp8 = ModelConfig(parameters=1_000, layers=2, query_heads=4, kv_heads=2, head_dim=8, weight_element_bytes=1)
    assert fp8.weight_bytes_read(1) == bf16.weight_bytes_read(1) / 2
    assert fp8.kv_bytes_per_token == bf16.kv_bytes_per_token


def test_attention_runs_at_its_own_peak():
    model = ModelConfig(parameters=1_000_000, layers=2, query_heads=4, kv_heads=2, head_dim=8)
    timing = RooflineConfig(2e12, 1e30, 1.0, 0.0, attention_flops_per_s=1e12)
    request = Request(cache_key="s", prompt_tokens=200, max_tokens=1)
    batch = Batch("W", [BatchItem(request, 100, 50)], 0.0)
    expected = 2 * 1_000_000 * 100 / 2e12 + model.attention_flops_per_pair * 100 * (50 + 50) / 1e12

    assert RooflineExecutionTimePredictor(model, timing).batch_time_s(batch) == pytest.approx(expected)


def test_tensor_parallelism_requires_an_allreduce_rate():
    with pytest.raises(ValueError, match="allreduce_bytes_per_s"):
        RooflineConfig(312e12, 2e12, 0.6, 0.002, tensor_parallel=2)


def test_config_rejects_links_to_unknown_workers():
    with pytest.raises(ValueError, match="unknown workers"):
        ClusterConfig(MODEL, (replica("P"),), (LinkConfig("P", "D", 0.0, 1.0),))
