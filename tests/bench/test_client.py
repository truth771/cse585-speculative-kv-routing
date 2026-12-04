from __future__ import annotations

from bench.client import CounterDelta


def test_counter_delta_reads_prompt_sources_by_label() -> None:
    from analysis.metrics import prom_samples

    before = prom_samples('vllm:prompt_tokens_by_source_total{source="local_compute"} 10\n')
    after = prom_samples(
        'vllm:prompt_tokens_by_source_total{engine="0",source="local_compute"} 30\n'
        'vllm:prompt_tokens_by_source_total{engine="0",source="external_kv_transfer"} 4096\n'
    )

    assert CounterDelta(before, after).sources() == {
        "local_compute": 20.0,
        "local_cache_hit": 0.0,
        "external_kv_transfer": 4096.0,
    }
