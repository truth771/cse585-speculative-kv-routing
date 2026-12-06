#!/usr/bin/env bash
# Run one handle-free P/D policy trial at fixed concurrency from the repository root.
#
# Arrivals come far faster than sessions finish, and replay.max_in_flight holds the number of sessions in flight,
# so load reaches its target at the start instead of building over a session lifetime.
# BENCH_ENV selects the deployment overlay (default vastai). BENCH_SESSIONS and BENCH_THRESHOLDS override the
# Copilot trace and the routing table.
set -euo pipefail

if [[ $# -lt 3 || ( "$1" != upstream_offload && "$1" != reactive && "$1" != oracle && "$1" != predictive ) ]]; then
    echo "Usage: bash bench/reactive_oracle.sh {upstream_offload|reactive|oracle|predictive} CONCURRENCY SEED [deploy.run options]" >&2
    exit 2
fi

policy=$1
concurrency=$2
seed=$3
shift 3

env_name=${BENCH_ENV:-vastai}
sessions=${BENCH_SESSIONS:-data/traces/copilot-2026-06-02.jsonl}
thresholds=${BENCH_THRESHOLDS:-results/measure-first-2026-12-05/model/thresholds_a100.yaml}

exec "${BENCH_PYTHON:-.venv/bin/python}" -m deploy.run \
    --env "$env_name" --deployment pd --policy "$policy" \
    --sessions "$sessions" \
    --set "cost.thresholds_file=$thresholds" \
    --set replay.mode=open --set replay.rate=1.0 --set "replay.max_in_flight=$concurrency" \
    --set "replay.seed=$seed" --set replay.duration_s=600 --set replay.preroll_s=0 \
    --set 'replay.measurement_window_s=[180,600]' \
    --set replay.num_sessions=null --set replay.allow_repeat=false \
    --set replay.margin_tokens=0 --set replay.latency_scale=1 \
    --set staging.p_inflight_cap=4 \
    --set "paths.runs_dir=runs/reactive-oracle/copilot/$env_name-c$concurrency" "$@" \
    --set vllm.kv_transfer.kv_connector_extra_config.bidirectional_kv_xfer=false \
    --set proxy.inline_d_handles=false --set staging.mode=recompute
