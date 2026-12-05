#!/usr/bin/env bash
# Run a reactive load probe or its matched oracle trial from the repository root.
set -euo pipefail

if [[ $# -lt 3 || ( "$1" != reactive && "$1" != oracle ) ]]; then
    echo "Usage: bash bench/reactive_oracle.sh {reactive|oracle} RATE SEED [deploy.run options]" >&2
    exit 2
fi

policy=$1
rate=$2
seed=$3
shift 3
exec "${BENCH_PYTHON:-.venv/bin/python}" -m deploy.run \
    --env runpod --deployment pd --policy "$policy" \
    --sessions data/traces/swebench-verified.jsonl \
    --set cost.thresholds_file=results/measure-first-2026-12-05/model/thresholds_a100.yaml \
    --set replay.mode=open --set "replay.rate=$rate" --set "replay.seed=$seed" \
    --set replay.duration_s=840 --set replay.preroll_s=240 \
    --set 'replay.measurement_window_s=[420,720]' \
    --set replay.num_sessions=null --set replay.allow_repeat=false \
    --set replay.margin_tokens=0 --set replay.latency_scale=1 \
    --set "paths.runs_dir=runs/reactive-oracle/recompute/rate-$rate" "$@" \
    --set vllm.kv_transfer.kv_connector_extra_config.bidirectional_kv_xfer=false \
    --set proxy.inline_d_handles=false --set staging.mode=recompute
