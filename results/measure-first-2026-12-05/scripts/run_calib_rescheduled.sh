#!/usr/bin/env bash
# Rescheduled sweeps after the 5-repeat resume pace proved too slow.
set -uo pipefail
cd /root/repo
export HF_HOME=/root/hf UV_CACHE_DIR=/root/uv-cache VLLM_CACHE_ROOT=/root/vllm-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PATH="$PWD/.venv/bin:/root/bin:$PATH"
PY=$PWD/.venv/bin/python; OUT=runs/micro/a100
log() { echo "[calib] $(date -u +%T) $*"; }
sweep() {
  local limit=$1 name=$2; shift 2
  log "start $name"
  timeout -k 30 "${limit}m" $PY -u -m bench.micro "$@" --env runpod --set paths.hf_home=/root/hf --out $OUT/$name > $OUT/$name.log 2>&1
  log "end $name exit=$?"
  for p in $(ps -eo pid,args | grep -E '[v]llm serve|[V]LLM::EngineCor' | awk '{print $1}'); do kill -9 "$p"; done
  sleep 3
}
sweep 24 resume_recompute resume --only m_h=1024 --only append_tokens=1024,4096 --only b=16 \
  --only route=inline,pull_on_return,staged --only stage_mode=null,recompute --repeats 3
sweep 8 prefill prefill
sweep 8 transfer transfer
sweep 8 interference interference --only b=16 --only append_tokens=4096,8192,16384 --only fit=false --repeats 3
log ALL_DONE
