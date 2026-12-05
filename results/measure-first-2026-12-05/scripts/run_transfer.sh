#!/usr/bin/env bash
# Plan 06 step 4 on a 2x A100 SXM pod: setup, gated pre-flight, then timed sweeps.
set -uo pipefail
cd /root/repo
export HF_HOME=/root/hf UV_CACHE_DIR=/root/uv-cache VLLM_CACHE_ROOT=/root/vllm-cache PATH=/root/bin:$PATH
mkdir -p "$HF_HOME" "$UV_CACHE_DIR" "$VLLM_CACHE_ROOT" /root/bin
log() { echo "[calib] $(date -u +%T) $*"; }
log setup
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/root/bin UV_NO_MODIFY_PATH=1 sh
uv sync --group serve --frozen --no-dev > /root/sync.log 2>&1 || { log "FAIL uv sync"; exit 1; }
.venv/bin/python -c '
from huggingface_hub import snapshot_download
from common.config import read_model_pin
m, r = read_model_pin()
snapshot_download(m, revision=r, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
' > /root/model.log 2>&1 || { log "FAIL model download"; exit 1; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PATH="$PWD/.venv/bin:$PATH"
PY=$PWD/.venv/bin/python; OUT=runs/micro/a100
mkdir -p $OUT/preflight
nvidia-smi topo -m > $OUT/preflight/topo.txt 2>&1
link=$(awk '$1=="GPU0"{print $3}' $OUT/preflight/topo.txt); log "GPU0-GPU1 link: $link"
case "$link" in NV*) ;; *) log "FAIL not NVLink"; exit 2 ;; esac
timeout -k 5 180 $PY -m bench.link_probe --out $OUT/preflight/link --repeats 3 > $OUT/preflight/link.log 2>&1
grep -q '"valid": true' $OUT/preflight/link/link_probe.json 2>/dev/null || { log "FAIL link probe"; exit 2; }
log PREFLIGHT_OK
sweep() {
  local limit=$1 name=$2; shift 2
  log "start $name"
  timeout -k 30 "${limit}m" $PY -u -m bench.micro "$@" --env runpod --set paths.hf_home=/root/hf --out $OUT/$name > $OUT/$name.log 2>&1
  log "end $name exit=$?"
  for p in $(ps -eo pid,args | grep -E '[v]llm serve|[V]LLM::EngineCor' | awk '{print $1}'); do kill -9 "$p"; done
  sleep 3
}
sweep 12 transfer transfer --only n_tokens=4096,16384,39936 --repeats 3
sweep 10 transfer_victims transfer --victims --repeats 3
sweep 8 resume_16k_4k resume --only m_h=1024 --only m_r=16384 --only append_tokens=4096 --only b=16 --only route=staged --only stage_mode=recompute --repeats 3
log ALL_DONE
