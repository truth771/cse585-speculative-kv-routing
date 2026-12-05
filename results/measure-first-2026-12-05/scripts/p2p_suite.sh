#!/usr/bin/env bash
# Run peer-copy tests from least to most likely to hang; stop at the first failure.
# Each step's output and a GPU health check are appended to $OUT.
set -u
cd "$(dirname "$0")"
PY=/root/repo/.venv/bin/python
OUT=${OUT:-/workspace/p2p_suite.log}

health() {
  for g in 0 1; do
    CUDA_VISIBLE_DEVICES=$g timeout -k 3 30 $PY -c "import torch; torch.ones(1, device='cuda').sum().item()" >/dev/null 2>&1 \
      || { echo "HEALTH GPU$g FAILED" >> "$OUT"; return 1; }
  done
  echo "HEALTH ok" >> "$OUT"
}

step() {  # step <label> <command...>
  local label=$1; shift
  echo "== $(date -u +%T) $label" >> "$OUT"
  timeout -k 5 60 "$@" >> "$OUT" 2>&1
  local rc=$?
  echo "exit=$rc" >> "$OUT"
  health || exit 1
  [ $rc -eq 0 ] || exit 1
}


{
  echo "== platform"
  nvidia-smi topo -m | sed -n 1,3p
  for m in r w; do echo "-- topo -p2p $m"; nvidia-smi topo -p2p $m | sed -n 1,4p; done
  grep -iE "p2p|peer|RegistryDwords|EnableResizableBar" /proc/driver/nvidia/params 2>/dev/null
  echo "-- cmdline: $(cat /proc/cmdline)"
  ls /sys/kernel/iommu_groups 2>/dev/null | wc -l | sed 's/^/iommu_groups=/'
} >> "$OUT" 2>&1
health || exit 1

step "write, engine GPU0, 0->1" $PY p2p_rw.py 0 0 1 256
step "write, engine GPU1, 1->0" $PY p2p_rw.py 1 1 0 256
step "nixl WRITE GPU1->GPU0" bash nixl_pair.sh WRITE 256
step "read, engine GPU1, 0->1, 4 MB" $PY p2p_rw.py 1 0 1 4
step "read, engine GPU1, 0->1, 256 MB" $PY p2p_rw.py 1 0 1 256
echo "SUITE_DONE" >> "$OUT"
