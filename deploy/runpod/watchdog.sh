#!/usr/bin/env bash
# In-pod dead-man's switch for RunPod pods.
#
# Stops (or deletes) the current pod when either:
#   1. WATCHDOG_MAX_SECONDS elapses since watchdog start (hard cap), or
#   2. No active lease (/tmp/pod-lease) and no benchmark/serving process is
#      running for WATCHDOG_IDLE_SECONDS consecutively.
#
# Intended to be launched detached (nohup/setsid) at pod boot or by bootstrap.sh
# so that laptop/agent crashes cannot leave a pod billing indefinitely.
set -euo pipefail

MAX_SECONDS="${WATCHDOG_MAX_SECONDS:-14400}"       # 4 hours hard cap
IDLE_SECONDS="${WATCHDOG_IDLE_SECONDS:-900}"      # 15 minutes idle grace
POLL_SECONDS="${WATCHDOG_POLL_SECONDS:-30}"
ACTION="${WATCHDOG_ACTION:-stop}"                 # stop | delete
DRY_RUN="${WATCHDOG_DRY_RUN:-0}"
LEASE_FILE="${WATCHDOG_LEASE_FILE:-/tmp/pod-lease}"
PID_FILE="${WATCHDOG_PID_FILE:-/tmp/runpod-watchdog.pid}"
PROC_PATTERN="${WATCHDOG_PROC_PATTERN:-bench\.(micro|matrix|gates|link_probe)|deploy\.(run|launch)|vllm\.entrypoints}"

LOG_DIR="/workspace/logs"
if [ ! -d /workspace ]; then
  LOG_DIR="/tmp"
fi
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/watchdog-${RUNPOD_POD_ID:-local}.log"

log() {
  printf '%s [watchdog] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >> "$LOG_FILE"
}

case "$ACTION" in
  stop|delete) ;;
  *)
    log "invalid WATCHDOG_ACTION=$ACTION (expected stop or delete); defaulting to stop"
    ACTION="stop"
    ;;
esac

echo "$$" > "$PID_FILE"
START_TS="$(date +%s)"
IDLE_SINCE=0

log "started pid=$$ pod=${RUNPOD_POD_ID:-unset} max=${MAX_SECONDS}s idle=${IDLE_SECONDS}s action=$ACTION dry_run=$DRY_RUN"

trigger_shutdown() {
  local reason="$1"
  log "triggering action=$ACTION reason='$reason'"
  if [ "$DRY_RUN" = "1" ]; then
    log "dry-run enabled; skipping runpodctl pod $ACTION"
    exit 0
  fi
  if [ -z "${RUNPOD_POD_ID:-}" ]; then
    log "RUNPOD_POD_ID is unset; cannot call runpodctl"
    exit 1
  fi
  if ! command -v runpodctl >/dev/null 2>&1; then
    log "runpodctl not found in PATH; cannot call runpodctl"
    exit 1
  fi
  runpodctl pod "$ACTION" "$RUNPOD_POD_ID" >> "$LOG_FILE" 2>&1 || {
    log "runpodctl pod $ACTION failed with exit $?"
    exit 1
  }
  exit 0
}

has_active_lease() {
  [ -f "$LEASE_FILE" ] || return 1
  local until
  until="$(cat "$LEASE_FILE" 2>/dev/null || true)"
  case "$until" in
    ''|*[!0-9]*) return 1 ;;
  esac
  local now
  now="$(date +%s)"
  [ "$now" -lt "$until" ]
}

has_active_work() {
  if command -v pgrep >/dev/null 2>&1; then
    pgrep -f "$PROC_PATTERN" >/dev/null 2>&1
    return $?
  fi
  return 1
}

while true; do
  NOW="$(date +%s)"
  ELAPSED=$((NOW - START_TS))

  if [ "$ELAPSED" -ge "$MAX_SECONDS" ]; then
    trigger_shutdown "hard max TTL reached (${ELAPSED}s >= ${MAX_SECONDS}s)"
  fi

  if has_active_lease || has_active_work; then
    if [ "$IDLE_SINCE" -ne 0 ]; then
      log "activity resumed; resetting idle timer"
      IDLE_SINCE=0
    fi
  else
    if [ "$IDLE_SINCE" -eq 0 ]; then
      IDLE_SINCE="$NOW"
      log "pod idle; starting ${IDLE_SECONDS}s grace timer"
    else
      IDLE_ELAPSED=$((NOW - IDLE_SINCE))
      if [ "$IDLE_ELAPSED" -ge "$IDLE_SECONDS" ]; then
        trigger_shutdown "idle timeout reached (${IDLE_ELAPSED}s >= ${IDLE_SECONDS}s)"
      fi
    fi
  fi

  sleep "$POLL_SECONDS"
done
