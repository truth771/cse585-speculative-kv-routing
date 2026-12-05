#!/usr/bin/env bash
# Run a benchmark/serving command on a RunPod pod while holding a watchdog lease.
# Pass --stop-on-exit or --delete-on-exit before `-- <command...>`.
#
# Keeps /tmp/pod-lease alive while the child command runs so the background
# watchdog does not stop the pod mid-run. When --stop-on-exit or
# --delete-on-exit is passed, stops/deletes the pod immediately after the
# command finishes (preserving the command's exit status in the log).
set -euo pipefail

EXIT_ACTION=""
LEASE_FILE="${WATCHDOG_LEASE_FILE:-/tmp/pod-lease}"
LEASE_TTL="${WATCHDOG_LEASE_TTL:-300}"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --stop-on-exit)
      EXIT_ACTION="stop"
      shift
      ;;
    --delete-on-exit)
      EXIT_ACTION="delete"
      shift
      ;;
    --)
      shift
      break
      ;;
    *)
      break
      ;;
  esac
done

if [ "$#" -eq 0 ]; then
  echo "usage: $0 [--stop-on-exit|--delete-on-exit] -- <command...>" >&2
  exit 2
fi

refresh_lease() {
  date -d "+${LEASE_TTL} seconds" +%s 2>/dev/null || python3 -c "import time; print(int(time.time()) + ${LEASE_TTL})"
}

# Background lease refresher; cleaned up on exit.
(
  while true; do
    refresh_lease > "$LEASE_FILE"
    sleep 60
  done
) &
LEASE_PID=$!

cleanup() {
  kill "$LEASE_PID" 2>/dev/null || true
  rm -f "$LEASE_FILE"
}
trap cleanup EXIT

set +e
"$@"
CMD_STATUS=$?
set -e

if [ -n "$EXIT_ACTION" ]; then
  if [ "${WATCHDOG_DRY_RUN:-0}" = "1" ]; then
    echo "[run_guarded] dry-run: would runpodctl pod $EXIT_ACTION ${RUNPOD_POD_ID:-unset} (cmd exit=$CMD_STATUS)"
  elif [ -n "${RUNPOD_POD_ID:-}" ] && command -v runpodctl >/dev/null 2>&1; then
    echo "[run_guarded] command exited ($CMD_STATUS); running runpodctl pod $EXIT_ACTION $RUNPOD_POD_ID"
    runpodctl pod "$EXIT_ACTION" "$RUNPOD_POD_ID"
  else
    echo "[run_guarded] RUNPOD_POD_ID or runpodctl missing; cannot $EXIT_ACTION pod" >&2
  fi
fi

exit "$CMD_STATUS"
