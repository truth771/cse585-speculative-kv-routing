#!/usr/bin/env bash
# Start two plain vLLM servers (GPU 0 and GPU 1, no KV connector) for the
# colocated baseline and stay attached; Ctrl-C stops both.
#   deploy/launch_colocated.sh [--set profile=prod] [--dry-run]
set -euo pipefail
cd "$(dirname "$0")/.."
exec uv run --group serve python -m deploy.launch up --deployment colocated --foreground "$@"
