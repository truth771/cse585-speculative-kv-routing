#!/usr/bin/env bash
# Start the configured P/D workers with bidirectional NIXL transfer.
# Ctrl-C stops both workers.
#   deploy/launch_pd.sh [--dry-run]
set -euo pipefail
cd "$(dirname "$0")/.."
exec uv run --group serve python -m deploy.launch up --deployment pd --foreground "$@"
