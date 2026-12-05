#!/usr/bin/env bash
# Set up a RunPod pod with the shared benchmark bootstrap.
set -euo pipefail

exec bash "$(dirname "${BASH_SOURCE[0]}")/../bootstrap.sh" runpod "$@"
