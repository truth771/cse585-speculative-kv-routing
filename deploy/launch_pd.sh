#!/usr/bin/env bash
# Start P (GPU 0) and D (GPU 1) with NixlConnector bidirectional transfer and
# stay attached; Ctrl-C stops both. Run inside a 2-GPU Slurm allocation:
#   srun -A engin1 -p spgpu --gres=gpu:2 --cpus-per-task=8 --mem=64G -t 01:00:00 --pty bash
#   deploy/launch_pd.sh [--set profile=prod] [--dry-run]
set -euo pipefail
cd "$(dirname "$0")/.."
exec uv run --group serve python -m deploy.launch up --deployment pd --foreground "$@"
