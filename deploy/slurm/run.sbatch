#!/usr/bin/env bash
# One run (deploy -> replay -> analysis) as a batch job on Great Lakes.
#   sbatch deploy/slurm/run.sbatch --deployment pd --policy baseline_disagg \
#       --sessions data/traces/swe.jsonl --set profile=prod --set replay.rate=0.2
# All arguments go to `python -m deploy.run`.
#SBATCH --job-name=agentic-pd
#SBATCH --account=engin1
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=runs/slurm-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
echo "job ${SLURM_JOB_ID:-?} on $(hostname), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi topo -m || true
exec uv run --group serve python -m deploy.run "$@"
