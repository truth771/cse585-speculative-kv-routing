#!/usr/bin/env bash
# Set up a cloud GPU container for benchmarking.
#
# BENCH_REPO_URL must name the repository and BENCH_COMMIT the pinned commit.
# BENCH_IMAGE, when set, names the base image digest recorded in env.json.
# Pass --skip-bringup to stop before the bring-up gate.
set -euo pipefail

BENCH_ENV="${1:-}"
case "$BENCH_ENV" in
  runpod) PROVIDER=runpod ;;
  vastai|vastai-2gpu) PROVIDER=vastai ;;
  *) echo "usage: bash deploy/bootstrap.sh {runpod|vastai|vastai-2gpu} [--skip-bringup]" >&2; exit 2 ;;
esac
shift

SKIP_BRINGUP=0
for arg in "$@"; do
  case "$arg" in
    --skip-bringup) SKIP_BRINGUP=1 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

: "${BENCH_REPO_URL:?set BENCH_REPO_URL to the repository URL}"
: "${BENCH_COMMIT:?set BENCH_COMMIT to the pinned commit}"

WORKSPACE=/workspace
REPO="$WORKSPACE/repo"

step() {
  echo "[bootstrap] $*"
}

# Caches live under /workspace, on the container disk unless a network volume is mounted there.
step "writing $WORKSPACE/bench.env"
mkdir -p "$WORKSPACE/bin" "$WORKSPACE/hf" "$WORKSPACE/uv-cache" "$WORKSPACE/vllm-cache"
cat > "$WORKSPACE/bench.env" <<ENV
export HF_HOME=$WORKSPACE/hf
export UV_CACHE_DIR=$WORKSPACE/uv-cache
export VLLM_CACHE_ROOT=$WORKSPACE/vllm-cache
export PATH=$WORKSPACE/bin:\$PATH
ENV
printf 'export BENCH_IMAGE=%q\n' "${BENCH_IMAGE:-}" >> "$WORKSPACE/bench.env"
if [ "$PROVIDER" = "vastai" ]; then
  {
    printf 'export CUDA_DEVICE_ORDER=PCI_BUS_ID\n'
    printf 'export CONTAINER_ID=%q\n' "${CONTAINER_ID:-}"
    printf 'export BENCH_VAST_OFFER_ID=%q\n' "${BENCH_VAST_OFFER_ID:-}"
  } >> "$WORKSPACE/bench.env"
fi
source "$WORKSPACE/bench.env"

# The official installer places uv under /workspace without editing shell profiles.
if ! command -v uv >/dev/null 2>&1; then
  step "installing uv into $WORKSPACE/bin"
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$WORKSPACE/bin" UV_NO_MODIFY_PATH=1 sh
fi

# A dirty worktree could hold unrecorded changes, so the script refuses to move it.
if [ -d "$REPO/.git" ]; then
  step "fetching $BENCH_REPO_URL"
  if [ -n "$(git -C "$REPO" status --porcelain)" ]; then
    echo "[bootstrap] $REPO has uncommitted changes; commit or remove them first" >&2
    exit 1
  fi
  git -C "$REPO" fetch --quiet origin
else
  step "cloning $BENCH_REPO_URL into $REPO"
  git clone --quiet "$BENCH_REPO_URL" "$REPO"
fi

step "checking out $BENCH_COMMIT"
git -C "$REPO" checkout --quiet --detach "$BENCH_COMMIT"
cd "$REPO"

# Start the in-pod watchdog detached unless explicitly disabled or already running.
if [ "$PROVIDER" = "runpod" ] && [ "${WATCHDOG_DISABLE:-0}" != "1" ] && [ -x "$REPO/deploy/runpod/watchdog.sh" ]; then
  WATCHDOG_PID_FILE="${WATCHDOG_PID_FILE:-/tmp/runpod-watchdog.pid}"
  if [ ! -f "$WATCHDOG_PID_FILE" ] || ! kill -0 "$(cat "$WATCHDOG_PID_FILE" 2>/dev/null || echo 0)" 2>/dev/null; then
    step "starting in-pod watchdog"
    nohup bash "$REPO/deploy/runpod/watchdog.sh" >/dev/null 2>&1 < /dev/null &
  fi
  # Hold a 30-minute lease during bootstrap so model download/uv sync cannot time out as idle.
  python3 -c "import time; print(int(time.time()) + 1800)" > "${WATCHDOG_LEASE_FILE:-/tmp/pod-lease}" 2>/dev/null || true
fi

step "installing the serving environment"
uv sync --group serve --frozen

# The model revision comes from deploy/versions.lock through the shared config reader.
step "downloading the pinned model"
uv run --frozen python -c '
from huggingface_hub import snapshot_download
from common.config import read_model_pin
model, revision = read_model_pin()
print(snapshot_download(model, revision=revision))
'

step "recording the environment"
if [ "$PROVIDER" = "vastai" ]; then
  ENV_RUN="runs/env-$BENCH_ENV-${CONTAINER_ID:-local}"
else
  ENV_RUN="runs/env-${RUNPOD_POD_ID:-local}"
fi
uv run --frozen python -m deploy.capture_env "$ENV_RUN" --env "$BENCH_ENV" > /dev/null

if [ "$SKIP_BRINGUP" -eq 1 ]; then
  step "skipping the bring-up gate"
  exit 0
fi

# Workers listen on 127.0.0.1 only; reach them through SSH.
step "running the bring-up gate"
uv run --frozen python -m bench.gates bringup --env "$BENCH_ENV"
step "done"
