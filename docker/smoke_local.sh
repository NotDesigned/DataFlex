#!/usr/bin/env bash
set -Eeuo pipefail

IMAGE="${IMAGE:-dataflex:local-smoke}"
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
SIMULATED_WORKSPACE="${SIMULATED_WORKSPACE:-$PROJECT_ROOT/.simulated_workspace}"
SMOKE_GPU="${SMOKE_GPU:-0}"

mkdir -p "$SIMULATED_WORKSPACE"
printf '[smoke] image=%s\n' "$IMAGE"
printf '[smoke] local directory %s -> /mnt/workspace\n' "$SIMULATED_WORKSPACE"

GPU_ARGS=()
if [[ "$SMOKE_GPU" == "1" ]]; then
  GPU_ARGS+=(--gpus all)
  printf '[smoke] using visible GPUs\n'
else
  printf '[smoke] using CPU mode (set SMOKE_GPU=1 to exercise a compatible GPU)\n'
fi

docker run --rm "${GPU_ARGS[@]}" \
  --ipc=host \
  --shm-size=16g \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
  -e CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}" \
  -e NPROC_PER_NODE="${NPROC_PER_NODE:-1}" \
  -e SMOKE=1 \
  -e TRAIN_STEPS=1 \
  -v "$SIMULATED_WORKSPACE:/mnt/workspace" \
  "$IMAGE" smoke
