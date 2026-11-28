#!/usr/bin/env bash
# Single physical node / pod, eight H200s. Three pairs per policy window.
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
env \
  PAI_BUNDLE_URI=oss://ai-oss-h200-1020.oss-us-southeast-1-internal.aliyuncs.com/users/liangluocheng/dataflex-pai-smoke-v22/ \
  PAI_JOB_NAME="${PAI_JOB_NAME:-dataflex-odm-forward-1x8-v22-20261108}" \
  PAI_WORKER_COUNT=1 PAI_GPUS_PER_WORKER=8 PAI_PRIORITY=5 \
  PAI_OVERSOLD_TYPE=AcceptQuotaOverSold \
  PAI_NCCL_P2P_DISABLE=0 PAI_NCCL_SHM_DISABLE=0 PAI_NCCL_IB_DISABLE=1 PAI_NCCL_NET=Socket \
  WORKSPACE_ROOT=/mnt/workspace/dataflex-odm-forward-1x8-v22 \
  MODEL_ROOT=/mnt/workspace/dataflex-4x4-speed-v10/models/qwen25-0.5b-from-scratch \
  DATA_ROOT=/mnt/workspace/dataflex-4x4-speed-v10/raw \
  TOKENIZED_PATH=/mnt/workspace/dataflex-4x4-speed-v10/tokenized/speed-qwen25-0.5b-c2048 \
  PAI_BOOTSTRAP_TIMEOUT_SECONDS=1800 PAI_MAX_RUNNING_MINUTES=35 \
  SPEED_BENCHMARK=1 TRAIN_STEPS=100 SAVE_STEPS=1000000 \
  SMOKE_STAGES=odm BENCHMARK_AB=odm-forward-prefetch \
  DATAFLEX_BENCHMARK_WARMUP_STEPS=20 DATAFLEX_BENCHMARK_SEQUENCE_LENGTH=2048 \
  DATAFLEX_PROFILE=0 DATAFLEX_ARTIFACTS_ONLY=1 \
  DATAFLEX_PROFILE_DIR=/mnt/workspace/dataflex-odm-forward-1x8-v22 \
  DATAFLEX_PROFILE_OSS_URI=oss://ai-oss-h200-1020/users/liangluocheng/dataflex-odm-forward-1x8-artifacts-v22 \
  DATAFLEX_DEBUG_STACK_SECONDS=120 \
  bash infra/submit_pai_smoke_4x4.sh "${1:-precheck}"
