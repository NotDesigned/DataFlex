#!/usr/bin/env bash
# Three independent plan lifetimes, three variants, three rotating repetitions.
# Default is read-only precheck; 'submit' starts the bounded cloud benchmark.
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
env \
  PAI_BUNDLE_URI=oss://ai-oss-h200-1020.oss-us-southeast-1-internal.aliyuncs.com/users/liangluocheng/dataflex-pai-smoke-v20/ \
  PAI_JOB_NAME=dataflex-doremi-plan-sweep-100-v20-20261102 \
  WORKSPACE_ROOT=/mnt/workspace/dataflex-doremi-plan-v20 \
  MODEL_ROOT=/mnt/workspace/dataflex-4x4-speed-v10/models/qwen25-0.5b-from-scratch \
  DATA_ROOT=/mnt/workspace/dataflex-4x4-speed-v10/raw \
  TOKENIZED_PATH=/mnt/workspace/dataflex-4x4-speed-v10/tokenized/speed-qwen25-0.5b-c2048 \
  PAI_BOOTSTRAP_TIMEOUT_SECONDS=2700 PAI_MAX_RUNNING_MINUTES=50 \
  SPEED_BENCHMARK=1 TRAIN_STEPS=100 SAVE_STEPS=1000000 \
  SMOKE_STAGES=doremi-step2 BENCHMARK_AB=doremi-plan-sweep \
  REFERENCE_CHECKPOINT=/mnt/workspace/dataflex-dynamic-speed-v2/checkpoints/doremi/step1 \
  WARMUP_STEP=0 UPDATE_STEP=1 DOREMI_SCORING_TIMING=same_step \
  DATAFLEX_BENCHMARK_WARMUP_STEPS=20 DATAFLEX_BENCHMARK_SEQUENCE_LENGTH=2048 \
  DATAFLEX_PROFILE=0 DATAFLEX_ARTIFACTS_ONLY=1 \
  DATAFLEX_PROFILE_DIR=/mnt/workspace/dataflex-doremi-plan-v20 \
  DATAFLEX_PROFILE_OSS_URI=oss://ai-oss-h200-1020/users/liangluocheng/dataflex-doremi-plan-artifacts-v20 \
  DATAFLEX_DEBUG_STACK_SECONDS=120 \
  bash infra/submit_pai_smoke_4x4.sh "${1:-precheck}"
