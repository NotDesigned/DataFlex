#!/usr/bin/env bash
# Archival record of commands actually submitted on 2026-11-01.
# This file is NOT invoked by report generation. Running it submits new jobs.
# Credentials stay in the private file consumed by infra/pai_env.sh.
# v15 bundle SHA256: 14e13bcbe08956c6a657a8c74f218ff6185623c1f63a9af1011e2f4dcf6299cb
# v17 bundle SHA256: 41567d14a182d7fb661ac41f9fa67063ba83a0a5dec16612cea1d5e1dadec411
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source infra/pai_env.sh

# ODM loader A/B: dlc1rlc0lni2u4pi, Succeeded.
env \
  PAI_BUNDLE_URI=oss://ai-oss-h200-1020.oss-us-southeast-1-internal.aliyuncs.com/users/liangluocheng/dataflex-pai-smoke-v15/ \
  PAI_JOB_NAME=dataflex-odm-loader-ab-100-v15 \
  WORKSPACE_ROOT=/mnt/workspace/dataflex-odm-loader-ab-v15 \
  MODEL_ROOT=/mnt/workspace/dataflex-4x4-speed-v10/models/qwen25-0.5b-from-scratch \
  DATA_ROOT=/mnt/workspace/dataflex-4x4-speed-v10/raw \
  TOKENIZED_PATH=/mnt/workspace/dataflex-4x4-speed-v10/tokenized/speed-qwen25-0.5b-c2048 \
  SPEED_BENCHMARK=1 TRAIN_STEPS=100 SAVE_STEPS=1000000 \
  SMOKE_STAGES=odm BENCHMARK_AB=odm-loader \
  WARMUP_STEP=5 UPDATE_STEP=10 DATAFLEX_DEBUG_STACK_SECONDS=120 \
  bash infra/submit_pai_smoke_4x4.sh submit

# DoReMi same-step proxy-loss A/B: dlc1rvblzfimc1yz, Succeeded.
env \
  PAI_BUNDLE_URI=oss://ai-oss-h200-1020.oss-us-southeast-1-internal.aliyuncs.com/users/liangluocheng/dataflex-pai-smoke-v15/ \
  PAI_JOB_NAME=dataflex-doremi-proxy-ab-100-v15 \
  WORKSPACE_ROOT=/mnt/workspace/dataflex-doremi-proxy-ab-v15 \
  MODEL_ROOT=/mnt/workspace/dataflex-4x4-speed-v10/models/qwen25-0.5b-from-scratch \
  DATA_ROOT=/mnt/workspace/dataflex-4x4-speed-v10/raw \
  TOKENIZED_PATH=/mnt/workspace/dataflex-4x4-speed-v10/tokenized/speed-qwen25-0.5b-c2048 \
  SPEED_BENCHMARK=1 TRAIN_STEPS=100 SAVE_STEPS=1000000 \
  SMOKE_STAGES=doremi-step2 BENCHMARK_AB=doremi-proxy \
  REFERENCE_CHECKPOINT=/mnt/workspace/dataflex-dynamic-speed-v2/checkpoints/doremi/step1 \
  WARMUP_STEP=5 UPDATE_STEP=1 DATAFLEX_REUSE_MIXTURE_LOADER=1 \
  DATAFLEX_DEBUG_STACK_SECONDS=120 \
  bash infra/submit_pai_smoke_4x4.sh submit

# Independent DoReMi boundary profile: dlc1m1my2z1x2ctj.
# Profile timing is excluded from all throughput comparisons.
env \
  PAI_BUNDLE_URI=oss://ai-oss-h200-1020.oss-us-southeast-1-internal.aliyuncs.com/users/liangluocheng/dataflex-pai-smoke-v17/ \
  PAI_JOB_NAME=dataflex-doremi-profile-20-v17 \
  WORKSPACE_ROOT=/mnt/workspace/dataflex-doremi-profile-v17 \
  MODEL_ROOT=/mnt/workspace/dataflex-4x4-speed-v10/models/qwen25-0.5b-from-scratch \
  DATA_ROOT=/mnt/workspace/dataflex-4x4-speed-v10/raw \
  TOKENIZED_PATH=/mnt/workspace/dataflex-4x4-speed-v10/tokenized/speed-qwen25-0.5b-c2048 \
  SPEED_BENCHMARK=1 TRAIN_STEPS=20 SAVE_STEPS=1000000 SMOKE_STAGES=doremi-step2 \
  REFERENCE_CHECKPOINT=/mnt/workspace/dataflex-dynamic-speed-v2/checkpoints/doremi/step1 \
  WARMUP_STEP=5 UPDATE_STEP=10 DOREMI_SCORING_TIMING=boundary \
  DOREMI_REUSE_PROXY_LOSS=0 DATAFLEX_REUSE_MIXTURE_LOADER=0 \
  DATAFLEX_PROFILE=1 DATAFLEX_PROFILE_WAIT=13 DATAFLEX_PROFILE_WARMUP=1 DATAFLEX_PROFILE_ACTIVE=4 \
  DATAFLEX_PROFILE_OSS_URI=oss://ai-oss-h200-1020/users/liangluocheng/dataflex-profiles-v17 \
  DATAFLEX_PROFILE_EXTRA_ROOTS=/mnt/workspace/dataflex-odm-loader-ab-v15:/mnt/workspace/dataflex-doremi-proxy-ab-v15:/mnt/workspace/dataflex-4x4-speed-v10/tokenized/speed-qwen25-0.5b-c2048:/mnt/workspace/dataflex-dynamic-speed-v2/checkpoints/doremi/step1 \
  DATAFLEX_DEBUG_STACK_SECONDS=120 \
  bash infra/submit_pai_smoke_4x4.sh submit

# Real seven-domain input, three methods sequentially: dlc1mlm4ujv30awz.
# The frozen reference is the short-trained two-domain v12 reference; this is a systems-only comparison.
env \
  PAI_BUNDLE_URI=oss://ai-oss-h200-1020.oss-us-southeast-1-internal.aliyuncs.com/users/liangluocheng/dataflex-pai-smoke-v17/ \
  PAI_SMOKE_DATA_URI=oss://ai-oss-h200-1020.oss-us-southeast-1-internal.aliyuncs.com/users/liangluocheng/dataflex-assets/slimpajama-short-v1/ \
  PAI_JOB_NAME=dataflex-seven-methods-100-v17 \
  WORKSPACE_ROOT=/mnt/workspace/dataflex-seven-short-v17 \
  MODEL_ROOT=/mnt/workspace/dataflex-4x4-speed-v10/models/qwen25-0.5b-from-scratch \
  TOKENIZED_PATH=/mnt/workspace/dataflex-seven-short-v17/tokenized/slimpajama-short-v1-qwen25-c2048 \
  SPEED_BENCHMARK=1 SPEED_DATASET=slimpajama-short-v1 \
  TRAIN_STEPS=100 SAVE_STEPS=1000000 SMOKE_STAGES=baseline,odm,doremi-step2 \
  REFERENCE_CHECKPOINT=/mnt/workspace/dataflex-dynamic-speed-v2/checkpoints/doremi/step1 \
  WARMUP_STEP=5 UPDATE_STEP=10 DOREMI_SCORING_TIMING=boundary \
  DOREMI_REUSE_PROXY_LOSS=0 DATAFLEX_REUSE_MIXTURE_LOADER=0 \
  DATAFLEX_PROFILE=0 DATAFLEX_ARTIFACTS_ONLY=1 \
  DATAFLEX_PROFILE_DIR=/mnt/workspace/dataflex-seven-short-v17 \
  DATAFLEX_PROFILE_OSS_URI=oss://ai-oss-h200-1020/users/liangluocheng/dataflex-seven-artifacts-v17 \
  DATAFLEX_DEBUG_STACK_SECONDS=120 \
  bash infra/submit_pai_smoke_4x4.sh submit
