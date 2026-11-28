#!/usr/bin/env bash
# One allocation, identical model/input/batch/timing; cumulative ablations.
set -Eeuo pipefail
export SKIP_EXISTING=0
export DATAFLEX_SKIP_MODEL_SAVE=1
unset DATAFLEX_DOREMI_PLAN_STEPS
export DATAFLEX_REUSE_MIXTURE_LOADER=0 DATAFLEX_ODM_FORWARD_PREFETCH=0
export DATAFLEX_DOREMI_FORWARD_PREFETCH=0 DOREMI_REUSE_PROXY_LOSS=0
export REFERENCE_CHECKPOINT="$WORKSPACE_ROOT/checkpoints/doremi/step1"

# A single matched reference is preparation, excluded from path comparisons.
DATAFLEX_SKIP_MODEL_SAVE=0 WARMUP_STEP=0 UPDATE_STEP=0 \
  /opt/dataflex/docker/train.sh doremi-step1
[[ -f "$REFERENCE_CHECKPOINT/config.json" ]] || { echo 'reference save incomplete' >&2; exit 1; }

# Exercise an actual boundary before launching the sweep. Not a speed result.
DOREMI_SCORING_TIMING=same_step DOREMI_REUSE_PROXY_LOSS=1 \
  DATAFLEX_REUSE_MIXTURE_LOADER=1 DATAFLEX_DOREMI_FORWARD_PREFETCH=1 \
  DATAFLEX_DOREMI_PLAN_STEPS=1 WARMUP_STEP=0 UPDATE_STEP=1 TRAIN_STEPS=3 \
  DATAFLEX_BENCHMARK_WARMUP_STEPS=0 TRAIN_OUTPUT_SUFFIX=preflight \
  /opt/dataflex/docker/train.sh doremi-step2

run_baseline() {
  local round="$1"
  WARMUP_STEP=0 UPDATE_STEP=0 TRAIN_OUTPUT_SUFFIX="r${round}" \
    /opt/dataflex/docker/train.sh baseline
}
run_odm() {
  local round="$1" window="$2" suffix reuse early
  local variants=(rebuild:0:0 workers:1:0 workers-prefetch:1:1)
  if [[ "$round" == 2 ]]; then variants=(workers:1:0 workers-prefetch:1:1 rebuild:0:0); fi
  if [[ "$round" == 3 ]]; then variants=(workers-prefetch:1:1 rebuild:0:0 workers:1:0); fi
  for variant in "${variants[@]}"; do
    IFS=: read -r suffix reuse early <<< "$variant"
    DATAFLEX_REUSE_MIXTURE_LOADER="$reuse" DATAFLEX_ODM_FORWARD_PREFETCH="$early" \
      WARMUP_STEP=5 UPDATE_STEP="$window" TRAIN_OUTPUT_SUFFIX="w${window}/r${round}-${suffix}" \
      /opt/dataflex/docker/train.sh odm
  done
}
run_doremi() {
  local round="$1" window="$2" suffix reuse loss early
  local variants=(recompute:0:0:0 workers:1:0:0 workers-loss:1:1:0 workers-loss-prefetch:1:1:1)
  # Keep each treatment adjacent to its predecessor, reverse order in round 2.
  # Three rounds cannot fully balance four positions; retain all paired values.
  if [[ "$round" == 2 ]]; then
    variants=(workers-loss-prefetch:1:1:1 workers-loss:1:1:0 workers:1:0:0 recompute:0:0:0)
  fi
  for variant in "${variants[@]}"; do
    IFS=: read -r suffix reuse loss early <<< "$variant"
    DOREMI_SCORING_TIMING=same_step DOREMI_REUSE_PROXY_LOSS="$loss" \
      DATAFLEX_REUSE_MIXTURE_LOADER="$reuse" DATAFLEX_DOREMI_FORWARD_PREFETCH="$early" \
      DATAFLEX_DOREMI_PLAN_STEPS="$window" WARMUP_STEP=5 UPDATE_STEP=1 \
      TRAIN_OUTPUT_SUFFIX="w${window}/r${round}-${suffix}" \
      /opt/dataflex/docker/train.sh doremi-step2
  done
}
for round in 1 2 3; do
  echo "[unified] round=$round begin"
  if [[ "$round" == 2 ]]; then
    run_doremi "$round" full
    run_doremi "$round" 10
    run_baseline "$round"
    run_odm "$round" 10
    run_odm "$round" 1
  else
    run_baseline "$round"
    run_odm "$round" 1
    run_odm "$round" 10
    run_doremi "$round" 10
    run_doremi "$round" full
  fi
  echo "[unified] round=$round complete"
done
