#!/usr/bin/env bash
# Run variants sequentially inside the same allocation to keep host placement fixed.
set -Eeuo pipefail
export SKIP_EXISTING=0
case "${1:-}" in
  unified-ablation)
    exec /opt/dataflex/docker/benchmark_unified.sh
    ;;
  odm-forward-prefetch)
    # Same workers/policy/plan sizes on both sides. Counterbalance execution
    # order; separately test per-step and ten-step policy windows.
    for round in 1 2 3; do
      case "$round" in
        1) windows=(1 10); variants=(late:0 early:1) ;;
        2) windows=(10 1); variants=(early:1 late:0) ;;
        3) windows=(1 10); variants=(late:0 early:1) ;;
      esac
      for window in "${windows[@]}"; do
        for variant in "${variants[@]}"; do
          IFS=: read -r suffix early <<< "$variant"
          DATAFLEX_REUSE_MIXTURE_LOADER=1 DATAFLEX_ODM_FORWARD_PREFETCH="$early" \
            WARMUP_STEP=5 UPDATE_STEP="$window" \
            TRAIN_OUTPUT_SUFFIX="w${window}/r${round}-${suffix}" \
            /opt/dataflex/docker/train.sh odm
        done
      done
    done
    ;;
  odm-loader)
    TRAIN_OUTPUT_SUFFIX=rebuild DATAFLEX_REUSE_MIXTURE_LOADER=0 \
      /opt/dataflex/docker/train.sh odm
    TRAIN_OUTPUT_SUFFIX=reuse DATAFLEX_REUSE_MIXTURE_LOADER=1 \
      /opt/dataflex/docker/train.sh odm
    ;;
  doremi-proxy)
    DOREMI_SCORING_TIMING=same_step DOREMI_REUSE_PROXY_LOSS=0 \
      TRAIN_OUTPUT_SUFFIX=same-step-recompute \
      /opt/dataflex/docker/train.sh doremi-step2
    DOREMI_SCORING_TIMING=same_step DOREMI_REUSE_PROXY_LOSS=1 \
      TRAIN_OUTPUT_SUFFIX=same-step-reuse \
      /opt/dataflex/docker/train.sh doremi-step2
    ;;
  doremi-threeway)
    # Keep scoring timing fixed; isolate worker lifetime before adding loss reuse.
    DOREMI_SCORING_TIMING=same_step DOREMI_REUSE_PROXY_LOSS=0 \
      DATAFLEX_REUSE_MIXTURE_LOADER=0 TRAIN_OUTPUT_SUFFIX=no-reuse \
      /opt/dataflex/docker/train.sh doremi-step2
    DOREMI_SCORING_TIMING=same_step DOREMI_REUSE_PROXY_LOSS=0 \
      DATAFLEX_REUSE_MIXTURE_LOADER=1 TRAIN_OUTPUT_SUFFIX=loader-only \
      /opt/dataflex/docker/train.sh doremi-step2
    DOREMI_SCORING_TIMING=same_step DOREMI_REUSE_PROXY_LOSS=1 \
      DATAFLEX_REUSE_MIXTURE_LOADER=1 TRAIN_OUTPUT_SUFFIX=loader-and-proxy \
      /opt/dataflex/docker/train.sh doremi-step2
    ;;
  doremi-threeway-balanced)
    # Three repetitions; every variant appears once in each ordinal position.
    variants=(
      r1-no-reuse:0:0 r1-loader-only:1:0 r1-loader-and-proxy:1:1
      r2-loader-only:1:0 r2-loader-and-proxy:1:1 r2-no-reuse:0:0
      r3-loader-and-proxy:1:1 r3-no-reuse:0:0 r3-loader-only:1:0
    )
    for variant in "${variants[@]}"; do
      IFS=: read -r suffix reuse_loader reuse_proxy <<< "$variant"
      DOREMI_SCORING_TIMING=same_step DOREMI_REUSE_PROXY_LOSS="$reuse_proxy" \
        DATAFLEX_REUSE_MIXTURE_LOADER="$reuse_loader" TRAIN_OUTPUT_SUFFIX="$suffix" \
        /opt/dataflex/docker/train.sh doremi-step2
    done
    ;;
  doremi-plan-sweep)
    # Alpha is still updated every optimizer step. Only the input-plan lifetime
    # changes. Rotate both plan order and variant order across repetitions.
    for round in 1 2 3; do
      case "$round" in
        1) windows=(10 50 full); variants=(no-reuse:0:0 loader-only:1:0 loader-and-proxy:1:1) ;;
        2) windows=(50 full 10); variants=(loader-only:1:0 loader-and-proxy:1:1 no-reuse:0:0) ;;
        3) windows=(full 10 50); variants=(loader-and-proxy:1:1 no-reuse:0:0 loader-only:1:0) ;;
      esac
      for window in "${windows[@]}"; do
        for variant in "${variants[@]}"; do
          IFS=: read -r suffix reuse_loader reuse_proxy <<< "$variant"
          DOREMI_SCORING_TIMING=same_step DOREMI_REUSE_PROXY_LOSS="$reuse_proxy" \
            WARMUP_STEP=0 UPDATE_STEP=1 DATAFLEX_DOREMI_PLAN_STEPS="$window" \
            DATAFLEX_REUSE_MIXTURE_LOADER="$reuse_loader" \
            TRAIN_OUTPUT_SUFFIX="w${window}/r${round}-${suffix}" \
            /opt/dataflex/docker/train.sh doremi-step2
        done
      done
    done
    ;;
  *) echo "unknown benchmark A/B: ${1:-}" >&2; exit 2 ;;
esac
