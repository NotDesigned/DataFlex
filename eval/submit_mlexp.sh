#!/usr/bin/env bash
# Fast parallel cloud launcher for DataFlex via `ml-exp` on Alibaba PAI H200 (`allow_idle`).
#
# Modes:
#   # 1. Submit 3 parallel jobs across PAI H200 (`baseline`, `odm`, `doremi` in parallel!):
#   bash eval/submit_mlexp.sh --parallel-step --gpus 8 --tier standard
#
#   # 2. Submit single unified step benchmark on PAI H200:
#   bash eval/submit_mlexp.sh --gpus 8 -- --mode step --tier standard --preset full_ladder
#
#   # 3. Submit overall PPL evaluation on PAI H200:
#   bash eval/submit_mlexp.sh --gpus 8 -- --mode ppl --tier standard --suite optimized
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ML_EXP_BIN="${ML_EXP_BIN:-/home/luocheng/.local/bin/ml-exp}"
EXECUTOR="${EXECUTOR:-pai-h200}"
ALLOCATION="${ALLOCATION:-allow_idle}"
GPUS=8
TIME_LIMIT="2h"
PARALLEL_STEP=0
TIER="standard"
RUN_PREFIX="dataflex"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) GPUS="$2"; shift 2 ;;
    --executor) EXECUTOR="$2"; shift 2 ;;
    --allocation) ALLOCATION="$2"; shift 2 ;;
    --time) TIME_LIMIT="$2"; shift 2 ;;
    --tier) TIER="$2"; shift 2 ;;
    --run-prefix) RUN_PREFIX="$2"; shift 2 ;;
    --parallel-step) PARALLEL_STEP=1; shift ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

cd "$PROJECT_ROOT"

if [[ "$PARALLEL_STEP" == "1" ]]; then
  for FAMILY in baseline odm doremi ado; do
    RUN_NAME="${RUN_PREFIX}-step-${FAMILY}-${TIER}-${GPUS}gpu"
    echo "[submit_mlexp] Submitting parallel shard: $RUN_NAME (executor=$EXECUTOR, gpus=$GPUS, alloc=$ALLOCATION)"
    "$ML_EXP_BIN" submit "$PROJECT_ROOT" \
      --dockerfile Docker/Dockerfile.pai \
      --file configs/ml-exp/pai_eval.json \
      --executor "$EXECUTOR" \
      --allocation "$ALLOCATION" \
      --gpus "$GPUS" \
      --time "$TIME_LIMIT" \
      --tracking none \
      --run "$RUN_NAME" \
      --detach --yes \
      -- /opt/venv/bin/python -u eval/run_mlexp_pai.py --mode step -- \
         --tier "$TIER" --preset full_ladder --methods "$FAMILY" "${EXTRA_ARGS[@]}"
  done
  exit 0
fi

RUN_NAME="${RUN_PREFIX}-${TIER}-${GPUS}gpu"
"$ML_EXP_BIN" submit "$PROJECT_ROOT" \
  --dockerfile Docker/Dockerfile.pai \
  --file configs/ml-exp/pai_eval.json \
  --executor "$EXECUTOR" \
  --allocation "$ALLOCATION" \
  --gpus "$GPUS" \
  --time "$TIME_LIMIT" \
  --tracking none \
  --run "$RUN_NAME" \
  --detach --yes \
  -- /opt/venv/bin/python -u eval/run_mlexp_pai.py "${EXTRA_ARGS[@]}"
