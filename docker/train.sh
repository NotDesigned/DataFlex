#!/usr/bin/env bash
set -Eeuo pipefail

STAGE="${1:-baseline}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/mnt/workspace}"
SMOKE="${SMOKE:-0}"
TRAIN_STEPS="${TRAIN_STEPS:-$([[ "$SMOKE" == "1" ]] && echo 1 || echo 4)}"
SAVE_STEPS="${SAVE_STEPS:-$TRAIN_STEPS}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"

case "$STAGE" in
  baseline)
    if [[ "${SPEED_BENCHMARK:-0}" == "1" ]]; then
      CONFIG=/opt/dataflex/docker/configs/speed_baseline.yaml
    else
      CONFIG=/opt/dataflex/docker/configs/$([[ "$SMOKE" == "1" ]] && echo smoke_baseline.yaml || echo cloud_baseline.yaml)
    fi
    OUTPUT="$WORKSPACE_ROOT/checkpoints/baseline"
    ;;
  doremi-step1) CONFIG=/opt/dataflex/docker/configs/$([[ "${SPEED_BENCHMARK:-0}" == "1" ]] && echo speed_doremi_step1.yaml || ([[ "$SMOKE" == "1" ]] && echo smoke_doremi_step1.yaml || echo cloud_doremi_step1.yaml)); OUTPUT="$WORKSPACE_ROOT/checkpoints/doremi/step1" ;;
  doremi-step2) CONFIG=/opt/dataflex/docker/configs/$([[ "${SPEED_BENCHMARK:-0}" == "1" ]] && echo speed_doremi_step2.yaml || ([[ "$SMOKE" == "1" ]] && echo smoke_doremi_step2.yaml || echo cloud_doremi_step2.yaml)); OUTPUT="$WORKSPACE_ROOT/checkpoints/doremi/step2" ;;
  doremi-step3) CONFIG=/opt/dataflex/docker/configs/$([[ "$SMOKE" == "1" ]] && echo smoke_doremi_step3.yaml || echo cloud_doremi_step3.yaml); OUTPUT="$WORKSPACE_ROOT/checkpoints/doremi/step3" ;;
  odm) CONFIG=/opt/dataflex/docker/configs/$([[ "${SPEED_BENCHMARK:-0}" == "1" ]] && echo speed_odm.yaml || ([[ "$SMOKE" == "1" ]] && echo smoke_odm.yaml || echo cloud_odm.yaml)); OUTPUT="$WORKSPACE_ROOT/checkpoints/odm" ;;
  *) echo "usage: train.sh {baseline|doremi-step1|doremi-step2|doremi-step3|odm}" >&2; exit 2 ;;
esac

if [[ "${SPEED_DATASET:-}" == slimpajama-short-v1 ]]; then
  CONFIG="/opt/dataflex/docker/configs/seven_speed_${STAGE//-/_}.yaml"
  [[ -f "$CONFIG" ]] || { echo "no seven-domain speed config for $STAGE" >&2; exit 2; }
fi

if [[ -n "${TRAIN_OUTPUT_SUFFIX:-}" ]]; then
  OUTPUT="${OUTPUT}/${TRAIN_OUTPUT_SUFFIX}"
fi

if [[ "$SKIP_EXISTING" == "1" && ( -f "$OUTPUT/model.safetensors" || -f "$OUTPUT/model-00001-of-00001.safetensors" ) ]]; then
  printf '[train] %s already has a final model; skipping\n' "$OUTPUT"
  exit 0
fi

/opt/dataflex/docker/prepare_workspace.sh
mkdir -p "$OUTPUT"

# Every pod gets a private component file. A/B variants must not overwrite
# the shared workspace configuration while other pods are reading it.
COMPONENTS_RUNTIME="/tmp/dataflex-components-${STAGE}-${HOSTNAME:-local}.yaml"
cp "$WORKSPACE_ROOT/configs/components_runtime.yaml" "$COMPONENTS_RUNTIME"
EXTRA=(
  "model_name_or_path=${MODEL_ROOT:-$WORKSPACE_ROOT/models/qwen25-0.5b-from-scratch}"
  "dataset_dir=${DATA_ROOT:-$WORKSPACE_ROOT/raw}"
  "tokenized_path=${TOKENIZED_PATH:-$WORKSPACE_ROOT/tokenized/$([[ "${SPEED_BENCHMARK:-0}" == "1" ]] && echo speed-qwen25-0.5b-c2048 || ([[ "$SMOKE" == "1" ]] && echo smoke-qwen25-0.5b-c128 || echo qwen25-0.5b-c2048-v1))}"
  "output_dir=$OUTPUT"
  "components_cfg_file=$COMPONENTS_RUNTIME"
  "train_step=$TRAIN_STEPS"
  "save_steps=$SAVE_STEPS"
  "overwrite_output_dir=false"
)

if [[ "$SMOKE" == "1" && -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  EXTRA+=("bf16=false" "use_cpu=true")
fi
[[ -n "${WARMUP_STEP:-}" ]] && EXTRA+=("warmup_step=$WARMUP_STEP")
[[ -n "${UPDATE_STEP:-}" ]] && EXTRA+=("update_step=$UPDATE_STEP")

if [[ "$STAGE" == "doremi-step2" ]]; then
  REFERENCE_CHECKPOINT="${REFERENCE_CHECKPOINT:-$WORKSPACE_ROOT/checkpoints/doremi/step1/checkpoint-$TRAIN_STEPS}"
  [[ -f "$REFERENCE_CHECKPOINT/config.json" ]] || {
    echo "missing DoReMi reference checkpoint: $REFERENCE_CHECKPOINT" >&2
    exit 1
  }
  python - "$COMPONENTS_RUNTIME" "$REFERENCE_CHECKPOINT" <<'PY'
from pathlib import Path
import os
import sys
import yaml

path = Path(sys.argv[1])
components = yaml.safe_load(path.read_text())
params = components['mixers']['doremi'].setdefault('params', {})
params['reference_model_path'] = sys.argv[2]
params['scoring_timing'] = os.environ.get('DOREMI_SCORING_TIMING', 'boundary')
params['reuse_proxy_loss'] = os.environ.get('DOREMI_REUSE_PROXY_LOSS', '0').lower() in {'1', 'true', 'yes'}
path.write_text(yaml.safe_dump(components, sort_keys=False))
PY
fi

if [[ "$STAGE" == "doremi-step3" ]]; then
  WEIGHTS_FILE="${DOREMI_WEIGHTS_FILE:-$WORKSPACE_ROOT/checkpoints/doremi/step2/doremi_average_weights.json}"
  if [[ -f "$WEIGHTS_FILE" ]]; then
    WEIGHTS=$(python - "$WEIGHTS_FILE" <<'PY'
import json
import sys
data = json.load(open(sys.argv[1]))
weights = data.get("average_weights") or data.get("weights")
if not weights:
    raise SystemExit("average_weights not found")
print(",".join(f"{float(x):.12g}" for x in weights))
PY
)
    EXTRA+=("init_mixture_proportions=[$WEIGHTS]")
  else
    echo "DoReMi Step 3 weights file is absent: $WEIGHTS_FILE" >&2
    exit 1
  fi
fi

printf '[train] stage=%s config=%s steps=%s output=%s\n' "$STAGE" "$CONFIG" "$TRAIN_STEPS" "$OUTPUT"
FORCE_TORCHRUN=1 dataflex-cli train "$CONFIG" "${EXTRA[@]}"
