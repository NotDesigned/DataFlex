#!/usr/bin/env bash
set -Eeuo pipefail

WORKSPACE_ROOT="${WORKSPACE_ROOT:-/mnt/workspace}"
DATA_ROOT="${DATA_ROOT:-${WORKSPACE_ROOT}/raw}"
MODEL_ROOT="${MODEL_ROOT:-${WORKSPACE_ROOT}/models/qwen25-0.5b-from-scratch}"
# Keep the smoke path aligned with train.sh.  The smoke configuration uses
# cutoff_len=128; using the cloud c2048 default here caused a second
# tokenization pass and left the training process looking at a different
# snapshot.
TOKENIZED_PATH="${TOKENIZED_PATH:-${WORKSPACE_ROOT}/tokenized/$([[ "${SPEED_BENCHMARK:-0}" == "1" ]] && echo speed-qwen25-0.5b-c2048 || ([[ "${SMOKE:-0}" == "1" ]] && echo smoke-qwen25-0.5b-c128 || echo qwen25-0.5b-c2048-v1))}"
CONFIG_ROOT="${WORKSPACE_ROOT}/configs"
PREP_ROOT="${WORKSPACE_ROOT}/.dataflex_prepare"
PREPARED_MARKER="${PREP_ROOT}/prepared"
FAILED_MARKER="${PREP_ROOT}/failed"
LOCK_DIR="${PREP_ROOT}/lock"
NODE_RANK="${NODE_RANK:-0}"
SMOKE="${SMOKE:-0}"
PREPARE_DATA_REQUIRED="${PREPARE_DATA_REQUIRED:-1}"

log() { printf '[prepare] %s\n' "$*"; }
die() { printf '[prepare] ERROR: %s\n' "$*" >&2; exit 1; }

mkdir -p "$WORKSPACE_ROOT" "$DATA_ROOT" "$MODEL_ROOT" "$TOKENIZED_PATH" \
  "$WORKSPACE_ROOT/checkpoints" "$WORKSPACE_ROOT/results" "$WORKSPACE_ROOT/logs" "$CONFIG_ROOT" "$PREP_ROOT"

# Only node 0 prepares a shared CPFS workspace. Other nodes wait for its
# marker, which prevents seven tokenizers or seven OSS copies from starting at
# the same time.
if [[ "$NODE_RANK" != "0" ]]; then
  log "node rank ${NODE_RANK} waiting for shared preparation"
  for _ in $(seq 1 3600); do
    [[ -f "$PREPARED_MARKER" ]] && exit 0
    [[ -f "$FAILED_MARKER" ]] && die "node 0 reported preparation failure"
    sleep 1
  done
  die "timed out waiting for node 0 preparation"
fi

if [[ -f "$PREPARED_MARKER" && -f "$TOKENIZED_PATH/dataflex_tokenized.json" ]]; then
  log "workspace and tokenized dataset already exist; skipping preparation"
  exit 0
fi

if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  log "another process owns the preparation lock; waiting"
  for _ in $(seq 1 3600); do
    [[ -f "$PREPARED_MARKER" ]] && exit 0
    [[ -f "$FAILED_MARKER" ]] && die "preparation failed in another process"
    sleep 1
  done
  die "timed out waiting for preparation lock"
fi

cleanup() {
  if [[ "$?" -ne 0 ]]; then
    touch "$FAILED_MARKER"
  fi
  rmdir "$LOCK_DIR" 2>/dev/null || true
}
trap cleanup EXIT

if [[ ! -f "$MODEL_ROOT/config.json" ]]; then
  log "model init is absent; installing the config/tokenizer-only scratch init"
  cp /opt/assets/qwen25-0.5b-from-scratch/* "$MODEL_ROOT/"
fi

for required in config.json tokenizer.json tokenizer_config.json; do
  [[ -f "$MODEL_ROOT/$required" ]] || die "missing model init file: $MODEL_ROOT/$required"
done

if [[ "$SMOKE" == "1" && ! -f "$DATA_ROOT/dataset_info.json" ]]; then
  SMOKE_RAW_SOURCE="${SMOKE_RAW_SOURCE:-/opt/assets/smoke_data}"
  log "SMOKE=1 and no dataset found; installing raw data from $SMOKE_RAW_SOURCE"
  cp "$SMOKE_RAW_SOURCE"/* "$DATA_ROOT/"
  if [[ -f "$SMOKE_RAW_SOURCE/../manifest.json" ]]; then
    cp "$SMOKE_RAW_SOURCE/../manifest.json" "$WORKSPACE_ROOT/results/input_manifest.json"
  fi
fi

if [[ ! -f "$CONFIG_ROOT/components_runtime.yaml" ]]; then
  if [[ "${SPEED_DATASET:-}" == slimpajama-short-v1 ]]; then
    cp /opt/dataflex/docker/configs/components_seven_speed.yaml "$CONFIG_ROOT/components_runtime.yaml"
  elif [[ "${SPEED_BENCHMARK:-0}" == "1" ]]; then
    cp /opt/dataflex/docker/configs/components_speed.yaml "$CONFIG_ROOT/components_runtime.yaml"
  elif [[ "$SMOKE" == "1" ]]; then
    cp /opt/dataflex/configs/components_smoke.yaml "$CONFIG_ROOT/components_runtime.yaml"
    python - "$CONFIG_ROOT/components_runtime.yaml" "$WORKSPACE_ROOT" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
root = sys.argv[2]
text = path.read_text()
text = text.replace("reference_model_path: runs/doremi_step1_qwen25_0.5b/checkpoint-4",
                    f"reference_model_path: {root}/checkpoints/doremi/step1/checkpoint-1")
path.write_text(text)
PY
  else
    cp /opt/dataflex/docker/configs/components_cloud.yaml "$CONFIG_ROOT/components_runtime.yaml"
  fi
fi

if [[ -f "$TOKENIZED_PATH/dataflex_tokenized.json" ]]; then
  log "tokenized snapshot exists; skipping tokenization"
else
  [[ -f "$DATA_ROOT/dataset_info.json" ]] || {
    if [[ "$PREPARE_DATA_REQUIRED" == "1" ]]; then
      die "raw dataset is absent at $DATA_ROOT; mount OSS/CPFS data or set SMOKE=1"
    fi
    log "raw dataset is absent; preparation is allowed to continue without tokenization"
    touch "$PREPARED_MARKER"
    exit 0
  }

  if [[ "${SPEED_DATASET:-}" == slimpajama-short-v1 ]]; then
    TOKENIZE_CONFIG="${TOKENIZE_CONFIG:-/opt/dataflex/docker/configs/seven_speed_baseline.yaml}"
  else
    TOKENIZE_CONFIG="${TOKENIZE_CONFIG:-$([[ "${SPEED_BENCHMARK:-0}" == "1" ]] && echo /opt/dataflex/docker/configs/speed_baseline.yaml || ([[ "$SMOKE" == "1" ]] && echo /opt/dataflex/docker/configs/smoke_baseline.yaml || echo /opt/dataflex/docker/configs/cloud_baseline.yaml))}"
  fi
  log "building tokenized snapshot from $TOKENIZE_CONFIG"
  TOKENIZE_EXTRA=()
  if [[ "$SMOKE" == "1" && -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    TOKENIZE_EXTRA+=(bf16=false use_cpu=true)
  fi
  # On a multi-node DLC job, tokenization is a shared-workspace preparation
  # step, not the training launch.  Keep it single-process or dataflex-cli
  # would inherit NNODES/NPROC_PER_NODE and wait for ranks that are blocked on
  # PREPARED_MARKER.  Local smoke runs keep their original CPU behavior.
  PREPARE_ENV=()
  if [[ "${NNODES:-1}" -gt 1 ]]; then
    PREPARE_ENV+=(NNODES=1 NODE_RANK=0 NPROC_PER_NODE=1 MASTER_ADDR=127.0.0.1)
    if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
      PREPARE_ENV+=(CUDA_VISIBLE_DEVICES=0)
    else
      PREPARE_ENV+=("CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*}")
    fi
  fi
  env "${PREPARE_ENV[@]}" dataflex-cli train "$TOKENIZE_CONFIG" \
      model_name_or_path="$MODEL_ROOT" \
      dataset_dir="$DATA_ROOT" \
      tokenized_path="$TOKENIZED_PATH" \
      output_dir="$PREP_ROOT/tokenize-output" \
      do_train=false \
      do_eval=false \
      train_step=0 \
      num_train_epochs=0.0 \
      save_only_model=true \
      overwrite_output_dir=true \
      "${TOKENIZE_EXTRA[@]}"
fi

[[ -f "$TOKENIZED_PATH/dataflex_tokenized.json" ]] || die "tokenization did not produce dataflex_tokenized.json"
touch "$PREPARED_MARKER"
log "preparation complete"
