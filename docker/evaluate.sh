#!/usr/bin/env bash
set -Eeuo pipefail

WORKSPACE_ROOT="${WORKSPACE_ROOT:-/mnt/workspace}"
MODEL_DIR="${1:-${WORKSPACE_ROOT}/checkpoints/baseline}"
OUTPUT_DIR="${EVAL_OUTPUT_DIR:-${WORKSPACE_ROOT}/results/$(basename "$MODEL_DIR")/lm_eval}"
TASKS="${EVAL_TASKS:-arc_challenge,arc_easy,mmlu,hellaswag,winogrande}"

[[ -f "$MODEL_DIR/config.json" ]] || { echo "model directory is missing config.json: $MODEL_DIR" >&2; exit 1; }
mkdir -p "$OUTPUT_DIR"

printf '[eval] model=%s tasks=%s output=%s\n' "$MODEL_DIR" "$TASKS" "$OUTPUT_DIR"
lm_eval \
  --model hf \
  --model_args "pretrained=$MODEL_DIR,trust_remote_code=True,dtype=bfloat16" \
  --tasks "$TASKS" \
  --device cuda:0 \
  --batch_size auto \
  --output_path "$OUTPUT_DIR" \
  --log_samples

# DataFlow's local evaluation pipeline is available when the image was built
# with INSTALL_DATAFLOW_EVAL=1.  It expects a user-provided eval_local.py in
# the workspace because its judge model and benchmark schema are experiment-
# specific.
if [[ -n "${DATAFLOW_EVAL_CONFIG:-}" ]]; then
  command -v dataflow >/dev/null || { echo "dataflow CLI is not installed in this image" >&2; exit 1; }
  cp "$DATAFLOW_EVAL_CONFIG" "$WORKSPACE_ROOT/eval_local.py"
  (cd "$WORKSPACE_ROOT" && dataflow eval local)
fi
