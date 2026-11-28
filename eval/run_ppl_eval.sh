#!/usr/bin/env bash
# Module Q: Standalone Overall Held-Out PPL, Convergence & Non-Degradation Suite.
#
# Examples:
#   # Fast optimized-only PPL comparison (skips slow unoptimized legacy rebuild/FP32 runs):
#   bash eval/run_ppl_eval.sh --tier smoke --suite optimized --gpus 0,1
#
#   # Full non-degradation audit (includes Control vs Opt Q1 equivalence gates + Q2 PPL):
#   bash eval/run_ppl_eval.sh --tier standard --suite full --gpus 0,1,2,3,4,5,6,7
#
#   # Evaluate a single already-trained checkpoint directly:
#   python eval/eval_domain_ppl.py --checkpoint <dir> --tokenizer-dir docker/assets/qwen25-0.5b-from-scratch \
#       --data-manifest runs/eval_suite_smoke/eval_data_manifest.json --output <out.json>
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

if [[ -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
  PYTHON_BIN="$PROJECT_ROOT/.venv/bin/python"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

export PATH="$(dirname "$PYTHON_BIN"):${PATH:-}"
export PYTHONPATH="$PROJECT_ROOT/src:$SCRIPT_DIR:${PYTHONPATH:-}"
exec "$PYTHON_BIN" "$SCRIPT_DIR/ppl_eval_pipeline.py" "$@"
