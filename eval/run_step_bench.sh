#!/usr/bin/env bash
# Module S: Standalone Per-Step Speed, Latency (p50/p95/boundary) & GPU VRAM Benchmark.
# Runs short steady-state windows without checkpoint saving or waiting for full training.
#
# Examples:
#   bash eval/run_step_bench.sh --tier smoke --gpus 0,1
#   bash eval/run_step_bench.sh --tier standard --preset full_ladder --gpus 0,1
#   bash eval/run_step_bench.sh --variants O0_rebuild,O5_p0_p1_full --steps 20 --warmup 4 --gpus 1
#   bash eval/run_step_bench.sh --list-variants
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
exec "$PYTHON_BIN" "$SCRIPT_DIR/bench_step_pipeline.py" "$@"
