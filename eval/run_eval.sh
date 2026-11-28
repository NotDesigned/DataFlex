#!/usr/bin/env bash
# Unified Dispatcher for DataFlex Decoupled Evaluation Suite.
#
# Modes (--mode):
#   step : Run ONLY Module S (per-step speed, p50/p95 latency, boundary overhead & GPU VRAM)
#   ppl  : Run ONLY Module Q (overall held-out multi-domain PPL, DoReMi 3-stage & Q1 gates)
#   all  : Run Module S then Module Q and merge into a unified report (default)
#
# Examples:
#   bash eval/run_eval.sh --mode step --tier smoke --gpus 0,1
#   bash eval/run_eval.sh --mode ppl  --tier smoke --suite optimized --gpus 0,1
#   bash eval/run_eval.sh --mode all  --tier standard --gpus 0,1,2,3,4,5,6,7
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

MODE="all"
TIER="smoke"
PASS_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="$2"
      shift 2
      ;;
    --tier)
      TIER="$2"
      PASS_ARGS+=("$1" "$2")
      shift 2
      ;;
    *)
      PASS_ARGS+=("$1")
      shift
      ;;
  esac
done

case "$MODE" in
  step)
    exec bash "$SCRIPT_DIR/run_step_bench.sh" "${PASS_ARGS[@]}"
    ;;
  ppl)
    exec bash "$SCRIPT_DIR/run_ppl_eval.sh" "${PASS_ARGS[@]}"
    ;;
  all)
    bash "$SCRIPT_DIR/run_step_bench.sh" "${PASS_ARGS[@]}"
    bash "$SCRIPT_DIR/run_ppl_eval.sh" "${PASS_ARGS[@]}"
    WORKSPACE="$PROJECT_ROOT/runs/eval_suite_${TIER}"
    "$PYTHON_BIN" - "$WORKSPACE" "$SCRIPT_DIR" <<'PY'
import json, subprocess, sys
from pathlib import Path

ws = Path(sys.argv[1])
eval_dir = Path(sys.argv[2])
s_meta = json.loads((ws / "step_bench_manifest.json").read_text(encoding="utf-8"))
q_meta = json.loads((ws / "ppl_eval_manifest.json").read_text(encoding="utf-8"))
merged = {
    "mode": "all",
    "tier": s_meta["tier"],
    "model": s_meta["model"],
    "cutoff_len": s_meta["cutoff_len"],
    "world_size": s_meta["world_size"],
    "domains": s_meta["domains"],
    "speed_runs": s_meta.get("speed_runs", []),
    "quality_runs": q_meta.get("quality_runs", []),
}
merged_path = ws / "eval_run_manifest.json"
merged_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
subprocess.run(
    [
        sys.executable,
        str(eval_dir / "audit_non_degradation.py"),
        "--run-manifest",
        str(merged_path),
        "--output-dir",
        str(ws / "reports"),
        "--prefix",
        "eval",
    ],
    check=True,
)
PY
    ;;
  *)
    echo "Unknown --mode '$MODE' (expected: step | ppl | all)" >&2
    exit 1
    ;;
esac
