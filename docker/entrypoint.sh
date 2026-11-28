#!/usr/bin/env bash
set -Eeuo pipefail

case "${1:-shell}" in
  prepare)
    exec /opt/dataflex/docker/prepare_workspace.sh
    ;;
  train)
    shift
    exec /opt/dataflex/docker/train.sh "$@"
    ;;
  evaluate|eval)
    shift
    exec /opt/dataflex/docker/evaluate.sh "$@"
    ;;
  smoke)
    export SMOKE=1 PREPARE_DATA_REQUIRED=1 SKIP_EXISTING="${SKIP_EXISTING:-1}"
    /opt/dataflex/docker/prepare_workspace.sh
    if [[ -n "${BENCHMARK_AB:-}" ]]; then
      exec /opt/dataflex/docker/benchmark_ab.sh "$BENCHMARK_AB"
    fi
    IFS=',' read -r -a stages <<< "${SMOKE_STAGES:-baseline}"
    for stage in "${stages[@]}"; do
      /opt/dataflex/docker/train.sh "$stage"
    done
    ;;
  version)
    python - <<'PY'
import importlib.metadata
print("dataflex", importlib.metadata.version("dataflex"))
try:
    print("open-dataflow", importlib.metadata.version("open-dataflow"))
except importlib.metadata.PackageNotFoundError:
    print("open-dataflow source present; optional runtime dependencies not installed")
PY
    ;;
  shell)
    exec /bin/bash
    ;;
  *)
    exec "$@"
    ;;
esac
