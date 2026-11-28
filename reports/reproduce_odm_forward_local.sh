#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PATH="$PWD/.venv/bin:$PATH" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}" OMP_NUM_THREADS=4
export DATAFLEX_REUSE_MIXTURE_LOADER=1 DATAFLEX_SKIP_MODEL_SAVE=1 FORCE_TORCHRUN=1 NPROC_PER_NODE=1 NNODES=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export DATAFLEX_BENCHMARK_WARMUP_STEPS=20 DATAFLEX_BENCHMARK_SEQUENCE_LENGTH=2048
# Requires the local c2048 snapshot prepared for this experiment.
# Outputs are kept apart from cloud /mnt/workspace paths.
for round in 1 2 3; do
  if [[ "$round" == 2 ]]; then variants=(early:1 late:0); windows=(10 1); else variants=(late:0 early:1); windows=(1 10); fi
  for window in "${windows[@]}"; do
    for variant in "${variants[@]}"; do
      IFS=: read -r name early <<< "$variant"
      suffix="w$window/r$round-$name"
      printf 'START %s\n' "$suffix"
      DATAFLEX_ODM_FORWARD_PREFETCH="$early" dataflex-cli train docker/configs/speed_odm.yaml \
        model_name_or_path="$PWD/docker/assets/qwen25-0.5b-from-scratch" \
        dataset_dir="$PWD/.simulated_workspace/raw" \
        tokenized_path="$PWD/.simulated_workspace/odm-forward-v21/tokenized/c2048" \
        output_dir="$PWD/.simulated_workspace/odm-forward-v21/checkpoints/$suffix" \
        components_cfg_file="$PWD/docker/configs/components_speed.yaml" \
        train_step=100 warmup_step=5 update_step="$window" overwrite_output_dir=true \
        > "/tmp/dataflex-forward-local-w$window-r$round-$name.log" 2>&1
      printf 'DONE %s\n' "$suffix"
    done
  done
done
