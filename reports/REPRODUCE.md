# Distributed reproduction guide

Run the local installation and smoke test in the [project README](../README.md#csci5540-project-reproducing-the-final-report) first. The local tests use a document split. The distributed benchmarks use the entire two-domain demo input in `docker/smoke_data` and a separate scratch reference. The following commands cover Tables 1, 4 and 5. They launch training on resources you already have. Use a fresh shared directory for each experiment.

## Prepare a container

Use a Linux container with the CUDA 12.8 driver interface and the Python environment from Step 1. Mount or copy the checkout to `/opt/dataflex` and a writable shared volume to `/mnt/workspace`. Run these commands inside each container. Provide the same workspace name on every rank.

```bash
cd /opt/dataflex
export PATH="/opt/dataflex/.venv/bin:$PATH"
mkdir -p /opt/assets
ln -sfnT /opt/dataflex/docker/assets/qwen25-0.5b-from-scratch /opt/assets/qwen25-0.5b-from-scratch
ln -sfnT /opt/dataflex/docker/smoke_data /opt/assets/smoke_data
export SMOKE=1 SPEED_BENCHMARK=1 TRAIN_STEPS=100 SAVE_STEPS=1000000
export DATAFLEX_SKIP_MODEL_SAVE=1 DATAFLEX_BENCHMARK_SEQUENCE_LENGTH=2048
export DATAFLEX_BENCHMARK_WARMUP_STEPS=20
export DATAFLEX_FUSED_CE=eager DATAFLEX_EMPTY_CACHE_ON_UPDATE=1
export DATAFLEX_DOREMI_REFERENCE_DTYPE=proxy_storage DATAFLEX_DOREMI_INFERENCE_MODE=0
```

The last two lines select the earlier eager-loss, FP32-reference execution path for the archived cluster protocols. Newer trainer revisions include additional optimizations. The recorded measurements below are the reference for the original runs. Keep the demo input and reference separate from the seven-domain throughput example in Section 5.3.

## Table 5 on one host with eight GPUs

```bash
export WORKSPACE_ROOT=/mnt/workspace/dataflex-table5
export NNODES=1 NODE_RANK=0 NPROC_PER_NODE=8 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export MASTER_ADDR=127.0.0.1 MASTER_PORT=29500
BENCHMARK_AB=unified-ablation bash docker/entrypoint.sh smoke
```

The [driver](../docker/benchmark_unified.sh) prepares a reference and a three-step preflight, then executes 45 measurements. The baseline has three runs. ODM has two intervals, three variants and three rounds. DoReMi has two plan lengths, four variants and three rounds. Each `steady_state_timing.json` under `$WORKSPACE_ROOT/checkpoints` reports 640 timed samples divided by maximum rank elapsed time. Exclude the preflight and reference. For each configuration take the median of three rates, then divide by the corresponding control median and subtract one.

[Archived per-run data and medians](evidence/unified-1x8-v24-summary.json) include both the prefetch flags and event counts. A full-run DoReMi plan executes zero boundary prefetches.

## Tables 1 and 4 on four workers with four GPUs each

Run each block on all four workers. Set `NODE_RANK` to a different integer from 0 through 3 on each worker, and `MASTER_ADDR` to a network address for worker 0 reachable from the other workers. The original four pods shared two hosts. Use network settings appropriate for your cluster.

```bash
export NNODES=4 NPROC_PER_NODE=4 CUDA_VISIBLE_DEVICES=0,1,2,3
export MASTER_PORT=29501
export NODE_RANK="${NODE_RANK:?Set this worker rank}"
export MASTER_ADDR="${MASTER_ADDR:?Set the worker zero address}"
export WORKSPACE_ROOT=/mnt/workspace/dataflex-reference
DATAFLEX_SKIP_MODEL_SAVE=0 SMOKE_STAGES=doremi-step1 bash docker/entrypoint.sh smoke
export REFERENCE_CHECKPOINT="$WORKSPACE_ROOT/checkpoints/doremi/step1"
test -f "$REFERENCE_CHECKPOINT/config.json"
```

Wait for all workers to finish the reference before starting the following blocks. Each invocation uses its own output directory. Run them in the same order on each worker.

```bash
WORKSPACE_ROOT=/mnt/workspace/dataflex-profile TRAIN_STEPS=20 \
  DATAFLEX_BENCHMARK_WARMUP_STEPS=0 DATAFLEX_PROFILE=1 \
  DATAFLEX_PROFILE_WAIT=13 DATAFLEX_PROFILE_WARMUP=1 DATAFLEX_PROFILE_ACTIVE=4 \
  WARMUP_STEP=5 UPDATE_STEP=10 DOREMI_SCORING_TIMING=boundary \
  SMOKE_STAGES=doremi-step2 bash docker/entrypoint.sh smoke

WORKSPACE_ROOT=/mnt/workspace/dataflex-odm WARMUP_STEP=5 UPDATE_STEP=10 \
  BENCHMARK_AB=odm-loader bash docker/entrypoint.sh smoke
WORKSPACE_ROOT=/mnt/workspace/dataflex-stress WARMUP_STEP=5 UPDATE_STEP=1 \
  BENCHMARK_AB=doremi-threeway-balanced bash docker/entrypoint.sh smoke
WORKSPACE_ROOT=/mnt/workspace/dataflex-sweep \
  BENCHMARK_AB=doremi-plan-sweep bash docker/entrypoint.sh smoke
```

- Table 1 uses [rank-zero CPU ranges](profiles/doremi-boundary-v17/profile_summary.json) from the profile run. For trace analysis, see [the SQL queries](profile_queries.sql).
- Table 4 uses 1,600 divided by the full Trainer runtime in `all_results.json` for [ODM](profiles/doremi-boundary-v17/root-1/checkpoints/odm/) and the [one-step DoReMi test](evidence/doremi-balanced-v19-independent-check.json).
- For the [10-, 50- and 100-step sweep](evidence/doremi-plan-v20-summary.json), use `samples_per_second` from `steady_state_timing.json` for steps 21–100. The [aggregation script](summarize_doremi_plan_sweep.py) expects a parent containing `root-0/checkpoints`.

## Adapting the archival PAI jobs

The scripts named `reports/reproduce_*.sh` record the original submissions. Some assign project-specific paths inside the script, and `reproduce_commands.sh` submits jobs immediately. For an independent deployment, use the container commands above with your scheduler, or copy the appropriate PAI recipe and replace its embedded values before running it.

1. Select your workspace, resource group, VPC, switch, security group and role through the settings in [pai_env.sh](../infra/pai_env.sh) and [submit_pai_smoke_4x4.sh](../infra/submit_pai_smoke_4x4.sh). Keep credentials in a private file outside the checkout. Set `PAI_BIN`, `PAI_CONFIG_DIR`, `ALIYUN_ACCESS_KEY_FILE`, `PAI_CREDENTIAL_CONFIG` and the regional image for your account.
2. Point `PAI_CPFS_URI` to a writable shared mount. Set `WORKSPACE_ROOT` under `/mnt/workspace`. Remove the historical `DATA_ROOT`, `TOKENIZED_PATH` and `MODEL_ROOT` assignments to let the preparation script initialize new copies. Set `REFERENCE_CHECKPOINT` to the saved reference above for 16-GPU runs.
3. For the public-image bootstrap, upload a tarball named `dataflex-bundle.tgz` to your own `PAI_BUNDLE_URI` prefix. The archive must contain the checkout under `dataflex-bundle/` and a copy of `infra/pai_bootstrap.sh` at `dataflex-bundle/pai_bootstrap.sh`. Use your own writable output prefix for `DATAFLEX_PROFILE_OSS_URI`, or omit the export settings and read results from the shared volume.
4. Use `precheck` on the adapted single-job wrapper before `submit`. Run the reference first for the four-worker tests. The eight-GPU driver trains its own reference.
