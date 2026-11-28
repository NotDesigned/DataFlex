#!/usr/bin/env bash
set -Eeuo pipefail

# Submit the public-image smoke before the custom ACR image is available.
# The bundle is mounted read-only at /mnt/input; CPFS is the shared workspace.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/pai_env.sh"

ACTION="${1:-precheck}"
case "$ACTION" in precheck|submit) ;; *) echo "usage: $0 {precheck|submit}" >&2; exit 2 ;; esac

IMAGE="${PAI_IMAGE:-dsw-registry-vpc.us-southeast-1.cr.aliyuncs.com/pai/pytorch:2.7.0-gpu-py312-cu128-ubuntu24.04-ngc25.03-deep-ep-4d7302ff-1770029761}"
BUNDLE_URI="${PAI_BUNDLE_URI:-oss://ai-oss-h200-1020.oss-us-southeast-1-internal.aliyuncs.com/users/liangluocheng/dataflex-pai-smoke-v5/}"
CPFS_URI="${PAI_CPFS_URI:-bmcpfs://cpfs-450013d67spyphid5xwud-000001.us-southeast-1.cpfs.aliyuncs.com/users/liangluocheng/}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/mnt/workspace/dataflex-4x4-smoke-v3}"
NAME="${PAI_JOB_NAME:-dataflex-4x4-smoke-$(date +%s)}"
WORKER_COUNT="${PAI_WORKER_COUNT:-4}"
GPUS_PER_WORKER="${PAI_GPUS_PER_WORKER:-4}"
case "$GPUS_PER_WORKER" in
  0|1|2|4|8) ;;
  *) echo "PAI H200 quota supports 0, 1, 2, 4, or 8 GPUs per worker; got $GPUS_PER_WORKER" >&2; exit 2 ;;
esac
if [[ -n "${PAI_CUDA_VISIBLE_DEVICES:-}" ]]; then
  CUDA_VISIBLE_DEVICES_VALUE="$PAI_CUDA_VISIBLE_DEVICES"
else
  CUDA_VISIBLE_DEVICES_VALUE="$(seq -s, 0 $((GPUS_PER_WORKER - 1)))"
fi
BOOTSTRAP_TIMEOUT_SECONDS="${PAI_BOOTSTRAP_TIMEOUT_SECONDS:-600}"
[[ "$BOOTSTRAP_TIMEOUT_SECONDS" =~ ^[1-9][0-9]*$ ]] || { echo 'PAI_BOOTSTRAP_TIMEOUT_SECONDS must be a positive integer' >&2; exit 2; }
COMMAND="mkdir -p /tmp/dataflex-package && tar -xzf /mnt/input/dataflex-bundle.tgz -C /tmp/dataflex-package && timeout --signal=TERM $BOOTSTRAP_TIMEOUT_SECONDS bash /tmp/dataflex-package/dataflex-bundle/pai_bootstrap.sh"
if [[ -n "${PAI_CREDENTIAL_CONFIG:-}" ]]; then
  CREDENTIAL_CONFIG="$PAI_CREDENTIAL_CONFIG"
else
  CREDENTIAL_CONFIG='{"AliyunEnvRoleKey":"0","EnableCredentialInject":true,"CredentialConfigItems":[{"Key":"0","Roles":[{"AssumeRoleFor":"5974191806864907","RoleArn":"acs:ram::5974191806864907:role/pai-data-liangluocheng","RoleType":"service"}],"Type":"Role"}]}'
fi
ROLE_SPEC="worker:count=${WORKER_COUNT},cpu=64,memory=512Gi,gpu=${GPUS_PER_WORKER},shared-memory=256Gi,oversold-type=${PAI_OVERSOLD_TYPE:-AcceptQuotaOverSold}"
OVERSOLD_TYPE="${PAI_OVERSOLD_TYPE:-AcceptQuotaOverSold}"

args=(
  dlc job submit
  --name "$NAME"
  --image "$IMAGE"
  --command "$COMMAND"
  --job-type PyTorchJob
  --resource-id "$PAI_RESOURCE_ID"
  --workspace-id "$PAI_WORKSPACE_ID"
  --priority "${PAI_PRIORITY:-6}"
  --max-running-time-minutes "${PAI_MAX_RUNNING_MINUTES:-10}"
  --scheduling-strategy Auto
  --settings "{\"EnableTideResource\":true,\"OversoldType\":\"$OVERSOLD_TYPE\",\"EnableRDMA\":true}"
  --credential-config "$CREDENTIAL_CONFIG"
  --user-vpc "{\"VpcId\":\"$PAI_VPC_ID\",\"SwitchId\":\"$PAI_SWITCH_ID\",\"SecurityGroupId\":\"$PAI_SECURITY_GROUP_ID\",\"DefaultRoute\":\"eth0\"}"
  --role "$ROLE_SPEC"
  --data-source "uri=$BUNDLE_URI,mount-path=/mnt/input,mount-access=RO"
  --data-source "uri=$CPFS_URI,mount-path=/mnt/workspace,mount-access=RW"
  --env "NNODES=$WORKER_COUNT"
  --env "NPROC_PER_NODE=$GPUS_PER_WORKER"
  # Make the four allocated GPUs visible to the public image.  Without this
  # explicit setting the image exposes NVIDIA_VISIBLE_DEVICES but leaves
  # CUDA_VISIBLE_DEVICES empty, and the smoke bootstrap would select CPU mode.
  --env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES_VALUE"
  --env "SMOKE_STAGES=${SMOKE_STAGES:-baseline}"
  --env WORKSPACE_ROOT="$WORKSPACE_ROOT"
  --env "DATA_ROOT=${DATA_ROOT:-$WORKSPACE_ROOT/raw}"
  --env "MODEL_ROOT=${MODEL_ROOT:-$WORKSPACE_ROOT/models/qwen25-0.5b-from-scratch}"
  --env "NCCL_DEBUG=${PAI_NCCL_DEBUG:-WARN}"
  # AcceptQuotaOverSold may place multiple worker pods on one physical host.
  # Use the RDMA/RoCE fabric exposed by EnableRDMA=true and avoid P2P/SHM
  # paths that are not valid across pod namespaces.
  --env "NCCL_P2P_DISABLE=${PAI_NCCL_P2P_DISABLE:-1}"
  --env "NCCL_SHM_DISABLE=${PAI_NCCL_SHM_DISABLE:-1}"
  --env "NCCL_IB_DISABLE=${PAI_NCCL_IB_DISABLE:-0}"
  --env "NCCL_NET=${PAI_NCCL_NET:-IB}"
  --env "NCCL_IB_HCA=${PAI_NCCL_IB_HCA:-mlx5}"
  --env "NCCL_SOCKET_IFNAME=${PAI_NCCL_SOCKET_IFNAME:-net0}"
  --env "DATAFLEX_SKIP_MODEL_SAVE=${PAI_SKIP_MODEL_SAVE:-1}"
  --env "DATAFLEX_SAVE_WAIT_SECONDS=${PAI_SAVE_WAIT_SECONDS:-1800}"
  --env "TORCH_NCCL_ASYNC_ERROR_HANDLING=${PAI_TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
  --env UCX_TLS=sm,self,tcp
  --env UCX_MEMTYPE_CACHE=n
)
if [[ "$WORKER_COUNT" == 1 ]]; then
  # A single-pod torchrun group always has node rank zero, regardless of the
  # cloud pod's worker/master naming convention.
  args+=(--env NODE_RANK=0)
fi
if [[ -n "${PAI_SMOKE_DATA_URI:-}" ]]; then
  args+=(--data-source "uri=$PAI_SMOKE_DATA_URI,mount-path=/mnt/smoke-data,mount-access=RO")
  args+=(--env "SMOKE_RAW_SOURCE=/mnt/smoke-data/raw")
fi
if [[ -n "${PAI_ALLOW_NODES:-}" ]]; then
  args+=(--allow-nodes "$PAI_ALLOW_NODES")
fi
if [[ -n "${PAI_DENY_NODES:-}" ]]; then
  args+=(--deny-nodes "$PAI_DENY_NODES")
fi
if [[ -n "${PAI_NCCL_DEBUG_SUBSYS:-}" ]]; then
  args+=(--env "NCCL_DEBUG_SUBSYS=$PAI_NCCL_DEBUG_SUBSYS")
fi
[[ -n "${SPEED_BENCHMARK:-}" ]] && args+=(--env "SPEED_BENCHMARK=$SPEED_BENCHMARK")
[[ -n "${TRAIN_STEPS:-}" ]] && args+=(--env "TRAIN_STEPS=$TRAIN_STEPS")
[[ -n "${SAVE_STEPS:-}" ]] && args+=(--env "SAVE_STEPS=$SAVE_STEPS")
[[ -n "${REFERENCE_CHECKPOINT:-}" ]] && args+=(--env "REFERENCE_CHECKPOINT=$REFERENCE_CHECKPOINT")
[[ -n "${SKIP_EXISTING:-}" ]] && args+=(--env "SKIP_EXISTING=$SKIP_EXISTING")
for key in SPEED_DATASET TOKENIZED_PATH BENCHMARK_AB TRAIN_OUTPUT_SUFFIX WARMUP_STEP UPDATE_STEP DOREMI_SCORING_TIMING DOREMI_REUSE_PROXY_LOSS DATAFLEX_REUSE_MIXTURE_LOADER DATAFLEX_DOREMI_PLAN_STEPS DATAFLEX_ODM_FORWARD_PREFETCH DATAFLEX_BENCHMARK_WARMUP_STEPS DATAFLEX_BENCHMARK_SEQUENCE_LENGTH DATAFLEX_PROFILE DATAFLEX_PROFILE_DIR DATAFLEX_PROFILE_WAIT DATAFLEX_PROFILE_WARMUP DATAFLEX_PROFILE_ACTIVE DATAFLEX_PROFILE_OSS_URI DATAFLEX_PROFILE_OSS_ENDPOINT DATAFLEX_PROFILE_EXTRA_ROOTS DATAFLEX_ARTIFACTS_ONLY DATAFLEX_DEBUG_STACK_SECONDS; do
  [[ -n "${!key:-}" ]] && args+=(--env "$key=${!key}")
done
[[ "$ACTION" == precheck ]] && args+=(--precheck)
[[ -n "${DATAFLEX_DOREMI_FORWARD_PREFETCH:-}" ]] && args+=(--env "DATAFLEX_DOREMI_FORWARD_PREFETCH=$DATAFLEX_DOREMI_FORWARD_PREFETCH")
exec "$PAI_BIN" --config-dir "$PAI_CONFIG_DIR" --region "$PAI_REGION" "${args[@]}"
