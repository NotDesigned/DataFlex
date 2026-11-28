#!/usr/bin/env bash
# Submit or validate one DataFlex stage on PAI DLC.
#
# Usage:
#   PAI_IMAGE=registry/.../dataflex:tag ./infra/submit_pai_4x4.sh dry-run baseline
#   PAI_IMAGE=registry/.../dataflex:tag ./infra/submit_pai_4x4.sh precheck baseline
#   PAI_IMAGE=registry/.../dataflex:tag ./infra/submit_pai_4x4.sh submit baseline
#
# Optional data mount:
#   PAI_DATA_SOURCE=oss://bucket/prefix ./infra/submit_pai_4x4.sh precheck baseline
#   PAI_DATA_SOURCE=<registered-data-source-id> ...
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=pai_env.sh
source "$SCRIPT_DIR/pai_env.sh"

ACTION="${1:-dry-run}"
STAGE="${2:-baseline}"
IMAGE="${PAI_IMAGE:-}"
[[ -n "$IMAGE" ]] || {
  echo "Set PAI_IMAGE to the pushed DataFlex image." >&2
  exit 2
}
case "$STAGE" in
  baseline|doremi-step1|doremi-step2|doremi-step3|odm) ;;
  *) echo "unsupported stage: $STAGE" >&2; exit 2 ;;
esac
case "$ACTION" in
  dry-run|precheck|submit) ;;
  *) echo "usage: $0 {dry-run|precheck|submit} {baseline|doremi-step1|doremi-step2|doremi-step3|odm}" >&2; exit 2 ;;
esac

JOB_NAME="${PAI_JOB_NAME:-dataflex-qwen25-0.5b-4x4-${STAGE}}"
COMMAND="/opt/dataflex/docker/entrypoint.sh train ${STAGE}"
OVERSOLD_TYPE="${PAI_OVERSOLD_TYPE:-AcceptQuotaOverSold}"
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

args=(
  dlc job submit
  --from-file "$SCRIPT_DIR/pai_job_4x4.yaml"
  --name "$JOB_NAME"
  --image "$IMAGE"
  --command "$COMMAND"
  --region "$PAI_REGION"
  --workspace-id "$PAI_WORKSPACE_ID"
  --resource-id "$PAI_RESOURCE_ID"
  --priority "${PAI_PRIORITY:-6}"
  --user-vpc "{\"VpcId\":\"${PAI_VPC_ID}\",\"SwitchId\":\"${PAI_SWITCH_ID}\",\"SecurityGroupId\":\"${PAI_SECURITY_GROUP_ID}\",\"DefaultRoute\":\"eth0\"}"
  # The H200 quota fixes the card type.  Passing gpu-type=H200 is accepted by
  # the CLI precheck but rejected by this Lingjun CreateJob API (its allowed
  # GPU-type list is empty).
  --role "worker:count=${WORKER_COUNT},cpu=64,memory=512Gi,gpu=${GPUS_PER_WORKER},shared-memory=256Gi,oversold-type=$OVERSOLD_TYPE"
  --settings "{\"EnableTideResource\":true,\"OversoldType\":\"$OVERSOLD_TYPE\",\"EnableRDMA\":true}"
  --env "NNODES=$WORKER_COUNT"
  --env "NPROC_PER_NODE=$GPUS_PER_WORKER"
  --env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES_VALUE"
  --env "MASTER_PORT=${MASTER_PORT:-29500}"
  --env "TORCH_NCCL_ASYNC_ERROR_HANDLING=${PAI_TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
  --env "NCCL_DEBUG=${PAI_NCCL_DEBUG:-WARN}"
  --env "NCCL_IB_DISABLE=${PAI_NCCL_IB_DISABLE:-0}"
  --env "NCCL_P2P_DISABLE=${PAI_NCCL_P2P_DISABLE:-1}"
  --env "NCCL_SHM_DISABLE=${PAI_NCCL_SHM_DISABLE:-1}"
  --env "NCCL_NET=${PAI_NCCL_NET:-IB}"
  --env "NCCL_IB_HCA=${PAI_NCCL_IB_HCA:-mlx5}"
  --env "NCCL_SOCKET_IFNAME=${PAI_NCCL_SOCKET_IFNAME:-net0}"
  --env "WORKSPACE_ROOT=${WORKSPACE_ROOT:-/mnt/workspace}"
  --env "DATA_ROOT=${DATA_ROOT:-/mnt/workspace/raw}"
  --env "MODEL_ROOT=${MODEL_ROOT:-/mnt/workspace/models/qwen25-0.5b-from-scratch}"
)

if [[ -n "${PAI_ALLOW_NODES:-}" ]]; then
  args+=(--allow-nodes "$PAI_ALLOW_NODES")
fi
if [[ -n "${PAI_DENY_NODES:-}" ]]; then
  args+=(--deny-nodes "$PAI_DENY_NODES")
fi
if [[ -n "${PAI_NCCL_DEBUG_SUBSYS:-}" ]]; then
  args+=(--env "NCCL_DEBUG_SUBSYS=$PAI_NCCL_DEBUG_SUBSYS")
fi

if [[ -n "${PAI_DATA_SOURCE:-}" ]]; then
  if [[ "$PAI_DATA_SOURCE" == oss://* || "$PAI_DATA_SOURCE" == http://* || "$PAI_DATA_SOURCE" == https://* ]]; then
    DATA_URI="$PAI_DATA_SOURCE"
    # DLC direct OSS mounts expect the regional internal endpoint. Accept the
    # convenient oss://bucket/prefix form and expand it automatically.
    if [[ "$DATA_URI" == oss://* ]]; then
      OSS_REST="${DATA_URI#oss://}"
      OSS_BUCKET="${OSS_REST%%/*}"
      if [[ "$OSS_BUCKET" != *.oss-*-internal.aliyuncs.com ]]; then
        OSS_PATH="/${OSS_REST#*/}"
        DATA_URI="oss://${OSS_BUCKET}.${PAI_OSS_ENDPOINT}${OSS_PATH}"
      fi
    fi
    args+=(--data-source "uri=${DATA_URI},mount-path=/mnt/workspace,mount-access=RW")
  else
    args+=(--data-source "id=${PAI_DATA_SOURCE},mount-path=/mnt/workspace,mount-access=RW")
  fi
fi

case "$ACTION" in
  dry-run) args+=(--dry-run) ;;
  precheck) args+=(--precheck) ;;
  submit) ;;
esac

exec "$PAI_BIN" "${args[@]}"
