#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/pai_env.sh"

ACTION="${1:-precheck}"
case "$ACTION" in precheck|submit) ;; *) echo "usage: $0 {precheck|submit}" >&2; exit 2 ;; esac

IMAGE="${PAI_IMAGE:-dsw-registry-vpc.us-southeast-1.cr.aliyuncs.com/pai/pytorch:2.7.0-gpu-py312-cu128-ubuntu24.04-ngc25.03-deep-ep-4d7302ff-1770029761}"
NAME="${PAI_JOB_NAME:-dataflex-nccl-diag-$(date +%s)}"
WORKER_COUNT="${PAI_WORKER_COUNT:-4}"
GPUS_PER_WORKER="${PAI_GPUS_PER_WORKER:-4}"
case "$GPUS_PER_WORKER" in
  1|2|4|8) ;;
  *) echo "PAI H200 quota supports 1, 2, 4, or 8 GPUs per worker; got $GPUS_PER_WORKER" >&2; exit 2 ;;
esac
CUDA_VISIBLE_DEVICES_VALUE="${PAI_CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((GPUS_PER_WORKER - 1)))}"
OVERSOLD_TYPE="${PAI_OVERSOLD_TYPE:-AcceptQuotaOverSold}"
SCRIPT_B64="$(base64 -w0 "$SCRIPT_DIR/nccl_diag.py")"

COMMAND="echo $SCRIPT_B64 | base64 -d > /tmp/nccl_diag.py; NR=\"\${NODE_RANK:-\${PAI_NODE_RANK:-}}\"; if [ -z \"\$NR\" ]; then case \"\${HOSTNAME:-}\" in *-master-0) NR=0 ;; *-worker-*) IDX=\"\${HOSTNAME##*-}\"; NR=\$((IDX + 1)) ;; *) NR=0 ;; esac; fi; echo \"[diag-launch] host=\${HOSTNAME:-} node_rank=\$NR master=\${MASTER_ADDR:-}:\${MASTER_PORT:-29500}\"; exec torchrun --nnodes=\${NNODES} --nproc_per_node=\${NPROC_PER_NODE} --node_rank=\$NR --master_addr=\${MASTER_ADDR} --master_port=\${MASTER_PORT:-29500} /tmp/nccl_diag.py"

args=(
  dlc job submit
  --name "$NAME"
  --image "$IMAGE"
  --command "$COMMAND"
  --job-type PyTorchJob
  --resource-id "$PAI_RESOURCE_ID"
  --workspace-id "$PAI_WORKSPACE_ID"
  --priority "${PAI_PRIORITY:-6}"
  --scheduling-strategy Auto
  --settings "{\"EnableTideResource\":true,\"OversoldType\":\"$OVERSOLD_TYPE\",\"EnableRDMA\":true}"
  --user-vpc "{\"VpcId\":\"$PAI_VPC_ID\",\"SwitchId\":\"$PAI_SWITCH_ID\",\"SecurityGroupId\":\"$PAI_SECURITY_GROUP_ID\",\"DefaultRoute\":\"eth0\"}"
  --role "worker:count=${WORKER_COUNT},cpu=64,memory=512Gi,gpu=${GPUS_PER_WORKER},shared-memory=256Gi,oversold-type=$OVERSOLD_TYPE"
  --env "NNODES=$WORKER_COUNT"
  --env "NPROC_PER_NODE=$GPUS_PER_WORKER"
  --env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES_VALUE"
  --env "NCCL_DEBUG=${PAI_NCCL_DEBUG:-INFO}"
  --env "NCCL_DEBUG_SUBSYS=${PAI_NCCL_DEBUG_SUBSYS:-INIT,NET}"
  --env "NCCL_IB_DISABLE=${PAI_NCCL_IB_DISABLE:-0}"
  --env "NCCL_P2P_DISABLE=${PAI_NCCL_P2P_DISABLE:-1}"
  --env "NCCL_SHM_DISABLE=${PAI_NCCL_SHM_DISABLE:-1}"
  --env "NCCL_ASYNC_ERROR_HANDLING=${PAI_NCCL_ASYNC_ERROR_HANDLING:-1}"
  --env "TORCH_NCCL_ASYNC_ERROR_HANDLING=${PAI_TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
  --env "DIAG_TIMEOUT=${PAI_DIAG_TIMEOUT:-90}"
)
[[ -n "${PAI_NCCL_SOCKET_IFNAME:-}" ]] && args+=(--env "NCCL_SOCKET_IFNAME=$PAI_NCCL_SOCKET_IFNAME")
[[ -n "${PAI_NCCL_NET:-}" ]] && args+=(--env "NCCL_NET=$PAI_NCCL_NET")
[[ -n "${PAI_NCCL_IB_HCA:-}" ]] && args+=(--env "NCCL_IB_HCA=$PAI_NCCL_IB_HCA")
[[ -n "${PAI_ALLOW_NODES:-}" ]] && args+=(--allow-nodes "$PAI_ALLOW_NODES")
[[ -n "${PAI_DENY_NODES:-}" ]] && args+=(--deny-nodes "$PAI_DENY_NODES")
[[ "$ACTION" == precheck ]] && args+=(--precheck)

exec "$PAI_BIN" --config-dir "$PAI_CONFIG_DIR" --region "$PAI_REGION" "${args[@]}"
