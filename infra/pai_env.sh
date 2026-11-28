#!/usr/bin/env bash
# Load the local PAI CLI and the account credentials without copying a secret
# into the repository or into the PAI profile.
set -Eeuo pipefail

PAI_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PAI_BIN="${PAI_BIN:-${PAI_PROJECT_ROOT}/.pai-cli/pai-linux-amd64}"
PAI_CONFIG_DIR="${PAI_CONFIG_DIR:-${PAI_PROJECT_ROOT}/.pai-cli-config}"

[[ -x "$PAI_BIN" ]] || {
  echo "PAI CLI is missing: $PAI_BIN" >&2
  echo "Download pai-linux-amd64 from the PAI installation page first." >&2
  return 1 2>/dev/null || exit 1
}
[[ -r "${ALIYUN_ACCESS_KEY_FILE:-$HOME/secret/AccessKey}" ]] || {
  echo "AccessKey file is missing or unreadable: ${ALIYUN_ACCESS_KEY_FILE:-$HOME/secret/AccessKey}" >&2
  return 1 2>/dev/null || exit 1
}

export PAI_BIN PAI_CONFIG_DIR
export ALIBABA_CLOUD_ACCESS_KEY_ID="$(sed -n '1p' "${ALIYUN_ACCESS_KEY_FILE:-$HOME/secret/AccessKey}")"
export ALIBABA_CLOUD_ACCESS_KEY_SECRET="$(sed -n '2p' "${ALIYUN_ACCESS_KEY_FILE:-$HOME/secret/AccessKey}")"

# These defaults are the values discovered from the account. They can be
# overridden for another workspace or resource quota at invocation time.
export PAI_REGION="${PAI_REGION:-us-southeast-1}"
export PAI_WORKSPACE_ID="${PAI_WORKSPACE_ID:-253}"
export PAI_RESOURCE_ID="${PAI_RESOURCE_ID:-quota6ansazrfpce}"
export PAI_OSS_ENDPOINT="${PAI_OSS_ENDPOINT:-oss-${PAI_REGION}-internal.aliyuncs.com}"
# The H200 quota's VPC is also the VPC of the discovered BMCPFS file system.
# Supplying it on the DLC request is required for CPFS mounts.
export PAI_VPC_ID="${PAI_VPC_ID:-vpc-3uftr9dfv0rd5dtncu784}"
export PAI_SWITCH_ID="${PAI_SWITCH_ID:-vsw-3ufjqced83137z81bnqrx}"
export PAI_SECURITY_GROUP_ID="${PAI_SECURITY_GROUP_ID:-sg-3uf67tgn1atarz7w0wm3}"

pai() {
  "$PAI_BIN" "$@"
}
