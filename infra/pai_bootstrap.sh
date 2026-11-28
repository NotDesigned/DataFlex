#!/usr/bin/env bash
set -Eeuo pipefail

# PAI fallback bootstrap for the public PyTorch image.  The production image
# built from Dockerfile already contains these packages; this path is useful
# while validating a job before an ACR image is available.
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1

ARCHIVE="${DATAFLEX_BUNDLE_ARCHIVE:-/mnt/input/dataflex-bundle.tgz}"
STAGE="${DATAFLEX_STAGE:-/tmp/dataflex-stage}"
mkdir -p "$STAGE"
tar -xzf "$ARCHIVE" -C "$STAGE" --strip-components=1

if [[ -e /opt/dataflex && ! -L /opt/dataflex ]]; then
  mv /opt/dataflex /opt/dataflex.image-base
fi
ln -sfn "$STAGE" /opt/dataflex
mkdir -p /opt/assets
ln -sfn /opt/dataflex/docker/assets/qwen25-0.5b-from-scratch /opt/assets/qwen25-0.5b-from-scratch
ln -sfn /opt/dataflex/docker/smoke_data /opt/assets/smoke_data

printf '[bootstrap] host=%s rank-related environment:\n' "${HOSTNAME:-unknown}"
env | sort | grep -E '^(CUDA|MASTER|NODE|NNODE|NPROC|PAI|RANK|WORLD|DLC|NVIDIA)_' || true

# The PAI public image ships CUDA 12.8 PyTorch.  Install the Python packages
# without dependency resolution so pip cannot replace the image's torch stack.
env -u PIP_CONSTRAINT python -m pip install --no-cache-dir --no-deps \
  "transformers==5.6.0" "tokenizers==0.22.2" "huggingface-hub==1.5.0" \
  "regex>=2025.10.22" "accelerate==1.11.0" "tyro==0.8.14" "datasets==4.0.0" \
  "pandas>=2.0.0,<3.0.0" scipy einops sentencepiece tiktoken protobuf \
  uvicorn pydantic fastapi sse-starlette "matplotlib>=3.7.0" fire packaging pyyaml av librosa omegaconf \
  multiprocess xxhash dill==0.3.9 peft==0.18.0 trl==0.24.0 torchdata==0.11.0
python -m pip install --no-cache-dir --no-deps "llamafactory==0.9.5"
python -m pip install --no-cache-dir --no-deps -e /opt/dataflex

# LlamaFactory imports torchaudio from its multimodal module even for text
# pretraining.  The public image's torchaudio CUDA minor does not match torch;
# text-only DataFlex runs need an importable module but never load audio.
python -m pip uninstall -y torchaudio >/dev/null 2>&1 || true
mkdir -p /tmp/torchaudio_stub/torchaudio
cat > /tmp/torchaudio_stub/torchaudio/__init__.py <<'PYTORCHSTUB'
__version__ = "0.0.dataflex-stub"

class _Functional:
    def load(self, *args, **kwargs):
        raise RuntimeError("torchaudio audio loading is unavailable in text-only DataFlex runs")

    def resample(self, *args, **kwargs):
        raise RuntimeError("torchaudio resampling is unavailable in text-only DataFlex runs")

functional = _Functional()
PYTORCHSTUB

export PYTHONPATH=/opt/dataflex/src:/opt/dataflex/vendor/DataFlow:/tmp/torchaudio_stub
if [[ -n "${DATAFLEX_PROFILE_OSS_URI:-}" && ( "${DATAFLEX_PROFILE:-0}" == 1 || "${DATAFLEX_ARTIFACTS_ONLY:-0}" == 1 ) ]]; then
  train_status=0
  env SMOKE=1 PREPARE_DATA_REQUIRED=1 SMOKE_STAGES="${SMOKE_STAGES:-baseline}" \
    /opt/dataflex/docker/entrypoint.sh smoke || train_status=$?
  # PAI gives the master pod this suffix; only it writes the shared trace.
  if [[ "${HOSTNAME:-}" == *-master-0 || "${NNODES:-1}" == 1 ]]; then
    env -u PIP_CONSTRAINT python -m pip install --no-cache-dir \
      oss2==2.19.1 alibabacloud-credentials==1.0.12
    profile_extra_args=()
    [[ "${DATAFLEX_ARTIFACTS_ONLY:-0}" == 1 ]] && profile_extra_args+=(--allow-no-trace)
    IFS=: read -r -a profile_extra_roots <<< "${DATAFLEX_PROFILE_EXTRA_ROOTS:-}"
    for profile_extra_root in "${profile_extra_roots[@]}"; do
      [[ -n "$profile_extra_root" ]] && profile_extra_args+=(--extra-root "$profile_extra_root")
    done
    timeout 120 python /opt/dataflex/infra/upload_profile.py \
      --root "${DATAFLEX_PROFILE_DIR:-$WORKSPACE_ROOT/checkpoints}" \
      --destination "$DATAFLEX_PROFILE_OSS_URI" \
      --endpoint "${DATAFLEX_PROFILE_OSS_ENDPOINT:-https://oss-us-southeast-1-internal.aliyuncs.com}" \
      "${profile_extra_args[@]}"
  fi
  exit "$train_status"
else
  exec env SMOKE=1 PREPARE_DATA_REQUIRED=1 \
    SMOKE_STAGES="${SMOKE_STAGES:-baseline}" \
    /opt/dataflex/docker/entrypoint.sh smoke
fi
