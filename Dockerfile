# DataFlex + DataFlow training/evaluation image.
# The cloud platform mounts a durable/shared workspace at /mnt/workspace.
# Large datasets and checkpoints are intentionally copied at runtime.
FROM python:3.12-slim-bookworm

ARG INSTALL_DATAFLOW_EVAL=0

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/mnt/workspace/cache/huggingface \
    HF_DATASETS_CACHE=/mnt/workspace/cache/huggingface/datasets \
    TRANSFORMERS_CACHE=/mnt/workspace/cache/huggingface/transformers \
    TOKENIZERS_PARALLELISM=false \
    PYTHONPATH=/opt/dataflex/src:/opt/dataflex/vendor/DataFlow

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        git \
        libgomp1 \
        libglib2.0-0 \
        libgl1 \
        ffmpeg \
        curl \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:${PATH}

WORKDIR /opt/dataflex
COPY requirements.txt pyproject.toml README.md MANIFEST.in ./

# Install the CUDA-enabled PyTorch build before DataFlex dependencies.  These
# versions match DataFlex/LlamaFactory's declared torchvision/torchaudio
# window, so the later dependency install does not download a second PyTorch
# stack. The wheels carry the CUDA runtime; the cloud host only needs a
# compatible NVIDIA driver and container runtime.
RUN pip install --upgrade pip wheel setuptools \
    && pip install --index-url https://download.pytorch.org/whl/cu124 \
        torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0

COPY src ./src
COPY configs ./configs
COPY data ./data
COPY infra ./infra
COPY tools ./tools
COPY skills ./skills
COPY docker ./docker
COPY vendor/DataFlow ./vendor/DataFlow

RUN pip install -e . \
    && pip install --no-cache-dir "lm-eval[hf]>=0.4.7,<0.5" \
    && pip install --no-cache-dir --no-deps -e ./vendor/DataFlow \
    && pip install --no-cache-dir \
        colorama \
        pandas \
        pyarrow \
        rich \
        typer \
        requests

# DataFlow's full evaluation extra pulls vLLM and its broader data-processing
# stack.  It is optional because the paper benchmark uses lm-eval and a full
# vLLM install is large and can conflict with a platform's CUDA stack.
RUN if [ "${INSTALL_DATAFLOW_EVAL}" = "1" ]; then \
        pip install --no-cache-dir -e "./vendor/DataFlow[eval]"; \
    fi

RUN mkdir -p /mnt/workspace /opt/assets/qwen25-0.5b-from-scratch /opt/assets/smoke_data \
    && cp docker/assets/qwen25-0.5b-from-scratch/* /opt/assets/qwen25-0.5b-from-scratch/ \
    && cp docker/smoke_data/* /opt/assets/smoke_data/

RUN chmod +x docker/*.sh

ENTRYPOINT ["/opt/dataflex/docker/entrypoint.sh"]
CMD ["shell"]
