#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: about 5 GB
# Estimated disk usage after extraction: about 6 GB
#
# This portability script writes only to workspace-local paths so a future
# user with just the repository can fetch everything required by the gym.

set -euo pipefail

cd /home/user

mkdir -p data/downloads/trivia_qa/rc.nocontext data/downloads/models

if [ ! -e data/downloads/trivia_qa/rc.nocontext/validation-00000-of-00001.parquet ]; then
  wget -O data/downloads/trivia_qa/rc.nocontext/validation-00000-of-00001.parquet \
    https://huggingface.co/datasets/mandarjoshi/trivia_qa/resolve/main/rc.nocontext/validation-00000-of-00001.parquet
fi

if [ ! -e data/downloads/models/Qwen3-1.7B/config.json ] || \
   [ ! -e data/downloads/models/Qwen3-1.7B/model.safetensors.index.json ] || \
   [ ! -e data/downloads/models/Qwen3-1.7B/model-00001-of-00002.safetensors ] || \
   [ ! -e data/downloads/models/Qwen3-1.7B/model-00002-of-00002.safetensors ]; then
  python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    "Qwen/Qwen3-1.7B",
    local_dir="/home/user/data/downloads/models/Qwen3-1.7B",
    local_dir_use_symlinks=False,
)
PY
fi

if [ ! -e data/downloads/models/DeBERTa-v3-base-mnli-fever-anli/config.json ] || \
   [ ! -e data/downloads/models/DeBERTa-v3-base-mnli-fever-anli/model.safetensors ]; then
  python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
    local_dir="/home/user/data/downloads/models/DeBERTa-v3-base-mnli-fever-anli",
    local_dir_use_symlinks=False,
)
PY
fi
