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

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p data/downloads/trivia_qa/rc.nocontext data/downloads/models

if [ ! -e data/downloads/trivia_qa/rc.nocontext/validation-00000-of-00001.parquet ]; then
  wget -O data/downloads/trivia_qa/rc.nocontext/validation-00000-of-00001.parquet \
    https://huggingface.co/datasets/mandarjoshi/trivia_qa/resolve/main/rc.nocontext/validation-00000-of-00001.parquet
fi

if [ ! -e data/downloads/models/Qwen3-1.7B/config.json ] || \
   [ ! -e data/downloads/models/Qwen3-1.7B/tokenizer_config.json ] || \
   [ ! -e data/downloads/models/Qwen3-1.7B/tokenizer.json ] || \
   [ ! -e data/downloads/models/Qwen3-1.7B/model.safetensors.index.json ] || \
   [ ! -e data/downloads/models/Qwen3-1.7B/model-00001-of-00002.safetensors ] || \
   [ ! -e data/downloads/models/Qwen3-1.7B/model-00002-of-00002.safetensors ]; then
  huggingface-cli download Qwen/Qwen3-1.7B \
    --local-dir data/downloads/models/Qwen3-1.7B
fi

if [ ! -e data/downloads/models/DeBERTa-v3-base-mnli-fever-anli/config.json ] || \
   [ ! -e data/downloads/models/DeBERTa-v3-base-mnli-fever-anli/tokenizer_config.json ] || \
   [ ! -e data/downloads/models/DeBERTa-v3-base-mnli-fever-anli/tokenizer.json ] || \
   [ ! -e data/downloads/models/DeBERTa-v3-base-mnli-fever-anli/spm.model ] || \
   [ ! -e data/downloads/models/DeBERTa-v3-base-mnli-fever-anli/model.safetensors ]; then
  huggingface-cli download MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli \
    --local-dir data/downloads/models/DeBERTa-v3-base-mnli-fever-anli
fi
