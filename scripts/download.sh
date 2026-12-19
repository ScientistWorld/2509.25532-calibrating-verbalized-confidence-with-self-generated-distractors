#!/bin/bash
# Download the models this gym needs into data/downloads/ (gitignored).
# Run on a node with internet access before submitting compute jobs.
# Idempotent: files that already exist are skipped.
#
#   data/downloads/models/Qwen3-8B                         answer + verbalized-confidence model (~16.4 GB)
#   data/downloads/models/DeBERTa-v3-base-mnli-fever-anli  NLI model (~0.7 GB)
#
# The gym's questions, fixed main answers and train labels are committed under
# data/triviaqa_qwen3_8b/; nothing else is needed to run a method or the scorers.
# Maintainers rebuilding the gym itself: GYM_REBUILD=1 additionally fetches the
# TriviaQA source split and the label judge (eval/test/build/fetch.sh).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

fetch_hf() {  # fetch_hf <repo> <dest dir> <file>...
  local repo="$1" dest="$2"
  shift 2
  mkdir -p "$dest"
  for f in "$@"; do
    if [ -s "$dest/$f" ]; then continue; fi
    echo "fetching $repo/$f"
    curl -fL --retry 10 --retry-all-errors -C - -o "$dest/$f.part" "https://huggingface.co/$repo/resolve/main/$f"
    mv "$dest/$f.part" "$dest/$f"
  done
}

fetch_hf Qwen/Qwen3-8B data/downloads/models/Qwen3-8B \
  LICENSE config.json generation_config.json merges.txt vocab.json tokenizer.json \
  tokenizer_config.json model.safetensors.index.json \
  model-00001-of-00005.safetensors model-00002-of-00005.safetensors \
  model-00003-of-00005.safetensors model-00004-of-00005.safetensors \
  model-00005-of-00005.safetensors

fetch_hf MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli data/downloads/models/DeBERTa-v3-base-mnli-fever-anli \
  added_tokens.json config.json model.safetensors special_tokens_map.json spm.model \
  tokenizer.json tokenizer_config.json

if [ "${GYM_REBUILD:-0}" = "1" ] && [ -f eval/test/build/fetch.sh ]; then
  bash eval/test/build/fetch.sh
fi
