#!/bin/bash
# Gym construction only: fetch the TriviaQA source split (holds the test gold
# answers) and the label judge into eval/test/build/_downloads/ (gitignored).

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
D="$HERE/_downloads"

P="$D/trivia_qa/rc.nocontext/validation-00000-of-00001.parquet"
if [ ! -s "$P" ]; then
  mkdir -p "$(dirname "$P")"
  curl -fL --retry 10 --retry-all-errors -C - -o "$P.part" \
    https://huggingface.co/datasets/mandarjoshi/trivia_qa/resolve/main/rc.nocontext/validation-00000-of-00001.parquet
  mv "$P.part" "$P"
fi

# Llama-3.1-8B-Instruct (the paper's TriviaQA judge), from an ungated public mirror.
J="$D/Meta-Llama-3.1-8B-Instruct"
mkdir -p "$J"
for f in config.json generation_config.json model.safetensors.index.json special_tokens_map.json \
         tokenizer.json tokenizer_config.json model-00001-of-00004.safetensors \
         model-00002-of-00004.safetensors model-00003-of-00004.safetensors \
         model-00004-of-00004.safetensors; do
  if [ -s "$J/$f" ]; then continue; fi
  curl -fL --retry 10 --retry-all-errors -C - -o "$J/$f.part" "https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct/resolve/main/$f"
  mv "$J/$f.part" "$J/$f"
done
