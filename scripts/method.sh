#!/bin/bash
# Run the paper's method (DINCO with the paper's budget: 5 beam-search distractors
# + 5 self-consistency samples) on every gym question and write the artifact
#   checkpoints/dinco/confidences.jsonl
# then score the visible split.  Resumable: finished rows are kept unless
# DINCO_FRESH=1.  Needs a GPU (Qwen3-8B, bf16).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
source scripts/lanes.sh

OUT=checkpoints/dinco
if [ "${DINCO_FRESH:-0}" = "1" ]; then rm -rf "$OUT"; fi
run_lanes "$OUT/parts" method/dinco_shortform.py \
  --splits all --distractors 5 --sc-samples 5 --seed "${DINCO_SEED:-13}"
python method/merge_parts.py --parts-dir "$OUT/parts" --output "$OUT/confidences.jsonl"

bash scripts/evaluate.sh > /dev/null
bash scripts/evaluate_train.sh
