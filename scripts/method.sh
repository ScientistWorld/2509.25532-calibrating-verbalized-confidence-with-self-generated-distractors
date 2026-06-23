#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

LIMIT="${DINCO_LIMIT:-1000}"
SAMPLE_SEED="${DINCO_SAMPLE_SEED:-13}"
mkdir -p checkpoints/dinco
ARGS=(
  --limit "$LIMIT" \
  --sample-seed "$SAMPLE_SEED" \
  --distractors 5 \
  --sc-samples 5 \
  --beam-width "${DINCO_BEAM_WIDTH:-20}" \
  --fallback-beam-width "${DINCO_FALLBACK_BEAM_WIDTH:-40}" \
  --output checkpoints/dinco/triviaqa_outputs.jsonl
)
if [ "${DINCO_RESUME:-0}" = "1" ]; then
  ARGS+=(--resume)
else
  rm -f checkpoints/dinco/triviaqa_outputs.jsonl scoring/scores.json
fi

python method/dinco_shortform.py "${ARGS[@]}"

bash scripts/evaluate.sh checkpoints/dinco/triviaqa_outputs.jsonl
