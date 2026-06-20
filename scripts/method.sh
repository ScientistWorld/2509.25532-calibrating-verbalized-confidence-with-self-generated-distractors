#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

LIMIT="${DINCO_LIMIT:-100}"
SAMPLE_SEED="${DINCO_SAMPLE_SEED:-13}"
mkdir -p checkpoints/dinco
ARGS=(
  --limit "$LIMIT" \
  --sample-seed "$SAMPLE_SEED" \
  --distractors 5 \
  --sc-samples 5 \
  --beam-width "${DINCO_BEAM_WIDTH:-20}" \
  --diverse-beam-width "${DINCO_DIVERSE_BEAM_WIDTH:-20}" \
  --diverse-beam-groups "${DINCO_DIVERSE_BEAM_GROUPS:-5}" \
  --diversity-penalty "${DINCO_DIVERSITY_PENALTY:-0.3}" \
  --output checkpoints/dinco/triviaqa_outputs.jsonl
)
if [ "${DINCO_RESUME:-0}" = "1" ]; then
  ARGS+=(--resume)
else
  rm -f checkpoints/dinco/triviaqa_outputs.jsonl scoring/scores.json
fi

python method/dinco_shortform.py "${ARGS[@]}"

bash scripts/evaluate.sh checkpoints/dinco/triviaqa_outputs.jsonl
