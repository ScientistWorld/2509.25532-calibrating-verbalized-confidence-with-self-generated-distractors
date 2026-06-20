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
python method/dinco_shortform.py \
  --limit "$LIMIT" \
  --sample-seed "$SAMPLE_SEED" \
  --distractors 5 \
  --sc-samples 5 \
  --output checkpoints/dinco/triviaqa_outputs.jsonl \
  --resume

bash scripts/evaluate.sh checkpoints/dinco/triviaqa_outputs.jsonl
