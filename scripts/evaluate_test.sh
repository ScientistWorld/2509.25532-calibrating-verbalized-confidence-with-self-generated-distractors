#!/bin/bash
# Evaluate the held-out test slice of the benchmark.
#
# Mirrors scripts/evaluate.sh's artifact contract. When scoring/scores_train.json
# exists, the test pass evaluates exactly the method names present there.

set -e

cd /home/user

mkdir -p scoring

INPUT="${1:-checkpoints/dinco/triviaqa_outputs.jsonl}"
python eval/test/evaluate.py \
  --input "$INPUT" \
  --output scoring/scores_test.json \
  --train-scores scoring/scores_train.json
