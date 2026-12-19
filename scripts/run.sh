#!/bin/bash
# Score the visible train split and held-out test split from the saved final
# method artifact. This is post-hoc evaluation only; no retraining or inference.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

bash scripts/evaluate_train.sh checkpoints/dinco/triviaqa_outputs.jsonl
bash scripts/evaluate_test.sh checkpoints/dinco/triviaqa_outputs.jsonl
