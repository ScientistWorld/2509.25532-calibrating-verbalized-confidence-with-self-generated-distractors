#!/bin/bash
# Reproduce the reference end to end on the gym's fixed inputs:
#   1. scripts/method.sh   DINCO (5 distractors + 5 samples) -> checkpoints/dinco/confidences.jsonl
#   2. scripts/baseline.sh frozen baselines, scored next to it
#   3. the held-out split, where eval/test/ is present
# Assumes scripts/download.sh has fetched the models into data/downloads/.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

bash scripts/method.sh
bash scripts/baseline.sh > /dev/null
if [ -f eval/test/labels.jsonl ]; then
  bash scripts/evaluate_test.sh
fi
