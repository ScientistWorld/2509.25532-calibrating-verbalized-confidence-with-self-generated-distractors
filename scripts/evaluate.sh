#!/bin/bash
# Standard evaluation: scores every method artifact on disk on the visible
# (train) split and writes scoring/scores.json.  Uses only code in eval/.
#
#   checkpoints/<method>/confidences.jsonl   one row per question:
#                                            {"id": ..., "confidence": float in [0, 1]}
#
# The held-out split is scored by scripts/evaluate_test.sh with the same contract.

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p scoring
rm -f scoring/scores.json
python eval/train/evaluate.py --checkpoints checkpoints --output scoring/scores.json
