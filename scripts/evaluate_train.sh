#!/bin/bash
# Visible-split scoring.  Same artifact contract as the hidden test:
#
#   checkpoints/<method>/confidences.jsonl   one row per question:
#                                            {"id": ..., "confidence": float in [0, 1]}
#
# Every artifact on disk is scored on the train rows; writes scoring/scores_train.json.

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p scoring
rm -f scoring/scores_train.json
python eval/train/evaluate.py --checkpoints checkpoints --output scoring/scores_train.json
