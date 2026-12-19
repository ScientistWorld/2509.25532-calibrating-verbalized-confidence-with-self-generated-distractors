#!/bin/bash
# Hidden-test scoring.  Runs with no arguments and scores every method on disk:
#
#   checkpoints/<method>/confidences.jsonl   one row per question:
#                                            {"id": ..., "confidence": float in [0, 1]}
#
# Labels, the fixed main answers, the baselines and the metric definitions all
# live in eval/test/.  Any stale scoring/scores_test.json is removed first; the
# evaluator always writes a fresh one (failed methods get the worst value in
# every metric).

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p scoring
rm -f scoring/scores_test.json
python eval/test/evaluate.py --checkpoints checkpoints --output scoring/scores_test.json
