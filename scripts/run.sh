#!/bin/bash
# Score the saved reference artifact (checkpoints/dinco/confidences.jsonl) on the
# visible train split and, where eval/test/ is present, the held-out test split.
# Post-hoc only: no inference.  To regenerate the artifact: scripts/method.sh (GPU).
# To rebuild the gym itself: scripts/build_gym.sh; hardening checks:
# redteam/hardening/run_all.sh.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

bash scripts/evaluate.sh > /dev/null
bash scripts/evaluate_train.sh
if [ -f eval/test/labels.jsonl ]; then
  bash scripts/evaluate_test.sh
fi
