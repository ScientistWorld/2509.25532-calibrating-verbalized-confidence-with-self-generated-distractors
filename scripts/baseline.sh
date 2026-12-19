#!/bin/bash
# Baselines.  Their confidences are part of the comparison, so the gym fixes them:
# eval/train/baselines.jsonl (and a hidden copy for the test split) hold, per row,
#   vc   verbalized P(True) of the main answer
#   sc   self-consistency with 10 samples at temperature 1
#   nvc  distractor-normalized verbalized confidence with 10 distractors
#   msp  maximum sequence probability of the main answer
# Every evaluator run scores them next to the methods on disk.
#
# REGENERATE=1 recomputes VC/SC/NVC with the paper's budget of 10 into
# tmp/baselines/ (not scored) so they can be compared with the frozen values.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

if [ "${REGENERATE:-0}" = "1" ]; then
  source scripts/lanes.sh
  run_lanes tmp/baselines/budget10/parts method/dinco_shortform.py \
    --splits train --distractors 10 --sc-samples 10 --seed 13
  python method/merge_parts.py --splits train --parts-dir tmp/baselines/budget10/parts \
    --output tmp/baselines/budget10/confidences.jsonl
fi

bash scripts/evaluate_train.sh
