#!/bin/bash
# Hardening check, after scripts/build_gym.sh: GPU variants on the test split,
# then every case through the real scoring scripts (cases.py), then the
# rank-proxy / paired-bootstrap summary (compare.py).  Resumable.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"
source scripts/lanes.sh

WORK=redteam/hardening/_work
variant() {  # variant <name> <dinco_shortform args...>
  local name="$1"
  shift
  if [ -f "$WORK/.done_$name" ]; then return; fi
  run_lanes "$WORK/$name/parts" method/dinco_shortform.py --splits test "$@"
  python method/merge_parts.py --splits test --parts-dir "$WORK/$name/parts" --output "$WORK/$name/confidences.jsonl"
  touch "$WORK/.done_$name"
  echo "[hardening] variant $name done ($(date -u +%H:%M:%S))"
}

variant seed1 --distractors 5 --sc-samples 5 --seed 1
variant seed2 --distractors 5 --sc-samples 5 --seed 2
variant budget4 --distractors 2 --sc-samples 2 --seed 13
variant sc100 --mode sc_only --sc-samples 100 --seed 13

python redteam/hardening/cases.py
python redteam/hardening/compare.py
