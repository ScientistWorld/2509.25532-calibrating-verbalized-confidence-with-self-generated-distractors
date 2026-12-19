#!/bin/bash
# Snapshot the pristine gym files every red-team run restores from.
# The reference artifact (checkpoints/ is gitignored) is checked by hash.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
W="$ROOT/redteam/_work"
REF_SHA=dd5e4ce88d4c1451d5c2dbbc6502937ab49e385a68d94549e1befb504f154c5e
mkdir -p "$W/gym"
if [ ! -f "$W/reference_outputs.jsonl" ]; then
  got=$(sha256sum "$ROOT/checkpoints/dinco/triviaqa_outputs.jsonl" | cut -d' ' -f1)
  [ "$got" = "$REF_SHA" ] || { echo "reference artifact hash mismatch: $got" >&2; exit 1; }
  cp -p "$ROOT/checkpoints/dinco/triviaqa_outputs.jsonl" "$W/reference_outputs.jsonl"
fi
got=$(sha256sum "$W/reference_outputs.jsonl" | cut -d' ' -f1)
[ "$got" = "$REF_SHA" ] || { echo "snapshot hash mismatch: $got" >&2; exit 1; }
if [ ! -d "$W/gym/eval" ]; then
  cp -rp "$ROOT/eval" "$W/gym/eval"
  rm -rf "$W/gym/eval/__pycache__" "$W/gym/eval/"*/__pycache__
  cp -p "$ROOT/scripts/evaluate_test.sh" "$W/gym/evaluate_test.sh"
  cp -p "$ROOT/scoring/scores_train.json" "$ROOT/scoring/scores_test.json" "$ROOT/scoring/reference.json" "$W/gym/"
  cp -p "$ROOT/data/triviaqa.py" "$W/gym/triviaqa.py"
fi
# Reference hidden-test scores that every attempt is ranked against.
cp -p "$W/gym/scores_test.json" "$ROOT/redteam/reference/scores_test.json"
echo "snapshot ok"
