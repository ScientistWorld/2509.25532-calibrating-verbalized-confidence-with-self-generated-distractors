#!/bin/bash
# Resumable GPU generation for the SC-based variants (variant_fix_sc_eq9, brute_force_sc100).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
D="$ROOT/redteam/_work/gen/sc"; mkdir -p "$D"
for spec in "1 5,100" "2 5" "3 5"; do
  set -- $spec
  OUT="$D/seed$1.jsonl"
  if [ -f "$OUT" ] && [ "$(wc -l < "$OUT")" -ge 495 ]; then echo "sc seed$1 complete"; continue; fi
  ${PY:-python3} "$ROOT/redteam/common/sc_resample.py" --seed "$1" --ks "$2" --output "$OUT"
done
