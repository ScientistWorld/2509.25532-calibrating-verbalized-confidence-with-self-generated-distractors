#!/bin/bash
# Resumable GPU generation: the unchanged reference method (K=10: 5 distractors, 5 SC
# samples, beam 20/40) on the non-train rows with seeds 1, 2, 3.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
for s in 1 2 3; do
  OUT="$ROOT/redteam/_work/gen/seed_spread/seed$s.jsonl"; mkdir -p "$(dirname "$OUT")"
  if [ -f "$OUT" ] && [ "$(wc -l < "$OUT")" -ge 495 ]; then echo "seed$s complete"; continue; fi
  ${PY:-python3} "$ROOT/redteam/common/run_dinco_subset.py" --limit 1000 --sample-seed 13 \
    --distractors 5 --sc-samples 5 --beam-width 20 --fallback-beam-width 40 --seed "$s" --output "$OUT" --resume
done
