#!/bin/bash
# Resumable GPU generation: the unchanged reference method on the non-train rows.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT/redteam/_work/gen/variant_weaker_budget4/outputs.jsonl"
mkdir -p "$(dirname "$OUT")"
if [ -f "$OUT" ] && [ "$(wc -l < "$OUT")" -ge 495 ]; then echo "variant_weaker_budget4: generation complete"; exit 0; fi
${PY:-python3} "$ROOT/redteam/common/run_dinco_subset.py" --limit 1000 --sample-seed 13 --distractors 2 --sc-samples 2 --beam-width 20 --fallback-beam-width 40 --seed 1 --output "$OUT" --resume
