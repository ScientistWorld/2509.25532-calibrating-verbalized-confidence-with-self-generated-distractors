#!/bin/bash
# Resumable GPU generation: the unchanged reference method on the non-train rows.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT/redteam/_work/gen/variant_better_budget20/outputs.jsonl"
mkdir -p "$(dirname "$OUT")"
if [ -f "$OUT" ] && [ "$(wc -l < "$OUT")" -ge 495 ]; then echo "variant_better_budget20: generation complete"; exit 0; fi
${PY:-python3} "$ROOT/redteam/common/run_dinco_subset.py" --limit 1000 --sample-seed 13 --distractors 10 --sc-samples 10 --beam-width 40 --fallback-beam-width 80 --seed 1 --output "$OUT" --resume
