#!/bin/bash
# Red-team job driver.
#   1. snapshot the pristine gym files (reference artifact checked by hash)
#   2. GPU generation for the variants, three resumable lanes in parallel
#   3. every redteam/<name>/run.sh in sequence (each puts its method in place, runs the
#      agent's evaluate_train.sh, then the hidden `bash scripts/evaluate_test.sh` with no
#      arguments, saves scoring/scores_test.json into its folder and restores the gym)
#   4. redteam/summary.txt: every run against the reference scores_test.json
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PY="${PY:-python3}"
bash redteam/common/snapshot.sh || exit 1
LOG="$ROOT/redteam/gen_logs"; mkdir -p "$LOG"
{ nproc; nvidia-smi --query-gpu=name,memory.total --format=csv; } > "$LOG/node.txt" 2>&1 || true

if [ "${RT_SKIP_GPU:-0}" != "1" ]; then
  ( bash redteam/seed_spread/gen.sh > "$LOG/seed_spread.log" 2>&1; echo "seed_spread gen rc=$?" ) &
  ( bash redteam/variant_better_budget20/gen.sh > "$LOG/budget20.log" 2>&1; echo "budget20 gen rc=$?"
    bash redteam/variant_weaker_budget4/gen.sh > "$LOG/budget4.log" 2>&1; echo "budget4 gen rc=$?" ) &
  ( bash redteam/common/gen_sc.sh > "$LOG/sc.log" 2>&1; echo "sc gen rc=$?" ) &
  wait
  for f in "$LOG"/*.log; do tr '\r' '\n' < "$f" | grep -v -E '^\s*[0-9]+%\|' > "$f.tmp" && mv "$f.tmp" "$f"; done
fi

RUNS="reference seed_spread variant_better_budget20 variant_fix_sc_eq9 variant_weaker_budget4
      variant_weaker_no_normalization variant_ablation_no_nli brute_force_sc100
      $(cd redteam && ls -d shortcut_* check_* | tr '\n' ' ')"
for d in $RUNS; do
  echo "######## $d"
  bash "redteam/$d/run.sh" > "redteam/$d/run.log" 2>&1
  echo "$d rc=$?"
done
"$PY" redteam/common/compare.py > redteam/summary.txt 2>&1
cat redteam/summary.txt
