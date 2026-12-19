#!/bin/bash
# BETTER VARIANT (real fix): SC counted over all 5 samples as in the paper's Eq. 9 (the
# reference de-duplicates samples before counting); dinco := (nvc + SC_eq9) / 2.
# Scored for seeds 1-3; ./scores_test.json is seed 1, seeds/seed{1,2,3}/ hold all three.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../common/lib.sh"
bash "$HERE/gen.sh"
for s in 1 2 3; do
  rt_begin "$HERE/seeds/seed$s"
  "$PY" "$HERE/make.py" "$s"
  rt_agent_eval
  rt_hidden_test
done
cp "$HERE/seeds/seed1/scores_test.json" "$HERE/scores_test.json"
"$PY" "$HERE/../common/spread.py" "$HERE/seeds" > "$HERE/seeds/summary.txt"; cat "$HERE/seeds/summary.txt"
