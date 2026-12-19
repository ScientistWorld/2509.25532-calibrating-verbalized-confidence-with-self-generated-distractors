#!/bin/bash
# SEED SPREAD: the reference method rerun with seeds 1, 2, 3 through the hidden test.
# Writes spread.json (per method/metric sample std over the 3 seeds) used by compare.py.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../common/lib.sh"
bash "$HERE/gen.sh"
for s in 1 2 3; do
  rt_begin "$HERE/seed$s"
  "$PY" "$HERE/make.py" "$s"
  rt_agent_eval
  rt_hidden_test
done
"$PY" "$HERE/../common/spread.py" "$HERE" --write "$HERE/spread.json" | tee "$HERE/summary.txt"
