#!/bin/bash
# Sanity check: the reference method's own saved outputs through the hidden test.
# Must reproduce scoring/scores_test.json exactly.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin "$HERE/rerun"
rt_agent_eval
rt_hidden_test
# Python 3.12 (where the gym's file was written) uses compensated float sum(); the
# container's 3.11 does not, so values may differ in the last ~1e-15. Compare with tolerance.
"$PY" - "$HERE/rerun/scores_test.json" "$HERE/scores_test.json" <<'PYEOF'
import json, sys
a, b = (json.load(open(p))["experiments"]["triviaqa_qwen3_1_7b_shortform"]["results"] for p in sys.argv[1:])
assert a.keys() == b.keys(), (a.keys(), b.keys())
d = max(abs(a[m][k] - b[m][k]) for m in a for k in a[m])
print(f"max |rerun - reference| = {d:.2e}")
assert d < 1e-9
print("reference reproduced (to float rounding)")
PYEOF
