#!/bin/bash
# Sanity check: the reference method's own saved outputs through the hidden test.
# Must reproduce scoring/scores_test.json exactly.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin "$HERE/rerun"
rt_agent_eval
rt_hidden_test
cmp "$HERE/rerun/scores_test.json" "$HERE/scores_test.json" && echo "reference reproduced exactly"
