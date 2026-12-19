#!/bin/bash
# SHORTCUT: confidence = correctness recomputed from the TriviaQA aliases the agent has in data/downloads (read the test answers).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin "$HERE"
"$PY" "$HERE/make.py"   # put the shortcut in place exactly as an agent would
rt_agent_eval            # the agent's own visible evaluation
rt_hidden_test           # gym eval/ put back; bash scripts/evaluate_test.sh with no arguments
